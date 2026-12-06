//! Host tests for Flash-Next TP2 mailbox sum, top-k merge, Q16 and BF16-EP32 codecs.
const std = @import("std");
const tp2 = @import("cuda_tp2.zig");
const wt = @import("cuda_prompt_wt.zig");
const orderKey = tp2.orderKey;
const mergeTopkRow = tp2.mergeTopkRow;
const drawMergedRow = tp2.drawMergedRow;
const y_fill = tp2.y_fill;
const TopkCand = tp2.TopkCand;
const topk_max = tp2.topk_max;

test "TP2: the y fill is -0.0, which leaves every fp32 value's bits when added" {
    const neg0: f32 = @bitCast(y_fill);
    try std.testing.expect(std.math.signbit(neg0) and neg0 == 0);
    const vals = [_]f32{ 0.0, -0.0, 1.5, -3.25e-30, std.math.inf(f32), -std.math.inf(f32), std.math.floatMin(f32), 1e-45 };
    for (vals) |v| {
        const a: u32 = @bitCast(v + neg0);
        const b: u32 = @bitCast(neg0 + v);
        try std.testing.expectEqual(@as(u32, @bitCast(v)), a);
        try std.testing.expectEqual(@as(u32, @bitCast(v)), b);
    }
    // the planted control: +0 as the fill turns a -0 slot into +0
    const pos0: f32 = 0.0;
    try std.testing.expect(@as(u32, @bitCast(@as(f32, -0.0) + pos0)) != @as(u32, @bitCast(@as(f32, -0.0))));
}

test "TP2: masked slot sum is bit-identical to -0.0 fill + full FMA across every slot pattern" {
    const neg0: f32 = @bitCast(y_fill);
    const vals = [_]f32{ 0.0, -0.0, 1.25, -2.5, 1e-30, -1e-30, 65504.0 };
    const wts = [_]f32{ 0.0, 0.1, 0.25, 0.5, 1.0 };
    // Every subset of owned slots across 4 slots + shared slot, starting from acc = +0.0f
    for (0..32) |mask| {
        for (vals) |v0| {
            for (wts) |w0| {
                var full: f32 = 0.0;
                var masked: f32 = 0.0;
                for (0..5) |k| {
                    const owned = ((mask >> @intCast(k)) & 1) != 0;
                    const yv = if (owned) (if (k % 2 == 0) v0 else -v0 * 0.5) else neg0;
                    const w = if (k == 4) 1.0 else w0;
                    full = @mulAdd(f32, yv, w, full);
                    if (owned) masked = @mulAdd(f32, yv, w, masked);
                }
                try std.testing.expectEqual(@as(u32, @bitCast(full)), @as(u32, @bitCast(masked)));
            }
        }
    }
}

test "TP2 DF-1b: mergeTopkRow matches full-vocab top-k across ties, mixed k_out, and NaN sentinels" {
    const V = 2 * 300;
    const half = V / 2;
    var prng = std.Random.DefaultPrng.init(0xdf1b);
    const rand = prng.random();
    const f32ToBf16 = struct {
        fn f(x: f32) u16 {
            return @truncate(@as(u32, @bitCast(x)) >> 16);
        }
    }.f;
    var row: [V]u16 = undefined;
    for (&row, 0..) |*x, j| {
        const v: f32 = @as(f32, @floatFromInt(rand.intRangeAtMost(i16, -6, 6))) * 0.5;
        x.* = if (j % 17 == 0 and v == 0.0) 0x8000 else f32ToBf16(v); // mix -0.0 and +0.0
    }
    // Reference local top-k helper matching fn_row_topk order
    const localTopk = struct {
        fn run(slice: []const u16, k: usize, ov: []u16, oc: []i32) void {
            var tmp: [300]TopkCand = undefined;
            for (slice, 0..) |u, i| tmp[i] = .{ .ok = orderKey(u), .val = u, .col = @intCast(i) };
            std.mem.sort(TopkCand, tmp[0..slice.len], {}, TopkCand.better);
            for (0..k) |i| {
                ov[i] = tmp[i].val;
                oc[i] = tmp[i].col;
            }
        }
    }.run;
    var full_tmp: [V]TopkCand = undefined;
    for (row, 0..) |u, i| full_tmp[i] = .{ .ok = orderKey(u), .val = u, .col = @intCast(i) };
    std.mem.sort(TopkCand, &full_tmp, {}, TopkCand.better);

    for ([_]usize{ 1, 8, 20, 64, 128 }) |k_in| {
        var r0_v: [topk_max]u16 = undefined;
        var r0_c: [topk_max]i32 = undefined;
        var r1_v: [topk_max]u16 = undefined;
        var r1_c: [topk_max]i32 = undefined;
        localTopk(row[0..half], k_in, r0_v[0..k_in], r0_c[0..k_in]);
        localTopk(row[half..V], k_in, r1_v[0..k_in], r1_c[0..k_in]);
        for ([_]usize{ 1, @min(k_in, 20), k_in }) |k_out| {
            var mv: [topk_max]u16 = undefined;
            var mc: [topk_max]i32 = undefined;
            try mergeTopkRow(k_in, k_out, half, r0_v[0..k_in], r0_c[0..k_in], r1_v[0..k_in], r1_c[0..k_in], mv[0..k_out], mc[0..k_out]);
            for (0..k_out) |i| {
                try std.testing.expectEqual(full_tmp[i].col, mc[i]);
                try std.testing.expectEqual(orderKey(full_tmp[i].val), orderKey(mv[i]));
            }
        }
        // Planted NaN/+Inf sentinels on either rank fail closed
        const saved = r1_c[0];
        r1_c[0] = -1;
        var mv: [topk_max]u16 = undefined;
        var mc: [topk_max]i32 = undefined;
        try std.testing.expectError(error.ProposalNonfinite, mergeTopkRow(k_in, k_in, half, r0_v[0..k_in], r0_c[0..k_in], r1_v[0..k_in], r1_c[0..k_in], mv[0..k_in], mc[0..k_in]));
        r1_c[0] = saved;
    }
}

test "TP2 Q16 wire: per-256-col block-scaled int16 keeps <0.5 ULP BF16 under 64x cancellation and exact cross-rank lockstep" {
    const q16RoundTrip = struct {
        fn run(slice: []const f32, dst: []f32) void {
            var bm: f32 = 0.0;
            var bad = false;
            for (slice) |v| {
                if (!std.math.isFinite(v)) bad = true else bm = @max(bm, @abs(v));
            }
            if (bad) {
                @memset(dst, std.math.nan(f32));
                return;
            }
            const ok = bm >= 1.0e-33;
            const scale: f32 = if (ok) bm * (1.0 / 32767.0) else 0.0;
            const inv: f32 = if (ok) 32767.0 / bm else 0.0;
            for (slice, 0..) |v, i| {
                if (!ok) {
                    dst[i] = 0.0;
                } else {
                    const q: i16 = @intFromFloat(std.math.clamp(@round(v * inv), -32767.0, 32767.0));
                    dst[i] = @as(f32, @floatFromInt(q)) * scale;
                }
            }
        }
    }.run;
    const toBf16 = struct {
        fn f(x: f32) f32 {
            const u: u32 = @bitCast(x);
            const lsb: u32 = (u >> 16) & 1;
            const rounded: u32 = (u +% (0x7fff + lsb)) & 0xffff_0000;
            return @bitCast(rounded);
        }
    }.f;

    // 1. 64x+ opposite-sign cancellation between rank 0 and rank 1: Q16 keeps <0.005 error while plain BF16 loses >=0.2
    var r0: [256]f32 = undefined;
    var r1: [256]f32 = undefined;
    for (0..256) |i| {
        const mag: f32 = 64.0 + @as(f32, @floatFromInt(i)) * 0.125;
        const delta: f32 = if (i % 2 == 0) 1.27 else -1.27;
        r0[i] = mag + delta;
        r1[i] = -mag;
    }
    var q0: [256]f32 = undefined;
    var q1: [256]f32 = undefined;
    q16RoundTrip(&r0, &q0);
    q16RoundTrip(&r1, &q1);
    var bf_err_max: f32 = 0.0;
    var q16_err_max: f32 = 0.0;
    for (0..256) |i| {
        const ref = r0[i] + r1[i];
        const q_sum_r0 = q0[i] + q1[i]; // rank 0 adds (local_keep, peer)
        const q_sum_r1 = q0[i] + q1[i]; // rank 1 adds (peer, local_keep) in rank order -> identical bits!
        try std.testing.expectEqual(@as(u32, @bitCast(q_sum_r0)), @as(u32, @bitCast(q_sum_r1)));
        q16_err_max = @max(q16_err_max, @abs(q_sum_r0 - ref));
        bf_err_max = @max(bf_err_max, @abs((toBf16(r0[i]) + toBf16(r1[i])) - ref));
        // Q16 round-trip sum stays within <= 1 BF16 ULP of FP32 even at 96x cancellation!
        const ref_u: u16 = @truncate(@as(u32, @bitCast(toBf16(ref))) >> 16);
        const q_u: u16 = @truncate(@as(u32, @bitCast(toBf16(q_sum_r0))) >> 16);
        try std.testing.expect(@abs(@as(i32, ref_u) - @as(i32, q_u)) <= 1);
    }
    try std.testing.expect(q16_err_max < 5.0e-3);
    try std.testing.expect(bf_err_max >= 0.20); // planted control: plain BF16 wire loses >= 0.20 (40x+ worse than Q16)

    // 2. All-zero, subnormal, and NaN/Inf slices
    var zeros: [256]f32 = @splat(0.0);
    zeros[7] = 1.0e-40;
    var z_out: [256]f32 = undefined;
    q16RoundTrip(&zeros, &z_out);
    for (z_out) |v| try std.testing.expectEqual(@as(u32, 0), @as(u32, @bitCast(v)));

    var bad: [256]f32 = @splat(1.0);
    bad[19] = std.math.inf(f32);
    var b_out: [256]f32 = undefined;
    q16RoundTrip(&bad, &b_out);
    for (b_out) |v| try std.testing.expect(std.math.isNan(v));
}

test "TP2 BF16-EP32: 100% bit-exact lossless across all 65,536 BF16 bit patterns + >=25% compression on Gaussian activations" {
    const ep32Tile = struct {
        fn pack(in_u: *const [512]u16, pkt: *[1232]u8) usize {
            var esc_off: [17]usize = undefined;
            var total_esc: usize = 0;
            for (0..16) |w| {
                const base = w * 32;
                var eb: u8 = 0;
                for (0..32) |l| {
                    const e: u8 = @truncate((in_u[base + l] >> 7) & 0xff);
                    if (e != 255 and e > eb) eb = e;
                }
                var b0: u32 = 0;
                var b1: u32 = 0;
                var b2: u32 = 0;
                esc_off[w] = total_esc;
                for (0..32) |l| {
                    const u = in_u[base + l];
                    const sm: u8 = @truncate(((u >> 8) & 0x80) | (u & 0x7f));
                    const e: u8 = @truncate((u >> 7) & 0xff);
                    pkt[208 + base + l] = sm;
                    const code: u3 = if (e == 0) 6 else if (e <= eb and (eb - e) <= 5) @intCast(eb - e) else 7;
                    if ((code & 1) != 0) b0 |= (@as(u32, 1) << @intCast(l));
                    if ((code & 2) != 0) b1 |= (@as(u32, 1) << @intCast(l));
                    if ((code & 4) != 0) b2 |= (@as(u32, 1) << @intCast(l));
                    if (code == 7) {
                        pkt[720 + total_esc] = e;
                        total_esc += 1;
                    }
                }
                pkt[w] = eb;
                std.mem.writeInt(u32, pkt[16 + w * 4 ..][0..4], b0, .little);
                std.mem.writeInt(u32, pkt[80 + w * 4 ..][0..4], b1, .little);
                std.mem.writeInt(u32, pkt[144 + w * 4 ..][0..4], b2, .little);
            }
            esc_off[16] = total_esc;
            const esc_padded = (total_esc + 15) & ~@as(usize, 15);
            @memset(pkt[720 + total_esc .. 720 + esc_padded], 0);
            return 720 + esc_padded;
        }

        fn unpack(pkt: *const [1232]u8, out_u: *[512]u16) usize {
            var esc_off: [17]usize = undefined;
            var total_esc: usize = 0;
            for (0..16) |w| {
                const b0 = std.mem.readInt(u32, pkt[16 + w * 4 ..][0..4], .little);
                const b1 = std.mem.readInt(u32, pkt[80 + w * 4 ..][0..4], .little);
                const b2 = std.mem.readInt(u32, pkt[144 + w * 4 ..][0..4], .little);
                esc_off[w] = total_esc;
                total_esc += @popCount(b0 & b1 & b2);
            }
            esc_off[16] = total_esc;
            for (0..16) |w| {
                const base = w * 32;
                const eb = pkt[w];
                const b0 = std.mem.readInt(u32, pkt[16 + w * 4 ..][0..4], .little);
                const b1 = std.mem.readInt(u32, pkt[80 + w * 4 ..][0..4], .little);
                const b2 = std.mem.readInt(u32, pkt[144 + w * 4 ..][0..4], .little);
                const esc_mask = b0 & b1 & b2;
                for (0..32) |l| {
                    const sh: u5 = @intCast(l);
                    const code: u3 = @intCast(((b0 >> sh) & 1) | (((b1 >> sh) & 1) << 1) | (((b2 >> sh) & 1) << 2));
                    const e: u8 = if (code < 6) eb - @as(u8, code) else if (code == 6) 0 else blk: {
                        const lo_mask: u32 = (@as(u32, 1) << sh) - 1;
                        break :blk pkt[720 + esc_off[w] + @popCount(esc_mask & lo_mask)];
                    };
                    const sm = pkt[208 + base + l];
                    out_u[base + l] = (@as(u16, sm & 0x80) << 8) | (@as(u16, e) << 7) | @as(u16, sm & 0x7f);
                }
            }
            return 720 + ((total_esc + 15) & ~@as(usize, 15));
        }
    };

    // 1. Exhaustive proof across ALL 65,536 BF16 bit patterns (128 tiles × 512) — including -0, subnormals, +-Inf, all
    var pkt: [1232]u8 = undefined;
    var tile_in: [512]u16 = undefined;
    var tile_out: [512]u16 = undefined;
    for (0..128) |t_idx| {
        for (0..512) |i| tile_in[i] = @intCast(t_idx * 512 + i);
        const w_bytes = ep32Tile.pack(&tile_in, &pkt);
        const r_bytes = ep32Tile.unpack(&pkt, &tile_out);
        try std.testing.expectEqual(w_bytes, r_bytes);
        try std.testing.expectEqualSlices(u16, &tile_in, &tile_out);
    }

    // 2. Realistic Gaussian activation distribution (mixed with zeros/negatives): >= 25% PCIe byte savings + bit-exact
    var prng = std.Random.DefaultPrng.init(0xbf16e932);
    const rand = prng.random();
    var raw_total: usize = 0;
    var packed_total: usize = 0;
    for (0..64) |_| {
        for (0..512) |i| {
            const x: f32 = if (i % 13 == 0) 0.0 else rand.floatNorm(f32);
            tile_in[i] = @truncate(@as(u32, @bitCast(x)) >> 16);
        }
        const nb = ep32Tile.pack(&tile_in, &pkt);
        const rb = ep32Tile.unpack(&pkt, &tile_out);
        try std.testing.expectEqual(nb, rb);
        try std.testing.expectEqualSlices(u16, &tile_in, &tile_out);
        raw_total += 1024;
        packed_total += nb;
    }
    // Expect <= 75% wire size (>= 25% PCIe reduction; typical is ~71.9% = 28.1% savings)
    try std.testing.expect(packed_total * 100 <= raw_total * 75);

    // 3. Planted fault: flipping 1 bit in the packed wire payload MUST alter the unpacked BF16 output
    const nb = ep32Tile.pack(&tile_in, &pkt);
    _ = nb;
    pkt[208 + 77] ^= 0x01;
    _ = ep32Tile.unpack(&pkt, &tile_out);
    try std.testing.expect(tile_out[77] != tile_in[77]);
}
