//! Host tests for Flash-Next DFlash2 context, plain rule, graph keys and compacted selection.
const std = @import("std");
const df = @import("dflash.zig");
const wt = @import("cuda_prompt_wt.zig");
const frame = @import("dflash_frame.zig");
const select = @import("dflash_select.zig");
const BLOCK = df.BLOCK;
const Drafter = df.Drafter;
const BlockGraphKey = df.BlockGraphKey;
const promptRun = df.promptRun;
const plainRule = df.plainRule;
const plainStreams = df.plainStreams;
const plainContext = df.plainContext;
const Run = df.Run;
const Plain = df.Plain;
const Slot = df.Slot;
const D = df.D;
const RANK = df.RANK;
const CW = df.CW;
const TAP_ROW = df.TAP_ROW;
const ring_bytes = df.ring_bytes;
const PROJ = df.PROJ;
const TOPK = df.TOPK;
const Req = df.Req;
const QKV = df.QKV;
const MAX_S = df.MAX_S;
const sort = df.sort;

test "a prompt keeps only its last window's rows in the drafter's context" {
    try std.testing.expectEqual(@as(?Run, null), try promptRun(1, 0, 0, 100, 3000, 4096));
    const r = (try promptRun(1, 0, 900, 200, 3000, 4096)).?;
    try std.testing.expectEqual(@as(usize, 148), r.n); // rows 952..1099 of 3000: past 3000 - 2048
    try std.testing.expectEqual(@as(i64, 952), r.pos0);
    try std.testing.expectEqual(@as(u64, 52 * TAP_ROW), r.taps);
    const all = (try promptRun(1, 0, 0, 500, 500, 4096)).?;
    try std.testing.expectEqual(@as(usize, 500), all.n);
    try std.testing.expectError(error.DrafterContextTooWide, promptRun(1, 0, 0, 5000, 5000, 4096));
}

test "the plain rule: enough streams at a long enough mean context draft none, and 0 turns it off" {
    const p: Plain = .{};
    try std.testing.expect(p.holds(12, 12 * 2048));
    try std.testing.expect(p.holds(16, 16 * 3000));
    try std.testing.expect(!p.holds(11, 11 * 9000)); // too few streams
    try std.testing.expect(!p.holds(16, 16 * 2048 - 1)); // a mean just short
    try std.testing.expect(!p.holds(0, 0));
    try std.testing.expect(!(Plain{ .streams = 0 }).holds(32, 32 * 9000));
    try std.testing.expect(!(Plain{ .context = 0 }).holds(32, 32 * 9000));
    try std.testing.expect((Plain{ .streams = 1, .context = 1 }).holds(1, 1));
}

test "a plain round's request feeds its context and stays out of the block pass" {
    var slots: [3]Slot = undefined;
    for (&slots, 0..) |*s, i| s.* = .{ .ring = .{ .d = undefined, .ptr = 0x1000 * (i + 1), .len = ring_bytes } };
    // a's verify rows are this round's; b's are a round old; c keeps none
    slots[0].v_step = 5;
    slots[0].v_row0 = 3;
    slots[0].v_rows = 2;
    slots[0].v_pos0 = 100;
    slots[1].v_step = 4;
    slots[1].v_rows = 1;
    slots[1].v_pos0 = 49;
    var outs: [3][BLOCK - 1]u32 = undefined;
    var probs: [3][BLOCK - 1]f64 = undefined;
    const reqs = [_]Req{
        .{ .slot = &slots[0], .pos = 101, .n = 1, .anchor = 7, .propose = false, .out = &outs[0], .probs = &probs[0] },
        .{ .slot = &slots[1], .pos = 50, .n = 1, .anchor = 8, .out = &outs[1], .probs = &probs[1] },
        .{ .slot = &slots[2], .pos = 9, .n = 0, .anchor = 9, .out = &outs[2], .probs = &probs[2] },
    };
    var runs: [MAX_S]Run = undefined;
    var active: [MAX_S]Req = undefined;
    var lost: u64 = 0;
    const got = sort(5, 0x10_0000, &reqs, &runs, &active, &lost);
    // the plain request's kept row still goes into its ring
    try std.testing.expectEqual(@as(usize, 1), got.runs.len);
    try std.testing.expectEqual(Run{ .ring = 0x1000, .taps = 0x10_0000 + 3 * TAP_ROW, .n = 1, .pos0 = 100 }, got.runs[0]);
    // and only the proposing ones take block rows, in order
    try std.testing.expectEqual(@as(usize, 2), got.active.len);
    try std.testing.expectEqual(@as(u32, 8), got.active[0].anchor);
    try std.testing.expectEqual(@as(u32, 9), got.active[1].anchor);
    // b's rows were gone: its context restarts at its position
    try std.testing.expectEqual(@as(u64, 1), lost);
    try std.testing.expectEqual(@as(i64, 50), slots[1].from);
    try std.testing.expectEqual(@as(i64, 0), slots[0].from);
    // a round with none proposing has runs to ingest and no block pass
    var plain = reqs;
    for (&plain) |*q| q.propose = false;
    slots[1].v_step = 5;
    const none = sort(5, 0x10_0000, &plain, &runs, &active, &lost);
    try std.testing.expectEqual(@as(usize, 0), none.active.len);
    try std.testing.expectEqual(@as(usize, 2), none.runs.len);
    try std.testing.expectEqual(@as(u64, 1), lost);
}

test "the drafter's widths are Flash Next's" {
    try std.testing.expectEqual(@as(usize, 2560), D);
    try std.testing.expectEqual(@as(usize, 640), PROJ);
    try std.testing.expectEqual(@as(usize, 6144), QKV);
    try std.testing.expectEqual(@as(u64, 41_943_040), ring_bytes);
}

test "DF-5 BlockGraphKey changes when FITQ kit_gen or head buffer changes (reserveHalves safety)" {
    const a: BlockGraphKey = .{ .s = 1, .attn_mode = 0, .dp = false, .gather_mixed = false, .sc_h = 0x1000, .sc_mixed = 0x2000, .sc_xsm = 0x3000, .kit_gen = 1, .fitq_head = 0x4000 };
    var b = a;
    b.kit_gen = 2;
    try std.testing.expect(!std.meta.eql(a, b));
    var c = a;
    c.fitq_head = 0x5000;
    try std.testing.expect(!std.meta.eql(a, c));
}

test "W4-E dflash_select matches bit-for-bit between compacted 7-row and uncompacted 8-row layouts" {
    const alloc = std.testing.allocator;
    const S = 2;
    const vocab_sub = 32;
    const pred = try alloc.alloc(u16, vocab_sub * RANK);
    defer alloc.free(pred);
    const succ = try alloc.alloc(u16, vocab_sub * RANK);
    defer alloc.free(succ);
    for (pred, 0..) |*v, idx| v.* = @as(u16, @intCast((@as(u32, @bitCast(@as(f32, @floatFromInt(@mod(idx, 7))) * 0.1 - 0.3))) >> 16));
    for (succ, 0..) |*v, idx| v.* = @as(u16, @intCast((@as(u32, @bitCast(@as(f32, @floatFromInt(@mod(idx + 3, 5))) * 0.1 - 0.2))) >> 16));

    const cand8 = try alloc.alloc(i32, S * BLOCK * CW);
    defer alloc.free(cand8);
    const gh8 = try alloc.alloc(f32, S * BLOCK * RANK);
    defer alloc.free(gh8);
    const cand7 = try alloc.alloc(i32, S * (BLOCK - 1) * CW);
    defer alloc.free(cand7);
    const gh7 = try alloc.alloc(f32, S * (BLOCK - 1) * RANK);
    defer alloc.free(gh7);
    @memset(cand8, 0);
    @memset(gh8, 999.0); // poisoned anchor slot 0

    for (0..S) |s| {
        for (1..BLOCK) |t| {
            const r8 = s * BLOCK + t;
            const r7 = s * (BLOCK - 1) + (t - 1);
            for (0..TOPK) |m| {
                const tok: i32 = @intCast((s * 13 + t * 5 + m) % vocab_sub);
                const val: f32 = @as(f32, @floatFromInt(TOPK - m)) * 0.25 + @as(f32, @floatFromInt(s + t)) * 0.1;
                cand8[r8 * CW + m] = tok;
                cand8[r8 * CW + TOPK + m] = @bitCast(val);
                cand7[r7 * CW + m] = tok;
                cand7[r7 * CW + TOPK + m] = @bitCast(val);
            }
            for (0..RANK) |k| {
                const gv: f32 = @as(f32, @floatFromInt((r7 * 3 + k) % 11)) * 0.05;
                gh8[r8 * RANK + k] = gv;
                gh7[r7 * RANK + k] = gv;
            }
        }
    }

    var dr8: Drafter = undefined;
    dr8.pred = pred;
    dr8.succ = succ;
    dr8.cand = cand8;
    dr8.gh = gh8;
    dr8.temp = 1.0;
    dr8.head64 = false;

    var dr7 = dr8;
    dr7.cand = cand7;
    dr7.gh = gh7;
    dr7.head64 = true;

    var slot: Slot = undefined;
    for (0..S) |s| {
        var out8: [BLOCK - 1]u32 = undefined;
        var prob8: [BLOCK - 1]f64 = undefined;
        var out7: [BLOCK - 1]u32 = undefined;
        var prob7: [BLOCK - 1]f64 = undefined;
        select.select(&dr8, s, .{ .slot = &slot, .pos = 10, .n = 0, .anchor = @intCast(s + 1), .out = &out8, .probs = &prob8 }, df.BLOCK - 1);
        select.select(&dr7, s, .{ .slot = &slot, .pos = 10, .n = 0, .anchor = @intCast(s + 1), .out = &out7, .probs = &prob7 }, df.BLOCK - 1);
        try std.testing.expectEqualSlices(u32, &out8, &out7);
        try std.testing.expectEqualSlices(f64, &prob8, &prob7);
    }
}

test "B3 dflash_select: selectBatch matches scalar select bit-for-bit across 16 streams (with planted control)" {
    const alloc = std.testing.allocator;
    const S = MAX_S;
    const vocab_sub = 64;
    const pred = try alloc.alloc(u16, vocab_sub * RANK);
    defer alloc.free(pred);
    const succ = try alloc.alloc(u16, vocab_sub * RANK);
    defer alloc.free(succ);
    for (pred, 0..) |*v, idx| v.* = @as(u16, @intCast((@as(u32, @bitCast(@as(f32, @floatFromInt(@mod(idx * 5 + 1, 13))) * 0.09 - 0.5))) >> 16));
    for (succ, 0..) |*v, idx| v.* = @as(u16, @intCast((@as(u32, @bitCast(@as(f32, @floatFromInt(@mod(idx * 3 + 7, 11))) * 0.08 - 0.4))) >> 16));

    const P = BLOCK - 1;
    const cand = try alloc.alloc(i32, S * P * CW);
    defer alloc.free(cand);
    const gh = try alloc.alloc(f32, S * P * RANK);
    defer alloc.free(gh);
    for (0..S) |s| for (0..P) |p_idx| {
        const r = s * P + p_idx;
        for (0..TOPK) |m| {
            cand[r * CW + m] = @intCast((s * 17 + p_idx * 7 + m * 3) % vocab_sub);
            const lg: f32 = @as(f32, @floatFromInt(TOPK - m)) * 0.15 + @as(f32, @floatFromInt(s)) * 0.03;
            cand[r * CW + TOPK + m] = @bitCast(lg);
        }
        for (0..RANK) |k| gh[r * RANK + k] = @as(f32, @floatFromInt((r * 11 + k * 5) % 17)) * 0.04 - 0.3;
    };

    var dr: Drafter = undefined;
    dr.pred = pred;
    dr.succ = succ;
    dr.cand = cand;
    dr.gh = gh;
    dr.temp = 1.0;
    dr.head64 = true;

    var slot: Slot = undefined;
    var out_ref: [S][P]u32 = undefined;
    var prob_ref: [S][P]f64 = undefined;
    var out_par: [S][P]u32 = undefined;
    var prob_par: [S][P]f64 = undefined;
    var reqs_par: [S]Req = undefined;
    for (0..S) |s| {
        const q_ref: Req = .{ .slot = &slot, .pos = 100, .n = 0, .anchor = @intCast((s * 7 + 3) % vocab_sub), .out = &out_ref[s], .probs = &prob_ref[s] };
        select.select(&dr, s, q_ref, df.BLOCK - 1);
        reqs_par[s] = .{ .slot = &slot, .pos = 100, .n = 0, .anchor = @intCast((s * 7 + 3) % vocab_sub), .out = &out_par[s], .probs = &prob_par[s] };
    }
    select.selectBatch(&dr, cand, gh, &reqs_par, df.BLOCK - 1);
    for (0..S) |s| {
        try std.testing.expectEqualSlices(u32, &out_ref[s], &out_par[s]);
        for (prob_ref[s], prob_par[s]) |a, b| try std.testing.expectEqual(@as(u64, @bitCast(a)), @as(u64, @bitCast(b)));
    }
    // Planted control: perturbing one candidate logit changes output and must fail bit-match.
    cand[TOPK] = @bitCast(@as(f32, 100.0));
    select.selectBatch(&dr, cand, gh, reqs_par[0..1], df.BLOCK - 1);
    var changed = false;
    for (prob_ref[0], prob_par[0]) |a, b| if (@as(u64, @bitCast(a)) != @as(u64, @bitCast(b))) {
        changed = true;
    };
    try std.testing.expect(changed);
}

test "B3 coalesceRuns merges contiguous tap spans and separates gaps" {
    const runs = [_]Run{
        .{ .ring = 0x1000, .taps = 0x100000, .n = 3, .pos0 = 10 },
        .{ .ring = 0x2000, .taps = 0x100000 + 3 * TAP_ROW, .n = 4, .pos0 = 20 },
        .{ .ring = 0x3000, .taps = 0x100000 + 9 * TAP_ROW, .n = 2, .pos0 = 30 },
        .{ .ring = 0x4000, .taps = 0x100000 + 11 * TAP_ROW, .n = 5, .pos0 = 40 },
    };
    var out: [MAX_S]df.CopySpan = undefined;
    const spans = df.coalesceRuns(&runs, &out);
    try std.testing.expectEqual(@as(usize, 2), spans.len);
    try std.testing.expectEqual(df.CopySpan{ .dst_row = 0, .taps = 0x100000, .n = 7 }, spans[0]);
    try std.testing.expectEqual(df.CopySpan{ .dst_row = 7, .taps = 0x100000 + 9 * TAP_ROW, .n = 7 }, spans[1]);
    try std.testing.expect(df.overlapOptOn());
}

test {
    _ = @import("dflash_taps.zig");
    _ = @import("dflash_mm.zig");
}
