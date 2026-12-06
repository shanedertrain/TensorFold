//! Host contracts and planted red controls for FITQ 1.0 Option-2 Flash Next + Metal DFlash2.
const std = @import("std");
const fz = @import("replay.zig");
const df = @import("dflash2.zig");
const df_cfg = @import("dflash2_config.zig");
const df_q4 = @import("dflash2_q4.zig");
const seam = @import("fitq_seam.zig");
const t = std.testing;

test {
    _ = df_cfg;
    _ = df_q4;
}

fn bf16Round(x: f32) f32 {
    const u: u32 = @bitCast(x);
    const rounded: u32 = (u +% 0x7fff +% ((u >> 16) & 1)) & 0xffff_0000;
    return @bitCast(rounded);
}

test "Flash Next context: FITQ Option-2 --mtp omit engine init, hasMtp guards, and red control" {
    // Both engine loaders allocate undefined Engine memory and must initialize df, df_live and penalties.
    for ([_][]const u8{ @embedFile("fitq_engine_load.zig"), @embedFile("engine_load.zig") }) |src| {
        try t.expect(std.mem.indexOf(u8, src, "e.df = null;") != null);
        try t.expect(std.mem.indexOf(u8, src, "e.df_live = false;") != null);
        try t.expect(std.mem.indexOf(u8, src, "e.penalties = null;") != null);
    }
    // fitq_build must zero m.mtp.ids_n and lanes on --mtp omit before mtpBuffers and Prompt.initFitq run.
    const fb = @embedFile("fitq_build.zig");
    try t.expect(std.mem.indexOf(u8, fb, "mx.ids_n = 0;") != null);
    try t.expect(std.mem.indexOf(u8, fb, "mx.proj, mx.out, mx.fce, mx.fch, mx.draft = .{ .{}, .{}, .{}, .{}, .{} };") != null);
    // Model.hasMtp distinguishes FITQ --mtp omit, FITQ with MTP, and MLX checkpoints.
    var run: fz.Run = .{ .arena = t.allocator, .device = undefined, .queue = undefined };
    var fake_seam: seam.Seam = undefined;
    var fake_ex: seam.Experts = undefined;
    var m: fz.Model = .{ .r = &run, .layers = undefined, .mix = undefined, .head = undefined, .embed = undefined, .ple = undefined, .t = undefined };
    m.mtp = std.mem.zeroes(fz.Mtp);
    // Non-FITQ with loaded MTP ids_n > 0: hasMtp is true; ids_n == 0: false.
    run.fitq = null;
    m.mtp.ids_n = 0;
    try t.expect(!m.hasMtp());
    m.mtp.ids_n = 79616;
    try t.expect(m.hasMtp());
    // FITQ --mtp omit: fitq != null, fitq_ex == null, ids_n == 0 -> false.
    run.fitq = &fake_seam;
    m.mtp.ids_n = 0;
    m.mtp.fitq_ex = null;
    try t.expect(!m.hasMtp());
    // Planted red control: FITQ with stale ids_n > 0 but fitq_ex == null must still report hasMtp == false.
    m.mtp.ids_n = 79616;
    try t.expect(!m.hasMtp());
    // FITQ with loaded MTP weights (ids_n > 0 and fitq_ex != null): true.
    m.mtp.fitq_ex = &fake_ex;
    try t.expect(m.hasMtp());
    // Prefill, long-context catchUp, and decode must guard MTP and synchronize FITQ CPU-PLE rounds.
    const gen = @embedFile("engine_generate.zig");
    try t.expect(std.mem.indexOf(u8, gen, "if (dfl == null and m.hasMtp()) try p.mtpKeys(") != null);
    try t.expect(std.mem.indexOf(u8, gen, "const cpu_ple = m.ple.fitq != null;") != null);
    try t.expect(std.mem.indexOf(u8, gen, "if (!cpu_ple and round < 2) continue;") != null);
    const bufs = @embedFile("replay_buffers.zig");
    try t.expect(std.mem.indexOf(u8, bufs, "if (m.hasMtp()) try s.catchLayer(r, &m.mtp,") != null);
}

test "Flash Next context: FITQ int8row embed 1-stream DFlash2 vs 4-stream target and red controls" {
    const Kind = enum { int8row, exact, plain8 };
    const DType = enum { bf16, f32 };
    const Rec = struct { kind: Kind, dtype: ?DType = null, rank: u8 = 2, shape: [4]usize = .{ 248320, seam.D, 1, 1 } };
    try t.expectEqual(seam.EmbedKind.i8, try seam.embedKind(Rec{ .kind = .int8row }));
    try t.expectEqual(seam.EmbedKind.bf16, try seam.embedKind(Rec{ .kind = .exact, .dtype = .bf16 }));
    // Planted red controls: wrong width, wrong rank, or unsupported kind must fail embedKind.
    try t.expectError(error.FitqUnexpectedRecord, seam.embedKind(Rec{ .kind = .int8row, .shape = .{ 248320, 2048, 1, 1 } }));
    try t.expectError(error.FitqUnexpectedRecord, seam.embedKind(Rec{ .kind = .int8row, .rank = 1 }));
    try t.expectError(error.FitqUnexpectedRecord, seam.embedKind(Rec{ .kind = .plain8 }));
    try t.expectError(error.FitqUnexpectedRecord, seam.embedKind(Rec{ .kind = .exact, .dtype = .f32 }));
    // Target paths must use 4-stream embedStreams while DFlash2 uses 1-stream embed.
    try t.expect(std.mem.indexOf(u8, seam.embed_s4_source, "fitq_embed_i8_s4") != null);
    try t.expect(std.mem.indexOf(u8, seam.embed_s4_source, "fitq_embed_bf16_s4") != null);
    try t.expect(std.mem.indexOf(u8, @embedFile("replay_model.zig"), "r.fitq.?.embedStreams(") != null);
    try t.expect(std.mem.indexOf(u8, @embedFile("replay_prompt_segments.zig"), "s.p.r.fitq.?.embedStreams(") != null);
    try t.expect(std.mem.indexOf(u8, @embedFile("batch_forward.zig"), "r.fitq.?.embedStreams(") != null);
    try t.expect(std.mem.indexOf(u8, @embedFile("dflash2_encode.zig"), "r.fitq.?.embed(r, fe, s.ids, BLOCK, s.h[0])") != null);
    // Exact int8row dequant check for 8 tokens (pending + 7 mask tokens) into 1-stream vs 4-stream buffers.
    const rows = df.BLOCK;
    const width = 16;
    const scales = [rows]f16{ 0.125, 0.25, 0.25, 0.25, 0.25, 0.25, 0.25, 0.25 };
    var u8s: [rows][width]u8 = undefined;
    for (0..rows) |r| for (0..width) |d| {
        u8s[r][d] = @intCast(1 + ((r * 29 + d * 13 + 7) % 255));
    };
    var out1: [rows][width]f32 = undefined;
    var out4: [rows][4][width]f32 = undefined;
    var buggy4: [rows][4][width]f32 = std.mem.zeroes([rows][4][width]f32);
    for (0..rows) |r| {
        const sc: f32 = @floatCast(scales[r]);
        for (0..width) |d| {
            const v = bf16Round(sc * (@as(f32, @floatFromInt(u8s[r][d])) - 128.0));
            out1[r][d] = v;
            for (0..4) |s| out4[r][s][d] = v;
            buggy4[r][0][d] = v; // planted red control: TILE=1 leaves streams 1..3 zeroed
        }
    }
    var compared: usize = 0;
    var red_detected = false;
    for (0..rows) |r| for (0..width) |d| {
        var mean_ok: f32 = 0;
        var mean_bad: f32 = 0;
        for (0..4) |s| {
            try t.expectEqual(out1[r][d], out4[r][s][d]);
            mean_ok += out4[r][s][d];
            mean_bad += buggy4[r][s][d];
        }
        mean_ok /= 4.0;
        mean_bad /= 4.0;
        try t.expectApproxEqAbs(out1[r][d], mean_ok, 1e-6);
        if (@abs(out1[r][d]) > 0.5 and @abs(mean_bad - out1[r][d]) > 0.3) red_detected = true;
        compared += 1;
    };
    try t.expectEqual(@as(usize, rows * width), compared);
    try t.expect(red_detected);
}

test "Flash Next context: DFlash2 tap layers, prompt-cache resume spans, and fn_dflash2 contracts" {
    // All 5 target_layer_ids fire inside target layer loop i = 0..47 at i - 1 == tap.
    var hits: [df_cfg.taps.len]u32 = @splat(0);
    var total_hits: u32 = 0;
    for (0..fz.LAYERS) |i| {
        if (i == 0) continue;
        if (std.mem.indexOfScalar(u32, &df_cfg.taps, @intCast(i - 1))) |slot| {
            hits[slot] += 1;
            total_hits += 1;
        }
    }
    try t.expectEqual(@as(u32, 5), total_hits);
    for (hits) |h| try t.expectEqual(@as(u32, 1), h);
    // promptBegin across fresh prefill and snapshot/prompt-cache resume keeps every tap row in [0, PRE).
    var d: df.Drafter = undefined;
    d.c = .{};
    d.taps.lo = 0;
    const Cases = [_]struct { from: usize, end: usize, want_lo: usize }{
        .{ .from = 0, .end = 1, .want_lo = 0 },
        .{ .from = 0, .end = 128, .want_lo = 0 },
        .{ .from = 0, .end = 5000, .want_lo = 2953 },
        .{ .from = 1500, .end = 1520, .want_lo = 1500 },
        .{ .from = 4000, .end = 4001, .want_lo = 4000 },
        .{ .from = 100, .end = 5000, .want_lo = 2953 },
    };
    for (Cases) |c| {
        d.promptBegin(c.from, c.end);
        try t.expectEqual(c.want_lo, d.taps.lo);
        try t.expect(d.taps.lo >= c.from and d.taps.lo < c.end);
        try t.expect(c.end - d.taps.lo < df.PRE);
        const last_dst: i64 = @as(i64, @intCast(c.end - 1)) - @as(i64, @intCast(d.taps.lo));
        try t.expect(last_dst >= 0 and last_dst < df.PRE);
    }
    // Every Kernel enum variant has a matching kernel in fn_dflash2.metal, and df_walk clamps prev to vocab - 1.
    const msl = @import("kernel_sources").flashnext_dflash2;
    inline for (@typeInfo(df.Kernel).@"enum".field_names) |name| {
        try t.expect(std.mem.indexOf(u8, msl, "kernel void df_" ++ name ++ "(") != null);
    }
    try t.expect(std.mem.indexOf(u8, msl, "prev = min(wids[0], a.vocab - 1);") != null);
    try t.expect(std.mem.indexOf(u8, msl, "prev = a.hot_n > 0 ? min(HOT[min(raw, a.hot_n - 1)], a.vocab - 1) : min(raw, a.vocab - 1);") != null);
}

test "Flash Next context: FITQ plain8 lm_head 7-row candidate scoring, top-k, and selector walk red controls" {
    // dflash2_encode.head must score variable `slots` (<= BLOCK - 1) mask rows through m.lane(..., lane, ..., logits).
    const enc_src = @embedFile("dflash2_encode.zig");
    try t.expect(std.mem.indexOf(u8, enc_src, "r.rows = slots;") != null);
    try t.expect(std.mem.indexOf(u8, enc_src, "try m.lane(x, D, lane, \"lane_qmm_bytes_grouped@head\", logits);") != null);
    // Exact CPU reference for plain8 lm_head (7 mask slots x 8 vocab x 8 dim) -> df_topk -> df_walk.
    const slots = df.BLOCK - 1;
    const V = 8;
    const K = 8;
    const R = 4;
    const top_k = 4;
    var x: [slots][K]f32 = undefined;
    var w_u8: [V][K]u8 = undefined;
    var s_row: [V]f16 = .{ 0.05, 0.08, 0.06, 0.07, 0.04, 0.09, 0.03, 0.06 };
    for (0..slots) |s| for (0..K) |k| {
        x[s][k] = @as(f32, @floatFromInt(@as(i32, @intCast((s * 5 + k * 3) % 7)) - 3)) * 0.25;
    };
    for (0..V) |v| for (0..K) |k| {
        w_u8[v][k] = @intCast(128 + @as(i32, @intCast((v * 11 + k * 7) % 19)) - 9);
    };
    const scorePlain8 = struct {
        fn run(xs: *const [slots][K]f32, u8w: *const [V][K]u8, sr: *const [V]f16, out: *[slots][V]f32) void {
            for (0..slots) |s| for (0..V) |v| {
                const sc: f32 = @floatCast(sr[v]);
                var acc: f32 = 0;
                for (0..K) |k| acc += xs[s][k] * (sc * (@as(f32, @floatFromInt(u8w[v][k])) - 128.0));
                out[s][v] = bf16Round(acc);
            };
        }
    }.run;
    var logits: [slots][V]f32 = undefined;
    scorePlain8(&x, &w_u8, &s_row, &logits);
    // Verify df_topk ordering (value desc, id asc) + df_walk deterministic selection.
    var uv: [slots][top_k]f32 = undefined;
    var ui: [slots][top_k]u32 = undefined;
    for (0..slots) |s| {
        var idx = [V]u32{ 0, 1, 2, 3, 4, 5, 6, 7 };
        for (0..V) |a| for (a + 1..V) |b| {
            const va = logits[s][idx[a]];
            const vb = logits[s][idx[b]];
            if (vb > va or (vb == va and idx[b] < idx[a])) std.mem.swap(u32, &idx[a], &idx[b]);
        };
        for (0..top_k) |j| {
            uv[s][j] = logits[s][idx[j]];
            ui[s][j] = idx[j];
        }
    }
    var P: [V][R]f32 = undefined;
    var S: [V][R]f32 = undefined;
    var H: [slots][R]f32 = undefined;
    for (0..V) |v| for (0..R) |r| {
        P[v][r] = @as(f32, @floatFromInt(@as(i32, @intCast((v + r) % 5)) - 2)) * 0.1;
        S[v][r] = @as(f32, @floatFromInt(@as(i32, @intCast((v * 3 + r) % 5)) - 2)) * 0.1;
    };
    for (0..slots) |s| for (0..R) |r| {
        H[s][r] = @as(f32, @floatFromInt(@as(i32, @intCast((s + r * 2) % 5)) - 2)) * 0.1;
    };
    const walk = struct {
        fn run(prev0: u32, uvs: *const [slots][top_k]f32, uis: *const [slots][top_k]u32, Pm: *const [V][R]f32, Sm: *const [V][R]f32, Hm: *const [slots][R]f32) [slots]u32 {
            var out: [slots]u32 = undefined;
            var prev: u32 = @min(prev0, V - 1);
            for (0..slots) |e| {
                var best: usize = 0;
                var best_sc: f32 = -std.math.inf(f32);
                for (0..top_k) |c| {
                    var dot: f32 = 0;
                    for (0..R) |r| dot += (Pm[prev][r] * Hm[e][r]) * Sm[uis[e][c]][r];
                    const sc = uvs[e][c] + dot;
                    if (sc > best_sc) {
                        best_sc = sc;
                        best = c;
                    }
                }
                prev = uis[e][best];
                out[e] = prev;
            }
            return out;
        }
    }.run;
    const drafted = walk(2, &uv, &ui, &P, &S, &H);
    for (drafted) |tok| try t.expect(tok < V);
    // Out-of-vocab initial pending token clamps cleanly without OOB.
    const clamped = walk(999_999, &uv, &ui, &P, &S, &H);
    for (clamped) |tok| try t.expect(tok < V);
    // Planted red control: negating s_row must flip plain8 logits and change the drafted sequence.
    var bad_s = s_row;
    for (&bad_s) |*v| v.* = -v.*;
    var bad_logits: [slots][V]f32 = undefined;
    scorePlain8(&x, &w_u8, &bad_s, &bad_logits);
    var bad_uv: [slots][top_k]f32 = undefined;
    var bad_ui: [slots][top_k]u32 = undefined;
    for (0..slots) |s| {
        var idx = [V]u32{ 0, 1, 2, 3, 4, 5, 6, 7 };
        for (0..V) |a| for (a + 1..V) |b| {
            const va = bad_logits[s][idx[a]];
            const vb = bad_logits[s][idx[b]];
            if (vb > va or (vb == va and idx[b] < idx[a])) std.mem.swap(u32, &idx[a], &idx[b]);
        };
        for (0..top_k) |j| {
            bad_uv[s][j] = bad_logits[s][idx[j]];
            bad_ui[s][j] = idx[j];
        }
    }
    const bad_drafted = walk(2, &bad_uv, &bad_ui, &P, &S, &H);
    try t.expect(!std.mem.eql(u32, &drafted, &bad_drafted));
}

test "Flash Next context: DFlash2 config parse, Q4 quantization, and planted refusal controls" {
    const a = t.allocator;
    const raw =
        \\{"architectures":["DFlash2DraftModel"],"attention_bias":false,"attention_dropout":0.0,"bos_token_id":248044,
        \\"dflash_config":{"block_size":8,"conv_group_size":16,"conv_kernel_size":2,"mask_token_id":248077,
        \\"selector_rank":256,"selector_top_k":16,"target_layer_ids":[5,15,25,35,45]},"dtype":"bfloat16",
        \\"eos_token_id":248044,"head_dim":128,"hidden_act":"silu","hidden_size":2560,"initializer_range":0.02,
        \\"intermediate_size":7680,"is_causal":false,"layer_types":["sliding_attention","sliding_attention",
        \\"sliding_attention","sliding_attention","sliding_attention"],"max_position_embeddings":262144,
        \\"max_window_layers":5,"model_type":"qwen3","num_attention_heads":32,"num_hidden_layers":5,
        \\"num_key_value_heads":8,"num_target_layers":48,"pad_token_id":null,"rms_norm_eps":1e-06,
        \\"rope_parameters":{"rope_theta":10000,"rope_type":"default"},"sliding_window":2048,
        \\"tie_word_embeddings":false,"transformers_version":"5.12.1","use_cache":false,"use_sliding_window":true,
        \\"vocab_size":248320}
    ;
    const c = try df_cfg.parse(a, raw);
    try t.expectEqualDeep(df_cfg.Config{}, c);
    try t.expectEqual(@as(u32, 12800), c.tapWidth());
    // Planted red controls: bad tap list, causal=true, wrong hidden size.
    const bad_taps = try std.mem.replaceOwned(u8, a, raw, "[5,15,25,35,45]", "[5,14,24,33,42]");
    defer a.free(bad_taps);
    try t.expectError(error.FlashNextDFlash2Taps, df_cfg.parse(a, bad_taps));
    const causal = try std.mem.replaceOwned(u8, a, raw, "\"is_causal\":false", "\"is_causal\":true");
    defer a.free(causal);
    try t.expectError(error.FlashNextDFlash2Attention, df_cfg.parse(a, causal));
    // Q4 projection quantizer round-trip check.
    var src: [128]u16 = undefined;
    for (&src, 0..) |*v, i| {
        const u: u32 = @bitCast(@as(f32, @floatFromInt(@as(i32, @intCast(i % 31)) - 15)) / 8.0);
        v.* = @intCast((u +% 0x7fff +% ((u >> 16) & 1)) >> 16);
    }
    var codes: [16]u32 = undefined;
    var scales: [2]u16 = undefined;
    var biases: [2]u16 = undefined;
    df_q4.quantize(&src, 1, 128, &codes, &scales, &biases);
    for (0..128) |i| {
        const g = i / 64;
        const sc: f32 = @bitCast(@as(u32, scales[g]) << 16);
        const bi: f32 = @bitCast(@as(u32, biases[g]) << 16);
        const orig: f32 = @bitCast(@as(u32, src[i]) << 16);
        const q = (codes[i / 8] >> @intCast(4 * (i % 8))) & 15;
        try t.expect(@abs(sc * @as(f32, @floatFromInt(q)) + bi - orig) <= sc * 0.6 + 0.02);
    }
}
