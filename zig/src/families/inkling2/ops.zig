//! Inkling 2's glue kernels (inkling2/ops.cu): embedding, residual mix, row dots, router, SwiGLU epilogue, convs.
const std = @import("std");
const cuda = @import("cuda");
const config = @import("config.zig");

pub const max_blocks = config.max_blocks;
pub const max_queries = 3;

/// ops.cu's MixArgs, field for field.
pub const MixArgs = extern struct {
    blocks: [max_blocks]u64 = @splat(0),
    partial: u64,
    query: u64,
    norm: [max_queries]u64 = @splat(0),
    out: u64,
    n_blocks: i32,
    partial_bf16: i32,
    nq: i32,
    rows: i32,
    c: i32,
    eps: f32,
};

/// ops.cu's ConvArgs, field for field.
pub const ConvArgs = extern struct {
    x: u64,
    state: u64,
    w: u64,
    dyn: u64 = 0,
    base: u64 = 0,
    resid: u64 = 0,
    out: u64 = 0,
    segs: u64 = 0, // int4 per stream: row0, rows, state slot (0: one stream)
    hist: u64 = 0, // fp32 [rows][c]: each row's input as the state keeps it (0: none)
    part_stride: i64 = 0, // elements between the ranks' partials of x (parts > 1)
    state_stride: i64 = 0, // elements between the streams' states
    parts: i32 = 1,
    x_bf16: i32 = 0,
    round_in: i32 = 0,
    heads: i32 = 1,
    c: i32,
    rows: i32,
    mode: i32,
};

pub const Kernels = struct {
    mod: cuda.Module,
    rows_mod: cuda.Module,
    rowdot_tiles: cuda.Function,
    rowdot_tc: cuda.Function,
    rowdot_tc_fast: cuda.Function,
    rowdot_warp: cuda.Function,
    rowdot_reg: cuda.Function,
    rowdot_pair: cuda.Function,
    rowdot_v288: cuda.Function,
    rowdot_pair_v288: cuda.Function,
    router_topk_v288: cuda.Function,
    router_topk_tc16: cuda.Function,
    router_topk_1u_w3: cuda.Function,
    rowdot_tc_small: cuda.Function,
    rowdot_tc_small_w3: cuda.Function,
    rowdot_tc_mid: cuda.Function,
    conv_static_p5: cuda.Function,
    mix_fast: cuda.Function,
    conv_kv: cuda.Function,
    conv_static: cuda.Function,
    topk_pad: cuda.Function,
    top1_p1: cuda.Function,
    top1_p2: cuda.Function,
    prompt_tail: cuda.Function,
    embed: cuda.Function,
    mix: cuda.Function,
    mix_rows: cuda.Function,
    rowdot: cuda.Function,
    topk: cuda.Function,
    topk_warp: cuda.Function,
    gateup: cuda.Function,
    conv: cuda.Function,
    softcap: cuda.Function,
    top1: cuda.Function,
    tobf: cuda.Function,
    put_words: cuda.Function,
    rewind: cuda.Function,
    race1: cuda.Function,

    pub fn load(d: *const cuda.Driver) !Kernels {
        if (!cuda.kernels.available) return error.BuiltWithoutKernels;
        var mod = try cuda.Module.load(d, cuda.kernels.inkling2_ops);
        errdefer mod.unload();
        var rows_mod = try cuda.Module.load(d, cuda.kernels.inkling2_rows);
        errdefer rows_mod.unload();
        return .{
            .mod = mod,
            .rows_mod = rows_mod,
            .rowdot_tiles = try rows_mod.function("tf_ink2_rowdot_tiles"),
            .rowdot_tc = try rows_mod.function("tf_ink2_rowdot_tc"),
            .rowdot_tc_fast = try rows_mod.function("tf_ink2_rowdot_tc_fast"),
            .rowdot_warp = try rows_mod.function("tf_ink2_rowdot_warp"),
            .rowdot_reg = try rows_mod.function("tf_ink2_rowdot_reg"),
            .rowdot_pair = try rows_mod.function("tf_ink2_rowdot_pair"),
            .rowdot_v288 = try rows_mod.function("tf_ink2_rowdot_v288"),
            .rowdot_pair_v288 = try rows_mod.function("tf_ink2_rowdot_pair_v288"),
            .router_topk_v288 = try rows_mod.function("tf_ink2_router_topk_v288"),
            .router_topk_tc16 = try rows_mod.function("tf_ink2_router_topk_tc16"),
            .router_topk_1u_w3 = try rows_mod.function("tf_ink2_router_topk_1u_w3"),
            .rowdot_tc_small = try rows_mod.function("tf_ink2_rowdot_tc_small"),
            .rowdot_tc_small_w3 = try rows_mod.function("tf_ink2_rowdot_tc_small_w3"),
            .rowdot_tc_mid = try rows_mod.function("tf_ink2_rowdot_tc_mid"),
            .conv_static_p5 = try rows_mod.function("tf_ink2_conv_static_p5"),
            .mix_fast = try rows_mod.function("tf_ink2_mix_fast"),
            .conv_kv = try rows_mod.function("tf_ink2_conv_kv"),
            .conv_static = try rows_mod.function("tf_ink2_conv_static"),
            .topk_pad = try rows_mod.function("tf_ink2_topk_pad"),
            .top1_p1 = try rows_mod.function("tf_ink2_top1_p1"),
            .top1_p2 = try rows_mod.function("tf_ink2_top1_p2"),
            .prompt_tail = try rows_mod.function("tf_ink2_prompt_tail"),
            .embed = try mod.function("tf_ink2_embed"),
            .mix = try mod.function("tf_ink2_mix"),
            .mix_rows = try mod.function("tf_ink2_mix_rows"),
            .rowdot = try mod.function("tf_ink2_rowdot"),
            .topk = try mod.function("tf_ink2_topk"),
            .topk_warp = try mod.function("tf_ink2_topk_warp"),
            .gateup = try mod.function("tf_ink2_gateup"),
            .conv = try mod.function("tf_ink2_conv"),
            .softcap = try mod.function("tf_ink2_softcap"),
            .top1 = try mod.function("tf_ink2_top1"),
            .tobf = try mod.function("tf_ink2_tobf"),
            .put_words = try mod.function("tf_ink2_put_words"),
            .rewind = try mod.function("tf_ink2_conv_rewind"),
            .race1 = try mod.function("tf_ink2_race1"),
        };
    }

    pub fn unload(k: *Kernels) void {
        k.rows_mod.unload();
        k.mod.unload();
        k.* = undefined;
    }
};

fn int(x: anytype) i32 {
    return @intCast(x);
}

fn go(f: cuda.Function, s: cuda.Stream, grid: cuda.Dim3, threads: u32, a: *cuda.Args) !void {
    try cuda.launch.launch(f, .{ .grid = grid, .block = .{ .x = threads } }, s, a);
}

/// Embedding rows of `ids` (int32 on the device) through embed_norm into bf16 [rows, c].
pub fn embed(k: *const Kernels, s: cuda.Stream, ids: u64, rows: usize, table: u64, norm: u64, out: u64, c: usize, eps: f32) !void {
    var a: cuda.Args = .{};
    for ([_]u64{ ids, table, norm, out }) |v| a.add(v);
    a.add(int(c));
    a.add(eps);
    try go(k.embed, s, .{ .x = @intCast(rows) }, 256, &a);
}

/// The residual mix of each row and query, normed: a block a row.
pub fn mix(k: *const Kernels, s: cuda.Stream, m: MixArgs) !void {
    return mixOpt(k, s, m, true);
}

pub fn mixOpt(k: *const Kernels, s: cuda.Stream, m: MixArgs, fast: bool) !void {
    if (m.c > 10 * 512 or @rem(m.c, 128) != 0) return error.Inkling2MixWidth; // ops.cu: kMixCache x 512 columns, 16-byte copies
    var a: cuda.Args = .{};
    a.add(m);
    if (fast and m.c <= 5 * 512 and m.n_blocks + 1 <= 5 and (m.nq == 1 or m.nq == 3) and (m.query != 0 or m.nq == 1))
        return go(k.mix_fast, s, .{ .x = @intCast(m.rows) }, 512, &a);
    try go(if (m.rows <= 16) k.mix else k.mix_rows, s, .{ .x = @intCast(m.rows) }, 512, &a); // equal bits either way
}

/// out[row, j] = x[row] . w[j] over `c` (bf16 in), `j` outputs a row, bf16 or fp32 out, sigmoid when `sigmoid`.
pub fn rowdot(k: *const Kernels, s: cuda.Stream, x: u64, w: u64, out: u64, rows: usize, j: usize, c: usize, out_bf16: bool, sigmoid: bool) !void {
    return rowdotActOpt(k, s, x, w, out, rows, j, c, out_bf16, @intFromBool(sigmoid), true);
}

pub fn rowdotOpt(k: *const Kernels, s: cuda.Stream, x: u64, w: u64, out: u64, rows: usize, j: usize, c: usize, out_bf16: bool, sigmoid: bool, fast: bool) !void {
    return rowdotActOpt(k, s, x, w, out, rows, j, c, out_bf16, @intFromBool(sigmoid), fast);
}

/// rowdot with explicit `act`: 0 = linear, 1 = sigmoid, 2 = BF16-round (FP32 output).
pub fn rowdotActOpt(k: *const Kernels, s: cuda.Stream, x: u64, w: u64, out: u64, rows: usize, j: usize, c: usize, out_bf16: bool, act: i32, fast: bool) !void {
    var a: cuda.Args = .{};
    for ([_]u64{ x, w, out }) |v| a.add(v);
    if (rows >= 32 and !out_bf16 and c % 128 == 0) { // prompt rows: 32 x 16 tiles, the same sums in the same order
        for ([_]i32{ int(rows), int(j), int(c), act }) |v| a.add(v);
        return go(k.rowdot_tiles, s, .{ .x = @intCast((rows + 31) / 32), .y = @intCast((j + 15) / 16) }, 256, &a);
    }
    if (fast and c % 256 == 0 and (x | w) % 16 == 0 and j <= 256) {
        for ([_]i32{ int(j), int(c), @intFromBool(out_bf16), act }) |v| a.add(v);
        return go(k.rowdot_warp, s, .{ .x = @intCast(rows), .y = @intCast(j) }, 32, &a);
    }
    for ([_]i32{ int(j), int(c), @intFromBool(out_bf16), @intFromBool(act == 1) }) |v| a.add(v);
    try go(k.rowdot, s, .{ .x = @intCast(rows), .y = @intCast((j + 7) / 8) }, 256, &a);
}

/// BF16 Tensor-Core prompt rowdot (`rows >= 32`, `c % 32 == 0`, FP32 out; `act`: 0=linear, 1=sigmoid, 2=BF16-round).
pub fn rowdotTc(k: *const Kernels, s: cuda.Stream, x: u64, w: u64, out: u64, rows: usize, j: usize, c: usize, act: i32) !void {
    var a: cuda.Args = .{};
    for ([_]u64{ x, w, out }) |v| a.add(v);
    for ([_]i32{ int(rows), int(j), int(c), act }) |v| a.add(v);
    try go(k.rowdot_tc, s, .{ .x = @intCast((rows + 31) / 32), .y = @intCast((j + 63) / 64) }, 128, &a);
}

/// Vectorized rowdot: 2-stage cp.async TC on prefill (>=64r), bit-exact zero-smem parallel warps on decode (<=16r).
pub fn rowdotP3(k: *const Kernels, s: cuda.Stream, x: u64, w: u64, out: u64, rows: usize, j: usize, c: usize, out_bf16: bool, act: i32) !void {
    var a: cuda.Args = .{};
    for ([_]u64{ x, w, out }) |v| a.add(v);
    if (rows >= 64 and c % 32 == 0) {
        for ([_]i32{ int(rows), int(j), int(c), @intFromBool(out_bf16), act }) |v| a.add(v);
        return go(k.rowdot_tc_fast, s, .{ .x = @intCast((rows + 31) / 32), .y = @intCast((j + 63) / 64) }, 128, &a);
    }
    if (rows <= 16 and c % 256 == 0 and j <= 256) {
        for ([_]i32{ int(rows), int(j), int(c), @intFromBool(out_bf16), act }) |v| a.add(v);
        if (j >= 64 and rows > 1) {
            return cuda.launch.launch(k.rowdot_reg, .{ .grid = .{ .x = @intCast(j) }, .block = .{ .x = 32, .y = @intCast(@min(rows, 8)) } }, s, &a);
        }
        return go(k.rowdot_reg, s, .{ .x = @intCast(j), .y = @intCast(rows) }, 32, &a);
    }
    return rowdotActOpt(k, s, x, w, out, rows, j, c, out_bf16, act, true);
}

/// 288t uint4 rowdot for C=2304, rows<=16 (falls back to rowdotP3 otherwise).
pub fn rowdotP4(k: *const Kernels, s: cuda.Stream, x: u64, w: u64, out: u64, rows: usize, j: usize, c: usize, out_bf16: bool, act: i32) !void {
    if (rows <= 16 and c == 2304 and j <= 256) {
        var a: cuda.Args = .{};
        for ([_]u64{ x, w, out }) |v| a.add(v);
        for ([_]i32{ int(rows), int(j), int(c), @intFromBool(out_bf16), act }) |v| a.add(v);
        return go(k.rowdot_v288, s, .{ .x = @intCast(j) }, 288, &a);
    }
    return rowdotP3(k, s, x, w, out, rows, j, c, out_bf16, act);
}

/// 288t uint4 batched pair rowdot for k_dynamic + v_dynamic (C=2304, rows<=16).
pub fn rowdotPairP4(k: *const Kernels, s: cuda.Stream, x0: u64, w0: u64, o0: u64, x1: u64, w1: u64, o1: u64, rows: usize, j: usize, c: usize, out_bf16: bool, act: i32) !void {
    if (rows <= 16 and c == 2304) {
        var a: cuda.Args = .{};
        for ([_]u64{ x0, w0, o0, x1, w1, o1 }) |v| a.add(v);
        for ([_]i32{ int(rows), int(j), int(c), @intFromBool(out_bf16), act }) |v| a.add(v);
        return go(k.rowdot_pair_v288, s, .{ .x = @intCast(j), .y = 2 }, 288, &a);
    }
    return rowdotPair(k, s, x0, w0, o0, x1, w1, o1, rows, j, c, out_bf16, act);
}

/// Fused 288t uint4 router (E=128, C=2304) + last-arriver K=8 topk_pad (rows<=16).
pub fn routerTopkP4(k: *const Kernels, s: cuda.Stream, x: u64, w: u64, bias: u64, scores: u64, pick: u64, wts: u64, done: u64, rows: usize, c: usize, scale: f32, pad_sentinel: i32) !void {
    var a: cuda.Args = .{};
    for ([_]u64{ x, w, bias, scores, pick, wts, done }) |v| a.add(v);
    a.add(int(rows));
    a.add(int(c));
    a.add(scale);
    a.add(pad_sentinel);
    try go(k.router_topk_v288, s, .{ .x = 128 }, 288, &a);
}

/// TC m16n8k16 split-K router (E=128, C=2304, rows<=16) + last-arriver K=8 topk_pad (part_buf >= 72 KiB).
pub fn routerTopkP5(k: *const Kernels, s: cuda.Stream, x: u64, w: u64, bias: u64, part_buf: u64, pick: u64, wts: u64, done: u64, rows: usize, c: usize, scale: f32, pad_sentinel: i32) !void {
    if (rows == 1 and c == 2304) {
        var a: cuda.Args = .{};
        for ([_]u64{ x, w, bias, part_buf, pick, wts, done }) |v| a.add(v);
        a.add(int(c));
        a.add(scale);
        a.add(pad_sentinel);
        return go(k.router_topk_1u_w3, s, .{ .x = 32 }, 288, &a);
    }
    var a: cuda.Args = .{};
    for ([_]u64{ x, w, bias, part_buf, pick, wts, done }) |v| a.add(v);
    a.add(int(rows));
    a.add(int(c));
    a.add(scale);
    a.add(pad_sentinel);
    try go(k.router_topk_tc16, s, .{ .x = 64 }, 288, &a);
}

/// Compact TC rowdot for prefill small-J (16x32 split-K for >=256r J<=32, 16x8 for <512r, 64x32 otherwise).
pub fn rowdotTcSmall(k: *const Kernels, s: cuda.Stream, x: u64, w: u64, out: u64, rows: usize, j: usize, c: usize, out_bf16: bool, act: i32) !void {
    var a: cuda.Args = .{};
    for ([_]u64{ x, w, out }) |v| a.add(v);
    for ([_]i32{ int(rows), int(j), int(c), @intFromBool(out_bf16), act }) |v| a.add(v);
    if (rows >= 256 and c % 64 == 0 and j <= 32) {
        return go(k.rowdot_tc_small_w3, s, .{ .x = @intCast((rows + 15) / 16), .y = @intCast((j + 31) / 32) }, 128, &a);
    }
    if (rows < 512 and c % 64 == 0) {
        return go(k.rowdot_tc_mid, s, .{ .x = @intCast((rows + 15) / 16), .y = @intCast((j + 7) / 8) }, 128, &a);
    }
    try go(k.rowdot_tc_small, s, .{ .x = @intCast((rows + 63) / 64), .y = @intCast((j + 31) / 32) }, 128, &a);
}

/// 288t uint4/float4 vectorized static causal conv for C=2304 (fallback to convOpt otherwise).
pub fn convP5(k: *const Kernels, s: cuda.Stream, c: ConvArgs, streams: usize, p3_opt: bool, p5_opt: bool) !void {
    if (p5_opt and c.c == 2304 and c.dyn == 0 and c.parts == 1 and c.x_bf16 == 1 and c.round_in == 0 and (c.mode == 1 or c.mode == 2)) {
        const chunk: i32 = if (c.rows <= 256) 8 else 32;
        var a: cuda.Args = .{};
        a.add(c);
        a.add(chunk);
        const gx: u32 = @intCast(std.math.divCeil(i32, c.rows, chunk) catch unreachable);
        return go(k.conv_static_p5, s, .{ .x = gx, .y = @intCast(streams) }, 288, &a);
    }
    return convOpt(k, s, c, streams, p3_opt);
}

/// Batched k_dynamic + v_dynamic bit-exact zero-smem rowdot for decode (<=16r).
pub fn rowdotPair(k: *const Kernels, s: cuda.Stream, x0: u64, w0: u64, o0: u64, x1: u64, w1: u64, o1: u64, rows: usize, j: usize, c: usize, out_bf16: bool, act: i32) !void {
    var a: cuda.Args = .{};
    for ([_]u64{ x0, w0, o0, x1, w1, o1 }) |v| a.add(v);
    for ([_]i32{ int(rows), int(j), int(c), @intFromBool(out_bf16), act }) |v| a.add(v);
    try go(k.rowdot_pair, s, .{ .x = @intCast(j), .y = @intCast(2 * rows) }, 32, &a);
}

/// Register-only E=128 K=8 top-K with optional sentinel padding (stride K+1 when pad_sentinel >= 0).
pub fn topkPad(k: *const Kernels, s: cuda.Stream, scores: u64, bias: u64, pick: u64, wts: u64, rows: usize, experts: usize, top: usize, scale: f32, pad_sentinel: i32) !void {
    if (experts > 256 or top > 32) return error.Inkling2RouterShape;
    var a: cuda.Args = .{};
    for ([_]u64{ scores, bias, pick, wts }) |v| a.add(v);
    a.add(int(experts));
    a.add(int(top));
    a.add(scale);
    a.add(pad_sentinel);
    try go(k.topk_pad, s, .{ .x = @intCast(rows) }, 32, &a);
}

/// The router's picks and weights from fp32 sigmoid scores [rows, experts] and the selection bias.
pub fn topk(k: *const Kernels, s: cuda.Stream, scores: u64, bias: u64, pick: u64, wts: u64, rows: usize, experts: usize, top: usize, scale: f32) !void {
    return topkOpt(k, s, scores, bias, pick, wts, rows, experts, top, scale, true);
}

pub fn topkOpt(k: *const Kernels, s: cuda.Stream, scores: u64, bias: u64, pick: u64, wts: u64, rows: usize, experts: usize, top: usize, scale: f32, fast: bool) !void {
    if (experts > 512 * 8 or top > 32) return error.Inkling2RouterShape;
    var a: cuda.Args = .{};
    for ([_]u64{ scores, bias, pick, wts }) |v| a.add(v);
    a.add(int(experts));
    a.add(int(top));
    a.add(scale);
    if (fast and experts <= 256) return go(k.topk_warp, s, .{ .x = @intCast(rows) }, 32, &a);
    try go(k.topk, s, .{ .x = @intCast(rows) }, 512, &a);
}

/// A short convolution over each of `streams` streams' rows, their states carried (ops.cu's tf_ink2_conv).
pub fn conv(k: *const Kernels, s: cuda.Stream, c: ConvArgs, streams: usize) !void {
    return convOpt(k, s, c, streams, false);
}

pub fn convOpt(k: *const Kernels, s: cuda.Stream, c: ConvArgs, streams: usize, p3_opt: bool) !void {
    var a: cuda.Args = .{};
    a.add(c);
    // a stream's rows in blocks of 32 (blocks past a stream's rows return at once)
    const z: u32 = @intCast(std.math.divCeil(i32, c.rows, 32) catch unreachable);
    const f = if (p3_opt and c.dyn == 0 and c.parts == 1 and c.x_bf16 == 1 and c.round_in == 0 and c.mode != 0) k.conv_static else k.conv;
    try go(f, s, .{ .x = @intCast(std.math.divCeil(i32, c.c, 128) catch unreachable), .y = @intCast(streams), .z = z }, 128, &a);
}

/// Fused K+V short causal convolution over `streams` streams (halves launch count, bit-exact with 2x conv()).
pub fn convKv(k: *const Kernels, s: cuda.Stream, ka: ConvArgs, va: ConvArgs, streams: usize) !void {
    var a: cuda.Args = .{};
    a.add(ka);
    a.add(va);
    a.add(int(streams));
    const z: u32 = @intCast(std.math.divCeil(i32, ka.rows, 32) catch unreachable);
    try go(k.conv_kv, s, .{ .x = @intCast(std.math.divCeil(i32, ka.c, 128) catch unreachable), .y = @intCast(2 * streams), .z = z }, 128, &a);
}

/// ops.cu's RewindSite: a conv site's slot-0 state, byte offsets of its rows in a hist and in a slot's backup, its C.
pub const RewindSite = extern struct { state: u64, hist: i64, backup: i64, c: i32, pad: i32 = 0 };

/// A slot's last window keeps `n` rows: every site's state from its backup (`backup`: the slot's) and `hist` rows.
pub fn rewind(k: *const Kernels, s: cuda.Stream, sites: u64, n_sites: usize, widest: usize, backup: u64, hist: u64, slot: usize, row0: usize, n: usize) !void {
    var a: cuda.Args = .{};
    for ([_]u64{ sites, backup, hist }) |v| a.add(v);
    for ([_]i32{ int(slot), int(row0), int(n) }) |v| a.add(v);
    try go(k.rewind, s, .{ .x = @intCast((widest + 127) / 128), .y = @intCast(n_sites) }, 128, &a);
}

/// tanh(x / cap) * cap over `n` fp32 logits in place.
pub fn softcap(k: *const Kernels, s: cuda.Stream, x: u64, n: usize, cap: f32) !void {
    var a: cuda.Args = .{};
    a.add(x);
    a.add(@as(i64, @intCast(n)));
    a.add(cap);
    try go(k.softcap, s, .{ .x = @intCast((n + 255) / 256) }, 256, &a);
}

/// Each of `rows` fp32 rows (`stride` apart): its largest value among the first `n` (lowest id on ties), id + `base`.
pub fn top1(k: *const Kernels, s: cuda.Stream, x: u64, rows: usize, stride: usize, n: usize, base: usize, val: u64, id: u64) !void {
    var a: cuda.Args = .{};
    a.add(x);
    a.add(@as(i64, @intCast(stride)));
    a.add(int(n));
    a.add(int(base));
    a.add(val);
    a.add(id);
    try go(k.top1, s, .{ .x = @intCast(rows) }, 1024, &a);
}

/// Multi-CTA vectorized top1 using 32 partials per row in `pval`/`pid` scratch.
pub fn top1Fast(k: *const Kernels, s: cuda.Stream, x: u64, rows: usize, stride: usize, n: usize, base: usize, pval: u64, pid: u64, val: u64, id: u64) !void {
    var a1: cuda.Args = .{};
    a1.add(x);
    a1.add(@as(i64, @intCast(stride)));
    a1.add(int(n));
    a1.add(pval);
    a1.add(pid);
    try go(k.top1_p1, s, .{ .x = 32, .y = @intCast(rows) }, 256, &a1);
    var a2: cuda.Args = .{};
    for ([_]u64{ pval, pid }) |v| a2.add(v);
    a2.add(int(base));
    for ([_]u64{ val, id }) |v| a2.add(v);
    try go(k.top1_p2, s, .{ .x = @intCast(rows) }, 32, &a2);
}

/// One fp32 row's keyed Gumbel race at position `pos` (sample.cu's keys, ids `base` + i): best score and id.
pub fn race1(k: *const Kernels, s: cuda.Stream, x: u64, n: usize, base: usize, seed: u64, inv_t: f32, pos: usize, val: u64, id: u64) !void {
    var a: cuda.Args = .{};
    a.add(x);
    a.add(int(n));
    a.add(int(base));
    a.add(seed);
    a.add(inv_t);
    a.add(@as(u32, @intCast(pos)));
    a.add(val);
    a.add(id);
    try go(k.race1, s, .{ .x = 1 }, 1024, &a);
}

/// `rows` fp32 rows into bf16 rows of `out` at column `col0`: `n` columns rounded, the rest of `width` set to -inf.
pub fn tobf(k: *const Kernels, s: cuda.Stream, x: u64, rows: usize, stride: usize, n: usize, out: u64, out_stride: usize, col0: usize, width: usize) !void {
    var a: cuda.Args = .{};
    a.add(x);
    a.add(@as(i64, @intCast(stride)));
    a.add(int(n));
    a.add(out);
    a.add(@as(i64, @intCast(out_stride)));
    a.add(@as(i64, @intCast(col0)));
    a.add(int(width));
    try go(k.tobf, s, .{ .x = @intCast((width + 255) / 256), .y = @intCast(rows) }, 256, &a);
}

/// ops.cu's Ink2Words: a link step's header and ids, passed by value.
pub const Words = extern struct { w: [96]u32 };

/// The first `n` of `words` to `dst` on the stream (no host buffer to keep alive).
pub fn putWords(k: *const Kernels, s: cuda.Stream, dst: u64, n: usize, words: Words) !void {
    var a: cuda.Args = .{};
    a.add(dst);
    a.add(int(n));
    a.add(words);
    try go(k.put_words, s, .{ .x = 1 }, 128, &a);
}

test "ops: the argument structs keep ops.cu's layouts" {
    try std.testing.expectEqual(@as(usize, 8 * 8 + 8 + 8 + 3 * 8 + 8 + 6 * 4), @sizeOf(MixArgs));
    try std.testing.expectEqual(@as(usize, 9 * 8 + 2 * 8 + 7 * 4 + 4), @sizeOf(ConvArgs));
    try std.testing.expectEqual(@as(usize, 32), @sizeOf(RewindSite));
}
