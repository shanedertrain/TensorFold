//! Inkling 2's attention kernels (inkling2/attention.cu): the launch plan's geometry and the four launches.
const std = @import("std");
const cuda = @import("cuda");
const config = @import("config.zig");

pub const head_dim = config.head_dim;
pub const d_rel = config.d_rel;
pub const extent = 1024;
/// Keys a tile of tf_ink2_attn reads at once, and (row, head) pairs a block holds.
pub const tile_keys = 64;
pub const tile_pairs = 64;
/// Key chunks: a chunk is one block's keys; rows fold their chunks in order, so a row's bits never depend on its call.
pub const sliding_chunk = 256;
pub const global_chunk = 16384;
/// A global chunk's keys fold in sub-chunks of this many: small calls run each in its own block (attention.cu kSub).
pub const global_sub = 1024;
pub const subs = global_chunk / global_sub;
/// Most rows a call splits its global chunks for (beyond, the tiles fill the GPU without it).
pub const split_rows = 64;
/// A prompt block's (row, head) pairs (8 warps) and its three K/V tile stages.
pub const prompt_pairs = 128;
pub const prompt_threads = 256;
pub const prompt_shared = 3 * 2 * tile_keys * head_dim * 2;
/// TF_INKLING_PROMPT_FAST (default 1): 64-key fast-ex2 prompt attention (`0` uses standard exp2f 32-key fallback).
pub fn promptFastOn() bool {
    return @import("sys").environment.read(bool, "TF_INKLING_PROMPT_FAST", true) catch true;
}

/// Fast fused prompt attention (4 warps, 32/64 keys, <=48.25 KiB SMEM, 0-spill, occ86=2 on 99 KiB GPUs).
pub const prompt_fast_pairs = 64;
pub const prompt_fast_threads = 128;
pub const prompt_fast_shared = 3 * 2 * 32 * head_dim * 2;
pub const prompt_w3_i8_shared = prompt_fast_shared + 2 * tile_keys * 2;

/// One stream's rows in a call (attention.cu's Seg): rows row0.. at positions p0.., its caches `off` elements in.
pub const Seg = extern struct { row0: i32, n: i32, p0: i32, pad: i32 = 0, off: i64 };
/// A block's (row, head) pairs: segment `seg`, pairs m0..m0+63 of it (attention.cu's int2).
pub const Tile = extern struct { seg: i32, m0: i32 };

/// A layer's cache shape for the kernels: `window` 0 is a global layer; `ring` slots a key head (a multiple of 64).
pub const Layer = struct {
    window: u32,
    ring: u32,
    chunk: u32,
    tau: bool,

    pub fn sliding(window: u32, rows: u32) Layer {
        return .{ .window = window, .ring = ringFor(window, rows), .chunk = sliding_chunk, .tau = false };
    }

    pub fn global(capacity: u32) Layer {
        return .{ .window = 0, .ring = @intCast(std.mem.alignForward(usize, capacity, tile_keys)), .chunk = global_chunk, .tau = true };
    }

    /// Bytes of one stream's K (or V) cache on a rank with `kv` key heads (bf16 rows).
    pub fn cacheBytes(l: Layer, kv: usize) usize {
        return @as(usize, l.ring) * kv * head_dim * 2;
    }
};

/// A layer's caches (addresses): K and V rows.
pub const Cache = struct { k: u64, v: u64 };

/// Sliding ring slots: the window plus a call's rows less one, so a chunk never overwrites keys it still reads.
pub fn ringFor(window: u32, rows: u32) u32 {
    return @intCast(std.mem.alignForward(usize, @as(usize, window) + rows - 1, tile_keys));
}

/// The tiles of a call's segments, `group` query heads a key head; returns how many were written.
pub fn tiles(segs: []const Seg, group: u32, out: []Tile) error{TooManyTiles}!usize {
    var n: usize = 0;
    for (segs, 0..) |s, i| {
        var m: usize = 0;
        while (m < @as(usize, @intCast(s.n)) * group) : (m += tile_pairs) {
            if (n == out.len) return error.TooManyTiles;
            out[n] = .{ .seg = @intCast(i), .m0 = @intCast(m) };
            n += 1;
        }
    }
    return n;
}

pub fn tileCount(rows: usize, group: u32) usize {
    return std.math.divCeil(usize, rows * group, tile_pairs) catch unreachable;
}

/// Chunks a call addresses: up to its last position's.
pub fn chunks(last_pos: usize, chunk: u32) u32 {
    return @intCast(last_pos / chunk + 1);
}

/// Scratch bytes of a call: the bias table (bf16) and the partials (fp32 sums plus each chunk's max and total).
pub fn tableBytes(rows: usize, heads: u32) usize {
    return rows * heads * extent * 2;
}

pub fn partialBytes(rows: usize, heads: u32, n_chunks: u32) usize {
    return rows * heads * n_chunks * (head_dim * 4 + 8);
}

pub const PrepConvArgs = extern struct {
    q_raw: u64, k_raw: u64, v_raw: u64, rel_raw: u64, q_scale: u64, rel_scale: u64,
    k_w: u64, v_w: u64, k_dyn: u64, v_dyn: u64, k_state: u64, v_state: u64,
    rpos: u64, rseg: u64, segs: u64, conv_segs: u64, q_out: u64, rel_out: u64, kc: u64, vc: u64,
    state_stride: i64, heads: i32, kv_heads: i32, ring: i32, global: i32,
    qk_clip: f32, rel_clip: f32, floor_pos: f32, alpha: f32, eps: f32,
};

pub const PrepConvP5Args = extern struct {
    base: PrepConvArgs,
    k_state_in: u64,
    v_state_in: u64,
    k_hist: u64,
    v_hist: u64,
    sink_x: u64,
    sink_w: u64,
    sink_out: u64,
    rows: i32,
    multi_row_stream: i32,
};

pub const Kernels = struct {
    mod: cuda.Module,
    prep: cuda.Function,
    prep_i8: cuda.Function,
    prep_conv_kv: cuda.Function,
    prep_conv_kv_sink: cuda.Function,
    prep_conv_kv_sink_p5: cuda.Function,
    prep_conv_kv_sink_p5_i8: cuda.Function,
    prep_conv_kv_pf_p5: cuda.Function,
    prep_conv_kv_pf_p5_i8: cuda.Function,
    prep_conv_kv_pf_w3: cuda.Function,
    prep_conv_kv_pf_w3_i8: cuda.Function,
    rel_table: cuda.Function,
    rel_table_vec: cuda.Function,
    rel_table_shared: cuda.Function,
    rel_table_tc: cuda.Function,
    attn: cuda.Function,
    attn_i8: cuda.Function,
    attn_fold: cuda.Function,
    attn_fold_i8: cuda.Function,
    attn_decode: cuda.Function,
    attn_decode_p4: cuda.Function,
    attn_decode_p5: cuda.Function,
    attn_decode_p5_i8: cuda.Function,
    attn_splitk_w4: cuda.Function,
    attn_splitk_w2: cuda.Function,
    attn_splitk_w1: cuda.Function,
    attn_splitk_w4_i8: cuda.Function,
    attn_splitk_w2_i8: cuda.Function,
    attn_splitk_w1_i8: cuda.Function,
    merge: cuda.Function,
    pmod: cuda.Module,
    attn_prompt: cuda.Function,
    attn_prompt_i8: cuda.Function,
    attn_prompt_sliding: cuda.Function,
    attn_prompt_fused: cuda.Function,
    attn_prompt_fused_i8: cuda.Function,
    attn_prompt_sliding_fused: cuda.Function,
    attn_prompt_p5: cuda.Function,
    attn_prompt_p5_i8: cuda.Function,
    attn_prompt_sliding_p5: cuda.Function,

    pub fn load(d: *const cuda.Driver) !Kernels {
        if (!cuda.kernels.available) return error.BuiltWithoutKernels;
        var mod = try cuda.Module.load(d, cuda.kernels.inkling2_attn);
        errdefer mod.unload();
        var pmod = try cuda.Module.load(d, cuda.kernels.inkling2_pattn);
        errdefer pmod.unload();
        const attn_prompt = try pmod.function("tf_ink2_attn_prompt");
        try attn_prompt.allowDynamicShared(prompt_shared);
        const attn_prompt_i8 = try pmod.function("tf_ink2_attn_prompt_i8");
        try attn_prompt_i8.allowDynamicShared(prompt_shared);
        const attn_prompt_sliding = try pmod.function("tf_ink2_attn_prompt_sliding");
        try attn_prompt_sliding.allowDynamicShared(prompt_shared);
        const attn_prompt_fused = try pmod.function("tf_ink2_attn_prompt_fused");
        try attn_prompt_fused.allowDynamicShared(prompt_fast_shared);
        const attn_prompt_fused_i8 = try pmod.function("tf_ink2_attn_prompt_fused_i8");
        try attn_prompt_fused_i8.allowDynamicShared(prompt_fast_shared);
        const attn_prompt_sliding_fused = try pmod.function("tf_ink2_attn_prompt_sliding_fused");
        try attn_prompt_sliding_fused.allowDynamicShared(prompt_fast_shared);
        const fast_prompt = promptFastOn();
        const attn_prompt_p5 = try pmod.function(if (fast_prompt) "tf_ink2_attn_prompt_w3" else "tf_ink2_attn_prompt_p5");
        try attn_prompt_p5.allowDynamicShared(prompt_fast_shared);
        try attn_prompt_p5.setAttribute(.preferred_shared_memory_carveout, 100);
        const attn_prompt_p5_i8 = try pmod.function(if (fast_prompt) "tf_ink2_attn_prompt_w3_i8" else "tf_ink2_attn_prompt_p5_i8");
        try attn_prompt_p5_i8.allowDynamicShared(prompt_w3_i8_shared);
        try attn_prompt_p5_i8.setAttribute(.preferred_shared_memory_carveout, 100);
        const attn_prompt_sliding_p5 = try pmod.function(if (fast_prompt) "tf_ink2_attn_prompt_sliding_w3" else "tf_ink2_attn_prompt_sliding_p5");
        try attn_prompt_sliding_p5.allowDynamicShared(prompt_fast_shared);
        try attn_prompt_sliding_p5.setAttribute(.preferred_shared_memory_carveout, 100);
        return .{
            .mod = mod,
            .pmod = pmod,
            .attn_prompt = attn_prompt,
            .attn_prompt_i8 = attn_prompt_i8,
            .attn_prompt_sliding = attn_prompt_sliding,
            .attn_prompt_fused = attn_prompt_fused,
            .attn_prompt_fused_i8 = attn_prompt_fused_i8,
            .attn_prompt_sliding_fused = attn_prompt_sliding_fused,
            .attn_prompt_p5 = attn_prompt_p5,
            .attn_prompt_p5_i8 = attn_prompt_p5_i8,
            .attn_prompt_sliding_p5 = attn_prompt_sliding_p5,
            .prep = try mod.function("tf_ink2_prep"),
            .prep_i8 = try mod.function("tf_ink2_prep_i8"),
            .prep_conv_kv = try mod.function("tf_ink2_prep_conv_kv"),
            .prep_conv_kv_sink = try mod.function("tf_ink2_prep_conv_kv_sink"),
            .prep_conv_kv_sink_p5 = try mod.function("tf_ink2_prep_conv_kv_sink_p5"),
            .prep_conv_kv_sink_p5_i8 = try mod.function("tf_ink2_prep_conv_kv_sink_p5_i8"),
            .prep_conv_kv_pf_p5 = try mod.function("tf_ink2_prep_conv_kv_pf_p5"),
            .prep_conv_kv_pf_p5_i8 = try mod.function("tf_ink2_prep_conv_kv_pf_p5_i8"),
            .prep_conv_kv_pf_w3 = try mod.function("tf_ink2_prep_conv_kv_pf_w3"),
            .prep_conv_kv_pf_w3_i8 = try mod.function("tf_ink2_prep_conv_kv_pf_w3_i8"),
            .rel_table = try mod.function("tf_ink2_rel_table"),
            .rel_table_vec = try mod.function("tf_ink2_rel_table_vec"),
            .rel_table_shared = try mod.function("tf_ink2_rel_table_shared"),
            .rel_table_tc = try mod.function("tf_ink2_rel_table_tc"),
            .attn = try mod.function("tf_ink2_attn"),
            .attn_i8 = try mod.function("tf_ink2_attn_i8"),
            .attn_fold = try mod.function("tf_ink2_attn_fold"),
            .attn_fold_i8 = try mod.function("tf_ink2_attn_fold_i8"),
            .attn_decode = try mod.function("tf_ink2_attn_decode"),
            .attn_decode_p4 = try mod.function("tf_ink2_attn_decode_p4"),
            .attn_decode_p5 = try mod.function("tf_ink2_attn_decode_p5"),
            .attn_decode_p5_i8 = try mod.function("tf_ink2_attn_decode_p5_i8"),
            .attn_splitk_w4 = try mod.function("tf_ink2_attn_splitk_w4"),
            .attn_splitk_w2 = try mod.function("tf_ink2_attn_splitk_w2"),
            .attn_splitk_w1 = try mod.function("tf_ink2_attn_splitk_w1"),
            .attn_splitk_w4_i8 = try mod.function("tf_ink2_attn_splitk_w4_i8"),
            .attn_splitk_w2_i8 = try mod.function("tf_ink2_attn_splitk_w2_i8"),
            .attn_splitk_w1_i8 = try mod.function("tf_ink2_attn_splitk_w1_i8"),
            .merge = try mod.function("tf_ink2_merge"),
        };
    }

    pub fn unload(k: *Kernels) void {
        k.pmod.unload();
        k.mod.unload();
        k.* = undefined;
    }
};

/// The constants tf_ink2_prep takes from config.json.
pub const Prep = struct { qk_clip: f32, rel_clip: f32, floor: f32, alpha: f32, eps: f32 };

/// The rows' device inputs and outputs (addresses); row arrays are `rows` long, the caches the layer's.
pub const Rows = struct {
    rows: u32,
    heads: u32,
    kv_heads: u32,
    pos: u64,
    seg_of: u64,
    segs: u64,
    tiles: u64,
    n_tiles: u32,
    last_pos: u32, // the call's latest row position (a global layer's chunks run to it)
    streams: u32 = 1, // segments in `segs`: one stream's prompt rows take the prompt kernel
    max_seg_rows: u32 = 0, // widest segment's rows (0 means `rows`)
    kv_i8: bool = false, // global layers using per-head symmetric INT8 KV cache
};

fn int(x: anytype) c_int {
    return @intCast(x);
}

fn go(f: cuda.Function, s: cuda.Stream, grid: cuda.Dim3, threads: u32, a: *cuda.Args) !void {
    try goShared(f, s, grid, threads, 0, a);
}

fn goShared(f: cuda.Function, s: cuda.Stream, grid: cuda.Dim3, threads: u32, shared: u32, a: *cuda.Args) !void {
    try cuda.launch.launch(f, .{ .grid = grid, .block = .{ .x = threads }, .shared = shared }, s, a);
}

/// q, rel (per head) and k, v (per key head, written to the caches at pos % ring) from the projections' rows.
pub fn prep(k: *const Kernels, s: cuda.Stream, r: Rows, l: Layer, c: Prep, raw: [4]u64, scales: [2]u64, q: u64, rel: u64, kv: Cache) !void {
    var a: cuda.Args = .{};
    for (raw) |v| a.add(v);
    for (scales) |v| a.add(v);
    for ([_]u64{ r.pos, r.seg_of, r.segs, q, rel, kv.k, kv.v }) |v| a.add(v);
    a.add(int(r.heads));
    a.add(int(r.kv_heads));
    a.add(int(l.ring));
    a.add(int(@intFromBool(l.tau)));
    for ([_]f32{ c.qk_clip, c.rel_clip, c.floor, c.alpha, c.eps }) |v| a.add(v);
    try go(if (r.kv_i8) k.prep_i8 else k.prep, s, .{ .x = r.rows, .y = r.heads + 2 * r.kv_heads }, 32, &a);
}

/// Fused K/V short causal conv + Q/K/V/rel prep for single-row-per-stream decode (bit-exact with convKv + prep).
pub fn prepConvKv(k: *const Kernels, s: cuda.Stream, r: Rows, arg: PrepConvArgs) !void {
    var a: cuda.Args = .{};
    a.add(arg);
    try go(k.prep_conv_kv, s, .{ .x = r.rows, .y = r.heads + 2 * r.kv_heads }, 32, &a);
}

/// Fused prep_conv_kv + bit-exact 288t sink rowdot in 1 wave (rows=1, C=2304).
pub fn prepConvKvSink(k: *const Kernels, s: cuda.Stream, r: Rows, arg: PrepConvArgs, sink_x: u64, sink_w: u64, sink_out: u64) !void {
    var a: cuda.Args = .{};
    a.add(arg);
    for ([_]u64{ sink_x, sink_w, sink_out }) |v| a.add(v);
    try go(k.prep_conv_kv_sink, s, .{ .x = r.rows, .y = 2 * r.heads + 2 * r.kv_heads }, 288, &a);
}

/// Fused multi-row prep_conv_kv (9 warps/CTA packed, 1..16r) + 288t uint4 sink rowdot.
pub fn prepConvKvSinkP5(k: *const Kernels, s: cuda.Stream, r: Rows, arg: PrepConvP5Args) !void {
    var a: cuda.Args = .{};
    a.add(arg);
    const pkv_ctas = (r.rows * (r.heads + 2 * r.kv_heads) + 8) / 9;
    try go(if (r.kv_i8) k.prep_conv_kv_sink_p5_i8 else k.prep_conv_kv_sink_p5, s, .{ .x = 1, .y = pkv_ctas + r.heads }, 288, &a);
}

/// Prefill fused conv_kv + prep: register-sliding chunk=16 (>=64r) or 8r/CTA (<64r).
pub fn prepConvKvPfP5(k: *const Kernels, s: cuda.Stream, r: Rows, arg: PrepConvP5Args) !void {
    var a: cuda.Args = .{};
    a.add(arg);
    if (r.rows >= 64) {
        const chunk: u32 = 16;
        a.add(int(chunk));
        return go(if (r.kv_i8) k.prep_conv_kv_pf_w3_i8 else k.prep_conv_kv_pf_w3, s, .{ .x = (r.rows + 8 * chunk - 1) / (8 * chunk), .y = r.heads + 2 * r.kv_heads }, 256, &a);
    }
    try go(if (r.kv_i8) k.prep_conv_kv_pf_p5_i8 else k.prep_conv_kv_pf_p5, s, .{ .x = (r.rows + 7) / 8, .y = r.heads + 2 * r.kv_heads }, 256, &a);
}

/// Single-pass fused prompt attention with L1-direct TC rel_proj (4w, 64k, 48.0/48.25 KiB, 168 regs, occ86=2/occ80=3).
pub fn attendPromptP5(k: *const Kernels, s: cuda.Stream, r: Rows, l: Layer, q: u64, kv: Cache, rel: u64, proj: u64, sink: u64, gate: u64, out: u64) !void {
    const scale: f32 = 1.0 / @sqrt(@as(f32, head_dim));
    var p: cuda.Args = .{};
    for ([_]u64{ q, kv.k, kv.v, rel, proj, r.segs, sink, gate, out }) |v| p.add(v);
    for ([_]u32{ r.heads, r.kv_heads, l.ring, if (l.window > 0) l.window else (r.last_pos + 1) }) |v| p.add(int(v));
    p.add(scale);
    const blocks = std.math.divCeil(u32, r.rows * (r.heads / r.kv_heads), prompt_fast_pairs) catch unreachable;
    const f = if (l.window > 0) k.attn_prompt_sliding_p5 else if (r.kv_i8) k.attn_prompt_p5_i8 else k.attn_prompt_p5;
    const sh: u32 = if (l.window == 0 and r.kv_i8) prompt_w3_i8_shared else prompt_fast_shared;
    try goShared(f, s, .{ .x = blocks, .y = r.kv_heads, .z = 1 }, prompt_fast_threads, sh, &p);
}

/// The bias table of each (row, head): its rel vector against the layer's rel_logits_proj [16][1024].
pub fn relTable(k: *const Kernels, s: cuda.Stream, r: Rows, rel: u64, proj: u64, tab: u64) !void {
    var a: cuda.Args = .{};
    for ([_]u64{ rel, proj, tab }) |v| a.add(v);
    try go(k.rel_table, s, .{ .x = r.rows * r.heads }, 256, &a);
}

/// Fast vectorized bias table: per-pair uint4 on decode (m <= 512), shared-proj uint4 on prefill (bit-exact).
pub fn relTableFast(k: *const Kernels, s: cuda.Stream, r: Rows, rel: u64, proj: u64, tab: u64) !void {
    return relTableOpt(k, s, r, rel, proj, tab, false);
}

pub fn relTableOpt(k: *const Kernels, s: cuda.Stream, r: Rows, rel: u64, proj: u64, tab: u64, use_tc: bool) !void {
    const m = r.rows * r.heads;
    var a: cuda.Args = .{};
    for ([_]u64{ rel, proj, tab }) |v| a.add(v);
    if (m <= 512) return go(k.rel_table_vec, s, .{ .x = m }, 128, &a);
    a.add(int(m));
    if (use_tc and r.rows >= 64) return go(k.rel_table_tc, s, .{ .x = (m + 31) / 32, .y = extent / 64 }, 128, &a);
    try go(k.rel_table_shared, s, .{ .x = (m + 31) / 32, .y = extent / 256 }, 256, &a);
}

/// Fused single-row-per-stream decode attention: cooperative smem K/V + rel bias + MMA attn + sink/gate.
pub fn attendDecode(k: *const Kernels, s: cuda.Stream, r: Rows, l: Layer, q: u64, kv: Cache, rel: u64, proj: u64, sink: u64, gate: u64, out: u64) !void {
    return attendDecodeOpt(k, s, r, l, q, kv, rel, proj, sink, gate, out, false);
}

pub fn attendDecodeOpt(k: *const Kernels, s: cuda.Stream, r: Rows, l: Layer, q: u64, kv: Cache, rel: u64, proj: u64, sink: u64, gate: u64, out: u64, p4_opt: bool) !void {
    const scale: f32 = 1.0 / @sqrt(@as(f32, head_dim));
    var a: cuda.Args = .{};
    for ([_]u64{ q, kv.k, kv.v, rel, proj, sink, gate, r.segs, out }) |v| a.add(v);
    for ([_]u32{ r.heads, r.kv_heads, l.ring, l.window, l.chunk }) |v| a.add(int(v));
    a.add(scale);
    try go(if (p4_opt) k.attn_decode_p4 else k.attn_decode, s, .{ .x = r.rows, .y = r.kv_heads }, 128, &a);
}

/// Decode/verify attention: handles both multi-stream (1u/8u/16u) and single-stream multi-row verify.
pub fn attendDecodeP5(k: *const Kernels, s: cuda.Stream, r: Rows, l: Layer, q: u64, kv: Cache, rel: u64, proj: u64, sink: u64, gate: u64, out: u64) !void {
    const scale: f32 = 1.0 / @sqrt(@as(f32, head_dim));
    var a: cuda.Args = .{};
    for ([_]u64{ q, kv.k, kv.v, rel, proj, sink, gate, r.pos, r.seg_of, r.segs, out }) |v| a.add(v);
    for ([_]u32{ r.heads, r.kv_heads, l.ring, l.window, l.chunk }) |v| a.add(int(v));
    a.add(scale);
    try go(if (r.kv_i8) k.attn_decode_p5_i8 else k.attn_decode_p5, s, .{ .x = r.rows, .y = r.kv_heads }, 128, &a);
}

/// Attention dispatch: uses fused prompt kernels (no merge launch) when single-chunk prompt, else attendOpt.
pub fn attendP3(k: *const Kernels, s: cuda.Stream, r: Rows, l: Layer, stride: u32, slots: usize, q: u64, kv: Cache, tab: u64, part_o: u64, part_ml: u64, sink: u64, gate: u64, out: u64, fast_sliding: bool, p3_opt: bool) !void {
    return attendP3SplitK(k, s, r, l, stride, slots, q, kv, tab, part_o, part_ml, sink, gate, out, fast_sliding, p3_opt, false);
}

pub fn attendP3SplitK(k: *const Kernels, s: cuda.Stream, r: Rows, l: Layer, stride: u32, slots: usize, q: u64, kv: Cache, tab: u64, part_o: u64, part_ml: u64, sink: u64, gate: u64, out: u64, fast_sliding: bool, p3_opt: bool, fast_splitk: bool) !void {
    if (p3_opt and r.streams == 1) {
        if (slotsFor(l, r.last_pos + 1) > stride) return error.Inkling2Partials;
        const scale: f32 = 1.0 / @sqrt(@as(f32, head_dim));
        if (l.window > 0 and fast_sliding and r.rows >= 64) {
            var p: cuda.Args = .{};
            for ([_]u64{ q, kv.k, kv.v, tab, r.segs, sink, gate, out }) |v| p.add(v);
            for ([_]u32{ r.heads, r.kv_heads, l.ring, l.window }) |v| p.add(int(v));
            p.add(scale);
            const blocks = std.math.divCeil(u32, r.rows * (r.heads / r.kv_heads), prompt_fast_pairs) catch unreachable;
            return goShared(k.attn_prompt_sliding_fused, s, .{ .x = blocks, .y = r.kv_heads, .z = 1 }, prompt_fast_threads, prompt_fast_shared, &p);
        }
        if (l.window == 0 and stride == 1 and !split(r, stride, slots)) {
            var p: cuda.Args = .{};
            for ([_]u64{ q, kv.k, kv.v, tab, r.segs, sink, gate, out }) |v| p.add(v);
            for ([_]u32{ r.heads, r.kv_heads, l.ring, l.chunk }) |v| p.add(int(v));
            p.add(scale);
            const blocks = std.math.divCeil(u32, r.rows * (r.heads / r.kv_heads), prompt_fast_pairs) catch unreachable;
            return goShared(if (r.kv_i8) k.attn_prompt_fused_i8 else k.attn_prompt_fused, s, .{ .x = blocks, .y = r.kv_heads, .z = 1 }, prompt_fast_threads, prompt_fast_shared, &p);
        }
    }
    return attendOptSplitK(k, s, r, l, stride, slots, q, kv, tab, part_o, part_ml, sink, gate, out, fast_sliding, fast_splitk);
}

/// Attention into chunk partials (`stride` a row and head; a split call's sub-chunks), then the ordered merge.
pub fn attend(k: *const Kernels, s: cuda.Stream, r: Rows, l: Layer, stride: u32, slots: usize, q: u64, kv: Cache, tab: u64, part_o: u64, part_ml: u64, sink: u64, gate: u64, out: u64) !void {
    return attendOptSplitK(k, s, r, l, stride, slots, q, kv, tab, part_o, part_ml, sink, gate, out, false, false);
}

pub fn attendOpt(k: *const Kernels, s: cuda.Stream, r: Rows, l: Layer, stride: u32, slots: usize, q: u64, kv: Cache, tab: u64, part_o: u64, part_ml: u64, sink: u64, gate: u64, out: u64, fast_sliding: bool) !void {
    return attendOptSplitK(k, s, r, l, stride, slots, q, kv, tab, part_o, part_ml, sink, gate, out, fast_sliding, false);
}

fn attendOptSplitK(k: *const Kernels, s: cuda.Stream, r: Rows, l: Layer, stride: u32, slots: usize, q: u64, kv: Cache, tab: u64, part_o: u64, part_ml: u64, sink: u64, gate: u64, out: u64, fast_sliding: bool, fast_splitk: bool) !void {
    if (slotsFor(l, r.last_pos + 1) > stride) return error.Inkling2Partials;
    const scale: f32 = 1.0 / @sqrt(@as(f32, head_dim));
    if (l.window > 0 and fast_sliding and r.streams == 1 and r.rows >= 64) {
        var p: cuda.Args = .{};
        for ([_]u64{ q, kv.k, kv.v, tab, r.segs, part_o, part_ml }) |v| p.add(v);
        for ([_]u32{ r.heads, r.kv_heads, l.ring, l.window }) |v| p.add(int(v));
        p.add(scale);
        const blocks = std.math.divCeil(u32, r.rows * (r.heads / r.kv_heads), prompt_pairs) catch unreachable;
        try goShared(k.attn_prompt_sliding, s, .{ .x = blocks, .y = r.kv_heads, .z = 1 }, prompt_threads, prompt_shared, &p);
        var b: cuda.Args = .{};
        for ([_]u64{ part_o, part_ml, sink, gate, r.pos, out }) |v| b.add(v);
        for ([_]u32{ r.heads, 0, r.last_pos + 1, 0, 1, 1 }) |v| b.add(int(v));
        return go(k.merge, s, .{ .x = r.rows * r.heads }, head_dim, &b);
    }
    var a: cuda.Args = .{};
    for ([_]u64{ q, kv.k, kv.v, tab, r.segs, r.tiles, part_o, part_ml }) |v| a.add(v);
    var slots_rh = stride; // partials a row and head
    var per: u32 = 1; // partials a chunk: its sub-chunks' when split
    if (l.window > 0) {
        for ([_]u32{ r.heads, r.kv_heads, l.ring, l.window, l.chunk, 0, stride }) |v| a.add(int(v));
        a.add(scale);
        a.add(int(0));
        try go(k.attn, s, .{ .x = r.n_tiles, .y = r.kv_heads, .z = tileChunks(r.heads / r.kv_heads, l) }, 128, &a);
    } else if (split(r, stride, slots)) {
        // every sub-chunk of `stride` chunks (past the rows return at once), so graphs replay by stride
        per = subs;
        slots_rh = stride * subs;
        if (fast_splitk) {
            for ([_]u32{ r.heads, r.kv_heads, l.ring, l.chunk, 0, slots_rh }) |v| a.add(int(v));
            a.add(scale);
            const seg_rows = if (r.max_seg_rows > 0) r.max_seg_rows else r.rows;
            const max_pairs = seg_rows * (r.heads / r.kv_heads);
            const fn_k = if (r.kv_i8)
                (if (max_pairs <= 16) k.attn_splitk_w4_i8 else if (max_pairs <= 32) k.attn_splitk_w2_i8 else k.attn_splitk_w1_i8)
            else
                (if (max_pairs <= 16) k.attn_splitk_w4 else if (max_pairs <= 32) k.attn_splitk_w2 else k.attn_splitk_w1);
            try go(fn_k, s, .{ .x = r.n_tiles, .y = r.kv_heads, .z = slots_rh }, 128, &a);
        } else {
            for ([_]u32{ r.heads, r.kv_heads, l.ring, 0, l.chunk, 0, slots_rh }) |v| a.add(int(v));
            a.add(scale);
            a.add(int(1));
            try go(if (r.kv_i8) k.attn_i8 else k.attn, s, .{ .x = r.n_tiles, .y = r.kv_heads, .z = slots_rh }, 128, &a);
        }
    } else if (r.streams == 1) { // one stream's rows: 128 pairs a block share each K/V tile, the fold's bits
        var p: cuda.Args = .{};
        for ([_]u64{ q, kv.k, kv.v, tab, r.segs, part_o, part_ml }) |v| p.add(v);
        for ([_]u32{ r.heads, r.kv_heads, l.ring, l.chunk, 0, stride }) |v| p.add(int(v));
        p.add(scale);
        const blocks = std.math.divCeil(u32, r.rows * (r.heads / r.kv_heads), prompt_pairs) catch unreachable;
        try goShared(if (r.kv_i8) k.attn_prompt_i8 else k.attn_prompt, s, .{ .x = blocks, .y = r.kv_heads, .z = stride }, prompt_threads, prompt_shared, &p);
    } else { // a block a chunk, its sub-chunks folded in order
        for ([_]u32{ r.heads, r.kv_heads, l.ring, l.chunk, 0, stride }) |v| a.add(int(v));
        a.add(scale);
        try go(if (r.kv_i8) k.attn_fold_i8 else k.attn_fold, s, .{ .x = r.n_tiles, .y = r.kv_heads, .z = stride }, 128, &a);
    }
    var b: cuda.Args = .{};
    for ([_]u64{ part_o, part_ml, sink, gate, r.pos, out }) |v| b.add(v);
    for ([_]u32{ r.heads, l.window, l.chunk, 0, slots_rh, per }) |v| b.add(int(v));
    try go(k.merge, s, .{ .x = r.rows * r.heads }, head_dim, &b);
}

/// Whether a global call runs a block a sub-chunk: few rows, and partials for every row, head and sub-chunk.
pub fn split(r: Rows, stride: u32, slots: usize) bool {
    return r.rows <= split_rows and @as(usize, r.rows) * r.heads * stride * subs <= slots;
}

/// Chunks a sliding tile's keys span at most: its rows (64 pairs over `group` heads) plus the window before them.
pub fn tileChunks(group: u32, l: Layer) u32 {
    return (63 / group + l.window) / l.chunk + 2;
}

/// Partials a (row, head) needs on a layer for positions below `context`: a sliding row's window, every global chunk.
pub fn slotsFor(l: Layer, context: usize) u32 {
    if (l.window > 0) return (l.window - 1) / l.chunk + 2;
    return chunks(context - 1, l.chunk);
}

/// The key chunk block `z` of a tile reads (attention.cu): a sliding tile counts from its first row's first key.
pub fn tileChunk(l: Layer, first_pos: usize, z: usize) usize {
    return if (l.window > 0) ((first_pos + 1) -| l.window) / l.chunk + z else z;
}

/// The partial slot tf_ink2_attn stores chunk `c` of a row at `pos` in; null outside the row's keys (stores nothing).
pub fn partialSlot(l: Layer, c: usize, pos: usize) ?usize {
    const lo = if (l.window > 0) (pos + 1) -| l.window else 0;
    if (c < lo / l.chunk or c > pos / l.chunk) return null;
    return c - lo / l.chunk;
}

test {
    try std.testing.expectEqual(@as(usize, 272), @sizeOf(PrepConvP5Args));
    _ = @import("kernels_test.zig");
}
