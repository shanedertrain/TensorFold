//! Inkling 2 Mini loop math (inkling2/loop_math.cu): raw AR, two-bank messages, rank-64 gates and split QKV inputs.
const std = @import("std");
const cuda = @import("cuda");
const w3 = @import("loop_w3_cuda.zig");

pub const rank = 64;
pub const max_blocks = 8;
pub const max_queries = 3;

/// loop_math.cu's ArArgs, field for field. `out[q][row][c]` is FP32 AR output before any controller or RMSNorm.
pub const ArArgs = extern struct {
    blocks: [max_blocks]u64 = @splat(0), // BF16 [rows][c], each a completed block state
    partial: u64, // BF16 when partial_bf16 != 0, otherwise FP32; always the final AR source
    query: u64, // FP32 [nq][c]
    out: u64, // FP32 [nq][rows][c]
    n_blocks: i32,
    partial_bf16: i32,
    nq: i32,
    rows: i32,
    c: i32,
    eps: f32,
};

pub const RmsNormArgs = extern struct {
    in: [3]u64 = @splat(0),
    w: [3]u64 = @splat(0),
    out: [3]u64 = @splat(0),
    c: i32,
    eps: f32,
};

pub const Gate3Args = extern struct {
    h: [3]u64 = @splat(0),
    m: [3]u64 = @splat(0),
    down: [3]u64 = @splat(0),
    forget: [3]u64 = @splat(0),
    gain: [3]u64 = @splat(0),
    zeta: [3]u64 = @splat(0),
    out: [3]u64 = @splat(0),
    c: i32,
    eps: f32,
};

pub const GateJoinArgs = extern struct {
    h: [3]u64 = @splat(0),
    m: [3]u64 = @splat(0),
    joined: [3]u64 = @splat(0),
    c: i32,
    eps: f32,
};

pub const GateDownMultiArgs = extern struct {
    joined: [3]u64 = @splat(0),
    down: [3]u64 = @splat(0),
    zeta: [3]u64 = @splat(0),
    rows: i32,
    c: i32,
};

pub const ConvArArgs = extern struct {
    ar: ArArgs,
    attn_out: u64,
    state: u64,
    conv_w: u64,
    base_in: u64,
    copy_dst: u64,
    resid_out: u64,
    segs: u64,
    state_stride: i64,
};

pub const ArJoinArgs = extern struct {
    ar: ArArgs,
    m: [3]u64 = @splat(0),
    joined: [3]u64 = @splat(0),
};

pub const ConvArJoinArgs = extern struct {
    ar: ArArgs,
    attn_out: u64,
    state_in: u64,
    state_out: u64,
    conv_w: u64,
    base_in: u64,
    copy_dst: u64,
    resid_out: u64,
    segs: u64,
    hist: u64,
    m: u64,
    joined: u64,
    state_stride: i64,
    multi_row_stream: i32,
    pad: i32 = 0,
};

pub const GateDownTc16Args = extern struct {
    joined: [3]u64 = @splat(0),
    down: [3]u64 = @splat(0),
    zeta: [3]u64 = @splat(0),
    part_buf: u64,
    done: u64,
    rows: i32,
    c: i32,
};

pub const Kernels = struct {
    mod: cuda.Module,
    ar_fn: cuda.Function,
    ar_nq1_fn: cuda.Function,
    ar_nq3_fn: cuda.Function,
    ar_nq1_pf_fn: cuda.Function,
    ar_nq3_pf_fn: cuda.Function,
    messages_fn: cuda.Function,
    messages_fast_fn: cuda.Function,
    gate_down_fn: cuda.Function,
    gate_up_fn: cuda.Function,
    gate_down3_fn: cuda.Function,
    gate_up3_fn: cuda.Function,
    gate_norm_join_fn: cuda.Function,
    gate_norm_join_vec_fn: cuda.Function,
    gate_down_vec1_fn: cuda.Function,
    gate_down_multi_fn: cuda.Function,
    gate_up_multi_fn: cuda.Function,
    gate_down_tc_fn: cuda.Function,
    gate_up_tc_fn: cuda.Function,
    gate_down_tc_fast_fn: cuda.Function,
    gate_up_tc_fast_fn: cuda.Function,
    conv_ar_nq1_fn: cuda.Function,
    ar_nq1_p4_fn: cuda.Function,
    gate_up_p4_fn: cuda.Function,
    ar_join_p5_fn: cuda.Function,
    conv_ar_join_p5_fn: cuda.Function,
    gate_down_tc16_fn: cuda.Function,
    gate_up_tc16_fn: cuda.Function,
    gate_norm_join_p5_fn: cuda.Function,
    gate_down_tc_p5_fn: cuda.Function,
    gate_down_tc_mid_fn: cuda.Function,
    gate_up_tc_p5_fn: cuda.Function,
    messages_p5_fn: cuda.Function,
    rms_norm_fn: cuda.Function,
    project_qkv_fn: cuda.Function,
    qkv_rows_fns: [3]cuda.Function, // decode QKV for at most 1, 4 and 16 rows
    round_bf16_fn: cuda.Function,
    bf16_to_f32_fn: cuda.Function,
    w3: w3.Kernels,

    pub fn load(d: *const cuda.Driver) !Kernels {
        if (!cuda.kernels.available) return error.BuiltWithoutKernels;
        var mod = try cuda.Module.load(d, cuda.kernels.inkling2_loop_math);
        errdefer mod.unload();
        return .{
            .mod = mod,
            .ar_fn = try mod.function("tf_ink2_loop_ar"),
            .ar_nq1_fn = try mod.function("tf_ink2_loop_ar_nq1"),
            .ar_nq3_fn = try mod.function("tf_ink2_loop_ar_nq3"),
            .ar_nq1_pf_fn = try mod.function("tf_ink2_loop_ar_nq1_pf"),
            .ar_nq3_pf_fn = try mod.function("tf_ink2_loop_ar_nq3_pf"),
            .messages_fn = try mod.function("tf_ink2_loop_messages"),
            .messages_fast_fn = try mod.function("tf_ink2_loop_messages_fast"),
            .gate_down_fn = try mod.function("tf_ink2_loop_gate_down"),
            .gate_up_fn = try mod.function("tf_ink2_loop_gate_up"),
            .gate_down3_fn = try mod.function("tf_ink2_loop_gate_down3"),
            .gate_up3_fn = try mod.function("tf_ink2_loop_gate_up3"),
            .gate_norm_join_fn = try mod.function("tf_ink2_loop_gate_norm_join"),
            .gate_norm_join_vec_fn = try mod.function("tf_ink2_loop_gate_norm_join_vec"),
            .gate_down_vec1_fn = try mod.function("tf_ink2_loop_gate_down_vec1"),
            .gate_down_multi_fn = try mod.function("tf_ink2_loop_gate_down_multi"),
            .gate_up_multi_fn = try mod.function("tf_ink2_loop_gate_up_multi"),
            .gate_down_tc_fn = try mod.function("tf_ink2_loop_gate_down_tc"),
            .gate_up_tc_fn = try mod.function("tf_ink2_loop_gate_up_tc"),
            .gate_down_tc_fast_fn = try mod.function("tf_ink2_loop_gate_down_tc_fast"),
            .gate_up_tc_fast_fn = try mod.function("tf_ink2_loop_gate_up_tc_fast"),
            .conv_ar_nq1_fn = try mod.function("tf_ink2_loop_conv_ar_nq1"),
            .ar_nq1_p4_fn = try mod.function("tf_ink2_loop_ar_nq1_p4"),
            .gate_up_p4_fn = try mod.function("tf_ink2_loop_gate_up_p4"),
            .ar_join_p5_fn = try mod.function("tf_ink2_loop_ar_join_p5"),
            .conv_ar_join_p5_fn = try mod.function("tf_ink2_loop_conv_ar_join_p5"),
            .gate_down_tc16_fn = try mod.function("tf_ink2_loop_gate_down_tc16"),
            .gate_up_tc16_fn = try mod.function("tf_ink2_loop_gate_up_tc16"),
            .gate_norm_join_p5_fn = try mod.function("tf_ink2_loop_gate_norm_join_p5"),
            .gate_down_tc_p5_fn = try mod.function("tf_ink2_loop_gate_down_tc_p5"),
            .gate_down_tc_mid_fn = try mod.function("tf_ink2_loop_gate_down_tc_mid"),
            .gate_up_tc_p5_fn = try mod.function("tf_ink2_loop_gate_up_tc_p5"),
            .messages_p5_fn = try mod.function("tf_ink2_loop_messages_p5"),
            .rms_norm_fn = try mod.function("tf_ink2_loop_rms_norm"),
            .project_qkv_fn = try mod.function("tf_ink2_loop_project_qkv"),
            .qkv_rows_fns = .{
                try mod.function("tf_ink2_loop_qkv_rows1"),
                try mod.function("tf_ink2_loop_qkv_rows4"),
                try mod.function("tf_ink2_loop_qkv_rows16"),
            },
            .round_bf16_fn = try mod.function("tf_ink2_loop_round_bf16"),
            .bf16_to_f32_fn = try mod.function("tf_ink2_loop_bf16_to_f32_rows"),
            .w3 = try w3.Kernels.resolve(mod),
        };
    }

    pub fn unload(k: *Kernels) void {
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

/// Unnormalized block attention residual. No scratch; nq <= 3 and at most 8 completed blocks plus `partial`.
pub fn ar(k: *const Kernels, s: cuda.Stream, a: ArArgs) !void {
    return arOpt(k, s, a, false);
}

pub fn arOpt(k: *const Kernels, s: cuda.Stream, a: ArArgs, p3_opt: bool) !void {
    return arP4(k, s, a, p3_opt, false);
}

pub fn arP4(k: *const Kernels, s: cuda.Stream, a: ArArgs, p3_opt: bool, p4_opt: bool) !void {
    return arP4Mode(k, s, a, p3_opt, p4_opt, true);
}

pub fn arP4Exact(k: *const Kernels, s: cuda.Stream, a: ArArgs, p3_opt: bool, p4_opt: bool) !void {
    return arP4Mode(k, s, a, p3_opt, p4_opt, false);
}

fn arP4Mode(k: *const Kernels, s: cuda.Stream, a: ArArgs, p3_opt: bool, p4_opt: bool, allow_pf: bool) !void {
    if (a.n_blocks < 0 or a.n_blocks > max_blocks or a.nq <= 0 or a.nq > max_queries or a.rows <= 0 or a.c <= 0)
        return error.Inkling2LoopArShape;
    var args: cuda.Args = .{};
    args.add(a);
    if (p3_opt and a.c == 2304 and a.n_blocks + 1 <= 5 and (a.nq == 1 or a.nq == 3)) {
        if (allow_pf and a.rows >= 64) return go(if (a.nq == 1) k.ar_nq1_pf_fn else k.ar_nq3_pf_fn, s, .{ .x = @intCast(a.rows) }, 288, &args);
        if (p4_opt and a.nq == 1) return go(k.ar_nq1_p4_fn, s, .{ .x = @intCast(a.rows) }, 512, &args);
        return go(if (a.nq == 1) k.ar_nq1_fn else k.ar_nq3_fn, s, .{ .x = @intCast(a.rows) }, 512, &args);
    }
    try go(k.ar_fn, s, .{ .x = @intCast(a.rows) }, 512, &args);
}

/// Bit-exact 512t fused optional boundary copy + attn_conv (mode=1) + AR (nq=1, n<=5, C=2304).
pub fn convArNq1(k: *const Kernels, s: cuda.Stream, ca: ConvArArgs) !void {
    var args: cuda.Args = .{};
    args.add(ca);
    try go(k.conv_ar_nq1_fn, s, .{ .x = @intCast(ca.ar.rows) }, 512, &args);
}

/// 288t reg-direct AR (nq=1 or 3) + fused norm_join into joined[0..roles-1] (C=2304, n<=5).
pub fn arJoinP5(k: *const Kernels, s: cuda.Stream, a: ArJoinArgs, roles: u32) !void {
    var args: cuda.Args = .{};
    args.add(a);
    try go(k.ar_join_p5_fn, s, .{ .x = @intCast(a.ar.rows), .y = roles }, 288, &args);
}

/// 288t reg-direct fused copy + attn_conv (multi-stream OR record) + AR(nq=1) + norm_join (C=2304, n<=5).
pub fn convArJoinP5(k: *const Kernels, s: cuda.Stream, ca: ConvArJoinArgs) !void {
    var args: cuda.Args = .{};
    args.add(ca);
    try go(k.conv_ar_join_p5_fn, s, .{ .x = @intCast(ca.ar.rows) }, 288, &args);
}

/// TC m16n8k16 gate (rows=1..16 with pre-joined input, or prefill rows>=32 with 288t join + 64x64 TC).
pub fn gateP5(k: *const Kernels, s: cuda.Stream, g: Gate3Args, joined_base: u64, done_base: u64, rows: usize, roles: u32, prejoined: bool) !void {
    if (rows == 0 or roles == 0 or roles > 3 or g.c != 2304) return error.Inkling2LoopGateShape;
    const j_stride: u64 = rows * 2 * @as(usize, @intCast(g.c)) * 2;
    var ja: GateJoinArgs = .{ .h = g.h, .m = g.m, .c = g.c, .eps = g.eps };
    for (0..roles) |r| ja.joined[r] = joined_base + r * j_stride;
    if (!prejoined) {
        var a1: cuda.Args = .{};
        a1.add(ja);
        try go(k.gate_norm_join_p5_fn, s, .{ .x = @intCast(rows), .y = roles }, 288, &a1);
    }
    if (rows <= 16) {
        const da: GateDownTc16Args = .{
            .joined = ja.joined,
            .down = g.down,
            .zeta = g.zeta,
            .part_buf = joined_base + 512 * 1024,
            .done = done_base,
            .rows = int(rows),
            .c = g.c,
        };
        var a2: cuda.Args = .{};
        a2.add(da);
        try go(k.gate_down_tc16_fn, s, .{ .x = 32, .y = 1, .z = roles }, 288, &a2);
        var a3: cuda.Args = .{};
        a3.add(g);
        a3.add(int(rows));
        return go(k.gate_up_tc16_fn, s, .{ .x = 72, .y = 1, .z = roles }, 128, &a3);
    }
    const da: GateDownMultiArgs = .{ .joined = ja.joined, .down = g.down, .zeta = g.zeta, .rows = int(rows), .c = g.c };
    var a2: cuda.Args = .{};
    a2.add(da);
    if (rows < 512) {
        try go(k.gate_down_tc_mid_fn, s, .{ .x = @intCast((rows + 15) / 16), .y = 8, .z = roles }, 128, &a2);
    } else {
        try go(k.gate_down_tc_p5_fn, s, .{ .x = @intCast((rows + 63) / 64), .y = 1, .z = roles }, 256, &a2);
    }
    if (rows >= 64) return w3.gateUpTcW3(&k.w3, s, g, rows, roles);
    var a3: cuda.Args = .{};
    a3.add(g);
    a3.add(int(rows));
    try go(k.gate_up_tc_p5_fn, s, .{ .x = @intCast((rows + 63) / 64), .y = @intCast((@as(usize, @intCast(g.c)) + 63) / 64), .z = roles }, 128, &a3);
}

/// TC m16n8k16 gate_down only (pre-joined input, rows<=16) paired with fused 1u gate_up+rms+rot.
pub fn gateDownTc16Only(k: *const Kernels, s: cuda.Stream, g: Gate3Args, joined_base: u64, done_base: u64, rows: usize, roles: u32) !void {
    const j_stride: u64 = rows * 2 * @as(usize, @intCast(g.c)) * 2;
    var joined: [3]u64 = @splat(0);
    for (0..roles) |r| joined[r] = joined_base + r * j_stride;
    const da: GateDownTc16Args = .{ .joined = joined, .down = g.down, .zeta = g.zeta, .part_buf = joined_base + 512 * 1024, .done = done_base, .rows = int(rows), .c = g.c };
    var a: cuda.Args = .{};
    a.add(da);
    try go(k.gate_down_tc16_fn, s, .{ .x = 32, .y = 1, .z = roles }, 288, &a);
}

/// 288t uint4/float4 messages sharing bank0/bank1 read across all 4 roles per (row, core_layer).
pub fn messagesP5(k: *const Kernels, s: cuda.Stream, bank0: u64, bank1: u64, qm: u64, qkv: u64, out: u64, rows: usize, core_layers: usize, c: usize, eps: f32) !void {
    var a: cuda.Args = .{};
    for ([_]u64{ bank0, bank1, qm, qkv, out }) |v| a.add(v);
    for ([_]i32{ int(rows), int(core_layers), int(c) }) |v| a.add(v);
    a.add(eps);
    try go(k.messages_p5_fn, s, .{ .x = @intCast(rows), .y = @intCast(core_layers) }, 288, &a);
}

/// Messages: BF16 banks, even/odd qm/kv FP32 queries/output; row-local q/k/v/mlp, no scratch/position/mask/cache.
pub fn messages(
    k: *const Kernels,
    s: cuda.Stream,
    bank0_bf16: u64,
    bank1_bf16: u64,
    queries_qm_f32: u64,
    queries_kv_f32: u64,
    out_f32: u64,
    rows: usize,
    core_layers: usize,
    c: usize,
    eps: f32,
) !void {
    return messagesOpt(k, s, bank0_bf16, bank1_bf16, queries_qm_f32, queries_kv_f32, out_f32, rows, core_layers, c, eps, false);
}

pub fn messagesOpt(
    k: *const Kernels,
    s: cuda.Stream,
    bank0_bf16: u64,
    bank1_bf16: u64,
    queries_qm_f32: u64,
    queries_kv_f32: u64,
    out_f32: u64,
    rows: usize,
    core_layers: usize,
    c: usize,
    eps: f32,
    p3_opt: bool,
) !void {
    if (rows == 0 or core_layers == 0 or c == 0) return error.Inkling2LoopMessageShape;
    var a: cuda.Args = .{};
    for ([_]u64{ bank0_bf16, bank1_bf16, queries_qm_f32, queries_kv_f32, out_f32 }) |v| a.add(v);
    for ([_]i32{ int(rows), int(core_layers), int(c) }) |v| a.add(v);
    a.add(eps);
    if (p3_opt and c == 2304) return go(k.messages_fast_fn, s, .{ .x = @intCast(rows), .y = 4, .z = @intCast(core_layers) }, 256, &a);
    try go(k.messages_fn, s, .{ .x = @intCast(rows), .y = 4 }, 256, &a);
}

/// Controller: BF16 D/F/G, FP32 F/G dots/tanh/four-step output; zeta [rows][64] BF16 scratch; out may alias state.
pub fn gate(
    k: *const Kernels,
    s: cuda.Stream,
    state_f32: u64,
    message_f32: u64,
    down_bf16: u64,
    forget_bf16: u64,
    gain_bf16: u64,
    zeta_bf16: u64,
    out_f32: u64,
    rows: usize,
    c: usize,
    eps: f32,
) !void {
    try gateDown(k, s, state_f32, message_f32, down_bf16, zeta_bf16, rows, rank / 2, c, eps);
    try gateUp(k, s, state_f32, message_f32, zeta_bf16, forget_bf16, gain_bf16, out_f32, rows, c);
}

/// The down half alone: `pairs` rank pairs from the first (all 32 in `gate`; fewer only for a contract control).
pub fn gateDown(k: *const Kernels, s: cuda.Stream, state_f32: u64, message_f32: u64, down_bf16: u64, zeta_bf16: u64, rows: usize, pairs: usize, c: usize, eps: f32) !void {
    if (rows == 0 or c == 0 or pairs == 0 or pairs > rank / 2) return error.Inkling2LoopGateShape;
    var a: cuda.Args = .{};
    for ([_]u64{ state_f32, message_f32, down_bf16, zeta_bf16 }) |v| a.add(v);
    a.add(int(c));
    a.add(eps);
    try go(k.gate_down_fn, s, .{ .x = @intCast(rows), .y = @intCast(pairs) }, 256, &a);
}

/// The up half: forget/gain from zeta and the four-step output, 64 columns a block.
pub fn gateUp(k: *const Kernels, s: cuda.Stream, state_f32: u64, message_f32: u64, zeta_bf16: u64, forget_bf16: u64, gain_bf16: u64, out_f32: u64, rows: usize, c: usize) !void {
    if (rows == 0 or c == 0) return error.Inkling2LoopGateShape;
    var a: cuda.Args = .{};
    for ([_]u64{ state_f32, message_f32, zeta_bf16, forget_bf16, gain_bf16, out_f32 }) |v| a.add(v);
    a.add(int(c));
    try go(k.gate_up_fn, s, .{ .x = @intCast(rows), .y = @intCast((c + 63) / 64) }, 64, &a);
}

/// Batched 3-role controller down half alone (roles 0..2 in grid.z).
pub fn gateDown3(k: *const Kernels, s: cuda.Stream, g: Gate3Args, rows: usize) !void {
    if (rows == 0 or g.c <= 0) return error.Inkling2LoopGateShape;
    var a: cuda.Args = .{};
    a.add(g);
    try go(k.gate_down3_fn, s, .{ .x = @intCast(rows), .y = rank / 2, .z = 3 }, 256, &a);
}

/// Batched 3-role controller decode (roles 0..2 in grid.z), bit-equal to three gate() calls.
pub fn gate3(k: *const Kernels, s: cuda.Stream, g: Gate3Args, rows: usize) !void {
    if (rows == 0 or g.c <= 0) return error.Inkling2LoopGateShape;
    var a: cuda.Args = .{};
    a.add(g);
    try go(k.gate_down3_fn, s, .{ .x = @intCast(rows), .y = rank / 2, .z = 3 }, 256, &a);
    try go(k.gate_up3_fn, s, .{ .x = @intCast(rows), .y = @intCast((@as(usize, @intCast(g.c)) + 63) / 64), .z = 3 }, 64, &a);
}

/// Tensor-Core BF16 prefill controller (`rows >= 32`, `c % 32 == 0`); `joined_bf16` holds [rows][2*c] scratch.
pub fn gateTc(
    k: *const Kernels,
    s: cuda.Stream,
    state_f32: u64,
    message_f32: u64,
    down_bf16: u64,
    forget_bf16: u64,
    gain_bf16: u64,
    zeta_bf16: u64,
    joined_bf16: u64,
    out_f32: u64,
    rows: usize,
    c: usize,
    eps: f32,
) !void {
    if (rows == 0 or c == 0 or c % 16 != 0) return error.Inkling2LoopGateShape;
    var a1: cuda.Args = .{};
    for ([_]u64{ state_f32, message_f32, joined_bf16 }) |v| a1.add(v);
    a1.add(int(c));
    a1.add(eps);
    try go(k.gate_norm_join_fn, s, .{ .x = @intCast(rows) }, 256, &a1);
    var a2: cuda.Args = .{};
    for ([_]u64{ joined_bf16, down_bf16, zeta_bf16 }) |v| a2.add(v);
    a2.add(int(rows));
    a2.add(int(2 * c));
    try go(k.gate_down_tc_fn, s, .{ .x = @intCast((rows + 31) / 32) }, 128, &a2);
    var a3: cuda.Args = .{};
    for ([_]u64{ state_f32, message_f32, zeta_bf16, forget_bf16, gain_bf16, out_f32 }) |v| a3.add(v);
    a3.add(int(rows));
    a3.add(int(c));
    try go(k.gate_up_tc_fn, s, .{ .x = @intCast((rows + 31) / 32), .y = @intCast((c + 63) / 64) }, 128, &a3);
}

/// Batched 1..3-role controller: 128t gate_up on 1-row, coalesced on 2..16r, cp.async TC on >=32r.
pub fn gateP3(k: *const Kernels, s: cuda.Stream, g: Gate3Args, joined_base: u64, rows: usize, roles: u32) !void {
    return gateP4(k, s, g, joined_base, rows, roles, false);
}

pub fn gateP4(k: *const Kernels, s: cuda.Stream, g: Gate3Args, joined_base: u64, rows: usize, roles: u32, p4_opt: bool) !void {
    if (rows == 0 or roles == 0 or roles > 3 or g.c != 2304) return error.Inkling2LoopGateShape;
    if (rows == 1) {
        var a1: cuda.Args = .{};
        a1.add(g);
        try go(k.gate_down_vec1_fn, s, .{ .x = rank, .y = 1, .z = roles }, 256, &a1);
        if (p4_opt) {
            var a2: cuda.Args = .{};
            a2.add(g);
            return go(k.gate_up_p4_fn, s, .{ .x = @intCast((@as(usize, @intCast(g.c)) + 15) / 16), .y = 1, .z = roles }, 128, &a2);
        }
        var a2: cuda.Args = .{};
        a2.add(g);
        a2.add(int(1));
        return go(k.gate_up_multi_fn, s, .{ .x = @intCast((@as(usize, @intCast(g.c)) + 31) / 32), .y = 1, .z = roles }, 256, &a2);
    }
    const j_stride: u64 = rows * 2 * @as(usize, @intCast(g.c)) * 2;
    var ja: GateJoinArgs = .{ .h = g.h, .m = g.m, .c = g.c, .eps = g.eps };
    for (0..roles) |r| ja.joined[r] = joined_base + r * j_stride;
    var a1: cuda.Args = .{};
    a1.add(ja);
    try go(k.gate_norm_join_vec_fn, s, .{ .x = @intCast(rows), .y = roles }, 256, &a1);
    const da: GateDownMultiArgs = .{ .joined = ja.joined, .down = g.down, .zeta = g.zeta, .rows = int(rows), .c = g.c };
    var a2: cuda.Args = .{};
    a2.add(da);
    if (rows <= 16) {
        try go(k.gate_down_multi_fn, s, .{ .x = if (roles == 3) rank / 2 else rank, .y = 1, .z = roles }, 256, &a2);
        var a3: cuda.Args = .{};
        a3.add(g);
        a3.add(int(rows));
        return go(k.gate_up_multi_fn, s, .{ .x = @intCast((@as(usize, @intCast(g.c)) + 31) / 32), .y = 1, .z = roles }, 256, &a3);
    }
    try go(k.gate_down_tc_fast_fn, s, .{ .x = @intCast((rows + 31) / 32), .y = 2, .z = roles }, 128, &a2);
    var a3: cuda.Args = .{};
    a3.add(g);
    a3.add(int(rows));
    try go(k.gate_up_tc_fast_fn, s, .{ .x = @intCast((rows + 63) / 64), .y = @intCast((@as(usize, @intCast(g.c)) + 63) / 64), .z = roles }, 128, &a3);
}

/// Fast FP32->BF16 RMSNorm over 1..3 independent roles (bit-equal to tf_ink2_mix with n_blocks=0, query=0).
pub fn rmsNorm(k: *const Kernels, s: cuda.Stream, r: RmsNormArgs, rows: usize, roles: u32) !void {
    if (rows == 0 or roles == 0 or roles > 3 or r.c <= 0) return error.Inkling2LoopArShape;
    var a: cuda.Args = .{};
    a.add(r);
    try go(k.rms_norm_fn, s, .{ .x = @intCast(rows), .y = roles }, 512, &a);
}

/// Mini QKV: normalized BF16 uq/uk/uv, query-side u_q; per-visit K/V conv/cache, then wo/post-conv; no history.
pub fn projectQkv(
    k: *const Kernels,
    s: cuda.Stream,
    u_q: u64,
    u_k: u64,
    u_v: u64,
    wq: u64,
    wk: u64,
    wv: u64,
    raw_q: u64,
    raw_k: u64,
    raw_v: u64,
    rows: usize,
    c: usize,
    q_width: usize,
    kv_width: usize,
) !void {
    const at = [9]u64{ u_q, u_k, u_v, wq, wk, wv, raw_q, raw_k, raw_v };
    return qkvLaunch(k, s, at, rows, c, q_width, kv_width, rows <= 16 and c % 64 == 0);
}

/// tf_ink2_loop_project_qkv's 16x16 tiles at any row count (projectQkv's order): the decode kernels' baseline.
pub fn projectQkvTiles(k: *const Kernels, s: cuda.Stream, at: [9]u64, rows: usize, c: usize, q_width: usize, kv_width: usize) !void {
    return qkvLaunch(k, s, at, rows, c, q_width, kv_width, false);
}

fn qkvLaunch(k: *const Kernels, s: cuda.Stream, at: [9]u64, rows: usize, c: usize, q_width: usize, kv_width: usize, decode: bool) !void {
    if (rows == 0 or c == 0 or q_width == 0 or kv_width == 0) return error.Inkling2LoopQkvShape;
    var a: cuda.Args = .{};
    for (at) |v| a.add(v);
    for ([_]i32{ int(rows), int(c), int(q_width), int(kv_width) }) |v| a.add(v);
    if (decode) { // a warp 32 outputs, the same sums in the same order
        const f = k.qkv_rows_fns[if (rows == 1) 0 else if (rows <= 4) 1 else 2];
        return go(f, s, .{ .x = @intCast((@max(q_width, kv_width) + 31) / 32), .y = 3 }, 32, &a);
    }
    try go(k.project_qkv_fn, s, .{ .x = @intCast((rows + 15) / 16), .y = @intCast((@max(q_width, kv_width) + 15) / 16), .z = 3 }, 256, &a);
}

/// BF16-round FP32 then widen, preserving section 6.3 unlike rowdot(false); in/out may alias, no scratch, n=0 no-op.
pub fn roundBf16(k: *const Kernels, s: cuda.Stream, in_f32: u64, out_f32: u64, n: usize) !void {
    if (n == 0) return;
    var a: cuda.Args = .{};
    for ([_]u64{ in_f32, out_f32 }) |v| a.add(v);
    a.add(@as(i64, @intCast(n)));
    try go(k.round_bf16_fn, s, .{ .x = @intCast((n + 255) / 256) }, 256, &a);
}

/// Widen BF16 [rows][src_stride] (first `cols` columns) to FP32 [rows][cols] for FITQ unembed logits.
pub fn bf16ToF32Rows(k: *const Kernels, s: cuda.Stream, in_bf16: u64, out_f32: u64, rows: usize, cols: usize, src_stride: usize) !void {
    const n = rows * cols;
    if (n == 0) return;
    var a: cuda.Args = .{};
    for ([_]u64{ in_bf16, out_f32 }) |v| a.add(v);
    for ([_]i32{ int(rows), int(cols), int(src_stride) }) |v| a.add(v);
    try go(k.bf16_to_f32_fn, s, .{ .x = @intCast((n + 255) / 256) }, 256, &a);
}

test "loop math argument ABI and message role offsets" {
    _ = w3;
    try std.testing.expectEqual(@as(usize, 112), @sizeOf(ArArgs));
    try std.testing.expectEqual(@as(usize, 80), @sizeOf(GateJoinArgs));
    try std.testing.expectEqual(@as(usize, 80), @sizeOf(GateDownMultiArgs));
    try std.testing.expectEqual(@as(usize, 176), @sizeOf(ConvArArgs));
    try std.testing.expectEqual(@as(usize, 160), @sizeOf(ArJoinArgs));
    try std.testing.expectEqual(@as(usize, 216), @sizeOf(ConvArJoinArgs));
    try std.testing.expectEqual(@as(usize, 96), @sizeOf(GateDownTc16Args));
    const c = 2304;
    const j = 7;
    const row = 3;
    const core_layers = 12;
    const base = ((row * core_layers + j) * 4) * c;
    for ([_]usize{ 0, 1, 2, 3 }, 0..) |role, i| {
        const at = base + role * c;
        const queries = @as(usize, 2 * j + @as(usize, @intFromBool(i == 2 or i == 3))) * c;
        try std.testing.expect(at >= base and queries < 24 * c);
    }
}
