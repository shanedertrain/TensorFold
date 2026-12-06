//! Inkling-2-Mini loop CUDA helpers (loop_fuse_w3.cuh): 128x64 TC gate_up, AR+join, 1u gate_up+rms+rot.
const std = @import("std");
const cuda = @import("cuda");
const loop_math = @import("loop_math_cuda.zig");

/// loop_fuse_w3.cuh's ink2lw3::GateUpFastArgs, field for field.
pub const GateUpFastArgs = extern struct {
    h: [3]u64 = @splat(0),
    m: [3]u64 = @splat(0),
    forget: [3]u64 = @splat(0),
    gain: [3]u64 = @splat(0),
    zeta: [3]u64 = @splat(0),
    out: [3]u64 = @splat(0),
    rows: i32,
    c: i32,
};

/// loop_fuse_w3.cuh's ink2lw3::ArJoinNq1Args, field for field.
pub const ArJoinNq1Args = extern struct {
    blocks: [loop_math.max_blocks]u64 = @splat(0),
    partial: u64,
    query: u64,
    out: u64,
    m: [3]u64 = @splat(0),
    joined: [3]u64 = @splat(0),
    n_blocks: i32,
    partial_bf16: i32,
    rows: i32,
    c: i32,
    eps: f32,
    pad: i32 = 0,
};

/// loop_fuse_w3.cuh's ink2lw3::GateUpRmsRotArgs, field for field.
pub const GateUpRmsRotArgs = extern struct {
    h: [3]u64 = @splat(0),
    m: [3]u64 = @splat(0),
    zeta: [3]u64 = @splat(0),
    forget: [3]u64 = @splat(0),
    gain: [3]u64 = @splat(0),
    norm_w: [3]u64 = @splat(0),
    norm_out: [3]u64 = @splat(0),
    isign: [4]u64 = @splat(0),
    xq: [4]u64 = @splat(0),
    xamax: [4]u64 = @splat(0),
    xsum: [4]u64 = @splat(0),
    rows: i32,
    c: i32,
    ldq: i32,
    is_multi: i32,
    eps: f32,
    pad: i32 = 0,
};

/// loop_fuse_w3.cuh's ink2lw3::GateUpRmsRot1uArgs, field for field.
pub const GateUpRmsRot1uArgs = extern struct {
    base: GateUpRmsRotArgs,
    tmp_raw: [3]u64 = @splat(0),
    done: u64,
};

pub const Kernels = struct {
    gate_up_tc_w3_fn: cuda.Function,
    ar_join_nq1_3r_w3_fn: cuda.Function,
    gate_up_rms_rot_1u_w3_fn: cuda.Function,

    pub fn resolve(mod: cuda.Module) !Kernels {
        return .{
            .gate_up_tc_w3_fn = try mod.function("tf_ink2_loop_gate_up_tc_w3"),
            .ar_join_nq1_3r_w3_fn = try mod.function("tf_ink2_loop_ar_join_nq1_3r_w3"),
            .gate_up_rms_rot_1u_w3_fn = try mod.function("tf_ink2_loop_gate_up_rms_rot_1u_w3"),
        };
    }
};

/// Coalesced 128x64 TC gate_up with SMEM float4 epilogue (0 ULP bit-exact with gate_up_tc_p5).
pub fn gateUpTcW3(k: *const Kernels, s: cuda.Stream, g: loop_math.Gate3Args, rows: usize, roles: u32) !void {
    const arg: GateUpFastArgs = .{
        .h = g.h,
        .m = g.m,
        .forget = g.forget,
        .gain = g.gain,
        .zeta = g.zeta,
        .out = g.out,
        .rows = @intCast(rows),
        .c = g.c,
    };
    var a: cuda.Args = .{};
    a.add(arg);
    const gx: u32 = @intCast((rows + 127) / 128);
    const gy: u32 = @intCast((@as(usize, @intCast(g.c)) + 63) / 64);
    try cuda.launch.launch(k.gate_up_tc_w3_fn, .{ .grid = .{ .x = gx, .y = gy, .z = roles }, .block = .{ .x = 128 } }, s, &a);
}

/// Fused sliding+msg AR(nq=1) + 3-role norm_join into BF16 joined[0..2] (1 launch, 0 ULP bit-exact).
pub fn arJoinNq1(k: *const Kernels, s: cuda.Stream, ar: loop_math.ArArgs, m_ptrs: [3]u64, joined: [3]u64) !void {
    const arg: ArJoinNq1Args = .{
        .blocks = ar.blocks,
        .partial = ar.partial,
        .query = ar.query,
        .out = ar.out,
        .m = m_ptrs,
        .joined = joined,
        .n_blocks = ar.n_blocks,
        .partial_bf16 = ar.partial_bf16,
        .rows = ar.rows,
        .c = ar.c,
        .eps = ar.eps,
    };
    var a: cuda.Args = .{};
    a.add(arg);
    try cuda.launch.launch(k.ar_join_nq1_3r_w3_fn, .{ .grid = .{ .x = @intCast(ar.rows) }, .block = .{ .x = 288 } }, s, &a);
}

/// 36-CTA fused 1u decode gate_up TC + last-arriver RMSNorm + FITQ rot_256_8 (zero spin-wait, 0 ULP).
pub fn gateUpRmsRot1u(k: *const Kernels, s: cuda.Stream, arg: GateUpRmsRot1uArgs) !void {
    var a: cuda.Args = .{};
    a.add(arg);
    const roles: u32 = if (arg.base.is_multi != 0) 3 else 1;
    try cuda.launch.launch(k.gate_up_rms_rot_1u_w3_fn, .{ .grid = .{ .x = 36, .y = 1, .z = roles }, .block = .{ .x = 288 } }, s, &a);
}

/// Bit-exact multi-stream verify gateP5: chunks exact FP32 gate_down_tc16 in 16-row strips + TC gate_up (0 ULP vs 1u).
pub fn gateP5Exact(k: *const loop_math.Kernels, s: cuda.Stream, g: loop_math.Gate3Args, joined_base: u64, done_base: u64, rows: usize, roles: u32, prejoined: bool) !void {
    if (rows <= 16) return loop_math.gateP5(k, s, g, joined_base, done_base, rows, roles, prejoined);
    const j_stride: u64 = rows * 2 * @as(usize, @intCast(g.c)) * 2;
    if (!prejoined) {
        var ja: loop_math.GateJoinArgs = .{ .h = g.h, .m = g.m, .c = g.c, .eps = g.eps };
        for (0..roles) |r| ja.joined[r] = joined_base + r * j_stride;
        var a1: cuda.Args = .{};
        a1.add(ja);
        try cuda.launch.launch(k.gate_norm_join_p5_fn, .{ .grid = .{ .x = @intCast(rows), .y = roles }, .block = .{ .x = 288 } }, s, &a1);
    }
    var r0: usize = 0;
    while (r0 < rows) : (r0 += 16) {
        const nr = @min(rows - r0, 16);
        var da: loop_math.GateDownTc16Args = .{ .down = g.down, .part_buf = 0, .done = done_base, .rows = @intCast(nr), .c = g.c };
        for (0..roles) |r| {
            da.joined[r] = joined_base + r * j_stride + r0 * 2 * @as(usize, @intCast(g.c)) * 2;
            da.zeta[r] = g.zeta[r] + r0 * loop_math.rank * 2;
        }
        var a2: cuda.Args = .{};
        a2.add(da);
        try cuda.launch.launch(k.gate_down_tc16_fn, .{ .grid = .{ .x = 32, .y = 1, .z = roles }, .block = .{ .x = 288 } }, s, &a2);
    }
    if (rows >= 64) return gateUpTcW3(&k.w3, s, g, rows, roles);
    var a3: cuda.Args = .{};
    a3.add(g);
    a3.add(@as(i32, @intCast(rows)));
    try cuda.launch.launch(k.gate_up_tc_p5_fn, .{ .grid = .{ .x = @intCast((rows + 63) / 64), .y = @intCast((@as(usize, @intCast(g.c)) + 63) / 64), .z = roles }, .block = .{ .x = 128 } }, s, &a3);
}

test "loop_w3_cuda: ABI struct sizes match loop_fuse_w3.cuh" {
    try std.testing.expectEqual(@as(usize, 152), @sizeOf(GateUpFastArgs));
    try std.testing.expectEqual(@as(usize, 160), @sizeOf(ArJoinNq1Args));
    try std.testing.expectEqual(@as(usize, 320), @sizeOf(GateUpRmsRotArgs));
    try std.testing.expectEqual(@as(usize, 352), @sizeOf(GateUpRmsRot1uArgs));
}
