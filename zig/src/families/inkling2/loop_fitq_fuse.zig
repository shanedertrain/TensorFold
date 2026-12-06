//! FITQ fused producer/dispatch helpers for Inkling-2-Mini (keeps loop_fitq/modelopt/loop_engine <= 600 lines).
const std = @import("std");
const cuda = @import("cuda");
const ops = @import("ops.zig");
const modelopt = @import("modelopt.zig");
const loop_fitq = @import("loop_fitq.zig");
const loop_math = @import("loop_math_cuda.zig");

const fq = cuda.fitq;
const fd = cuda.fitq_dense;

pub const MultiRotOut = extern struct {
    isign: [4]u64 = @splat(0),
    xq: [4]u64 = @splat(0),
    xamax: [4]u64 = @splat(0),
    xsum: [4]u64 = @splat(0),
    ldq: i32 = 0,
    pad: i32 = 0,
};

pub const RmsMultiRotArgs = extern struct {
    in: [3]u64 = @splat(0),
    w: [3]u64 = @splat(0),
    out: [3]u64 = @splat(0),
    rot: MultiRotOut = .{},
    c: i32 = 0,
    eps: f32 = 0,
};

pub const ConvMixArgs = extern struct {
    mix: ops.MixArgs,
    attn_out: u64,
    state: u64,
    conv_w: u64,
    base_in: u64,
    copy_dst: u64,
    resid_out: u64,
    segs: u64,
    state_stride: i64,
};

pub const ConvMixP5Args = extern struct {
    mix: ops.MixArgs,
    attn_out: u64,
    state_in: u64,
    state_out: u64,
    conv_w: u64,
    base_in: u64,
    copy_dst: u64,
    resid_out: u64,
    segs: u64,
    hist: u64,
    state_stride: i64,
    multi_row_stream: i32,
    pad: i32 = 0,
};

pub const Kernels = struct {
    rms_rot256_v2: cuda.Function,
    mix_rot256_v2: cuda.Function,
    rms_rot_multi256: cuda.Function,
    mix_rot_multi256: cuda.Function,
    rms_rot256_pf: cuda.Function,
    mix_rot256_pf: cuda.Function,
    rms_rot_multi256_pf: cuda.Function,
    mix_rot_multi256_pf: cuda.Function,
    combine_conv_f32: cuda.Function,
    conv_mix_rot256: cuda.Function,
    mix_rot256_p4: cuda.Function,
    mix_rot_multi256_p4: cuda.Function,
    act_rot128_8: cuda.Function,
    act_rot64_8_288: cuda.Function,
    act_rot128_8_288: cuda.Function,
    act_rot256_8_288: cuda.Function,
    act_rot128_8_p5: cuda.Function,
    act_rot128_8_pf_p5: cuda.Function,
    rms_rot_multi256_p5: cuda.Function,
    mix_rot_multi256_p5: cuda.Function,
    conv_mix_rot256_p5: cuda.Function,
    combine_conv_f32_p5: cuda.Function,
    pre8_u8_p5: cuda.Function,
    pre8_u8_ok: bool,
    moe_table_segs_w3: cuda.Function,
    moe_table_fill_w3: cuda.Function,
    gather_combine_f32_w3: cuda.Function,

    pub const pre8_u8_shared: u32 = 3 * 2 * 128 * 64;

    pub fn resolve(mod: cuda.Module) !Kernels {
        const pre8 = try mod.function("tf_ink2_pre8_u8_p5");
        const pre8_ok = if (pre8.allowDynamicShared(pre8_u8_shared)) |_| true else |_| false;
        return .{
            .rms_rot256_v2 = try mod.function("tf_ink2_fitq_rms_rot256_v2"),
            .mix_rot256_v2 = try mod.function("tf_ink2_fitq_mix_rot256_v2"),
            .rms_rot_multi256 = try mod.function("tf_ink2_fitq_rms_rot_multi256"),
            .mix_rot_multi256 = try mod.function("tf_ink2_fitq_mix_rot_multi256"),
            .rms_rot256_pf = try mod.function("tf_ink2_fitq_rms_rot256_pf"),
            .mix_rot256_pf = try mod.function("tf_ink2_fitq_mix_rot256_pf"),
            .rms_rot_multi256_pf = try mod.function("tf_ink2_fitq_rms_rot_multi256_pf"),
            .mix_rot_multi256_pf = try mod.function("tf_ink2_fitq_mix_rot_multi256_pf"),
            .combine_conv_f32 = try mod.function("tf_ink2moe_combine_conv_f32"),
            .conv_mix_rot256 = try mod.function("tf_ink2_fitq_conv_mix_rot256"),
            .mix_rot256_p4 = try mod.function("tf_ink2_fitq_mix_rot256_p4"),
            .mix_rot_multi256_p4 = try mod.function("tf_ink2_fitq_mix_rot_multi256_p4"),
            .act_rot128_8 = try mod.function("tf_ink2moe_act_rot128_8"),
            .act_rot64_8_288 = try mod.function("tf_ink2moe_act_rot64_8_288"),
            .act_rot128_8_288 = try mod.function("tf_ink2moe_act_rot128_8_288"),
            .act_rot256_8_288 = try mod.function("tf_ink2moe_act_rot256_8_288"),
            .act_rot128_8_p5 = try mod.function("tf_ink2moe_act_rot128_8_p5"),
            .act_rot128_8_pf_p5 = try mod.function("tf_ink2moe_act_rot128_8_pf_p5"),
            .rms_rot_multi256_p5 = try mod.function("tf_ink2_fitq_rms_rot_multi256_p5"),
            .mix_rot_multi256_p5 = try mod.function("tf_ink2_fitq_mix_rot_multi256_p5"),
            .conv_mix_rot256_p5 = try mod.function("tf_ink2_fitq_conv_mix_rot256_p5"),
            .combine_conv_f32_p5 = try mod.function("tf_ink2moe_combine_conv_f32_p5"),
            .pre8_u8_p5 = pre8,
            .pre8_u8_ok = pre8_ok,
            .moe_table_segs_w3 = try mod.function("tf_ink2_moe_table_segs_w3"),
            .moe_table_fill_w3 = try mod.function("tf_ink2_moe_table_fill_w3"),
            .gather_combine_f32_w3 = try mod.function("tf_ink2moe_gather_combine_f32_w3"),
        };
    }
};

/// Parallel MoE table build (bit-exact with tf_fitq_moe_table, builds inv_pos for direct gather).
pub fn runMoeTableW3(k: *const Kernels, s: cuda.Stream, p: fq.moe.PlanArgs, gu: fq.moe.Side, dn: fq.moe.Side, seg_prefix: u64, inv_pos: u64) !void {
    if (p.nitems <= 0) return;
    var a1: cuda.Args = .{};
    a1.add(p);
    a1.add(seg_prefix);
    try cuda.launch.launch(k.moe_table_segs_w3, .{ .grid = .{ .x = 1 }, .block = .{ .x = 512 } }, s, &a1);
    var a2: cuda.Args = .{};
    a2.add(p);
    a2.add(gu);
    a2.add(dn);
    a2.add(seg_prefix);
    a2.add(inv_pos);
    try cuda.launch.launch(k.moe_table_fill_w3, .{ .grid = .{ .x = @intCast(p.nitems) }, .block = .{ .x = 128 } }, s, &a2);
}

/// Direct BF16-grouped gather + ascending-expert FP32 combine (eliminates tf_fitq_moe_out scatter, 0 ULP).
pub fn runGatherCombineW3(k: *const Kernels, s: cuda.Stream, pick: u64, wts: u64, inv_pos: u64, hdn: u64, ldh: usize, out: u64, rows: usize, hidden: usize, slots: usize, experts: usize) !void {
    var a: cuda.Args = .{};
    for ([_]u64{ pick, wts, inv_pos, hdn }) |v| a.add(v);
    a.add(@as(i32, @intCast(ldh)));
    a.add(out);
    for ([_]usize{ rows, hidden, slots, experts }) |v| a.add(@as(i32, @intCast(v)));
    try cuda.launch.launch(k.gather_combine_f32_w3, .{ .grid = .{ .x = @intCast(rows) }, .block = .{ .x = @intCast(hidden / 8) } }, s, &a);
}

/// Launch 3-stage cp.async 128x128x64 grouped u8 x s8 IMMA over raw row-major u8 weights (bit-exact with FITQ).
pub fn runPre8U8P5(k: *const Kernels, s: cuda.Stream, segs: u64, nseg: u32, units: u32) !void {
    if (nseg == 0 or units == 0) return;
    var a: cuda.Args = .{};
    a.add(segs);
    a.add(@as(i32, @intCast(nseg)));
    try cuda.launch.launch(k.pre8_u8_p5, .{ .grid = .{ .x = units, .y = 1, .z = 1 }, .block = .{ .x = 256 }, .shared = Kernels.pre8_u8_shared }, s, &a);
}

pub const CombineConv = struct { state: u64, w: u64, resid: u64, out: u64, segs: u64, hist: u64 = 0, state_stride: i64, mode: i32 = 0 };

pub fn runCombineConvF32(k: *const Kernels, s: cuda.Stream, pick: u64, wts: u64, ey: u64, cc: CombineConv, rows: usize, hidden: usize, slots: usize, experts: usize, p5_opt: bool) !void {
    if (p5_opt and cc.mode == 1 and rows <= 8 and hidden % 64 == 0) {
        var a: cuda.Args = .{};
        for ([_]u64{ pick, wts, ey, cc.state, cc.w, cc.resid, cc.out, cc.segs, cc.hist }) |v| a.add(v);
        a.add(cc.state_stride);
        for ([_]usize{ rows, hidden, slots, experts }) |v| a.add(@as(i32, @intCast(v)));
        a.add(cc.mode);
        return cuda.launch.launch(k.combine_conv_f32_p5, .{ .grid = .{ .x = 1, .y = @intCast(hidden / 64) }, .block = .{ .x = 256 } }, s, &a);
    }
    var a: cuda.Args = .{};
    for ([_]u64{ pick, wts, ey, cc.state, cc.w, cc.resid, cc.out, cc.segs }) |v| a.add(v);
    a.add(cc.state_stride);
    for ([_]usize{ rows, hidden, slots, experts }) |v| a.add(@as(i32, @intCast(v)));
    try cuda.launch.launch(k.combine_conv_f32, .{ .grid = .{ .x = @intCast(rows), .y = @intCast((hidden + 255) / 256) }, .block = .{ .x = 64 } }, s, &a);
}

pub const ActRotCtx = struct { fk: *const Kernels, gc: f32, uc: f32, p5_opt: bool = false, rot_in: u32 = 128 };

pub fn actRotCb(ctx_ptr: *const anyopaque, s: cuda.Stream, gu: u64, isign: u64, sidx: u64, sstride: u32, xdn: fq.host.Rows, rows: u32, width: u32) anyerror!void {
    const c: *const ActRotCtx = @ptrCast(@alignCast(ctx_ptr));
    if (width == 2304) return runActRot288(c.fk, s, gu, width, c.gc, c.uc, isign, sidx, sstride, xdn, rows, c.rot_in);
    if (c.p5_opt and width == 1152) return runActRot128P5(c.fk, s, gu, width, c.gc, c.uc, isign, sidx, sstride, xdn, rows);
    return runActRot128(c.fk, s, gu, width, c.gc, c.uc, isign, sidx, sstride, xdn, rows);
}

pub fn runActRot288(k: *const Kernels, s: cuda.Stream, gu: u64, width: u32, gc: f32, uc: f32, isign: u64, sidx: u64, sstride: u32, xdn: fq.host.Rows, rows: u32, rot_in: u32) !void {
    if (rows == 0) return;
    var a: cuda.Args = .{};
    a.add(gu);
    a.add(@as(i32, @intCast(width)));
    a.add(gc);
    a.add(uc);
    a.add(isign);
    a.add(sidx);
    a.add(@as(i32, @intCast(sstride)));
    a.add(xdn.xq);
    a.add(@as(i32, @intCast(xdn.ldx)));
    a.add(xdn.amax);
    a.add(xdn.sum);
    const fn_k = if (rot_in == 256) k.act_rot256_8_288 else if (rot_in == 64) k.act_rot64_8_288 else k.act_rot128_8_288;
    try cuda.launch.launch(fn_k, .{ .grid = .{ .x = rows }, .block = .{ .x = 288 } }, s, &a);
}

pub fn runActRot128P5(k: *const Kernels, s: cuda.Stream, gu: u64, width: u32, gc: f32, uc: f32, isign: u64, sidx: u64, sstride: u32, xdn: fq.host.Rows, rows: u32) !void {
    if (rows >= 64) {
        var a: cuda.Args = .{};
        a.add(gu);
        a.add(@as(i32, @intCast(rows)));
        a.add(@as(i32, @intCast(width)));
        a.add(gc);
        a.add(uc);
        a.add(isign);
        a.add(sidx);
        a.add(@as(i32, @intCast(sstride)));
        a.add(xdn.xq);
        a.add(@as(i32, @intCast(xdn.ldx)));
        a.add(xdn.amax);
        a.add(xdn.sum);
        return cuda.launch.launch(k.act_rot128_8_pf_p5, .{ .grid = .{ .x = (rows + 1) / 2 }, .block = .{ .x = 288 } }, s, &a);
    }
    var a: cuda.Args = .{};
    a.add(gu);
    a.add(@as(i32, @intCast(width)));
    a.add(gc);
    a.add(uc);
    a.add(isign);
    a.add(sidx);
    a.add(@as(i32, @intCast(sstride)));
    a.add(xdn.xq);
    a.add(@as(i32, @intCast(xdn.ldx)));
    a.add(xdn.amax);
    a.add(xdn.sum);
    try cuda.launch.launch(k.act_rot128_8_p5, .{ .grid = .{ .x = rows }, .block = .{ .x = 160 } }, s, &a);
}

pub fn runActRot128(k: *const Kernels, s: cuda.Stream, gu: u64, width: u32, gc: f32, uc: f32, isign: u64, sidx: u64, sstride: u32, xdn: fq.host.Rows, rows: u32) !void {
    var a: cuda.Args = .{};
    a.add(gu);
    a.add(@as(i32, @intCast(width)));
    a.add(gc);
    a.add(uc);
    a.add(isign);
    a.add(sidx);
    a.add(@as(i32, @intCast(sstride)));
    a.add(xdn.xq);
    a.add(@as(i32, @intCast(xdn.ldx)));
    a.add(xdn.amax);
    a.add(xdn.sum);
    try cuda.launch.launch(k.act_rot128_8, .{ .grid = .{ .x = rows }, .block = .{ .x = 160 } }, s, &a);
}

pub fn multiRotOut(g: *const fq.multi.Group) MultiRotOut {
    return multiOut(g);
}

fn multiOut(g: *const fq.multi.Group) MultiRotOut {
    return .{
        .isign = g.rot_base.isign,
        .xq = g.rot_base.xq,
        .xamax = g.rot_base.xamax,
        .xsum = g.rot_base.xsum,
        .ldq = g.rot_base.ldq,
    };
}

pub fn canFuse288(h: usize) bool {
    return h == 2304;
}

pub fn attnSameFuseSign(sc: *const loop_fitq.Scratch, layer_idx: usize, h: usize) ?u64 {
    if (!fd.optOn() or !canFuse288(h)) return null;
    const lt = sc.layer_tables[layer_idx];
    if (!lt.same_single_sign) return null;
    const idx = lt.attn_same orelse return null;
    const t = sc.dense.at(idx);
    if (t.count == 0 or !t.l[0].produce or t.l[0].k != h or t.l[0].rot_in != 256) return null;
    return t.l[0].isign;
}

pub fn attnSameFuseSign512(sc: *const loop_fitq.Scratch, layer_idx: usize, h: usize) ?u64 {
    if (!fd.optOn() or h != 4608) return null;
    const lt = sc.layer_tables[layer_idx];
    if (!lt.same_single_sign) return null;
    const idx = lt.attn_same orelse return null;
    const t = sc.dense.at(idx);
    if (t.count == 0 or !t.l[0].produce or t.l[0].k != h or t.l[0].rot_in != 512) return null;
    return t.l[0].isign;
}

pub fn attnMultiGroup(sc: *const loop_fitq.Scratch, layer_idx: usize, h: usize) ?*const fq.multi.Group {
    if (!fd.optOn() or !canFuse288(h)) return null;
    const lt = &sc.layer_tables[layer_idx];
    if (lt.attn_multi) |*g| return g;
    return null;
}

pub fn runRmsRot256V2(k: *const Kernels, s: cuda.Stream, in_f32: u64, w: u64, out: u64, rows: usize, c: usize, eps: f32, isign: u64, xin: fq.host.Rows, p4_opt: bool, allow_pf: bool) !void {
    const p5_opt = p4_opt and @import("loop_engine.zig").p5OptOn();
    var a: cuda.Args = .{};
    for ([_]u64{ in_f32, w, out }) |v| a.add(v);
    a.add(@as(i32, @intCast(c)));
    a.add(eps);
    a.add(isign);
    a.add(xin.xq);
    a.add(@as(i32, @intCast(xin.ldx)));
    a.add(xin.amax);
    a.add(xin.sum);
    if ((allow_pf and rows >= 64) or (allow_pf and p5_opt)) return cuda.launch.launch(k.rms_rot256_pf, .{ .grid = .{ .x = @intCast(rows) }, .block = .{ .x = 288 } }, s, &a);
    try cuda.launch.launch(k.rms_rot256_v2, .{ .grid = .{ .x = @intCast(rows) }, .block = .{ .x = 512 } }, s, &a);
}

pub fn runMixRot256V2(k: *const Kernels, s: cuda.Stream, m: ops.MixArgs, isign: u64, xin: fq.host.Rows, p4_opt: bool, allow_pf: bool) !void {
    const p5_opt = p4_opt and @import("loop_engine.zig").p5OptOn();
    var a: cuda.Args = .{};
    a.add(m);
    a.add(isign);
    a.add(xin.xq);
    a.add(@as(i32, @intCast(xin.ldx)));
    a.add(xin.amax);
    a.add(xin.sum);
    if ((allow_pf and m.rows >= 64) or (allow_pf and p5_opt)) return cuda.launch.launch(k.mix_rot256_pf, .{ .grid = .{ .x = @intCast(m.rows) }, .block = .{ .x = 288 } }, s, &a);
    if (p4_opt) return cuda.launch.launch(k.mix_rot256_p4, .{ .grid = .{ .x = @intCast(m.rows) }, .block = .{ .x = 512 } }, s, &a);
    try cuda.launch.launch(k.mix_rot256_v2, .{ .grid = .{ .x = @intCast(m.rows) }, .block = .{ .x = 512 } }, s, &a);
}

pub fn runConvMixRot256(k: *const Kernels, s: cuda.Stream, cm: ConvMixArgs, isign: u64, xin: fq.host.Rows) !void {
    var a: cuda.Args = .{};
    a.add(cm);
    a.add(isign);
    a.add(xin.xq);
    a.add(@as(i32, @intCast(xin.ldx)));
    a.add(xin.amax);
    a.add(xin.sum);
    try cuda.launch.launch(k.conv_mix_rot256, .{ .grid = .{ .x = @intCast(cm.mix.rows) }, .block = .{ .x = 512 } }, s, &a);
}

pub fn runConvMixRot256P5(k: *const Kernels, s: cuda.Stream, cm: ConvMixP5Args, isign: u64, xin: fq.host.Rows) !void {
    var a: cuda.Args = .{};
    a.add(cm);
    a.add(isign);
    a.add(xin.xq);
    a.add(@as(i32, @intCast(xin.ldx)));
    a.add(xin.amax);
    a.add(xin.sum);
    try cuda.launch.launch(k.conv_mix_rot256_p5, .{ .grid = .{ .x = @intCast(cm.mix.rows) }, .block = .{ .x = 288 } }, s, &a);
}

pub fn runRmsRotMulti256(k: *const Kernels, s: cuda.Stream, rn: loop_math.RmsNormArgs, rows: usize, g: *const fq.multi.Group, p4_opt: bool, allow_pf: bool) !void {
    const p5_opt = p4_opt and @import("loop_engine.zig").p5OptOn();
    const arg: RmsMultiRotArgs = .{ .in = rn.in, .w = rn.w, .out = rn.out, .rot = multiOut(g), .c = rn.c, .eps = rn.eps };
    var a: cuda.Args = .{};
    a.add(arg);
    if (allow_pf and rows >= 64) return cuda.launch.launch(k.rms_rot_multi256_pf, .{ .grid = .{ .x = @intCast(rows), .y = 3 }, .block = .{ .x = 288 } }, s, &a);
    if (allow_pf and p5_opt) return cuda.launch.launch(k.rms_rot_multi256_p5, .{ .grid = .{ .x = @intCast(rows), .y = 4 }, .block = .{ .x = 288 } }, s, &a);
    try cuda.launch.launch(k.rms_rot_multi256, .{ .grid = .{ .x = @intCast(rows), .y = 4 }, .block = .{ .x = 512 } }, s, &a);
}

pub fn runMixRotMulti256(k: *const Kernels, s: cuda.Stream, m: ops.MixArgs, g: *const fq.multi.Group, p4_opt: bool, allow_pf: bool) !void {
    const p5_opt = p4_opt and @import("loop_engine.zig").p5OptOn();
    var a: cuda.Args = .{};
    a.add(m);
    a.add(multiOut(g));
    if (allow_pf and m.rows >= 64) return cuda.launch.launch(k.mix_rot_multi256_pf, .{ .grid = .{ .x = @intCast(m.rows) }, .block = .{ .x = 288 } }, s, &a);
    if (allow_pf and p5_opt) return cuda.launch.launch(k.mix_rot_multi256_p5, .{ .grid = .{ .x = @intCast(m.rows), .y = 4 }, .block = .{ .x = 288 } }, s, &a);
    if (p4_opt) return cuda.launch.launch(k.mix_rot_multi256_p4, .{ .grid = .{ .x = @intCast(m.rows), .y = 4 }, .block = .{ .x = 512 } }, s, &a);
    try cuda.launch.launch(k.mix_rot_multi256, .{ .grid = .{ .x = @intCast(m.rows), .y = 4 }, .block = .{ .x = 512 } }, s, &a);
}

/// Run pre-planned multi-sign group launches after its 4 INT8 x-slots were already populated by a fused kernel.
pub fn runMultiFed(s: cuda.Stream, fk: *const fq.Kernels, g: *const fq.multi.Group, once: ?cuda.DeviceBuffer, rows: u32, p4_opt: bool) !void {
    if (rows == 0) return;
    if (p4_opt and rows <= fd.wide_rows and g.has_p4) {
        const l = &g.p4_launch;
        const segs = if (l.has_wide) l.wide[0..l.nseg] else l.segs[0..l.nseg];
        return fk.decode(s, l.code, segs, rows);
    }
    for (g.launches[0..g.n_launches]) |*l| try fq.multi.execLaunch(fk, s, l, once, rows);
}

/// Run single-sign attn_same launches after sc.dense.x was already populated by a fused mix+rot256 kernel.
pub fn runSameFed(s: cuda.Stream, fk: *const fq.Kernels, sc: *const loop_fitq.Scratch, layer_idx: usize, rows: u32, p4_opt: bool) !void {
    const t = sc.dense.at(sc.layer_tables[layer_idx].attn_same.?);
    if (p4_opt and rows <= fd.wide_rows and t.count == 1 and t.l[0].nseg == 5 and t.l[0].code == .plain8) {
        const l = &t.l[0];
        var segs: [5]fq.Seg = sc.dense.tabs.items[l.tab];
        const kt: u32 = @intCast(segs[0].kt);
        const f: u32 = if (l.blocks > 0) @min((3 * fk.sms) / l.blocks, kt / 12) else 1;
        if (f > 1) {
            _ = fq.host.plan(&segs, fk.sms, f);
            return fk.decode(s, .plain8, &segs, rows);
        }
    }
    for (t.l[0..t.count]) |*l| try sc.dense.runFed(s, fk, l, null, null, rows);
}

/// Wide-split dec_plain8_1 for Inkling wo (rows <= 4): avoids narrow plain8 register pressure.
pub fn runWoP4(s: cuda.Stream, fk: *const fq.Kernels, sc: *const loop_fitq.Scratch, layer_idx: usize, x: u64, rows: u32) !bool {
    if (rows > fd.wide_rows or !fd.optOn()) return false;
    const idx = sc.layer_tables[layer_idx].wo orelse return false;
    const t = sc.dense.at(idx);
    if (t.count != 1 or t.l[0].nseg != 1 or t.l[0].code != .plain8) return false;
    const l = &t.l[0];
    if (l.blocks == 0 or l.blocks > 24) return false;
    try fk.produce(s, x, l.k, l.k, l.rot_in, l.isign, 0, 0, sc.dense.x, rows, sc.dense.rot_spread);
    var seg = [1]fq.Seg{sc.dense.tabs.items[l.tab][0]};
    const kt: u32 = @intCast(seg[0].kt);
    const f: u32 = @min((3 * fk.sms) / l.blocks, @max(kt / 12, 1));
    if (f > 1) _ = fq.host.plan(&seg, fk.sms, f);
    try fk.decode(s, .plain8, &seg, rows);
    return true;
}

fn tryAttnRmsRotMode(mk: *const modelopt.Kernels, sc: *const loop_fitq.Scratch, s: cuda.Stream, layer: usize, rn: loop_math.RmsNormArgs, rows: usize, h: usize, p4_opt: bool, allow_pf: bool) !loop_fitq.AttnFed {
    if (attnMultiGroup(sc, layer, h)) |g| {
        try runRmsRotMulti256(&mk.fitq_fuse, s, rn, rows, g, p4_opt, allow_pf);
        return .multi;
    }
    return .none;
}

pub fn tryAttnRmsRot(mk: *const modelopt.Kernels, sc: *const loop_fitq.Scratch, s: cuda.Stream, layer: usize, rn: loop_math.RmsNormArgs, rows: usize, h: usize, p4_opt: bool) !loop_fitq.AttnFed {
    return tryAttnRmsRotMode(mk, sc, s, layer, rn, rows, h, p4_opt, true);
}

pub fn tryAttnRmsRotExact(mk: *const modelopt.Kernels, sc: *const loop_fitq.Scratch, s: cuda.Stream, layer: usize, rn: loop_math.RmsNormArgs, rows: usize, h: usize, p4_opt: bool) !loop_fitq.AttnFed {
    return tryAttnRmsRotMode(mk, sc, s, layer, rn, rows, h, p4_opt, false);
}

fn tryAttnMixRotMode(mk: *const modelopt.Kernels, sc: *const loop_fitq.Scratch, s: cuda.Stream, layer: usize, ma: ops.MixArgs, nq: usize, h: usize, p4_opt: bool, allow_pf: bool) !loop_fitq.AttnFed {
    if (ma.n_blocks + 1 > 5) return .none;
    if (nq == 1) {
        if (attnSameFuseSign(sc, layer, h)) |isg| {
            try runMixRot256V2(&mk.fitq_fuse, s, ma, isg, sc.dense.x, p4_opt, allow_pf);
            return .same;
        }
    }
    if ((nq == 1 or nq == 3) and ma.query != 0) if (attnMultiGroup(sc, layer, h)) |g| {
        try runMixRotMulti256(&mk.fitq_fuse, s, ma, g, p4_opt, allow_pf);
        return .multi;
    };
    return .none;
}

pub fn tryAttnMixRot(mk: *const modelopt.Kernels, sc: *const loop_fitq.Scratch, s: cuda.Stream, layer: usize, ma: ops.MixArgs, nq: usize, h: usize, p4_opt: bool) !loop_fitq.AttnFed {
    return tryAttnMixRotMode(mk, sc, s, layer, ma, nq, h, p4_opt, true);
}

pub fn tryAttnMixRotExact(mk: *const modelopt.Kernels, sc: *const loop_fitq.Scratch, s: cuda.Stream, layer: usize, ma: ops.MixArgs, nq: usize, h: usize, p4_opt: bool) !loop_fitq.AttnFed {
    return tryAttnMixRotMode(mk, sc, s, layer, ma, nq, h, p4_opt, false);
}

pub fn runMlpRmsRot(mk: *const modelopt.Kernels, sc: *const loop_fitq.Scratch, ex_l: fq.moe.Layer, s: cuda.Stream, in_f32: u64, w: u64, out: u64, rows: usize, h: usize, eps: f32, p3_opt: bool, p4_opt: bool) !void {
    const xin = loop_fitq.moeInRows(ex_l, sc);
    if (p3_opt and canFuse288(h)) return runRmsRot256V2(&mk.fitq_fuse, s, in_f32, w, out, rows, h, eps, ex_l.gu.signs, xin, p4_opt, true);
    try mk.fitqRmsRot256(s, in_f32, w, out, rows, h, eps, ex_l.gu.signs, xin);
}

pub fn runMlpRmsRotExact(mk: *const modelopt.Kernels, sc: *const loop_fitq.Scratch, ex_l: fq.moe.Layer, s: cuda.Stream, in_f32: u64, w: u64, out: u64, rows: usize, h: usize, eps: f32, p3_opt: bool, p4_opt: bool) !void {
    const xin = loop_fitq.moeInRows(ex_l, sc);
    if (p3_opt and canFuse288(h)) return runRmsRot256V2(&mk.fitq_fuse, s, in_f32, w, out, rows, h, eps, ex_l.gu.signs, xin, p4_opt, false);
    try mk.fitqRmsRot256(s, in_f32, w, out, rows, h, eps, ex_l.gu.signs, xin);
}

pub fn runMlpMixRot(mk: *const modelopt.Kernels, sc: *const loop_fitq.Scratch, ex_l: fq.moe.Layer, s: cuda.Stream, ma: ops.MixArgs, h: usize, p3_opt: bool, p4_opt: bool) !void {
    const xin = loop_fitq.moeInRows(ex_l, sc);
    if (p3_opt and canFuse288(h)) return runMixRot256V2(&mk.fitq_fuse, s, ma, ex_l.gu.signs, xin, p4_opt, true);
    try mk.fitqMixRot256(s, ma, ex_l.gu.signs, xin);
}

pub fn runMlpMixRotExact(mk: *const modelopt.Kernels, sc: *const loop_fitq.Scratch, ex_l: fq.moe.Layer, s: cuda.Stream, ma: ops.MixArgs, h: usize, p3_opt: bool, p4_opt: bool) !void {
    const xin = loop_fitq.moeInRows(ex_l, sc);
    if (p3_opt and canFuse288(h)) return runMixRot256V2(&mk.fitq_fuse, s, ma, ex_l.gu.signs, xin, p4_opt, false);
    try mk.fitqMixRot256(s, ma, ex_l.gu.signs, xin);
}

pub fn runMlpConvMixRot(mk: *const modelopt.Kernels, sc: *const loop_fitq.Scratch, ex_l: fq.moe.Layer, s: cuda.Stream, cm: ConvMixArgs) !void {
    const xin = loop_fitq.moeInRows(ex_l, sc);
    try runConvMixRot256(&mk.fitq_fuse, s, cm, ex_l.gu.signs, xin);
}

pub fn runMlpConvMixRotP5(mk: *const modelopt.Kernels, sc: *const loop_fitq.Scratch, ex_l: fq.moe.Layer, s: cuda.Stream, cm: ConvMixP5Args) !void {
    const xin = loop_fitq.moeInRows(ex_l, sc);
    try runConvMixRot256P5(&mk.fitq_fuse, s, cm, ex_l.gu.signs, xin);
}

test "loop_fitq_fuse: ABI struct sizes match modelopt_fitq.cuh" {
    try std.testing.expectEqual(@as(usize, 136), @sizeOf(MultiRotOut));
    try std.testing.expectEqual(@as(usize, 216), @sizeOf(RmsMultiRotArgs));
    try std.testing.expectEqual(@as(usize, 200), @sizeOf(ConvMixArgs));
    try std.testing.expectEqual(@as(usize, 224), @sizeOf(ConvMixP5Args));
}
