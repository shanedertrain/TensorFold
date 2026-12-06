//! Phase-5 DFlash2 fused conv+rmsnorm/rot and multi-sign coalesced t6_8v dispatch (bit-identical to separate passes).
const std = @import("std");
const cuda = @import("cuda");
const fp = @import("cuda_fitq_proj.zig");
const df = @import("dflash.zig");
const fq = cuda.fitq;
const D = df.D;
const FF = df.FF;

pub const ConvRotMulti = extern struct {
    isign: [3]u64 = @splat(0),
    xq: [3]u64 = @splat(0),
    xamax: [3]u64 = @splat(0),
    xsum: [3]u64 = @splat(0),
    n: i32 = 0,
    ldq: i32 = 0,
};

comptime {
    std.debug.assert(@sizeOf(ConvRotMulti) == 104);
}

pub const LayerPlan = struct {
    qkv_ok: bool = false,
    qkv_segs: [3]fq.Seg = undefined,
    qkv_vs: [3]u64 = @splat(0),
    qkv_signs: [3]u64 = @splat(0),
    kv_ok: bool = false,
    kv_segs: [2]fq.Seg = undefined,
    kv_vs: [2]u64 = @splat(0),
    kv_signs: [2]u64 = @splat(0),
    gu_ok: bool = false,
    gu_segs: [2]fq.Seg = undefined,
    gu_vs: [2]u64 = @splat(0),
    gu_signs: [2]u64 = @splat(0),
    a_proj_fed: ?fp.Launch = null,
    m_proj_fed: ?fp.Launch = null,
    down_fed: ?fp.Launch = null,
};

pub const State = struct {
    conv_rmsnorm: cuda.Function,
    conv_rmsnorm_rot512: cuda.Function,
    rmsnorm_rot512: cuda.Function,
    conv_rot512_multi: cuda.Function,
    swiglu_rot512: cuda.Function,
    work: ?cuda.DeviceBuffer = null,
    slots: [3]fq.Rows = undefined,
    layers: [df.LAYERS]LayerPlan = @splat(.{}),

    pub fn init(gpa: std.mem.Allocator, d: *const cuda.Driver, dr: *const df.Drafter) !*State {
        const st = try gpa.create(State);
        errdefer gpa.destroy(st);
        st.* = .{
            .conv_rmsnorm = try dr.module.function("df_conv_rmsnorm"),
            .conv_rmsnorm_rot512 = try dr.module.function("df_conv_rmsnorm_rot512"),
            .rmsnorm_rot512 = try dr.module.function("df_rmsnorm_rot512"),
            .conv_rot512_multi = try dr.module.function("df_conv_rot512_multi"),
            .swiglu_rot512 = try dr.module.function("df_swiglu_rot512"),
        };
        const kit = dr.kit orelse return st;
        const cap: usize = df.MAX_M;
        const rbytes = fp.aligned(fq.rowsBytes(cap, D));
        const acc0_b = fp.aligned(fq.accBytes(FF));
        const acc1_b = fp.aligned(fq.accBytes(FF));
        const acc2_b = fp.aligned(fq.accBytes(df.KVW));
        const cnt0_b = fp.aligned(fq.countBytes(FF));
        const cnt1_b = fp.aligned(fq.countBytes(FF));
        const cnt2_b = fp.aligned(fq.countBytes(df.KVW));
        const total = 3 * rbytes + acc0_b + acc1_b + acc2_b + cnt0_b + cnt1_b + cnt2_b;
        var buf = try cuda.DeviceBuffer.alloc(d, total);
        errdefer buf.free();
        try buf.fill8(0, null);
        st.work = buf;
        const ldx = fq.rowPitch(D);
        for (0..3) |i| {
            const base = buf.ptr + i * rbytes;
            st.slots[i] = .{ .xq = base, .ldx = ldx, .amax = base + cap * ldx, .sum = base + cap * ldx + cap * 4 };
        }
        const accs = [3]u64{ buf.ptr + 3 * rbytes, buf.ptr + 3 * rbytes + acc0_b, buf.ptr + 3 * rbytes + acc0_b + acc1_b };
        const cnts = [3]u64{ accs[2] + acc2_b, accs[2] + acc2_b + cnt0_b, accs[2] + acc2_b + cnt0_b + cnt1_b };
        for (dr.layers, 0..) |l, li| {
            var lp: LayerPlan = .{};
            if (l.qkv == .fitq) {
                const f = l.qkv.fitq;
                if (f.count == 3 and allT6Rot512(f.ms[0..3], D)) {
                    for (0..3) |i| {
                        lp.qkv_segs[i] = try fq.segment(f.ms[i].m, st.slots[i], .{ .y = dr.qkv + @as(u64, f.col[i]) * 2, .ldo = @intCast(df.QKV), .acc = accs[i], .cnt = cnts[i] });
                        lp.qkv_vs[i] = f.ms[i].m.vsum;
                        lp.qkv_signs[i] = f.ms[i].isign;
                    }
                    _ = fq.plan(&lp.qkv_segs, kit.k.sms, 2);
                    lp.qkv_ok = true;
                }
            }
            if (l.kv == .fitq) {
                const f = l.kv.fitq;
                if (f.count == 2 and allT6Rot512(f.ms[0..2], D)) {
                    for (0..2) |i| {
                        lp.kv_segs[i] = try fq.segment(f.ms[i].m, st.slots[i], .{ .y = dr.ckv + @as(u64, f.col[i]) * 2, .ldo = @intCast(2 * df.KVW), .acc = accs[i], .cnt = cnts[i] });
                        lp.kv_vs[i] = f.ms[i].m.vsum;
                        lp.kv_signs[i] = f.ms[i].isign;
                    }
                    _ = fq.plan(&lp.kv_segs, kit.k.sms, 2);
                    lp.kv_ok = true;
                }
            }
            if (l.gu == .fitq) {
                const f = l.gu.fitq;
                if (f.count == 2 and allT6Rot512(f.ms[0..2], D)) {
                    for (0..2) |i| {
                        lp.gu_segs[i] = try fq.segment(f.ms[i].m, st.slots[i], .{ .y = dr.gu + @as(u64, f.col[i]) * 2, .ldo = @intCast(2 * FF), .acc = accs[i], .cnt = cnts[i] });
                        lp.gu_vs[i] = f.ms[i].m.vsum;
                        lp.gu_signs[i] = f.ms[i].isign;
                    }
                    _ = fq.plan(&lp.gu_segs, kit.k.sms, 0);
                    lp.gu_ok = true;
                }
            }
            if (l.a_proj == .fitq) if (kit.table(l.a_proj.fitq.ms[0].m.w, dr.dyn)) |tab| {
                lp.a_proj_fed = fp.Kit.fedLaunch(tab, D, 512);
            } else |_| {};
            if (l.m_proj == .fitq) if (kit.table(l.m_proj.fitq.ms[0].m.w, dr.dyn)) |tab| {
                lp.m_proj_fed = fp.Kit.fedLaunch(tab, D, 512);
            } else |_| {};
            if (l.down == .fitq) if (kit.table(l.down.fitq.ms[0].m.w, dr.a)) |tab| {
                lp.down_fed = fp.Kit.fedLaunch(tab, FF, 512);
            } else |_| {};
            st.layers[li] = lp;
        }
        return st;
    }

    pub fn deinit(st: *State, gpa: std.mem.Allocator) void {
        if (st.work) |*b| b.free();
        gpa.destroy(st);
    }

    pub fn convRmsnorm(st: *const State, s: cuda.Stream, z: u64, dyn: u64, which: i32, base: u64, x_io: u64, w: u64, out_y: u64, m: usize) !void {
        var a: cuda.Args = .{};
        inline for (.{ z, dyn, which, base, x_io, w, out_y, df.EPS }) |v| a.add(v);
        try cuda.launch.launch(st.conv_rmsnorm, .{ .grid = .{ .x = @intCast(m) }, .block = .{ .x = 256 } }, s, &a);
    }

    pub fn convRmsnormRot512(st: *const State, s: cuda.Stream, z: u64, dyn: u64, which: i32, base: u64, x_io: u64, w: u64, out_y: u64, isign: u64, x: fq.Rows, m: usize) !void {
        var a: cuda.Args = .{};
        inline for (.{ z, dyn, which, base, x_io, w, out_y, df.EPS, isign, x.xq, @as(i32, @intCast(x.ldx)), x.amax, x.sum }) |v| a.add(v);
        const cfg: cuda.launch.Config = .{ .grid = .{ .x = @intCast(m) }, .block = .{ .x = fq.host.rotThreads(D, 8) }, .shared = fq.host.rotShared(D, 512, 8) };
        try cuda.launch.launch(st.conv_rmsnorm_rot512, cfg, s, &a);
    }

    pub fn rmsnormRot512(st: *const State, s: cuda.Stream, x_in: u64, w: u64, out_y: u64, isign: u64, x: fq.Rows, m: usize) !void {
        var a: cuda.Args = .{};
        inline for (.{ x_in, w, out_y, df.EPS, isign, x.xq, @as(i32, @intCast(x.ldx)), x.amax, x.sum }) |v| a.add(v);
        const cfg: cuda.launch.Config = .{ .grid = .{ .x = @intCast(m) }, .block = .{ .x = fq.host.rotThreads(D, 8) }, .shared = fq.host.rotShared(D, 512, 8) };
        try cuda.launch.launch(st.rmsnorm_rot512, cfg, s, &a);
    }

    pub fn convRot512Multi(st: *const State, s: cuda.Stream, z: u64, dyn: u64, which: i32, base: u64, out_y2: u64, signs: []const u64, m: usize) !void {
        var cm: ConvRotMulti = .{ .n = @intCast(signs.len), .ldq = @intCast(st.slots[0].ldx) };
        for (signs, 0..) |sg, i| {
            cm.isign[i] = sg;
            cm.xq[i] = st.slots[i].xq;
            cm.xamax[i] = st.slots[i].amax;
            cm.xsum[i] = st.slots[i].sum;
        }
        var a: cuda.Args = .{};
        inline for (.{ z, dyn, which, base, out_y2, cm }) |v| a.add(v);
        const cfg: cuda.launch.Config = .{ .grid = .{ .x = @intCast(m), .y = @intCast(signs.len) }, .block = .{ .x = fq.host.rotThreads(D, 8) }, .shared = fq.host.rotShared(D, 512, 8) };
        try cuda.launch.launch(st.conv_rot512_multi, cfg, s, &a);
    }

    pub fn swigluRot512(st: *const State, s: cuda.Stream, gu: u64, isign: u64, x: fq.Rows, m: usize) !void {
        var a: cuda.Args = .{};
        inline for (.{ gu, @as(i32, @intCast(FF)), isign, x.xq, @as(i32, @intCast(x.ldx)), x.amax, x.sum }) |v| a.add(v);
        const cfg: cuda.launch.Config = .{ .grid = .{ .x = @intCast(m) }, .block = .{ .x = fq.host.rotThreads(FF, 8) }, .shared = fq.host.rotShared(FF, 512, 8) };
        try cuda.launch.launch(st.swiglu_rot512, cfg, s, &a);
    }

    pub fn tryIngestKv(st: *const State, dr: *const df.Drafter, s: cuda.Stream, li: usize, n: usize) !bool {
        if (!fq.p5.on() or n == 0 or n > 8) return false;
        const kit = dr.kit orelse return false;
        const lp = st.layers[li];
        if (!lp.kv_ok) return false;
        var rm: fq.host.RotMulti256 = .{ .n = 2, .ldi = @intCast(D), .d = @intCast(D), .ldq = @intCast(st.slots[0].ldx) };
        for (0..2) |i| {
            rm.in[i] = dr.ctx;
            rm.isign[i] = lp.kv_signs[i];
            rm.xq[i] = st.slots[i].xq;
            rm.xamax[i] = st.slots[i].amax;
            rm.xsum[i] = st.slots[i].sum;
        }
        try kit.k.p5k.produceMulti512(s, rm, @intCast(n));
        if (n <= 4) try kit.k.decode4(s, .t6, &lp.kv_segs, @intCast(n), &lp.kv_vs) else try kit.k.decode(s, .t6, &lp.kv_segs, @intCast(n));
        return true;
    }
};

fn allT6Rot512(ms: []const @import("cuda_fitq_matrix.zig").Fq, k: usize) bool {
    for (ms) |m| {
        if (m.m.code != .t6 or m.m.rot_in != 512 or m.m.k != k or m.m.vsum == 0) return false;
    }
    return true;
}
