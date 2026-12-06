//! Phase-5 DFlash2 fused conv+rmsnorm/rot512, swiglu+rot512, and rot_multi_512 bit-exact parity + planted control.
const std = @import("std");
const cuda = @import("cuda");
const check = @import("check.zig");
const rig = @import("flashnext_rig.zig");
const fq = cuda.fitq;

const D: usize = 2560;
const FF: usize = 7680;
const GROUPS: usize = D / 16;
const EPS: f32 = 1e-6;

const ConvRotMulti = extern struct {
    isign: [3]u64 = @splat(0),
    xq: [3]u64 = @splat(0),
    xamax: [3]u64 = @splat(0),
    xsum: [3]u64 = @splat(0),
    n: i32 = 0,
    ldq: i32 = 0,
};

fn go(f: cuda.Function, grid: cuda.Dim3, block: u32, shared: u32, s: cuda.Stream, a: *cuda.Args) !void {
    try cuda.launch.launch(f, .{ .grid = grid, .block = .{ .x = block }, .shared = shared }, s, a);
}

fn eqBytes(r: *rig.Rig, name: []const u8, a_ptr: u64, b_ptr: u64, nbytes: usize) !void {
    const a_b = try r.back(u8, a_ptr, nbytes);
    const b_b = try r.back(u8, b_ptr, nbytes);
    if (!std.mem.eql(u8, a_b, b_b)) {
        for (a_b, b_b, 0..) |x, y, i| if (x != y) {
            std.debug.print("FAIL {s}: byte {d} got 0x{x:0>2} want 0x{x:0>2}\n", .{ name, i, x, y });
            return error.Mismatch;
        };
    }
}

fn eqRows(r: *rig.Rig, name: []const u8, a_x: fq.Rows, b_x: fq.Rows, rows: usize) !void {
    try eqBytes(r, name, a_x.xq, b_x.xq, rows * a_x.ldx);
    try eqBytes(r, name, a_x.amax, b_x.amax, rows * 4);
    try eqBytes(r, name, a_x.sum, b_x.sum, rows * 4);
}

fn makeRows(r: *rig.Rig, rows: usize, d: usize) !fq.Rows {
    const ldx = fq.rowPitch(@intCast(d));
    const b = try r.out(fq.rowsBytes(rows, @intCast(d)));
    return .{ .xq = b, .ldx = ldx, .amax = b + rows * ldx, .sum = b + rows * ldx + rows * 4 };
}

pub fn run(gpu: check.Gpu) !void {
    var arena = std.heap.ArenaAllocator.init(gpu.gpa);
    defer arena.deinit();
    const a = arena.allocator();
    var rng = std.Random.DefaultPrng.init(0xdf1a5405);
    var r = try rig.Rig.init(gpu, a, rng.random());
    defer r.deinit();

    var mod = try cuda.Module.load(gpu.d, cuda.kernels.flashnext_dflash);
    defer mod.unload();
    var fk = try fq.Kernels.load(gpu.d);
    defer fk.unload();

    const f_conv = try mod.function("df_conv");
    const f_rms = try mod.function("df_rmsnorm");
    const f_swiglu = try mod.function("df_swiglu");
    const f_cr = try mod.function("df_conv_rmsnorm");
    const f_crr = try mod.function("df_conv_rmsnorm_rot512");
    const f_rr = try mod.function("df_rmsnorm_rot512");
    const f_crm = try mod.function("df_conv_rot512_multi");
    const f_sr = try mod.function("df_swiglu_rot512");

    const max_m: usize = 16;
    const z_h = r.bfs(max_m * D, 1.0);
    const x_h = r.bfs(max_m * D, 1.0);
    const dyn_h = r.bfs(max_m * 4 * GROUPS, 0.25);
    const base_h = r.bfs(2 * D, 0.5);
    const w_h = r.bfs(D, 1.0);
    const gu_h = r.bfs(max_m * 2 * FF, 1.0);
    const signs_d = try a.alloc(u32, 3 * (D / 32));
    for (signs_d) |*sv| sv.* = rng.random().int(u32);
    const signs_f = try a.alloc(u32, FF / 32);
    for (signs_f) |*sv| sv.* = rng.random().int(u32);

    const dz = try r.dev(std.mem.sliceAsBytes(z_h));
    const ddyn = try r.dev(std.mem.sliceAsBytes(dyn_h));
    const dbase = try r.dev(std.mem.sliceAsBytes(base_h));
    const dw = try r.dev(std.mem.sliceAsBytes(w_h));
    const dgu = try r.dev(std.mem.sliceAsBytes(gu_h));
    const ds_d = [3]u64{
        try r.dev(std.mem.sliceAsBytes(signs_d[0 .. D / 32])),
        try r.dev(std.mem.sliceAsBytes(signs_d[D / 32 .. 2 * (D / 32)])),
        try r.dev(std.mem.sliceAsBytes(signs_d[2 * (D / 32) .. 3 * (D / 32)])),
    };
    const ds_f = try r.dev(std.mem.sliceAsBytes(signs_f));
    const cols_d: u32 = @intCast((D + 1023) / 1024);
    const cols_f: u32 = @intCast((FF + 1023) / 1024);

    var checked: usize = 0;
    for ([_]usize{ 1, 8, 16 }) |m| {
        const dx_ref = try r.dev(std.mem.sliceAsBytes(x_h[0 .. m * D]));
        const dx_got = try r.dev(std.mem.sliceAsBytes(x_h[0 .. m * D]));
        const dy_ref = try r.out(m * D * 2);
        const dy_got = try r.out(m * D * 2);
        const rx_ref = try makeRows(&r, m, D);
        const rx_got = try makeRows(&r, m, D);

        // 1. df_conv_rmsnorm & df_conv_rmsnorm_rot512 vs df_conv + df_rmsnorm + tf_fitq_rot_512_8
        {
            var ca: cuda.Args = .{};
            inline for (.{ dz, ddyn, @as(i32, 1), dbase, dx_ref, @as(i32, 1) }) |v| ca.add(v);
            try go(f_conv, .{ .x = @intCast(m), .y = cols_d }, 256, 0, r.s, &ca);
            var ra: cuda.Args = .{};
            inline for (.{ dx_ref, @as(c_longlong, D), dw, dy_ref, @as(u64, 0), EPS }) |v| ra.add(v);
            try go(f_rms, .{ .x = @intCast(m) }, 256, 0, r.s, &ra);
            try fk.produce(r.s, dy_ref, D, D, 512, ds_d[0], 0, 0, rx_ref, @intCast(m), 0);

            var fa: cuda.Args = .{};
            inline for (.{ dz, ddyn, @as(i32, 1), dbase, dx_got, dw, dy_got, EPS }) |v| fa.add(v);
            try go(f_cr, .{ .x = @intCast(m) }, 256, 0, r.s, &fa);
            try eqBytes(&r, "df_conv_rmsnorm x_io", dx_got, dx_ref, m * D * 2);
            try eqBytes(&r, "df_conv_rmsnorm out_y", dy_got, dy_ref, m * D * 2);

            const dx_got2 = try r.dev(std.mem.sliceAsBytes(x_h[0 .. m * D]));
            const dy_got2 = try r.out(m * D * 2);
            var fb: cuda.Args = .{};
            inline for (.{ dz, ddyn, @as(i32, 1), dbase, dx_got2, dw, dy_got2, EPS, ds_d[0], rx_got.xq, @as(i32, @intCast(rx_got.ldx)), rx_got.amax, rx_got.sum }) |v| fb.add(v);
            try go(f_crr, .{ .x = @intCast(m) }, fq.host.rotThreads(D, 8), fq.host.rotShared(D, 512, 8), r.s, &fb);
            try eqBytes(&r, "df_conv_rmsnorm_rot512 x_io", dx_got2, dx_ref, m * D * 2);
            try eqBytes(&r, "df_conv_rmsnorm_rot512 out_y", dy_got2, dy_ref, m * D * 2);
            try eqRows(&r, "df_conv_rmsnorm_rot512 rot", rx_got, rx_ref, m);
            checked += 2;
        }

        // 2. df_rmsnorm_rot512 vs df_rmsnorm + tf_fitq_rot_512_8
        {
            const dy_r = try r.out(m * D * 2);
            const dy_g = try r.out(m * D * 2);
            const rr_ref = try makeRows(&r, m, D);
            const rr_got = try makeRows(&r, m, D);
            var ra: cuda.Args = .{};
            inline for (.{ dz, @as(c_longlong, D), dw, dy_r, @as(u64, 0), EPS }) |v| ra.add(v);
            try go(f_rms, .{ .x = @intCast(m) }, 256, 0, r.s, &ra);
            try fk.produce(r.s, dy_r, D, D, 512, ds_d[1], 0, 0, rr_ref, @intCast(m), 0);
            var fa: cuda.Args = .{};
            inline for (.{ dz, dw, dy_g, EPS, ds_d[1], rr_got.xq, @as(i32, @intCast(rr_got.ldx)), rr_got.amax, rr_got.sum }) |v| fa.add(v);
            try go(f_rr, .{ .x = @intCast(m) }, fq.host.rotThreads(D, 8), fq.host.rotShared(D, 512, 8), r.s, &fa);
            try eqBytes(&r, "df_rmsnorm_rot512 out_y", dy_g, dy_r, m * D * 2);
            try eqRows(&r, "df_rmsnorm_rot512 rot", rr_got, rr_ref, m);
            checked += 1;
        }

        // 3. df_conv_rot512_multi (n=3) & tf_fitq_rot_multi_512_8 (n=3)
        {
            const dy2_ref = try r.out(m * D * 2);
            const dy2_got = try r.out(m * D * 2);
            var ca: cuda.Args = .{};
            inline for (.{ dz, ddyn, @as(i32, 0), dbase, dy2_ref, @as(i32, 0) }) |v| ca.add(v);
            try go(f_conv, .{ .x = @intCast(m), .y = cols_d }, 256, 0, r.s, &ca);
            var refs: [3]fq.Rows = undefined;
            var gots: [3]fq.Rows = undefined;
            var gots_m: [3]fq.Rows = undefined;
            var cm: ConvRotMulti = .{ .n = 3, .ldq = @intCast(fq.rowPitch(D)) };
            var rm: fq.host.RotMulti256 = .{ .n = 3, .ldi = D, .d = D, .ldq = @intCast(fq.rowPitch(D)) };
            for (0..3) |i| {
                refs[i] = try makeRows(&r, m, D);
                gots[i] = try makeRows(&r, m, D);
                gots_m[i] = try makeRows(&r, m, D);
                try fk.produce(r.s, dy2_ref, D, D, 512, ds_d[i], 0, 0, refs[i], @intCast(m), 0);
                cm.isign[i] = ds_d[i];
                cm.xq[i] = gots[i].xq;
                cm.xamax[i] = gots[i].amax;
                cm.xsum[i] = gots[i].sum;
                rm.in[i] = dy2_ref;
                rm.isign[i] = ds_d[i];
                rm.xq[i] = gots_m[i].xq;
                rm.xamax[i] = gots_m[i].amax;
                rm.xsum[i] = gots_m[i].sum;
            }
            var fa: cuda.Args = .{};
            inline for (.{ dz, ddyn, @as(i32, 0), dbase, dy2_got, cm }) |v| fa.add(v);
            try go(f_crm, .{ .x = @intCast(m), .y = 3 }, fq.host.rotThreads(D, 8), fq.host.rotShared(D, 512, 8), r.s, &fa);
            try fk.p5k.produceMulti512(r.s, rm, @intCast(m));
            try eqBytes(&r, "df_conv_rot512_multi out_y2", dy2_got, dy2_ref, m * D * 2);
            for (0..3) |i| {
                try eqRows(&r, "df_conv_rot512_multi slot", gots[i], refs[i], m);
                try eqRows(&r, "tf_fitq_rot_multi_512_8 slot", gots_m[i], refs[i], m);
            }
            checked += 2;
        }

        // 4. df_swiglu_rot512 vs df_swiglu + tf_fitq_rot_512_8
        {
            const dact = try r.out(m * FF * 2);
            const sr_ref = try makeRows(&r, m, FF);
            const sr_got = try makeRows(&r, m, FF);
            var sa: cuda.Args = .{};
            inline for (.{ dgu, dact, @as(i32, FF) }) |v| sa.add(v);
            try go(f_swiglu, .{ .x = @intCast(m), .y = cols_f }, 256, 0, r.s, &sa);
            try fk.produce(r.s, dact, FF, FF, 512, ds_f, 0, 0, sr_ref, @intCast(m), 0);
            var fa: cuda.Args = .{};
            inline for (.{ dgu, @as(i32, FF), ds_f, sr_got.xq, @as(i32, @intCast(sr_got.ldx)), sr_got.amax, sr_got.sum }) |v| fa.add(v);
            try go(f_sr, .{ .x = @intCast(m) }, fq.host.rotThreads(FF, 8), fq.host.rotShared(FF, 512, 8), r.s, &fa);
            try eqRows(&r, "df_swiglu_rot512 rot", sr_got, sr_ref, m);
            checked += 1;
        }
    }

    // 5. Planted red control: wrong sign must trigger mismatch.
    {
        const dy_r = try r.out(D * 2);
        const rr_a = try makeRows(&r, 1, D);
        const rr_b = try makeRows(&r, 1, D);
        var fa: cuda.Args = .{};
        inline for (.{ dz, dw, dy_r, EPS, ds_d[0], rr_a.xq, @as(i32, @intCast(rr_a.ldx)), rr_a.amax, rr_a.sum }) |v| fa.add(v);
        try go(f_rr, .{ .x = 1 }, fq.host.rotThreads(D, 8), fq.host.rotShared(D, 512, 8), r.s, &fa);
        var fb: cuda.Args = .{};
        inline for (.{ dz, dw, dy_r, EPS, ds_d[1], rr_b.xq, @as(i32, @intCast(rr_b.ldx)), rr_b.amax, rr_b.sum }) |v| fb.add(v);
        try go(f_rr, .{ .x = 1 }, fq.host.rotThreads(D, 8), fq.host.rotShared(D, 512, 8), r.s, &fb);
        const a_b = try r.back(u8, rr_a.xq, rr_a.ldx);
        const b_b = try r.back(u8, rr_b.xq, rr_b.ldx);
        if (std.mem.eql(u8, a_b, b_b)) return error.ControlMissed;
    }

    std.debug.print("PASS flashnext-dflash-p5: {d} kernel-shape bit-exact checks (M=1,8,16), 1/1 planted control red\n", .{checked});
}
