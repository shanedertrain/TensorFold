//! The DFlash2 drafter's bf16 linears on tensor cores: glm_mm's bf16 kernels (GLM's cuda_mm.zig launches the same
const std = @import("std");
const cuda = @import("cuda");

/// A linear's bf16 tiles (glm_mm_tile16) of [n][k].
pub const Tiled = struct { w: u64, n: usize, k: usize };

/// glm_mm's bf16 kernels the drafter launches.
pub const Kern = enum(u8) { m16, m32, m64, m128, rows };

/// A kernel: rows a block, threads, pipeline stages, row blocks fastest (blocks sharing a weight tile run together).
pub const Shape = struct { name: [:0]const u8, bm: usize, threads: u32, stages: usize, rows_first: bool };

pub const kerns = [_]Shape{
    .{ .name = "glm_mm16_16", .bm = 16, .threads = 128, .stages = 3, .rows_first = false },
    .{ .name = "glm_mm16_32", .bm = 32, .threads = 128, .stages = 3, .rows_first = false },
    .{ .name = "glm_mm16_64", .bm = 64, .threads = 256, .stages = 3, .rows_first = false },
    .{ .name = "glm_mm16_128", .bm = 128, .threads = 256, .stages = 3, .rows_first = false },
    .{ .name = "glm_mm16_rows", .bm = 128, .threads = 256, .stages = 3, .rows_first = true },
};

pub fn shape(k: Kern) Shape {
    return kerns[@intFromEnum(k)];
}

/// A call's launch: its kernel and K slices.
pub const Plan = struct { kern: Kern, sk: usize };

pub const Kernels = struct {
    f: [kerns.len]cuda.Function,
    reduce: cuda.Function,
    tile: cuda.Function,
    pdl: bool, // dependent launches (sm_90 on): a matmul's weights stream in while the kernel before it finishes
    tip: bool = false, // the tip's launches (matmulTip): TF_FLASHNEXT_DFLASH2_KERNELS=0

    pub fn load(m: cuda.Module, ctx: *const cuda.Context) !Kernels {
        var k: Kernels = .{ .f = undefined, .reduce = try m.function("glm_mm_reduce"), .tile = try m.function("glm_mm_tile16"), .pdl = try ctx.attribute(.compute_capability_major) >= 9 };
        for (kerns, 0..) |s, i| {
            k.f[i] = try m.function(s.name);
            try k.f[i].allowDynamicShared(smem(s));
        }
        return k;
    }
};

const split_target = 192; // column tiles times K slices a launch aims at

/// A block's shared memory: its stages of `bm` rows of x and a 64-column tile of bf16 weights.
pub fn smem(s: Shape) u32 {
    return @intCast(s.stages * (s.bm * 128 + 8 * 32 * 8 * 4 + 128));
}

/// K slices fixed by the shape: column tiles times slices reach the target, each slice at least 4 groups of 64.
pub fn splitK(n: usize, k: usize) usize {
    const tiles = (n + 63) / 64;
    const steps = k / 64;
    var sk: usize = 1;
    while (sk < 8 and tiles * sk < split_target and steps % (sk * 2) == 0 and steps / (sk * 2) >= 4) sk *= 2;
    return sk;
}

/// The K slices of a call over `m` rows: what its bits depend on.
pub fn slices(w: Tiled, m: usize) usize {
    return if (m >= 128) 1 else splitK(w.n, w.k);
}

/// Bytes of fp32 partials a call needs (0: one slice): up to 127 rows in one launch.
pub fn partBytes(w: Tiled) usize {
    const sk = splitK(w.n, w.k);
    return if (sk > 1) sk * 128 * w.n * 4 else 0;
}

/// The launch a call of `m` rows of `w` takes: its slices (fixed: the tip's bits), the tile measured fastest at them
pub fn plan(w: Tiled, m: usize) Plan {
    const sk = slices(w, m);
    const c = (w.n + 63) / 64;
    const kern: Kern = if (m > 128)
        .rows
    else if (m == 128)
        (if (c >= 96) .rows else if (c >= 40) .m32 else if (c >= 16) .m64 else if (c >= 8) .m32 else .m16)
    else if (m > 64)
        (if (c >= 16) .m128 else .m32)
    else if (c < 16)
        (if (m <= 32) .m16 else .m32)
    else if (m <= 16) .m16 else if (m <= 32) .m32 else .m64;
    return .{ .kern = kern, .sk = sk };
}

/// One launch of `m` rows through `p` (and its slices' reduce): x [m][k] (`ldx` apart) by `w` -> out [m][n] bf16
pub fn launchPlan(k: *const Kernels, s: cuda.Stream, x: u64, ldx: usize, w: Tiled, out: u64, part: u64, m: usize, wide: bool, p: Plan) !void {
    const sh = shape(p.kern);
    var a: cuda.Args = .{};
    a.add(x);
    a.add(@as(c_longlong, @intCast(ldx)));
    a.add(w.w);
    a.add(@as(u64, 0)); // bf16 tiles carry no scales
    a.add(out);
    a.add(part);
    a.add(@as(c_int, @intFromBool(wide)));
    a.add(@as(c_int, @intCast(m)));
    a.add(@as(c_int, @intCast(w.n)));
    a.add(@as(c_int, @intCast(w.k)));
    a.add(@as(c_int, @intCast(p.sk)));
    const cols: u32 = @intCast((w.n + 63) / 64);
    const rb: u32 = @intCast((m + sh.bm - 1) / sh.bm);
    const grid: cuda.Dim3 = if (sh.rows_first) .{ .x = rb, .y = cols, .z = @intCast(p.sk) } else .{ .x = cols, .y = rb, .z = @intCast(p.sk) };
    try cuda.launch.launch(k.f[@intFromEnum(p.kern)], .{ .grid = grid, .block = .{ .x = sh.threads }, .shared = smem(sh), .pdl = k.pdl }, s, &a);
    if (p.sk > 1) try reduce(k, s, part, out, m * w.n, p.sk, wide);
}

fn reduce(k: *const Kernels, s: cuda.Stream, part: u64, out: u64, total: usize, sk: usize, wide: bool) !void {
    var r: cuda.Args = .{};
    r.add(part);
    r.add(out);
    r.add(@as(c_longlong, @intCast(total)));
    r.add(@as(c_int, @intCast(sk)));
    r.add(@as(c_int, @intFromBool(wide)));
    try cuda.launch.launch(k.reduce, .{ .grid = .{ .x = @intCast((total + 255) / 256) }, .block = .{ .x = 256 } }, s, &r);
}

fn checkShape(w: Tiled, x: u64, ldx: usize) !void {
    if (w.k % 64 != 0 or w.n % 8 != 0 or x % 16 != 0 or ldx % 8 != 0) return error.BadShape;
}

/// x [m][k] (`ldx` apart) by `w` -> out [m][n] bf16 (`wide`: fp32): one launch (plan()).
pub fn matmul(k: *const Kernels, s: cuda.Stream, x: u64, ldx: usize, w: Tiled, out: u64, part: u64, m: usize, wide: bool) !void {
    try checkShape(w, x, ldx);
    if (k.tip) return matmulTip(k, s, x, ldx, w, out, part, m, wide);
    if (m == 0) return;
    try launchPlan(k, s, x, ldx, w, out, part, m, wide, plan(w, m));
}

/// The tip's launches (d89f170bd): below 128 rows, 64 rows a launch by the 16/32/64-row tile; from 128 rows one
pub fn matmulTip(k: *const Kernels, s: cuda.Stream, x: u64, ldx: usize, w: Tiled, out: u64, part: u64, m: usize, wide: bool) !void {
    try checkShape(w, x, ldx);
    var done: usize = 0;
    while (done < m) {
        const big = m - done >= 128;
        const rows = if (big) m - done else @min(m - done, 64);
        const p: Plan = if (big) .{ .kern = .rows, .sk = 1 } else .{ .kern = if (rows <= 16) .m16 else if (rows <= 32) .m32 else .m64, .sk = splitK(w.n, w.k) };
        const o = out + done * w.n * @as(usize, if (wide) 4 else 2);
        try launchPlan(k, s, x + done * ldx * 2, ldx, w, o, part, rows, wide, p);
        done += rows;
    }
}

/// A row-major bf16 [n][k] linear at `src` tiled into `dst` (as many bytes).
pub fn tile(k: *const Kernels, s: cuda.Stream, src: u64, dst: u64, n: usize, kk: usize) !void {
    const chunks = n / 8 * (kk / 64) * 32;
    var a: cuda.Args = .{};
    a.add(src);
    a.add(dst);
    a.add(@as(c_int, @intCast(n)));
    a.add(@as(c_int, @intCast(kk)));
    try cuda.launch.launch(k.tile, .{ .grid = .{ .x = @intCast((chunks + 255) / 256) }, .block = .{ .x = 256 } }, s, &a);
}

test "the drafter's shapes take K slices by shape alone below 128 rows, one slice from 128" {
    try std.testing.expectEqual(@as(usize, 2), splitK(6144, 2560)); // q | k | v: 96 tiles, 40 groups
    try std.testing.expectEqual(@as(usize, 1), splitK(15360, 2560)); // gate | up: 240 tiles already
    try std.testing.expectEqual(@as(usize, 8), splitK(2560, 12800)); // fc: 40 tiles, 200 groups
    const fc: Tiled = .{ .w = 0, .n = 2560, .k = 12800 };
    try std.testing.expectEqual(@as(usize, 8), slices(fc, 127));
    try std.testing.expectEqual(@as(usize, 1), slices(fc, 128));
    for (1..300) |m| try std.testing.expectEqual(slices(fc, m), plan(fc, m).sk);
}

test "every kernel's shared memory fits a block" {
    for (kerns) |s| try std.testing.expect(smem(s) <= 163 * 1024);
}
