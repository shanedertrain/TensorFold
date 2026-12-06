//! Fast decode BF16 (exact) hyper-connection read-out launches (flashnext_hc_bf16.cuh), as Glue methods.
const cuda = @import("cuda");
const glue = @import("cuda_glue.zig");
const Glue = glue.Glue;
const go = Glue.go;
const ptrs = Glue.ptrs;
const ints = Glue.ints;

/// Zero-at-rest self-resetting arrival counter buffer: 96 x 128-byte aligned counters (12,288 B).
pub const cnt_bytes: usize = 96 * 32 * 4;
pub const dn8_smem: u32 = 4 * (16 * 128 + 8 * 128);
pub const dn16_smem: u32 = 4 * (16 * 128 + 16 * 128);
pub const up32_smem: u32 = 4 * (16 * 128 + 32 * 128);

/// Fused writeback (wb_mode: 1 bf16, 2 fp32 slices, 3 pss-only, 4 MoE slots) + RMSNorm, 4*M CTAs x 256t.
pub fn hcBf16Wbn(g: *const Glue, s: cuda.Stream, h: u64, hout: u64, pss: u64, br: u64, inj: u64, y: u64, wts: u64, scale: u64, norm: u64, rs: usize, eps: f32, rows: usize, wb_mode: usize, topk: usize, slots: usize, world: usize) !void {
    if (rows == 0 or wb_mode < 1 or wb_mode > 4) return error.RowShape;
    var a: cuda.Args = .{};
    ptrs(&a, &.{ h, hout, pss, br, inj, y, wts, scale, norm });
    a.add(@as(i64, @intCast(rs)));
    a.add(eps);
    ints(&a, &.{ wb_mode, topk, slots, world });
    try go(g.f.bf16_wbn, s, .{ rows, 4, 1 }, 256, 0, &a);
}

/// Contiguous bn8_1w BF16 down + zero-spin self-resetting per-32-col reduce_act (rows <= 2).
pub fn hcBf16Dn8Act(g: *const Glue, s: cuda.Stream, norm: u64, w_dn: u64, act: u64, xs: u64, inj: u64, part: u64, cnt: u64, rows: usize, has_inj: usize) !void {
    if (rows == 0 or rows > 16) return error.RowShape;
    var a: cuda.Args = .{};
    ptrs(&a, &.{ norm, w_dn, act, xs, inj, part, cnt });
    ints(&a, &.{ rows, has_inj });
    const gx: usize = if (has_inj != 0) 41 else 40;
    try go(g.f.bf16_dn8_act, s, .{ gx, 8, 1 }, 32, dn8_smem, &a);
}

/// Contiguous bn8_1w BF16 down into K-slice partials (rows 3..8, followed by fn_hc_reduce_act).
pub fn hcBf16Dn8(g: *const Glue, s: cuda.Stream, norm: u64, w_dn: u64, part: u64, rows: usize, has_inj: usize) !void {
    if (rows == 0 or rows > 16) return error.RowShape;
    var a: cuda.Args = .{};
    ptrs(&a, &.{ norm, w_dn, part });
    ints(&a, &.{ rows, has_inj });
    const gx: usize = if (has_inj != 0) 41 else 40;
    try go(g.f.bf16_dn8, s, .{ gx, 8, 1 }, 32, dn8_smem, &a);
}

/// Contiguous bn16_2w BF16 down into K-slice partials (rows 9..16, followed by fn_hc_reduce_act).
pub fn hcBf16Dn16(g: *const Glue, s: cuda.Stream, norm: u64, w_dn: u64, part: u64, rows: usize, has_inj: usize) !void {
    if (rows == 0 or rows > 16) return error.RowShape;
    var a: cuda.Args = .{};
    ptrs(&a, &.{ norm, w_dn, part });
    ints(&a, &.{ rows, has_inj });
    const gx: usize = if (has_inj != 0) 21 else 20;
    try go(g.f.bf16_dn16, s, .{ gx, 8, 1 }, 64, dn16_smem, &a);
}

/// Contiguous 4 KB half-tile BF16 up + zero-spin self-resetting 4th-stream dense_mix (rows <= 4).
pub fn hcBf16Up32Mix(g: *const Glue, s: cuda.Stream, act: u64, w_up: u64, norm: u64, up: u64, mixed: u64, xsm: u64, cnt: u64, rows: usize) !void {
    if (rows == 0 or rows > 16) return error.RowShape;
    var a: cuda.Args = .{};
    ptrs(&a, &.{ act, w_up, norm, up, mixed, xsm, cnt });
    ints(&a, &.{rows});
    try go(g.f.bf16_up32_mix, s, .{ 320, 1, 1 }, 128, up32_smem, &a);
}

/// Contiguous 4 KB half-tile BF16 up into UP (rows 5..8, followed by fn_hc_dense_mix8).
pub fn hcBf16Up32(g: *const Glue, s: cuda.Stream, act: u64, w_up: u64, up: u64, rows: usize) !void {
    if (rows == 0 or rows > 16) return error.RowShape;
    var a: cuda.Args = .{};
    ptrs(&a, &.{ act, w_up, up });
    ints(&a, &.{rows});
    try go(g.f.bf16_up32, s, .{ 320, 1, 1 }, 128, up32_smem, &a);
}
