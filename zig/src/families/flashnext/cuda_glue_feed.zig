//! The FITQ read-out's producers carried by Flash Next's HC row kernels (flashnext_hc_feed.cuh), as Glue methods.
const std = @import("std");
const cuda = @import("cuda");
const glue = @import("cuda_glue.zig");
const Glue = glue.Glue;
const cdiv = glue.cdiv;
const go = Glue.go;
const ptrs = Glue.ptrs;
const ints = Glue.ints;

/// flashnext_hc.cu's HcFeed: a FITQ group's input signs and the producer rows a row kernel writes (Kernels.produce's).
pub const HcFeed = extern struct { isign: u64 = 0, xq: u64 = 0, ldq: c_int = 0, xamax: u64 = 0, xsum: u64 = 0 };

/// A producer geometry a row kernel carries: rot_in over d values, e a thread, threads and shared bytes.
pub const FeedGeometry = struct { rot_in: u32, d: u32, e: u32, threads: u32, shared: u32 };

/// The HC down's producer the writeback+normalize carries: rot_in 2048 over 10,240 normed values, 16 a thread.
pub const feed_down: FeedGeometry = geometry(2048, 10240, 16);
/// The HC up's producer fn_hc_reduce_act_fitq carries: rot_in 64 over the 320 act values (the final file).
pub const feed_up: FeedGeometry = geometry(64, 320, cuda.fitq.host.perThread(64, 320) catch unreachable);

fn geometry(rot_in: u32, d: u32, e: u32) FeedGeometry {
    const plan = cuda.fitq.host;
    return .{ .rot_in = rot_in, .d = d, .e = e, .threads = plan.rotThreads(d, e), .shared = plan.rotShared(d, rot_in, e) };
}

comptime {
    // flashnext_hc.cu's instances: FEED_DOWN_E / _BS (FEED_DOWN_NT threads) and FEED_UP_E / _BS
    std.debug.assert(feed_down.e == 16 and feed_down.threads == 640 and feed_down.shared <= 44 * 1024);
    std.debug.assert(feed_up.e == 8 and feed_up.threads <= 1024 and feed_up.shared == 0);
}

/// Prompt rows from here (past the fused read-out's 64) take fn_hc_wbn_rows_*: a block a row on 320 threads, 16-byte
pub const rows_from: usize = 65;
/// fn_hc_wbn_rows_*: threads a row (eight columns a thread) and, carrying the producer, its exchange's shared bytes.
pub const rows_threads: u32 = 2560 / 8;
pub const rows_shared: u32 = 10240 * 4;

/// On by default: prompt rows' writeback and normalize (and the down's producer) as fn_hc_wbn_rows_* (same bits);
pub fn rowsOn() bool {
    // the startup check refused every malformed value already, so a plain default stands here
    return true;
}

/// hcWritebackNorm, then (`feed`) the FITQ down's producer over each normed row in the same block (feed_down only).
pub fn hcWritebackNormFeed(g: *const Glue, s: cuda.Stream, h: u64, hout: u64, pss: u64, branch: u64, inj: u64, y: u64, wts: u64, scale: u64, norm: u64, eps: f32, rs: usize, rows: usize, dims: usize, streams: usize, mode: usize, topk: usize, slots: usize, world: usize, feed: ?HcFeed) !void {
    if (dims != 2560 or streams != 4) return error.RowShape;
    if (rows >= rows_from and rowsOn()) return wbnRows(g, s, h, hout, pss, branch, inj, y, wts, scale, norm, eps, rs, rows, mode, topk, slots, world, feed);
    var a: cuda.Args = .{};
    const grid: [3]usize = .{ rows, 1, 1 };
    const shared: u32 = if (feed != null) feed_down.shared else 0;
    const block: u32 = if (feed != null) feed_down.threads else 256;
    switch (mode) {
        0 => {
            ptrs(&a, &.{ h, pss, scale, norm });
            a.add(eps);
            if (feed) |f| a.add(f);
            try go(if (feed != null) g.f.wbn0_feed else g.f.wbn0, s, grid, block, shared, &a);
        },
        2 => {
            ptrs(&a, &.{ h, hout, pss, inj, y, wts, scale, norm });
            a.add(eps);
            ints(&a, &.{ topk, slots });
            if (feed) |f| a.add(f);
            try go(if (feed != null) g.f.wbn_moe_feed else g.f.wbn_moe, s, grid, block, shared, &a);
        },
        4 => {
            ptrs(&a, &.{ h, hout, pss, branch, inj });
            a.add(@as(i64, @intCast(rs)));
            ptrs(&a, &.{ scale, norm });
            a.add(eps);
            ints(&a, &.{world});
            if (feed) |f| a.add(f);
            try go(if (feed != null) g.f.wbn_slices_feed else g.f.wbn_slices, s, grid, block, shared, &a);
        },
        else => return error.RowShape,
    }
}

/// The prompt rows' kernels: fn_hc_wbn_rows0 / _moe / _slices, the producer when `feed` names its rows (else none).
pub fn wbnRows(g: *const Glue, s: cuda.Stream, h: u64, hout: u64, pss: u64, branch: u64, inj: u64, y: u64, wts: u64, scale: u64, norm: u64, eps: f32, rs: usize, rows: usize, mode: usize, topk: usize, slots: usize, world: usize, feed: ?HcFeed) !void {
    if (topk >= slots) return error.RowShape;
    var a: cuda.Args = .{};
    const grid: [3]usize = .{ rows, 1, 1 };
    const shared: u32 = if (feed != null) rows_shared else 0;
    switch (mode) {
        0 => {
            ptrs(&a, &.{ h, pss, scale, norm });
            a.add(eps);
            a.add(feed orelse HcFeed{});
            try go(g.f.wbn_rows0, s, grid, rows_threads, shared, &a);
        },
        2 => {
            ptrs(&a, &.{ h, hout, pss, inj, y, wts, scale, norm });
            a.add(eps);
            ints(&a, &.{ topk, slots });
            a.add(feed orelse HcFeed{});
            try go(g.f.wbn_rows_moe, s, grid, rows_threads, shared, &a);
        },
        4 => {
            ptrs(&a, &.{ h, hout, pss, branch, inj });
            a.add(@as(i64, @intCast(rs)));
            ptrs(&a, &.{ scale, norm });
            a.add(eps);
            ints(&a, &.{world});
            a.add(feed orelse HcFeed{});
            try go(g.f.wbn_rows_slices, s, grid, rows_threads, shared, &a);
        },
        5 => {
            ptrs(&a, &.{ h, hout, pss, branch, inj, scale, norm });
            a.add(eps);
            a.add(feed orelse HcFeed{});
            try go(g.f.wbn_rows_bf16, s, grid, rows_threads, shared, &a);
        },
        else => return error.RowShape,
    }
}

/// fn_hc_reduce_act for a FITQ read-out: bf16 rows below `tcol`, the exact tail's K slices after, then `feed`.
pub fn hcReduceActFitq(g: *const Glue, s: cuda.Stream, ybf: u64, ldy: usize, tcol: usize, tail: u64, tsk: usize, t: usize, act: u64, xs: u64, inj: u64, rows: usize, streams: usize, low: usize, has_inj: usize, feed: ?HcFeed) !void {
    const cols = low + has_inj * streams;
    if (cols > 1024 or tsk == 0 or tsk > 32 or tcol > cols or (tcol < cols and tcol + t != cols)) return error.RowShape;
    if (feed != null and low != feed_up.d) return error.RowShape;
    var a: cuda.Args = .{};
    a.add(ybf);
    ints(&a, &.{ ldy, tcol });
    a.add(tail);
    ints(&a, &.{ tsk, @max(t, 1) });
    ptrs(&a, &.{ act, xs, inj });
    ints(&a, &.{ rows, streams, low, has_inj });
    a.add(feed orelse HcFeed{});
    const threads = @max(cdiv(@max(cols, low / 32), 32) * 32, if (feed != null) feed_up.threads else 0);
    try go(g.f.reduce_act_fitq, s, .{ rows, 1, 1 }, @intCast(threads), 0, &a);
}

/// The FITQ down's producer over `rows` normed rows at feed_down's geometry: Kernels.produce's bits.
pub fn hcRotDown(g: *const Glue, s: cuda.Stream, norm: u64, rows: usize, feed: HcFeed) !void {
    var a: cuda.Args = .{};
    a.add(norm);
    a.add(feed);
    try go(g.f.rot_down, s, .{ rows, 1, 1 }, feed_down.threads, feed_down.shared, &a);
}

/// Rows a spread launch serves: the scratch a pass gives it (Spread) holds this many.
pub const spread_rows: usize = 16;
/// The spread producer's scratch: fp32 rotated rows, the blocks' absmax, the rows' arrival counts (zero at rest).
pub const Spread = struct { rot: u64, bmax: u64, arrive: u64 };
pub const spread_bytes: usize = spread_rows * feed_down.d * 4 + spread_rows * 8 * 4 + spread_rows * 4;

pub fn spreadAt(base: u64) Spread {
    return .{ .rot = base, .bmax = base + spread_rows * feed_down.d * 4, .arrive = base + spread_rows * feed_down.d * 4 + spread_rows * 8 * 4 };
}

/// hcRotDown over up to spread_rows rows on five CTAs a row; `sp` from spreadAt over zeroed spread_bytes.
pub fn hcRotDownSpread(g: *const Glue, s: cuda.Stream, norm: u64, rows: usize, feed: HcFeed, sp: Spread) !void {
    if (rows > spread_rows) return error.RowShape;
    var a: cuda.Args = .{};
    a.add(norm);
    a.add(feed);
    ptrs(&a, &.{ sp.rot, sp.bmax, sp.arrive });
    const nt = feed_down.rot_in / 16;
    try go(g.f.rot_down_spread, s, .{ rows, feed_down.d / feed_down.rot_in, 1 }, nt, cuda.fitq.host.rotShared(feed_down.rot_in, feed_down.rot_in, 16), &a);
}

/// The fused FITQ read-out at decode and verify rows (flashnext_hc_readout.cuh): the exact inject tail's K slices and
pub const readout = struct {
    /// Token rows a launch takes at most: below v_from fn_hc_readout_* (decode and draft rounds), from it a drafting
    pub const rows: usize = 64;
    pub const v_from: usize = 17;
    /// The inject tail's K slices the launch takes at most (fn_hro TAIL_SK).
    pub const tail_slices: usize = 8;
    /// The 1-16-row kernel's rows at most (fn_hro MAXR, its 16-row chunks to 32).
    const small_rows: u32 = 32;
    const chunk: u32 = 16;
    pub const threads: u32 = 256;
    /// The up's 128-row blocks (an up CTA each); the down's rows (the SiLU's) and its blocks at most.
    pub const up_blocks: u32 = feed_down.d / 128;
    pub const down_rows: u32 = feed_up.d;
    const down_blocks: u32 = 3;
    const streams: usize = 4;
    /// Shared bytes after the weight tiles: a chunk's sums plane, SiLU rows and up int8 rows (fn_hro SM_PLANE + SM_WORK
    const work: u32 = chunk * feed_up.d * 2 + chunk * (feed_up.d + 16);
    const after_tiles: u32 = chunk * 128 * 4 + work;
    /// The int8 rows' slice a down CTA stages: k-tiles at most (fn_hro xb_stride within SM_WORK).
    const slice_ktiles: u32 = work / chunk / 64 - 1;
    /// The 1-16-row kernel's scratch (fn_hro::hro_scratch): 96 counters, block absmax, int8 sums, the down's sums, the
    const small_tparts: usize = 96 * 32 * 4 + small_rows * 8 * 4 + small_rows * 4 + small_rows * down_blocks * 128 * 4;
    const small_bytes: usize = small_tparts + tail_slices * small_rows * streams * 4;
    /// The verify kernel's scratch at v_at (fn_hro::hro_v_scratch): 192 counters, block absmax, int8 sums, the up's
    const v_counters: usize = 192 * 32 * 4;
    const v_uamax: usize = v_counters + rows * 8 * 4 + rows * 4;
    const v_acc: usize = v_uamax + 2 * rows * 4 + rows * feed_up.d;
    const v_tparts: usize = v_acc + rows * down_blocks * 128 * 4;
    pub const v_at: usize = std.mem.alignForward(usize, small_bytes, 256);
    /// Scratch bytes of both kernels; zero at rest but for `dirty` (rewritten by each launch before it reads them).
    pub const scratch_bytes: usize = v_at + v_tparts + tail_slices * rows * streams * 4;
    /// [from, to) scratch bytes that need not be zero at rest: each kernel's block absmax and tail slice sums, the veri
    pub const dirty = [_][2]usize{
        .{ 96 * 32 * 4, 96 * 32 * 4 + small_rows * 8 * 4 },
        .{ small_tparts, small_bytes },
        .{ v_at + v_counters, v_at + v_counters + rows * 8 * 4 },
        .{ v_at + v_uamax, v_at + v_acc },
        .{ v_at + v_tparts, scratch_bytes },
    };
    /// The verify kernel's per-half int8 slice (32 x (LOW + 16)) after the 5 weight tiles (up or down nk=5),
    const v_xqu: u32 = 2 * chunk * (feed_up.d + 16);
    const v_min_grid: u32 = 216;
    /// Dynamic shared bytes the launch may opt into (2 CTAs an SM for small, 3 CTAs an SM for verify).
    pub const smem_most: u32 = 96 * 1024;
};

/// fn_hro::Args, field for field.
pub const ReadoutArgs = extern struct {
    dn: cuda.fitq.Seg,
    up: cuda.fitq.Seg,
    norm: u64,
    isign_dn: u64,
    isign_up: u64,
    scratch: u64,
    act: u64,
    xs: u64,
    mixed: u64,
    xsm: u64,
    /// the exact inject tail's BF16 weights (the native lane's packing) and the gates out; 0: the tail runs outside
    tail_w: u64 = 0,
    inj: u64 = 0,
    rows: c_int,
    tile_bytes: c_int,
    tail_sk: c_int = 0,
    /// bit 0: the down producer's last stages through shared memory (TF_FLASHNEXT_HC_HI=0); bit 1: no L2 prefetch of th
    flags: c_int = 0,
    /// the normalize folded in (decode rows, below readout.v_from): the streams bf16 [rows][wide], their per-256-column
    h: u64 = 0,
    pss: u64 = 0,
    nscale: u64 = 0,
    eps: f32 = 0,
    pad2: c_int = 0,
    /// folded hc_writeback before normalize (decode rows below readout.v_from, with h/pss/nscale set):
    wb_br: u64 = 0,
    wb_inj: u64 = 0,
    wb_mode: c_int = 0,
    pad3: c_int = 0,
};

/// A code's fused read-out geometry: the grid (all CTAs resident), its weight tiles' and whole shared bytes; `v`: the
pub const ReadoutPlan = struct { grid: u32, tile_bytes: u32, smem: u32, v: bool, v_grid: u32 = 0, v_smem: u32 = 0 };

/// Down CTA i of nd: its block and k-tiles (fn_hro::dn_part).
fn dnPart(n: u32, n128: u32, kt: u32, i: u32, nd: u32) struct { blk: u32, k0: u32, k1: u32 } {
    const nb = n128 / 128;
    var tot: u32 = 0;
    for (0..nb) |b| tot += @min(8, (n - @as(u32, @intCast(b)) * 128) / 16);
    var pre: u32 = 0;
    for (0..nb) |b| {
        const w: u32 = @min(8, (n - @as(u32, @intCast(b)) * 128) / 16);
        const c0 = nd * pre / tot;
        const c1 = nd * (pre + w) / tot;
        if (i < c1) {
            const per = (kt + (c1 - c0) - 1) / (c1 - c0);
            const k0 = @min(kt, (i - c0) * per);
            return .{ .blk = @intCast(b), .k0 = k0, .k1 = @min(kt, k0 + per) };
        }
        pre += w;
    }
    return .{ .blk = 0, .k0 = 0, .k1 = 0 };
}

/// The weight tiles' shared bytes a CTA of `code`'s read-out loads at most with `nd` down CTAs: the up's block, or the
pub fn tileBytes(code: cuda.fitq.Code, nd: u32) ?u32 {
    const words: u32 = code.words();
    const n = readout.down_rows;
    const n128 = cuda.fitq.host.rows128(n);
    const kt = feed_down.d / 64;
    var tile_bytes: u32 = upTileBytes(code);
    for (0..nd) |i| {
        const p = dnPart(n, n128, kt, @intCast(i), nd);
        if (p.k1 - p.k0 > readout.slice_ktiles) return null;
        // u32 before the product: @min(8, x) alone is a u4, and 4 x 8 would wrap to 0 (the read-out's own tiles then
        const vl: u32 = 4 * @as(u32, @min(8, (n - p.blk * 128) / 16));
        tile_bytes = @max(tile_bytes, (p.k1 - p.k0) * (words / 4) * vl * 16);
    }
    return tile_bytes;
}

/// The up's block of tiles (an up CTA's shared bytes for its weights).
fn upTileBytes(code: cuda.fitq.Code) u32 {
    return (feed_up.d / 64) * (code.words() / 4) * 32 * 16;
}

/// The plan of `code`'s read-out (f; fv the verify rows' kernel) on `sms` SMs, f permitting two CTAs an SM and fv three
pub fn readoutPlan(f: cuda.Function, fv: cuda.Function, code: cuda.fitq.Code, sms: u32) !?ReadoutPlan {
    const grid = 2 * sms;
    if (grid <= readout.up_blocks + readout.down_blocks * 8) return null;
    const tile_bytes = tileBytes(code, grid - readout.up_blocks) orelse return null;
    const smem = tile_bytes + readout.after_tiles;
    if (smem > readout.smem_most or try f.occupancy(readout.threads, smem) < 2) return null;
    const v_grid = 3 * sms;
    const v_smem = upTileBytes(code) + readout.v_xqu;
    const v = v_grid >= readout.v_min_grid and v_smem <= readout.smem_most and
        try fv.occupancy(readout.threads, v_smem) >= 3;
    return .{ .grid = grid, .tile_bytes = tile_bytes, .smem = smem, .v = v, .v_grid = v_grid, .v_smem = v_smem };
}

/// Cooperative launch config for grid-sync `fn_hc_readout*` so concurrent side streams cannot starve CTAs.
pub fn readoutConfig(p: ReadoutPlan, v: bool) cuda.Config {
    return .{
        .grid = .{ .x = if (v) p.v_grid else p.grid },
        .block = .{ .x = readout.threads },
        .shared = if (v) p.v_smem else p.smem,
        .cooperative = true,
    };
}

/// The fused read-out of `a.rows` (1 .. readout.rows) rows on plan `p`: from readout.v_from rows the verify kernel (its
pub fn hcReadout(g: *const Glue, s: cuda.Stream, code: cuda.fitq.Code, a: ReadoutArgs) !void {
    const p = g.readoutPlanOf(code) orelse return error.RowShape;
    const v = a.rows >= @as(c_int, readout.v_from);
    if (a.rows < 1 or a.rows > @as(c_int, readout.rows) or (v and !p.v) or a.tile_bytes != @as(c_int, @intCast(p.tile_bytes))) return error.RowShape;
    if (a.h != 0 and (a.pss == 0 or a.nscale == 0)) return error.RowShape;
    if (a.wb_mode != 0 and (a.h == 0 or a.wb_mode < 0 or a.wb_mode > 3 or (a.wb_mode != 3 and (a.wb_br == 0 or a.wb_inj == 0)))) return error.RowShape;
    // the tail's slices: 1 .. tail_slices, dividing the wide inputs' 64-column groups, and somewhere to put the gates
    if (a.tail_w != 0 and (a.tail_sk < 1 or a.tail_sk > @as(c_int, readout.tail_slices) or @rem(@as(c_int, feed_down.d / 64), a.tail_sk) != 0 or a.inj == 0)) return error.RowShape;
    var at = a;
    if (v) at.scratch += readout.v_at;
    var args: cuda.Args = .{};
    args.add(at);
    const f = if (v) g.f.readout_v8 else g.f.readout_p8;
    try cuda.launch.launch(f, readoutConfig(p, v), s, &args);
}

/// fn_hc_reduce_act_fitq's inject gates alone: `tsk` K slices of the exact tail's `t` columns into inj [rows][streams].
pub fn hcInject(g: *const Glue, s: cuda.Stream, tail: u64, tsk: usize, t: usize, inj: u64, rows: usize, streams: usize) !void {
    if (tsk == 0 or tsk > 32 or t != streams or streams > 32) return error.RowShape;
    var a: cuda.Args = .{};
    a.add(tail);
    ints(&a, &.{ tsk, t });
    a.add(inj);
    ints(&a, &.{ rows, streams });
    try go(g.f.inject_fitq, s, .{ rows, 1, 1 }, 32, 0, &a);
}

test "fused read-out: the planned tile bytes hold the largest down part (the kernel's dn_part), not only the up's block" {
    // 74 SMs: 68 down CTAs, 6 k-tiles x 8 row groups (blocks 0, 1) or 12 x 4 (block 2); 70 SMs: 60, 7 x 8 or 14 x 4
    try std.testing.expectEqual(@as(?u32, 6 * 16 * 32 * 16), tileBytes(.plain8, 68));
    try std.testing.expectEqual(@as(?u32, 7 * 16 * 32 * 16), tileBytes(.plain8, 60));
    // past the int8 slice's 14 k-tiles: no plan
    try std.testing.expectEqual(@as(?u32, null), tileBytes(.plain8, 40));
}

test "fused read-out: decode and verify launches always set cooperative=true for full-grid co-residency" {
    const p: ReadoutPlan = .{ .grid = 148, .tile_bytes = 49152, .smem = 72960, .v = true, .v_grid = 222, .v_smem = 51712 };
    const dec = readoutConfig(p, false);
    try std.testing.expect(dec.cooperative);
    try std.testing.expectEqual(@as(u32, 148), dec.grid.x);
    try std.testing.expectEqual(@as(u32, 72960), dec.shared);
    const ver = readoutConfig(p, true);
    try std.testing.expect(ver.cooperative);
    try std.testing.expectEqual(@as(u32, 222), ver.grid.x);
    try std.testing.expectEqual(@as(u32, 51712), ver.shared);
}
