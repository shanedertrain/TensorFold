//! Persistent VRAM-gated row-major u8 MoE prefill shadow cache for Inkling-2-Mini (3-stage cp.async IMMA).
const std = @import("std");
const cuda = @import("cuda");
const config = @import("config.zig");
const loop_fitq = @import("loop_fitq.zig");

const fq = cuda.fitq;
const gib: usize = 1024 * 1024 * 1024;
const all_headroom: usize = 16 * gib;
const core_headroom: usize = 12 * gib;
const min_partial_core: usize = 6;
const prefill_min_rows: usize = 512;

pub const Mode = enum { off, auto, core };

pub const Span = struct { lo: usize = 0, hi: usize = 0 };

/// Choose cached layer span [lo, hi) from free VRAM and required KV/scratch headroom (24/24, 6..12/12, or 0).
pub fn planSpan(free_vram: usize, headroom_bytes: usize, per_layer: usize, n_layers: usize, core_start: usize, core_end: usize, mode: Mode) Span {
    if (mode == .off or per_layer == 0 or n_layers == 0) return .{};
    const all_bytes = n_layers * per_layer;
    if (mode == .auto and free_vram >= all_bytes + @max(headroom_bytes, all_headroom)) {
        return .{ .lo = 0, .hi = n_layers };
    }
    if (core_end > core_start and core_end <= n_layers) {
        const core_n = core_end - core_start;
        const avail = free_vram -| headroom_bytes;
        const fit = @min(core_n, avail / per_layer);
        if (fit >= min_partial_core) return .{ .lo = core_start, .hi = core_start + fit };
    }
    return .{};
}

fn align256(len: usize) usize {
    return std.mem.alignForward(usize, @max(len, 1), 256);
}

fn cacheMode() Mode {
    // Fused in-register FITQ prefill GEMMs reach 92-97% of the 22.8 GiB shadow cache at 0 GiB VRAM.
    return .off;
}

/// Optional per-layer raw row-major u8 shadow weights for compute-bound MoE prefill (decode stays on packed FITQ).
pub const Cache = struct {
    gpa: std.mem.Allocator,
    layers: []?fq.moe.Layer = &.{},
    arena: ?cuda.DeviceBuffer = null,
    cached_layers: usize = 0,
    bytes: usize = 0,

    pub fn deinit(c: *Cache) void {
        if (c.layers.len > 0) c.gpa.free(c.layers);
        if (c.arena) |*a| a.free();
        c.* = .{ .gpa = c.gpa };
    }

    /// Return the row-major u8 shadow layer when `rows` is in the compute-bound prefill regime, else null.
    pub fn layerFor(c: *const Cache, li: usize, rows: usize) ?fq.moe.Layer {
        if (rows < prefill_min_rows or li >= c.layers.len) return null;
        return c.layers[li];
    }
};

/// Build the VRAM-gated row-major u8 MoE prefill cache via fk.qplane (returns null if disabled or VRAM is tight).
pub fn build(gpa: std.mem.Allocator, d: *const cuda.Driver, s: cuda.Stream, fk: *const fq.Kernels, c: *const config.Config, layers: []const loop_fitq.Layer, all_gu: []const fq.Matrix, all_dn: []const fq.Matrix) !?Cache {
    return buildWithHeadroom(gpa, d, s, fk, c, layers, all_gu, all_dn, core_headroom);
}

pub fn buildWithHeadroom(gpa: std.mem.Allocator, d: *const cuda.Driver, s: cuda.Stream, fk: *const fq.Kernels, c: *const config.Config, layers: []const loop_fitq.Layer, all_gu: []const fq.Matrix, all_dn: []const fq.Matrix, headroom_bytes: usize) !?Cache {
    const mode = cacheMode();
    if (mode == .off) return null;
    const t = c.text;
    const experts: usize = t.experts;
    if (t.layers == 0 or experts == 0 or t.hidden % 64 != 0 or t.expert_inter % 64 != 0) return null;
    var free_vram: usize = 0;
    var total_vram: usize = 0;
    d.check(d.api.cuMemGetInfo_v2(&free_vram, &total_vram), "cuMemGetInfo") catch return null;

    const gu_b = align256(@as(usize, 2 * t.expert_inter) * t.hidden);
    const dn_b = align256(@as(usize, t.hidden) * t.expert_inter);
    const ws_b = align256(2 * experts * @sizeOf(fq.moe.W));
    const per_layer = ws_b + experts * (gu_b + dn_b);
    const cs: usize = if (t.loop) |lp| lp.core_start else 0;
    const ce: usize = if (t.loop) |lp| lp.core_end else 0;
    const sp = planSpan(free_vram, headroom_bytes, per_layer, t.layers, cs, ce, mode);
    const lo = sp.lo;
    const hi = sp.hi;
    const need_bytes = (hi - lo) * per_layer;
    if (hi <= lo or need_bytes == 0) return null;

    var arena = cuda.DeviceBuffer.alloc(d, need_bytes) catch return null;
    errdefer arena.free();
    const pf_layers = try gpa.alloc(?fq.moe.Layer, t.layers);
    errdefer gpa.free(pf_layers);
    @memset(pf_layers, null);
    const n_cached = hi - lo;
    const ws_words = try gpa.alloc(u64, n_cached * (ws_b / 8));
    defer gpa.free(ws_words);
    @memset(ws_words, 0);
    const ws_host = std.mem.sliceAsBytes(ws_words);

    var w_off: usize = n_cached * ws_b;
    for (lo..hi, 0..) |li, ci| {
        const orig = layers[li].experts.layer;
        const base = li * experts;
        const ws_slice: []fq.moe.W = @alignCast(std.mem.bytesAsSlice(fq.moe.W, ws_host[ci * ws_b ..][0 .. 2 * experts * @sizeOf(fq.moe.W)]));
        for (all_gu[base..][0..experts], 0..) |m, e| {
            var we = try fq.moe.weight(m);
            const dst = arena.ptr + w_off;
            w_off += gu_b;
            try fk.qplane(s, m.code, m.w, m.n, m.k, dst);
            we.w = dst;
            ws_slice[e] = we;
        }
        for (all_dn[base..][0..experts], 0..) |m, e| {
            var we = try fq.moe.weight(m);
            const dst = arena.ptr + w_off;
            w_off += dn_b;
            try fk.qplane(s, m.code, m.w, m.n, m.k, dst);
            we.w = dst;
            ws_slice[experts + e] = we;
        }
        const ws_ptr = arena.ptr + ci * ws_b;
        var gk = orig.gu;
        gk.code = .plain8;
        gk.w = ws_ptr;
        var dk = orig.dn;
        dk.code = .plain8;
        dk.w = ws_ptr + experts * @sizeOf(fq.moe.W);
        pf_layers[li] = .{
            .experts = orig.experts,
            .gu = gk,
            .dn = dk,
            .width = orig.width,
            .dims = orig.dims,
            .mix = null,
            .ranks = orig.ranks,
        };
    }
    if (w_off != need_bytes) return error.FitqArenaMismatch;
    try s.synchronize();
    try arena.upload(0, ws_host);
    std.log.info("inkling2: prefill u8 IMMA cache built ({d}/{d} layers, {d} MiB, {d} MiB free before)", .{ n_cached, t.layers, need_bytes / (1024 * 1024), free_vram / (1024 * 1024) });
    return .{ .gpa = gpa, .layers = pf_layers, .arena = arena, .cached_layers = n_cached, .bytes = need_bytes };
}

test "prefill u8 IMMA cache selects u8 only on compute-bound prefill rows" {
    const k_gu: fq.moe.Kind = .{ .code = .plain8, .n = 2304, .k = 2304, .rot_in = 256 };
    const k_dn: fq.moe.Kind = .{ .code = .plain8, .n = 2304, .k = 1152, .rot_in = 128 };
    const pf: fq.moe.Layer = .{ .experts = 128, .gu = k_gu, .dn = k_dn, .width = 1152, .dims = 2304 };
    var ls = [_]?fq.moe.Layer{pf};
    const cache: Cache = .{ .gpa = std.testing.allocator, .layers = &ls, .cached_layers = 1 };
    try std.testing.expect(cache.layerFor(0, 1) == null);
    try std.testing.expect(cache.layerFor(0, 16) == null);
    try std.testing.expect(cache.layerFor(0, 256) == null);
    try std.testing.expect(cache.layerFor(0, 512) != null);
    try std.testing.expect(cache.layerFor(0, 2059) != null);
}

test "prefill u8 IMMA cache plans 24/24 on 64 GiB, partial core on 24 GiB 10.1GB, and 0/12 on 24 GiB 15.9GB" {
    const per_layer: usize = 1_019_216_128; // ~0.949 GiB/layer
    // 64 GiB CMP 170HX (~45 GiB free after weights): all 24 layers
    try std.testing.expectEqual(Span{ .lo = 0, .hi = 24 }, planSpan(45 * gib, 3 * gib, per_layer, 24, 6, 18, .auto));
    // 24 GiB RTX 3090 with 10.10 GB (~13.9 GiB free): 32K 1u INT8 KV -> 11/12 core layers
    try std.testing.expectEqual(Span{ .lo = 6, .hi = 17 }, planSpan(139 * gib / 10, 3 * gib, per_layer, 24, 6, 18, .auto));
    // 4K 16u INT8 KV (~6.3 GiB headroom) -> 8/12 core layers
    try std.testing.expectEqual(Span{ .lo = 6, .hi = 14 }, planSpan(139 * gib / 10, 63 * gib / 10, per_layer, 24, 6, 18, .auto));
    // 384K 1u INT8 KV (~8.4 GiB headroom) -> 0/12 (keeps full 384K KV headroom)
    try std.testing.expectEqual(Span{ .lo = 0, .hi = 0 }, planSpan(139 * gib / 10, 84 * gib / 10, per_layer, 24, 6, 18, .auto));
    // 24 GiB RTX 3090 with 15.90 GB (~7.8 GiB free after weights) -> safely 0/12
    try std.testing.expectEqual(Span{ .lo = 0, .hi = 0 }, planSpan(78 * gib / 10, 3 * gib, per_layer, 24, 6, 18, .auto));
}
