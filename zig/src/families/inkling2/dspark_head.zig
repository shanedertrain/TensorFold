//! Inkling 2 shared DSpark pass (Mini & Small): one projection and one batched kernel launch per layer across active streams.
const std = @import("std");
const cuda = @import("cuda");
const dspark = @import("dspark.zig");
const dsp = @import("dspark_ops.zig");
const ops = @import("ops.zig");
const loop_fitq = @import("loop_fitq.zig");
const loop_math = @import("loop_math_cuda.zig");
const fd = cuda.fitq.dense;

const DeviceBuffer = cuda.DeviceBuffer;
const R = dspark.rank;
const T = dspark.rows;
const max_streams = 16;
const GraphKind = enum(u64) { draft = 1 };

fn chunkBucket(c: usize, max_c: usize) usize {
    if (c <= 1) return 1;
    if (c <= 4) return @min(4, max_c);
    if (c <= 16) return @min(16, max_c);
    return max_c;
}

pub const Head = struct {
    gpa: std.mem.Allocator,
    w: *const dspark.Weights,
    k: *const dsp.Kernels,
    t: dspark.Target,
    glue: *const ops.Kernels,
    d: *const cuda.Driver,
    cap: usize,
    kv_i8: bool = false,
    po_buf: ?DeviceBuffer = null,
    pml_buf: ?DeviceBuffer = null,
    po_streams: usize = 0,
    po_chunks: usize = 0,
    buffers: std.ArrayList(DeviceBuffer) = .empty,
    fused: u64 = 0,
    ctx_kv: u64 = 0,
    resid: u64 = 0,
    x: u64 = 0,
    qkv: u64 = 0,
    q: u64 = 0,
    po: u64 = 0,
    pml: u64 = 0,
    att: u64 = 0,
    y: u64 = 0,
    gu: u64 = 0,
    act: u64 = 0,
    context: u64 = 0,
    state: u64 = 0,
    latent: u64 = 0,
    hidden: u64 = 0,
    logits: u64 = 0,
    picks: u64 = 0,
    rnn_raw: u64 = 0,
    pick_part: u64 = 0,
    walk: u64 = 0,
    table: u64 = 0,
    at: u64 = 0,
    part: u64 = 0,
    ph_x_chunks: u64 = 0,
    ph_m: u64 = 0,
    ph_mn: u64 = 0,
    ph_hid: u64 = 0,
    ph_up: u64 = 0,
    ph_y: u64 = 0,
    ph_table: u64 = 0,
    fitq_kit: ?fd.Kit = null,
    qkv_tbl: [dspark.max_layers]usize = @splat(0),
    ctx_kv_tbl: [dspark.max_layers]usize = @splat(0),
    o_tbl: [dspark.max_layers]usize = @splat(0),
    gu_tbl: [dspark.max_layers]usize = @splat(0),
    down_tbl: [dspark.max_layers]usize = @splat(0),
    unembed_tbl: ?usize = null,
    logits_bf16: u64 = 0,
    graphs: cuda.step_graph.Cache(GraphKind, "inkling2_dspark") = .{},

    fn alloc(h: *Head, len: usize) !u64 {
        var b = try DeviceBuffer.alloc(h.d, @max(len, 256));
        errdefer b.free();
        try h.buffers.append(h.gpa, b);
        return b.ptr;
    }

    pub fn maxChunksFor(context: usize, photon: bool) usize {
        if (photon) {
            const cr: usize = dspark.photonCoarseRing(@intCast(context));
            return cr / dsp.chunk + 3;
        }
        const cap = std.math.add(usize, context, T) catch return 2;
        return cap / dsp.chunk + 2;
    }

    /// Per-stream attention partial scratch bytes (po + pml) at full context.
    pub fn partialsPerStreamBytes(g: dspark.Geometry, context: usize) usize {
        return partialsPerStreamBytesOpts(g, context, false);
    }

    pub fn partialsPerStreamBytesOpts(g: dspark.Geometry, context: usize, photon: bool) usize {
        const maxc = maxChunksFor(context, photon);
        return maxc * T * g.q_heads * (dsp.head_dim + 2) * 4;
    }

    fn ensurePartials(h: *Head, streams: usize, maxc: usize) !void {
        const need_s = @max(@as(usize, 1), @min(max_streams, streams));
        const need_c = @max(@as(usize, 1), maxc);
        if (need_s <= h.po_streams and need_c <= h.po_chunks) return;
        const s_n = @max(need_s, h.po_streams);
        const c_n = @max(need_c, h.po_chunks);
        const g = h.w.g;
        var new_po = try DeviceBuffer.alloc(h.d, @max(s_n * c_n * T * g.q_heads * dsp.head_dim * 4, 256));
        errdefer new_po.free();
        const new_pml = try DeviceBuffer.alloc(h.d, @max(s_n * c_n * T * g.q_heads * 2 * 4, 256));
        if (h.po_buf) |*b| b.free();
        if (h.pml_buf) |*b| b.free();
        h.po_buf = new_po;
        h.pml_buf = new_pml;
        h.po = new_po.ptr;
        h.pml = new_pml.ptr;
        h.po_streams = s_n;
        h.po_chunks = c_n;
        h.graphs.clear();
    }

    /// Size po/pml for the admitted stream count instead of statically reserving all 16 streams at load.
    pub fn reservePartials(h: *Head, streams: usize) !void {
        const maxc = maxChunksFor(h.cap -| T, h.w.photon != null);
        try h.ensurePartials(streams, maxc);
    }

    pub fn init(gpa: std.mem.Allocator, d: *const cuda.Driver, w: *const dspark.Weights, k: *const dsp.Kernels, glue: *const ops.Kernels, t: dspark.Target, context: usize) !Head {
        return initWithOpts(gpa, d, w, k, glue, t, context, false);
    }

    pub fn initWithOpts(gpa: std.mem.Allocator, d: *const cuda.Driver, w: *const dspark.Weights, k: *const dsp.Kernels, glue: *const ops.Kernels, t: dspark.Target, context: usize, kv_i8: bool) !Head {
        const cap = std.math.add(usize, context, T) catch return error.DSparkHoldGeometry;
        const g = w.g;
        const fusions = g.layers + 1;
        var h: Head = .{ .gpa = gpa, .w = w, .k = k, .glue = glue, .t = t, .d = d, .cap = cap, .kv_i8 = kv_i8 };
        errdefer h.deinit(gpa);
        const batch = max_streams * T;
        const maxc = cap / dsp.chunk + 2;
        var partial: usize = if (t.unembed) |u| t.lane.partBytes(max_streams, u) else 0;
        for (w.proj[0..g.layers]) |p| for ([_]dspark.Linear{ p.qkv, p.ctx_kv, p.o, p.gu, p.down }) |lin| {
            switch (lin) {
                .bf16 => |weight| partial = @max(partial, t.lane.partBytes(batch, weight)),
                .fitq => {},
            }
        };
        const max_abs_chunks: usize = dspark.absorb_rows / dspark.photon_c + 1;
        if (w.photon) |pw| {
            partial = @max(partial, t.lane.partBytes(max_abs_chunks, pw.pool_down));
            partial = @max(partial, t.lane.partBytes(max_abs_chunks, pw.pool_up));
            partial = @max(partial, t.lane.partBytes(max_abs_chunks, pw.ctx_kv_coarse));
        }
        const H = g.hidden;
        const Q = g.query;
        const KV = g.kv;
        const I = g.inter;
        h.fused = try h.alloc(fusions * dspark.absorb_rows * H * 2);
        h.ctx_kv = try h.alloc(dspark.absorb_rows * 2 * KV * 2);
        h.resid = try h.alloc(batch * H * 2);
        h.x = try h.alloc(batch * H * 2);
        h.qkv = try h.alloc(batch * (Q + 2 * KV) * 2);
        h.q = try h.alloc(batch * Q * 2);
        // Start with 1 stream x 2 chunks for warm(); reservePartials() sizes to the admitted stream count.
        try h.ensurePartials(1, @min(maxc, 2));
        h.att = try h.alloc(batch * Q * 2);
        h.y = try h.alloc(batch * H * 4);
        h.gu = try h.alloc(batch * 2 * I * 2);
        h.act = try h.alloc(batch * I * 2);
        h.context = try h.alloc(max_streams * T * 3 * R * 4);
        h.state = try h.alloc(max_streams * R * 2);
        h.latent = try h.alloc(max_streams * R * 2);
        h.hidden = try h.alloc(max_streams * H * 2);
        h.logits = try h.alloc(max_streams * t.w.c.text.unpadded_vocab * 4);
        h.picks = try h.alloc(max_streams * 16);
        h.rnn_raw = try h.alloc(max_streams * 3 * R * 4);
        h.pick_part = try h.alloc(max_streams * 32 * 8);
        h.walk = try h.alloc(max_streams * T * 4);
        h.table = try h.alloc(max_streams * @sizeOf(dsp.Stream));
        h.at = try h.alloc(batch * @sizeOf([2]i32));
        h.part = try h.alloc(partial);
        if (w.photon != null) {
            h.ph_x_chunks = try h.alloc(max_abs_chunks * dspark.photon_c * H * 2);
            h.ph_m = try h.alloc(max_abs_chunks * H * 4);
            h.ph_mn = try h.alloc(max_abs_chunks * H * 2);
            h.ph_hid = try h.alloc(max_abs_chunks * dspark.photon_pool_rank * 2);
            h.ph_up = try h.alloc(max_abs_chunks * H * 4);
            h.ph_y = try h.alloc(max_abs_chunks * H * 2);
            h.ph_table = try h.alloc(max_streams * @sizeOf(dsp.PhotonStream));
        }
        if (w.is_fitq) {
            const fk = t.fitq_k orelse return error.DSparkKernelsMissing;
            var calls: std.ArrayList(fd.Call) = .empty;
            defer calls.deinit(gpa);
            const y_bf16 = h.y + batch * H * 2;
            for (w.proj[0..g.layers], 0..) |p, i| {
                h.qkv_tbl[i] = calls.items.len;
                try calls.append(gpa, try p.qkv.fitq.toCall(h.qkv, batch));
                h.ctx_kv_tbl[i] = calls.items.len;
                try calls.append(gpa, try p.ctx_kv.fitq.toCall(h.ctx_kv, dspark.absorb_rows));
                h.o_tbl[i] = calls.items.len;
                try calls.append(gpa, try p.o.fitq.toCall(y_bf16, batch));
                h.gu_tbl[i] = calls.items.len;
                try calls.append(gpa, try p.gu.fitq.toCall(h.gu, batch));
                h.down_tbl[i] = calls.items.len;
                try calls.append(gpa, try p.down.fitq.toCall(y_bf16, batch));
            }
            if (w.draft_unembed) |du| {
                const du_vocab = if (w.hot_vocab_len != 0) w.hot_vocab_len else t.w.c.text.vocab;
                h.logits_bf16 = try h.alloc(max_streams * du_vocab * 2);
                h.unembed_tbl = calls.items.len;
                try calls.append(gpa, try du.toCall(h.logits_bf16, max_streams));
            }
            h.fitq_kit = try fd.Kit.init(gpa, d, fk, @intCast(@max(batch, dspark.absorb_rows)), calls.items);
        }
        return h;
    }

    pub fn deinit(h: *Head, gpa: std.mem.Allocator) void {
        h.graphs.clear();
        if (h.fitq_kit) |*k| k.deinit();
        if (h.po_buf) |*b| b.free();
        if (h.pml_buf) |*b| b.free();
        for (h.buffers.items) |*b| b.free();
        h.buffers.deinit(gpa);
    }

    fn gemm(h: *const Head, s: cuda.Stream, x: u64, rows: usize, lin: dspark.Linear, tbl: usize, out: u64, kind: cuda.qmmf.Out) !void {
        switch (lin) {
            .bf16 => |weight| try h.t.lane.matmulOut(s, x, weight.k, rows, weight, out, kind, h.part),
            .fitq => {
                const kit = &(h.fitq_kit orelse return error.DSparkKernelsMissing);
                const fk = h.t.fitq_k orelse return error.DSparkKernelsMissing;
                try kit.run(s, fk, kit.at(tbl), x, @intCast(rows));
                if (kind == .f32) {
                    const H = h.w.g.hidden;
                    const y_bf16 = h.y + max_streams * T * H * 2;
                    try loop_math.bf16ToF32Rows(h.t.loop_k.?, s, y_bf16, out, rows, H, H);
                }
            },
        }
    }

    pub fn absorb(h: *const Head, s: cuda.Stream, c: *dspark.Context, taps: u64, start: u64, n: usize) !void {
        const g = h.w.g;
        const H = g.hidden;
        const KV = g.kv;
        const fusions = g.layers + 1;
        const want_ph: ?usize = if (h.w.photon) |pw| pw.layer else null;
        if (c.photon_layer != want_ph) return error.DSparkHoldGeometry;
        if (want_ph == null and c.kv_int8 != h.kv_i8) return error.DSparkHoldGeometry;
        const span = try c.admit(start, n);
        if (want_ph != null and (start == 0 or start > c.end)) {
            c.photon_pend_len = 0;
            c.photon_chunks = if (start == 0) 0 else (start + dspark.photon_c - 1) / dspark.photon_c;
            try h.d.check(h.d.api.cuMemsetD8Async(c.photon_hist.?.ptr, 0, c.photon_hist.?.len, s.handle), "cuMemsetD8Async");
        }
        var at: usize = 0;
        while (at < n) : (at += dspark.absorb_rows) {
            const count: usize = @min(dspark.absorb_rows, n - at);
            const input = taps + at * g.taps_n * H * 2;
            for (0..fusions) |f| {
                try dsp.mix(h.k, s, input, h.w.alpha + f * g.taps_n * 4, h.w.dflare + f * H * 2, h.fused + f * count * H * 2, count, g.taps_n, H, 1e-6);
            }
            try h.d.check(h.d.api.cuMemcpyDtoDAsync_v2(c.newest.ptr, h.fused + (g.layers * count + count - 1) * H * 2, H * 2, s.handle), "cuMemcpyDtoDAsync");
            for (h.w.proj[0..g.layers], h.w.norms[0..g.layers], 0..) |p, norms, layer| {
                const fused_l = h.fused + layer * count * H * 2;
                if (h.w.photon) |pw| {
                    if (layer == pw.layer) {
                        // 1) Exact BF16 local tail write (ring=144)
                        try h.gemm(s, fused_l, count, p.ctx_kv, h.ctx_kv_tbl[layer], h.ctx_kv, .bf16);
                        try dsp.qk(h.k, s, .{
                            .x = h.ctx_kv,
                            .qw = 0,
                            .kw = norms.k_ctx,
                            .q = 0,
                            .kc = c.k_loc.?.ptr,
                            .vc = c.v_loc.?.ptr,
                            .ld = @intCast(2 * KV),
                            .hq = 0,
                            .hk = @intCast(g.kv_heads),
                            .ring = @intCast(dspark.photon_local_ring),
                            .pos0 = @intCast(start + at),
                            .eps = 1e-6,
                            .theta = g.rope_theta,
                        }, count);
                        // 2) Assemble aligned C=8 chunks and commit to coarse INT8 KV pool
                        const row_b = H * 2;
                        const pend: usize = c.photon_pend_len;
                        const total = pend + count;
                        const n_full = total / dspark.photon_c;
                        const new_pend = total % dspark.photon_c;
                        if (n_full > 0) {
                            const take_from_fused = n_full * dspark.photon_c - pend;
                            if (pend > 0) {
                                try h.d.check(h.d.api.cuMemcpyDtoDAsync_v2(h.ph_x_chunks, c.photon_pend.?.ptr, pend * row_b, s.handle), "cuMemcpyDtoDAsync");
                            }
                            if (take_from_fused > 0) {
                                try h.d.check(h.d.api.cuMemcpyDtoDAsync_v2(h.ph_x_chunks + pend * row_b, fused_l, take_from_fused * row_b, s.handle), "cuMemcpyDtoDAsync");
                            }
                            try dsp.photonPool(h.k, s, h.ph_x_chunks, pw.pool_gate, pw.pool_bias, pw.pool_norm, h.ph_m, h.ph_mn, n_full, H, 1e-6);
                            try h.t.lane.matmulOut(s, h.ph_mn, H, n_full, pw.pool_down, h.ph_hid, .bf16, h.part);
                            try dsp.siluBf16(h.k, s, h.ph_hid, n_full * dspark.photon_pool_rank);
                            try h.t.lane.matmulOut(s, h.ph_hid, dspark.photon_pool_rank, n_full, pw.pool_up, h.ph_up, .f32, h.part);
                            try dsp.photonConv(h.k, s, h.ph_m, h.ph_up, pw.conv_w, c.photon_hist.?.ptr, h.ph_y, n_full, H);
                            try h.t.lane.matmulOut(s, h.ph_y, H, n_full, pw.ctx_kv_coarse, h.ctx_kv, .bf16, h.part);
                            try dsp.qkCoarseI8(h.k, s, .{
                                .x = h.ctx_kv,
                                .qw = 0,
                                .kw = pw.k_norm_coarse,
                                .q = 0,
                                .kc = c.k[layer].ptr,
                                .vc = c.v[layer].ptr,
                                .ld = @intCast(2 * KV),
                                .hq = 0,
                                .hk = @intCast(g.kv_heads),
                                .ring = @intCast(c.rings[layer]),
                                .pos0 = @intCast(c.photon_chunks),
                                .eps = 1e-6,
                                .theta = g.rope_theta,
                            }, n_full);
                            c.photon_chunks += n_full;
                            if (new_pend > 0) {
                                try h.d.check(h.d.api.cuMemcpyDtoDAsync_v2(c.photon_pend.?.ptr, fused_l + take_from_fused * row_b, new_pend * row_b, s.handle), "cuMemcpyDtoDAsync");
                            }
                            c.photon_pend_len = @intCast(new_pend);
                        } else if (count > 0) {
                            try h.d.check(h.d.api.cuMemcpyDtoDAsync_v2(c.photon_pend.?.ptr + pend * row_b, fused_l, count * row_b, s.handle), "cuMemcpyDtoDAsync");
                            c.photon_pend_len = @intCast(total);
                        }
                        continue;
                    }
                }
                try h.gemm(s, fused_l, count, p.ctx_kv, h.ctx_kv_tbl[layer], h.ctx_kv, .bf16);
                const qk_args: dsp.QkArgs = .{
                    .x = h.ctx_kv,
                    .qw = 0,
                    .kw = norms.k_ctx,
                    .q = 0,
                    .kc = c.k[layer].ptr,
                    .vc = c.v[layer].ptr,
                    .ld = @intCast(2 * KV),
                    .hq = 0,
                    .hk = @intCast(g.kv_heads),
                    .ring = @intCast(c.rings[layer]),
                    .pos0 = @intCast(start + at),
                    .eps = 1e-6,
                    .theta = g.rope_theta,
                };
                if (h.kv_i8 and !g.local[layer]) {
                    try dsp.qkI8(h.k, s, qk_args, count);
                } else {
                    try dsp.qk(h.k, s, qk_args, count);
                }
            }
        }
        c.from, c.end = .{ span.from, span.end };
    }

    pub fn draftMany(h: *Head, s: cuda.Stream, contexts: []const *dspark.Context, pending: []const u32, max_depth: usize, out: []u32) !void {
        const g = h.w.g;
        const n = contexts.len;
        if (n == 0 or n > max_streams or pending.len != n or out.len != n * T or max_depth == 0 or max_depth > dspark.depth)
            return error.DSparkHoldGeometry;
        const vocab = h.t.w.c.text.unpadded_vocab;
        const want_ph: ?usize = if (h.w.photon) |pw| pw.layer else null;
        var table: [max_streams]dsp.Stream = undefined;
        var ptable: [max_streams]dsp.PhotonStream = @splat(.{});
        var at: [max_streams * T][2]i32 = undefined;
        var walk: [max_streams * T]u32 = @splat(0);
        for (contexts, pending, 0..) |c, token, stream| {
            if (c.photon_layer != want_ph or (want_ph == null and c.kv_int8 != h.kv_i8) or c.end <= c.from or c.end + T > h.cap or c.end + T - c.from > c.global_ring or token >= h.t.w.c.text.vocab)
                return error.DSparkHoldGeometry;
            for (0..g.layers) |layer| if (c.rings[layer] != contexts[0].rings[layer]) return error.DSparkHoldGeometry;
            walk[stream * T] = token;
            const p: i32 = @intCast(c.end);
            table[stream] = .{ .frnn = c.newest.ptr, .p = p };
            for (0..g.layers) |layer| {
                if (want_ph != null and layer == want_ph.?) {
                    // Transient draft keys write to the exact BF16 local tail ring (144).
                    table[stream].kc[layer] = c.k_loc.?.ptr;
                    table[stream].vc[layer] = c.v_loc.?.ptr;
                    const split: u64 = if (c.end > dspark.photon_wloc)
                        @max(c.from, (c.end - dspark.photon_wloc) & ~@as(u64, dspark.photon_c - 1))
                    else
                        c.from;
                    const c_lo: u64 = (c.from + dspark.photon_c - 1) / dspark.photon_c;
                    const c_hi: u64 = @min(c.photon_chunks, split / dspark.photon_c);
                    table[stream].lo[layer] = @intCast(split);
                    ptable[stream] = .{
                        .kc_coarse = c.k[layer].ptr,
                        .vc_coarse = c.v[layer].ptr,
                        .kc_loc = c.k_loc.?.ptr,
                        .vc_loc = c.v_loc.?.ptr,
                        .c_lo = @intCast(c_lo),
                        .c_hi = @intCast(c_hi),
                        .l_lo = @intCast(split),
                        .p = p,
                    };
                } else {
                    const ring = c.rings[layer];
                    table[stream].kc[layer] = c.k[layer].ptr;
                    table[stream].vc[layer] = c.v[layer].ptr;
                    const window: u64 = if (g.local[layer]) g.window else ring;
                    table[stream].lo[layer] = @intCast(@max(c.from, c.end + T -| window));
                }
            }
            for (0..T) |row| at[stream * T + row] = .{ @intCast(stream), p + @as(i32, @intCast(row)) };
        }
        const cap_chunks = maxChunksFor(h.cap -| T, want_ph != null);
        var layer_maxc: [dspark.max_layers]usize = @splat(1);
        var max_layer_c: usize = 1;
        var photon_max_cc: usize = 0;
        for (0..g.layers) |layer| {
            if (want_ph != null and layer == want_ph.?) {
                var mc: usize = 0;
                for (ptable[0..n]) |item| {
                    if (item.c_hi > item.c_lo) {
                        mc = @max(mc, dsp.chunks(@intCast(item.c_lo), @intCast(item.c_hi - 1)));
                    }
                }
                photon_max_cc = if (mc == 0) 0 else chunkBucket(mc, cap_chunks -| 1);
                layer_maxc[layer] = photon_max_cc + 1;
            } else {
                var mc: usize = 1;
                for (table[0..n]) |item| mc = @max(mc, dsp.chunks(@intCast(item.lo[layer]), @intCast(item.p + T - 1)));
                layer_maxc[layer] = chunkBucket(mc, cap_chunks);
            }
            max_layer_c = @max(max_layer_c, layer_maxc[layer]);
        }
        try h.ensurePartials(n, max_layer_c);
        const Step = struct {
            h: *const Head, s: cuda.Stream, n: usize, max_depth: usize, vocab: usize,
            table: []const dsp.Stream, ptable: []const dsp.PhotonStream, at: []const [2]i32, walk: []const u32,
            rings: [dspark.max_layers]u32, layer_maxc: [dspark.max_layers]usize, photon_max_cc: usize, cap_chunks: usize,
            pub fn prepare(st: @This()) !void {
                try cuda.copy_source.enqueue(st.h.d, st.h.table, std.mem.sliceAsBytes(st.table), st.s);
                if (st.h.w.photon != null) try cuda.copy_source.enqueue(st.h.d, st.h.ph_table, std.mem.sliceAsBytes(st.ptable), st.s);
                try cuda.copy_source.enqueue(st.h.d, st.h.at, std.mem.sliceAsBytes(st.at), st.s);
                try cuda.copy_source.enqueue(st.h.d, st.h.walk, std.mem.sliceAsBytes(st.walk), st.s);
            }
            pub fn body(st: @This()) !void {
                const hh = st.h;
                const ss = st.s;
                const gg = hh.w.g;
                const HH = gg.hidden;
                const QQ = gg.query;
                const KVV = gg.kv;
                const II = gg.inter;
                for (0..st.n) |stream| {
                    if (hh.t.w.fitq) |*fw| {
                        try loop_fitq.forwardEmbed(hh.t.fitq_k.?, hh.glue, ss, fw.embed, hh.walk + stream * T * 4, hh.t.w.embed_norm, hh.x, hh.resid + stream * T * HH * 2, 1, HH, hh.t.w.c.text.eps);
                    } else {
                        try ops.embed(hh.glue, ss, hh.walk + stream * T * 4, 1, hh.t.w.embed, hh.t.w.embed_norm, hh.resid + stream * T * HH * 2, HH, hh.t.w.c.text.eps);
                    }
                    for (1..T) |row| try hh.d.check(hh.d.api.cuMemcpyDtoDAsync_v2(hh.resid + (stream * T + row) * HH * 2, hh.w.mask, HH * 2, ss.handle), "cuMemcpyDtoDAsync");
                }
                try dsp.addNorm(hh.k, ss, hh.resid, 0, 0, st.n * T * HH, hh.w.norms[0].input, hh.x, st.n * T, HH, 1e-6);
                const tab: dsp.Table = .{ .dev = hh.table, .host = st.table };
                const row_ids: dsp.Rows = .{ .dev = hh.at, .host = st.at };
                for (hh.w.proj[0..gg.layers], hh.w.norms[0..gg.layers], 0..) |p, norms, layer| {
                    try hh.gemm(ss, hh.x, st.n * T, p.qkv, hh.qkv_tbl[layer], hh.qkv, .bf16);
                    const partials_cap = hh.po_streams * hh.po_chunks;
                    if (hh.w.photon != null and layer == hh.w.photon.?.layer) {
                        const pw = hh.w.photon.?;
                        try dsp.qkMany(hh.k, ss, .{
                            .x = hh.qkv,
                            .qw = norms.q,
                            .kw = norms.k,
                            .q = hh.q,
                            .kc = 0,
                            .vc = 0,
                            .ld = @intCast(QQ + 2 * KVV),
                            .hq = @intCast(gg.q_heads),
                            .hk = @intCast(gg.kv_heads),
                            .ring = @intCast(dspark.photon_local_ring),
                            .pos0 = 0,
                            .eps = 1e-6,
                            .theta = gg.rope_theta,
                        }, tab, row_ids, layer);
                        try dsp.attendManyPhoton(hh.k, ss, .{
                            .q = hh.q,
                            .kc = 0,
                            .vc = 0,
                            .po = hh.po,
                            .pml = hh.pml,
                            .T = T,
                            .hq = @intCast(gg.q_heads),
                            .hk = @intCast(gg.kv_heads),
                            .ring = @intCast(st.rings[layer]),
                            .lo = 0,
                            .hi = 0,
                            .c0 = 0,
                            .scale = 1.0 / @sqrt(@as(f32, dsp.head_dim)),
                        }, .{ .dev = hh.ph_table, .host = st.ptable }, pw.beta_coarse, dspark.photon_local_ring, st.photon_max_cc, st.layer_maxc[layer], partials_cap, hh.att);
                    } else {
                        const use_i8 = hh.kv_i8 and !gg.local[layer];
                        const qk_args: dsp.QkArgs = .{
                            .x = hh.qkv,
                            .qw = norms.q,
                            .kw = norms.k,
                            .q = hh.q,
                            .kc = 0,
                            .vc = 0,
                            .ld = @intCast(QQ + 2 * KVV),
                            .hq = @intCast(gg.q_heads),
                            .hk = @intCast(gg.kv_heads),
                            .ring = @intCast(st.rings[layer]),
                            .pos0 = 0,
                            .eps = 1e-6,
                            .theta = gg.rope_theta,
                        };
                        if (use_i8) {
                            try dsp.qkManyI8(hh.k, ss, qk_args, tab, row_ids, layer);
                        } else {
                            try dsp.qkMany(hh.k, ss, qk_args, tab, row_ids, layer);
                        }
                        const attn_args: dsp.AttnArgs = .{
                            .q = hh.q,
                            .kc = 0,
                            .vc = 0,
                            .po = hh.po,
                            .pml = hh.pml,
                            .T = T,
                            .hq = @intCast(gg.q_heads),
                            .hk = @intCast(gg.kv_heads),
                            .ring = @intCast(st.rings[layer]),
                            .lo = 0,
                            .hi = 0,
                            .c0 = 0,
                            .scale = 1.0 / @sqrt(@as(f32, dsp.head_dim)),
                        };
                        if (use_i8) {
                            try dsp.attendManyI8(hh.k, ss, attn_args, tab, layer, st.layer_maxc[layer], partials_cap, hh.att);
                        } else {
                            try dsp.attendMany(hh.k, ss, attn_args, tab, layer, st.layer_maxc[layer], partials_cap, hh.att);
                        }
                    }
                    try hh.gemm(ss, hh.att, st.n * T, p.o, hh.o_tbl[layer], hh.y, .f32);
                    try dsp.addNorm(hh.k, ss, hh.resid, hh.y, 1, st.n * T * HH, norms.post, hh.x, st.n * T, HH, 1e-6);
                    try hh.gemm(ss, hh.x, st.n * T, p.gu, hh.gu_tbl[layer], hh.gu, .bf16);
                    try dsp.silu(hh.k, ss, hh.gu, hh.act, st.n * T, II);
                    try hh.gemm(ss, hh.act, st.n * T, p.down, hh.down_tbl[layer], hh.y, .f32);
                    try dsp.addNorm(hh.k, ss, hh.resid, hh.y, 1, st.n * T * HH, if (layer + 1 < gg.layers) hh.w.norms[layer + 1].input else hh.w.norm, hh.x, st.n * T, HH, 1e-6);
                }
                try dsp.ctxMany(hh.k, ss, hh.x + HH * 2, T * HH, hh.table, hh.w.rnn, hh.w.rnn_b, hh.context, st.n, T - 1, HH, R);
                try hh.d.check(hh.d.api.cuMemsetD8Async(hh.state, 0, st.n * R * 2, ss.handle), "cuMemsetD8Async");
                for (0..st.max_depth) |step| {
                    try dsp.rnnManyFast(hh.k, ss, hh.context + step * 3 * R * 4, (T - 1) * 3 * R, hh.w.rnn, hh.w.markov, hh.walk, T, step, hh.state, hh.rnn_raw, hh.latent, st.n, R, HH);
                    try dsp.miniHidden(hh.k, ss, hh.x + (step + 1) * HH * 2, T * HH, hh.latent, hh.w.hidden_w, hh.w.hidden_b, hh.hidden, st.n, HH, R);
                    const hv_len = hh.w.hot_vocab_len;
                    const pick_vocab = if (hh.unembed_tbl != null and hv_len != 0) hv_len else st.vocab;
                    if (hh.unembed_tbl) |utbl| {
                        const du_ld = if (hv_len != 0) hv_len else hh.t.w.c.text.vocab;
                        try hh.fitq_kit.?.run(ss, hh.t.fitq_k.?, hh.fitq_kit.?.at(utbl), hh.hidden, @intCast(st.n));
                        try dsp.pickManyBf16(hh.k, ss, hh.logits_bf16, du_ld, pick_vocab, pick_vocab, 0, hh.table, step, hh.pick_part, hh.picks, st.n);
                    } else {
                        if (hh.t.w.fitq) |*fw| {
                            try loop_fitq.forwardUnembed(hh.t.fitq_k.?, hh.glue, hh.t.loop_k.?, ss, hh.t.fitq_s.?, fw.unembed, hh.hidden, hh.logits, st.n, hh.t.w.c.text.vocab, st.vocab, HH);
                        } else {
                            try hh.t.lane.matmulOut(ss, hh.hidden, hh.t.unembed.?.k, st.n, hh.t.unembed.?, hh.logits, .f32, hh.part);
                        }
                        try dsp.pickMany(hh.k, ss, hh.logits, pick_vocab, pick_vocab, 0, hh.table, step, hh.picks, st.n);
                    }
                    if (hh.unembed_tbl != null and hh.w.hot_vocab != 0) {
                        try dsp.pickRowsMap(hh.k, ss, hh.picks, 1, st.n, hh.walk, T, step, hh.w.hot_vocab);
                    } else {
                        try dsp.pickRows(hh.k, ss, hh.picks, 1, st.n, hh.walk, T, step);
                    }
                }
            }
        };
        const step_obj: Step = .{
            .h = h, .s = s, .n = n, .max_depth = max_depth, .vocab = vocab,
            .table = table[0..n], .ptable = ptable[0..n], .at = at[0 .. n * T], .walk = walk[0 .. n * T],
            .rings = contexts[0].rings, .layer_maxc = layer_maxc, .photon_max_cc = photon_max_cc, .cap_chunks = cap_chunks,
        };
        var ran = false;
        if (@import("loop_engine.zig").decodeGraphOn()) {
            try h.graphs.begin(h.gpa, .draft);
            try h.graphs.word(n);
            try h.graphs.word(max_depth);
            try h.graphs.word(@intFromBool(h.kv_i8));
            try h.graphs.word(photon_max_cc);
            for (0..g.layers) |layer| {
                try h.graphs.word(contexts[0].rings[layer]);
                try h.graphs.word(layer_maxc[layer]);
            }
            ran = try h.graphs.run(s, step_obj);
        }
        if (!ran) {
            try step_obj.prepare();
            try step_obj.body();
        }
        try s.synchronize();
        try (DeviceBuffer{ .d = h.d, .ptr = h.walk, .len = n * T * 4, .borrowed = true }).download(0, std.mem.sliceAsBytes(out));
    }
};
