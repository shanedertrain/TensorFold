//! Llama/Nanbeige4.3-33B DFlash2 drafter on CUDA: FITQ/BF16 weights, CUDA graphs, variable-K.
const std = @import("std");
const cuda = @import("cuda");
const env = @import("sys").environment;
const lanes = @import("lanes");
const dense = @import("cuda_dense");
const recipe = @import("cuda_recipe.zig");
const dc = @import("dflash2_config.zig");
const dw = @import("cuda_dflash2_weights.zig");
const dk = @import("cuda_dflash2_kernels.zig");

const dr = lanes.drafter;
const Stream = lanes.Stream;
const DeviceBuffer = cuda.DeviceBuffer;
const Target = dense.backend.Dense(recipe);

pub const max_blocks: usize = 8;
pub const absorb_most: usize = 512;
const max_attn_z: usize = 32;

const draft_prior = [_]f64{ 0.78, 0.70, 0.64, 0.58, 0.52, 0.46, 0.40 };
const GraphKind = enum(u64) { block = 1 };
const GraphCache = cuda.step_graph.Cache(GraphKind, "llama_dflash2");

fn graphOn() bool {
    return env.read(bool, "TF_DENSE_DECODE_GRAPH", true) catch true;
}

/// One stream's 3-layer DFlash2 KV context and currently held draft tokens.
const Lane = struct {
    kv: DeviceBuffer, // [layers][2 (K, V)][capacity][kv_heads][128] bf16
    capacity: usize,
    end: u64 = 0, // absorbed target positions [0, end)
    held: [16]u32 = @splat(0),
    held_len: u32 = 0,
};

pub const Block = struct { lane: *Lane, pending: u32, anchor: u64, depth: u32 };

const Scratch = struct {
    inv: u64,
    ids: u64,
    pos: u64,
    anchors: u64,
    ctx_lens: u64,
    k_ptrs: u64, // [layers][max_blocks]u64
    v_ptrs: u64, // [layers][max_blocks]u64
    fcx: u64,
    hctx: u64,
    ck: u64,
    cv: u64,
    resid: u64,
    x: u64,
    xc: u64,
    y: u64,
    dyn: u64,
    q_raw: u64,
    q: u64,
    kb: u64,
    vb: u64,
    att: u64,
    po: u64,
    pm: u64,
    pl: u64,
    gate: u64,
    up: u64,
    act: u64,
    logits: u64,
    hid: u64,
    pv: u64,
    pi: u64,
    top_v: u64,
    top_i: u64,
    out_ids: u64,
    part: u64,
};

pub const Drafter = struct {
    gpa: std.mem.Allocator,
    io: std.Io,
    d: *const cuda.Driver,
    s: cuda.Stream,
    target: *Target,
    c: dc.Config,
    w: dw.Weights,
    k: dk.Kernels,
    graphs: GraphCache = .{},
    lanes: std.AutoHashMapUnmanaged(*Stream, *Lane) = .empty,
    buffers: std.ArrayList(DeviceBuffer) = .empty,
    x: Scratch = undefined,
    part_bytes: usize = 0,
    block_ms: f64 = 0,
    step_ms: f64 = 0,

    /// Open a DFlash2 drafter (BF16 or FITQ).
    pub fn init(gpa: std.mem.Allocator, io: std.Io, target: *Target, dir: []const u8) !*Drafter {
        const g = target.m.g;
        const c = try dc.Config.read(gpa, io, dir);
        try c.admitTarget(g.hidden, g.vocab, g.layers);
        const x = try gpa.create(Drafter);
        errdefer gpa.destroy(x);
        x.* = .{
            .gpa = gpa,
            .io = io,
            .d = target.d,
            .s = target.e.s,
            .target = target,
            .c = c,
            .w = undefined,
            .k = undefined,
        };
        x.k = try dk.Kernels.load(x.d);
        errdefer x.k.deinit();
        const block_rows: u32 = @intCast(max_blocks * c.block);
        const kit_cap: u32 = @intCast(@max(max_blocks * c.block, absorb_most));
        x.w = try dw.load(gpa, io, x.d, x.s, &target.e.own.fitq, dir, c, target.e.w.fitq_target, block_rows, kit_cap);
        errdefer x.w.deinit();
        errdefer {
            x.graphs.clear();
            for (x.buffers.items) |*b| b.free();
            x.buffers.deinit(gpa);
        }
        try x.allocScratch();
        try target.setTaps(c.tapList());
        try x.warm();
        std.log.info("llama CUDA DFlash2: loaded {s} ({d} layers, block={d}, coded={d}, graphs={d}, block_ms={d:.2})", .{
            dir, c.layers, c.block, x.w.coded_count, @intFromBool(graphOn()), x.block_ms,
        });
        return x;
    }

    pub fn headVocab(x: *const Drafter) usize {
        return x.c.vocab;
    }

    fn alloc(x: *Drafter, bytes: usize) !u64 {
        const b = try DeviceBuffer.alloc(x.d, @max(bytes, 256));
        errdefer {
            var tmp = b;
            tmp.free();
        }
        try x.buffers.append(x.gpa, b);
        return b.ptr;
    }

    fn allocScratch(x: *Drafter) !void {
        const c = x.c;
        const h = c.hidden;
        const qw = c.queryWidth();
        const kvw = c.kvWidth();
        const rows_most = max_blocks * c.block;
        const n1_most = max_blocks * (c.block - 1);
        const kv_rows = @max(rows_most, absorb_most);
        const hv = x.headVocab();
        const chunks = (hv + dk.topk_chunk_cols - 1) / dk.topk_chunk_cols;
        x.part_bytes = if (x.w.has_exact) dw.maxPartBytes(&x.target.e.k.lane, c, rows_most, absorb_most) else 256;

        x.x = .{
            .inv = try x.alloc((c.head_dim / 2) * 4),
            .ids = try x.alloc(rows_most * 4),
            .pos = try x.alloc(rows_most * 4),
            .anchors = try x.alloc(max_blocks * 4),
            .ctx_lens = try x.alloc(max_blocks * 4),
            .k_ptrs = try x.alloc(c.layers * max_blocks * 8),
            .v_ptrs = try x.alloc(c.layers * max_blocks * 8),
            .fcx = try x.alloc(absorb_most * h * 2),
            .hctx = try x.alloc(absorb_most * h * 2),
            .ck = try x.alloc(kv_rows * kvw * 2),
            .cv = try x.alloc(kv_rows * kvw * 2),
            .resid = try x.alloc(rows_most * h * 2),
            .x = try x.alloc(rows_most * h * 2),
            .xc = try x.alloc(rows_most * h * 2),
            .y = try x.alloc(rows_most * h * 2),
            .dyn = try x.alloc(rows_most * c.convProjWidth() * 2),
            .q_raw = try x.alloc(rows_most * qw * 2),
            .q = try x.alloc(rows_most * qw * 2),
            .kb = try x.alloc(rows_most * kvw * 2),
            .vb = try x.alloc(rows_most * kvw * 2),
            .att = try x.alloc(rows_most * qw * 2),
            .po = try x.alloc(rows_most * c.heads * max_attn_z * c.head_dim * 4),
            .pm = try x.alloc(rows_most * c.heads * max_attn_z * 4),
            .pl = try x.alloc(rows_most * c.heads * max_attn_z * 4),
            .gate = try x.alloc(rows_most * c.intermediate * 2),
            .up = try x.alloc(rows_most * c.intermediate * 2),
            .act = try x.alloc(rows_most * c.intermediate * 2),
            .logits = try x.alloc(n1_most * hv * 2),
            .hid = try x.alloc(n1_most * c.sel_rank * 2),
            .pv = try x.alloc(n1_most * chunks * dk.topk_width * 4),
            .pi = try x.alloc(n1_most * chunks * dk.topk_width * 4),
            .top_v = try x.alloc(n1_most * dk.topk_width * 4),
            .top_i = try x.alloc(n1_most * dk.topk_width * 4),
            .out_ids = try x.alloc(n1_most * 4),
            .part = try x.alloc(x.part_bytes),
        };
        var inv: [64]f32 = undefined;
        c.inverseFrequencies(&inv);
        try dense.model.put(x.d, x.s, x.x.inv, std.mem.sliceAsBytes(&inv));
        try x.s.synchronize();
    }

    pub fn deinit(x: *Drafter) void {
        x.s.synchronize() catch {};
        x.graphs.clear();
        var it = x.lanes.valueIterator();
        while (it.next()) |l| x.dropLane(l.*);
        x.lanes.deinit(x.gpa);
        for (x.buffers.items) |*b| b.free();
        x.buffers.deinit(x.gpa);
        x.w.deinit();
        x.k.deinit();
        x.gpa.destroy(x);
    }

    pub fn drafter(x: *Drafter) dr.Drafter {
        return .{
            .kind = "DFlash2",
            .ptr = x,
            .vtable = &.{
                .taps = tapsFn,
                .facts = factsFn,
                .open = openFn,
                .absorb = absorbFn,
                .hold = holdFn,
                .held = heldFn,
                .release = releaseFn,
            },
        };
    }

    fn cast(ptr: *anyopaque) *Drafter {
        return @ptrCast(@alignCast(ptr));
    }

    fn tapsFn(ptr: *anyopaque) []const u32 {
        return cast(ptr).c.tapList();
    }

    fn rowBytes(x: *const Drafter) usize {
        return x.c.layers * 2 * x.c.kvWidth() * 2;
    }

    fn cacheCap(x: *const Drafter, max_tokens: usize) usize {
        if (x.c.window > 0) return x.c.window;
        return @min(x.target.m.context, (max_tokens + 2 * x.c.block + 63) / 64 * 64);
    }

    fn cachePtr(x: *const Drafter, l: *const Lane, layer: usize, is_val: bool) u64 {
        const stride = l.capacity * x.c.kvWidth() * 2;
        return l.kv.ptr + (2 * layer + @intFromBool(is_val)) * stride;
    }

    fn factsFn(ptr: *anyopaque) dr.Facts {
        const x = cast(ptr);
        const cap = if (x.c.window > 0) x.c.window else x.target.m.context;
        const sb = x.rowBytes() * cap;
        return .{
            .fixed_block = true,
            .depth = @intCast(x.c.block - 1),
            .step_ms = x.step_ms,
            .prior = &draft_prior,
            .plain_guard = false,
            .batched = true,
            .draft_kv = .{ .bytes = sb, .dtype = .bf16, .scope = .stream_limit },
            .stream_bytes = sb,
        };
    }

    fn newLane(x: *Drafter, capacity: usize) !*Lane {
        const l = try x.gpa.create(Lane);
        errdefer x.gpa.destroy(l);
        l.* = .{ .kv = try DeviceBuffer.alloc(x.d, x.rowBytes() * capacity), .capacity = capacity };
        return l;
    }

    fn dropLane(x: *Drafter, l: *Lane) void {
        l.kv.free();
        x.gpa.destroy(l);
    }

    fn openFn(ptr: *anyopaque, s: *Stream) anyerror!void {
        const x = cast(ptr);
        if (x.lanes.contains(s)) return error.DraftStreamOpen;
        const l = try x.newLane(x.cacheCap(s.prompt_len + s.max_new));
        errdefer x.dropLane(l);
        try x.lanes.put(x.gpa, s, l);
    }

    fn releaseFn(ptr: *anyopaque, s: *Stream) void {
        const x = cast(ptr);
        if (x.lanes.fetchRemove(s)) |e| {
            x.s.synchronize() catch {};
            x.dropLane(e.value);
        }
    }

    fn heldFn(ptr: *anyopaque, streams: []const *Stream, out: []const []u32) anyerror!void {
        const x = cast(ptr);
        for (streams, out) |s, o| {
            const l = x.lanes.get(s) orelse return error.DraftStreamUnknown;
            if (o.len > l.held_len) return error.DraftHeldFewer;
            @memcpy(o, l.held[0..o.len]);
        }
    }

    fn proj(x: *const Drafter, lin: dw.Linear, tab: ?usize, in: u64, out: u64, rows: usize) !void {
        switch (lin) {
            .exact => |w| {
                if (x.target.e.k.lane.partBytes(rows, w) > x.part_bytes) return error.LanePartTooSmall;
                try x.target.e.k.lane.matmul(x.s, in, w.k, rows, w, out, x.x.part);
            },
            .coded => {
                const kit = if (x.w.fitq_kit) |*k| k else return error.MissingFitqScratch;
                const idx = tab orelse return error.MissingFitqScratch;
                try kit.runInto(x.s, &x.target.e.own.fitq, kit.at(idx), in, &.{out}, null, @intCast(rows));
            },
        }
    }

    fn projGroup(x: *const Drafter, tab: usize, in: u64, outs: []const u64, rows: usize) !void {
        const kit = if (x.w.fitq_kit) |*k| k else return error.MissingFitqScratch;
        try kit.runInto(x.s, &x.target.e.own.fitq, kit.at(tab), in, outs, null, @intCast(rows));
    }

    fn embedTarget(x: *const Drafter, ids: u64, out: u64, rows: usize) !void {
        switch (x.target.e.w.embed) {
            .exact => |ptr| try x.target.e.k.embed.bf16(x.s, ids, ptr, out, rows, x.c.hidden),
            .int8row => |ir| try x.target.e.k.embed.int8RowCopies(x.s, ids, ir.u8_ptr, ir.scale_ptr, out, rows, x.c.hidden, 1),
        }
    }

    fn headTarget(x: *const Drafter, in: u64, out: u64, rows: usize) !void {
        switch (x.target.e.w.head) {
            .exact => |w| {
                if (x.target.e.k.lane.partBytes(rows, w) > x.target.m.part_bytes) return error.LanePartTooSmall;
                try x.target.e.k.lane.matmul(x.s, in, w.k, rows, w, out, x.target.m.s.part);
            },
            .coded => {
                const kit = if (x.target.e.w.fitq_kit) |*k| k else return error.MissingFitqScratch;
                const tab = x.target.e.w.head_tab orelse return error.MissingFitqScratch;
                try kit.runInto(x.s, &x.target.e.own.fitq, kit.at(tab), in, &.{out}, null, @intCast(rows));
            },
        }
    }

    /// Absorb `n` packed target tap rows [p0, p0 + n) into lane `l`'s 3-layer KV cache.
    fn absorbRows(x: *Drafter, l: *Lane, src: u64, n: usize, p0: u64) !void {
        const c = x.c;
        const s = x.x;
        try x.proj(x.w.fc, x.w.fc_tab, src, s.fcx, n);
        try x.k.rms(x.s, s.fcx, 0, x.w.hidden_norm, s.hctx, n, c.hidden, c.eps);
        for (x.w.layers, 0..) |ly, i| {
            if (ly.kv_tab) |kt| {
                try x.projGroup(kt, s.hctx, &.{ s.ck, s.cv }, n);
            } else {
                try x.proj(ly.k, ly.k_tab, s.hctx, s.ck, n);
                try x.proj(ly.v, ly.v_tab, s.hctx, s.cv, n);
            }
            try x.k.ctxKv(x.s, s.ck, s.cv, ly.k_norm, s.inv, x.cachePtr(l, i, false), x.cachePtr(l, i, true), n, @intCast(p0), c.kv_heads, l.capacity, c.window, c.eps);
        }
    }

    fn absorbFn(ptr: *anyopaque, items: []const dr.Absorb) anyerror!void {
        const x = cast(ptr);
        const c = x.c;
        const expect_rb = c.tap_count * c.hidden * 2;
        for (items) |it| {
            const l = x.lanes.get(it.stream) orelse return error.DraftStreamUnknown;
            const f = it.features;
            if (f.space != .device or f.dtype != .bf16 or f.row_bytes != expect_rb) return error.DraftFeaturesUnsupported;
            if (it.rows != null) return error.DraftTreesUnsupported;
            if (it.start > l.end) return error.DraftContextGap;
            if (c.window == 0 and it.start + f.rows > l.capacity) return error.DraftContextGap;
            var at: usize = 0;
            while (at < f.rows) : (at += absorb_most) {
                const n = @min(absorb_most, f.rows - at);
                try x.absorbRows(l, f.buffer + f.offset + at * f.row_bytes, n, it.start + at);
            }
            l.end = it.start + f.rows;
            l.held_len = 0;
        }
    }

    fn splitZ(total_keys: usize) usize {
        if (total_keys <= 256) return 1;
        var z: usize = 1;
        while (z < max_attn_z and z * 128 < total_keys) z <<= 1;
        return z;
    }

    const Step = struct {
        x: *Drafter,
        bs: []const Block,
        out_slots: usize,
        z: usize,

        pub fn prepare(st: Step) !void {
            const x = st.x;
            const c = x.c;
            const s = x.x;
            const B = c.block;
            const S = st.bs.len;
            const rows = S * B;
            var ids: [max_blocks * 16]i32 = undefined;
            var pos: [max_blocks * 16]i32 = undefined;
            var anchors: [max_blocks]i32 = undefined;
            var ctx_lens: [max_blocks]i32 = undefined;
            var k_ptrs: [dc.max_layers * max_blocks]u64 = @splat(0);
            var v_ptrs: [dc.max_layers * max_blocks]u64 = @splat(0);
            for (st.bs, 0..) |b, j| {
                anchors[j] = @intCast(b.pending);
                ctx_lens[j] = @intCast(b.anchor);
                for (0..B) |t| {
                    ids[j * B + t] = @intCast(if (t == 0) b.pending else c.mask_id);
                    pos[j * B + t] = @intCast(b.anchor + t);
                }
            }
            for (0..c.layers) |i| {
                for (st.bs, 0..) |b, j| {
                    k_ptrs[i * max_blocks + j] = x.cachePtr(b.lane, i, false);
                    v_ptrs[i * max_blocks + j] = x.cachePtr(b.lane, i, true);
                }
            }
            try dense.model.put(x.d, x.s, s.ids, std.mem.sliceAsBytes(ids[0..rows]));
            try dense.model.put(x.d, x.s, s.pos, std.mem.sliceAsBytes(pos[0..rows]));
            try dense.model.put(x.d, x.s, s.anchors, std.mem.sliceAsBytes(anchors[0..S]));
            try dense.model.put(x.d, x.s, s.ctx_lens, std.mem.sliceAsBytes(ctx_lens[0..S]));
            try dense.model.put(x.d, x.s, s.k_ptrs, std.mem.sliceAsBytes(k_ptrs[0 .. c.layers * max_blocks]));
            try dense.model.put(x.d, x.s, s.v_ptrs, std.mem.sliceAsBytes(v_ptrs[0 .. c.layers * max_blocks]));
        }

        pub fn body(st: Step) !void {
            const x = st.x;
            const c = x.c;
            const s = x.x;
            const B = c.block;
            const S = st.bs.len;
            const rows = S * B;
            const n1 = S * st.out_slots;
            const h = c.hidden;

            try x.embedTarget(s.ids, s.resid, rows);
            for (x.w.layers, 0..) |ly, i| {
                try x.k.rms(x.s, s.resid, 0, ly.in_norm, s.x, rows, h, c.eps);
                try x.proj(ly.aconv_proj, ly.aconv_tab, s.x, s.dyn, rows);
                try x.k.conv(x.s, s.x, s.dyn, ly.aconv_base, s.xc, rows, B, h, c.conv_g, 0, false);
                if (ly.qkv_tab) |qt| {
                    try x.projGroup(qt, s.xc, &.{ s.q_raw, s.ck, s.cv }, rows);
                } else {
                    try x.proj(ly.q, ly.q_tab, s.xc, s.q_raw, rows);
                    try x.proj(ly.k, ly.k_tab, s.xc, s.ck, rows);
                    try x.proj(ly.v, ly.v_tab, s.xc, s.cv, rows);
                }
                try x.k.blockQkv(x.s, s.q_raw, s.ck, s.cv, ly.q_norm, ly.k_norm, s.inv, s.pos, s.q, s.kb, s.vb, rows, c.heads, c.kv_heads, c.eps);
                const kp = s.k_ptrs + i * max_blocks * 8;
                const vp = s.v_ptrs + i * max_blocks * 8;
                try x.k.attn(x.s, s.q, s.kb, s.vb, kp, vp, s.ctx_lens, S, B, c.heads, c.kv_heads, st.z, c.window, c.scale(), s.att, s.po, s.pm, s.pl);
                try x.proj(ly.o, ly.o_tab, s.att, s.y, rows);
                try x.k.conv(x.s, s.y, s.dyn, ly.aconv_base, s.resid, rows, B, h, c.conv_g, 1, true);

                try x.k.rms(x.s, s.resid, 0, ly.post_norm, s.x, rows, h, c.eps);
                try x.proj(ly.mconv_proj, ly.mconv_tab, s.x, s.dyn, rows);
                try x.k.conv(x.s, s.x, s.dyn, ly.mconv_base, s.xc, rows, B, h, c.conv_g, 0, false);
                if (ly.gu_tab) |gt| {
                    try x.projGroup(gt, s.xc, &.{ s.gate, s.up }, rows);
                } else {
                    try x.proj(ly.gate, ly.gate_tab, s.xc, s.gate, rows);
                    try x.proj(ly.up, ly.up_tab, s.xc, s.up, rows);
                }
                try x.k.swiglu(x.s, s.gate, s.up, s.act, rows * c.intermediate);
                try x.proj(ly.down, ly.down_tab, s.act, s.y, rows);
                try x.k.conv(x.s, s.y, s.dyn, ly.mconv_base, s.resid, rows, B, h, c.conv_g, 1, true);
            }
            try x.k.rms(x.s, s.resid, 0, x.w.norm, s.x, rows, h, c.eps);
            const row_b = h * 2;
            for (0..S) |j| {
                const src_off = (j * B + 1) * row_b;
                const dst_off = j * st.out_slots * row_b;
                try x.d.check(x.d.api.cuMemcpyDtoDAsync_v2(s.xc + dst_off, s.x + src_off, st.out_slots * row_b, x.s.handle), "cuMemcpyDtoDAsync");
            }
            try x.headTarget(s.xc, s.logits, n1);
            try x.proj(x.w.hidden_proj, x.w.hidden_proj_tab, s.xc, s.hid, n1);
            try x.k.topk32(x.s, s.logits, n1, x.headVocab(), 0, s.pv, s.pi, s.top_v, s.top_i);
            try x.k.walk32(x.s, s.top_v, s.top_i, s.hid, x.w.pred_cb, x.w.succ_cb, s.anchors, s.out_ids, S, st.out_slots, c.sel_rank, c.sel_top_k, c.vocab, c.out_mult);
        }
    };

    /// Run `bs.len` (<= max_blocks) DFlash2 proposal blocks, compacting only `max_depth` prediction rows.
    pub fn runBlocks(x: *Drafter, bs: []const Block, out_host: []i32) !usize {
        const c = x.c;
        const B = c.block;
        const S = bs.len;
        var out_slots: usize = 1;
        var max_keys: usize = B;
        for (bs) |b| {
            out_slots = @max(out_slots, @min(@as(usize, b.depth), B - 1));
            const eff_ctx = if (c.window > 0) @min(@as(usize, @intCast(b.anchor)), c.window) else @as(usize, @intCast(b.anchor));
            max_keys = @max(max_keys, eff_ctx + B);
        }
        const z = splitZ(max_keys);
        const step: Step = .{ .x = x, .bs = bs, .out_slots = out_slots, .z = z };
        var ran = false;
        if (graphOn()) {
            try x.graphs.begin(x.gpa, .block);
            try x.graphs.word(@intCast(S));
            try x.graphs.word(@intCast(out_slots));
            try x.graphs.word(@intCast(z));
            try x.graphs.word(@intCast(x.headVocab()));
            ran = try x.graphs.run(x.s, step);
        }
        if (!ran) {
            try step.prepare();
            try step.body();
        }
        const n1 = S * out_slots;
        try x.s.synchronize();
        try cuda.memory.download(x.d, x.x.out_ids, std.mem.sliceAsBytes(out_host[0..n1]));
        return out_slots;
    }

    fn holdFn(ptr: *anyopaque, items: []const dr.Hold) anyerror!void {
        const x = cast(ptr);
        const slots = x.c.block - 1;
        var at: usize = 0;
        while (at < items.len) {
            var bs: [max_blocks]Block = undefined;
            var n: usize = 0;
            while (at < items.len and n < max_blocks) : (at += 1) {
                const it = items[at];
                const l = x.lanes.get(it.stream) orelse return error.DraftStreamUnknown;
                if (it.depth == 0 or it.depth > slots or it.position == 0) return error.DraftDepth;
                if (it.lanes != null) return error.DraftTreesUnsupported;
                const anchor = it.position - 1;
                if (l.end != anchor) return error.DraftContextGap;
                bs[n] = .{ .lane = l, .pending = it.pending, .anchor = anchor, .depth = it.depth };
                n += 1;
            }
            var got: [max_blocks * 16]i32 = undefined;
            const stride = try x.runBlocks(bs[0..n], &got);
            for (bs[0..n], 0..) |b, j| {
                for (0..b.depth) |i| {
                    const tok = got[j * stride + i];
                    if (tok < 0 or tok >= @as(i32, @intCast(x.c.vocab))) return error.DraftNonfinite;
                    b.lane.held[i] = @intCast(tok);
                }
                b.lane.held_len = b.depth;
            }
        }
    }

    fn warm(x: *Drafter) !void {
        const l = try x.newLane(64);
        defer x.dropLane(l);
        var got: [16]i32 = undefined;
        var best: f64 = std.math.inf(f64);
        for (0..4) |i| {
            const t0 = std.Io.Clock.awake.now(x.io);
            _ = try x.runBlocks(&.{.{ .lane = l, .pending = 1, .anchor = 0, .depth = @intCast(x.c.block - 1) }}, &got);
            const ms = @as(f64, @floatFromInt(t0.durationTo(std.Io.Clock.awake.now(x.io)).toNanoseconds())) / 1e6;
            if (i >= 2) best = @min(best, ms);
        }
        x.block_ms = best;
        x.step_ms = best / @as(f64, @floatFromInt(x.c.block - 1));
    }

    pub fn explain(err: anyerror) ?[]const u8 {
        return switch (err) {
            error.NotDFlash2 => "--drafter: Llama on CUDA takes a DFlash2DraftModel checkpoint (e.g. Nanbeige4.3-33B-DFlash2)",
            error.BadDFlash2Config => "--drafter: this DFlash2 config.json is malformed or missing required fields",
            error.UnsupportedDFlash2Shape => "--drafter: this DFlash2 geometry or attention layout is unsupported on CUDA",
            error.DFlash2TargetMismatch => "--drafter: this DFlash2 drafter does not match the served Llama checkpoint's width, vocab, or layer count",
            error.UnusedDFlash2Tensors => "--drafter: this DFlash2 checkpoint contains unexpected tensors",
            error.DrafterFolderAmbiguous => "--drafter: drafter folder holds both model.fitq and model.safetensors",
            error.DrafterFitqPartial => "--drafter: drafter model.fitq is a partial layer file, not a complete drafter",
            error.DrafterTargetMismatch => "--drafter: FITQ drafter does not pair with the served FITQ target's weights_sha256",
            else => null,
        };
    }
};
