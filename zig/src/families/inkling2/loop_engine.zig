//! One-rank, text-only Inkling 2 Mini: the complete 48-visit CUDA forward.
const std = @import("std");
const cuda = @import("cuda");
const env = @import("sys").environment;
const config = @import("config.zig");
const loop = @import("loop.zig");
const weights_ = @import("loop_weights.zig");
const ops = @import("ops.zig");
const attention = @import("kernels.zig");
const modelopt = @import("modelopt.zig");
const loop_math = @import("loop_math_cuda.zig");
const round = @import("loop_round.zig");
const dspark = @import("dspark.zig");
const dflash2_ops = @import("dflash2_ops.zig");
const loop_fitq = @import("loop_fitq.zig");
const fitq_fuse = @import("loop_fitq_fuse.zig");
const loop_snapshot = @import("loop_snapshot.zig");
const loop_slots = @import("loop_slots.zig");

const GraphKind = enum(u64) { decode = 1, window = 2, batch = 3 };

/// One stream's segment inside a multi-stream batched forward call.
pub const BatchSeg = struct { slot: usize, tokens: []const u32, p0: usize };

pub const prompt_rows: usize = loop.max_prompt_rows;
pub const window_rows: usize = 16;
/// A shared forward's rows at most: several streams' windows in one pass (loop_round.zig).
pub const round_rows: usize = 128;

pub fn loopOptOn() bool {
    return true;
}

pub fn decodeGraphOn() bool {
    return env.read(bool, "TF_INKLING2_DECODE_GRAPH", true) catch true;
}

pub fn tpGraphOn() bool {
    return env.read(bool, "TF_INKLING2_TP_GRAPH", true) catch true;
}

pub fn p3OptOn() bool {
    return true;
}

pub fn p4OptOn() bool {
    return true;
}

pub fn longctxOptOn() bool {
    return true;
}

pub fn p5OptOn() bool {
    return true;
}

/// Coarse power-of-two bucket for global chunk stride so decode CUDA graphs do not thrash every 16K tokens.
pub fn globalStrideBucket(raw: u32, cap: u32) u32 {
    const b: u32 = if (raw <= 1) 1 else if (raw <= 2) 2 else if (raw <= 4) 4 else if (raw <= 8) 8 else if (raw <= 16) 16 else if (raw <= 32) 32 else 64;
    return @min(b, cap);
}

pub const Kernels = struct {
    glue: ops.Kernels,
    attn: attention.Kernels,
    moe: modelopt.Kernels,
    loop: loop_math.Kernels,
    sample_mod: cuda.Module,
    draws: cuda.sample.Draws,
    tfq3: ?cuda.tfq3.Kernels = null,
    draft: ?dspark.Kernels = null,
    dflash2: ?dflash2_ops.Kernels = null,
    fitq: ?loop_fitq.Kernels = null,

    pub fn hasDraftKernels(k: *const Kernels) bool {
        return k.draft != null or k.dflash2 != null;
    }

    pub fn captureTap(k: *const Kernels, s: cuda.Stream, src: u64, dst: u64, rows: usize, channel: usize, taps_n: usize, h: usize) !void {
        if (k.draft) |*dk| return @import("dspark_ops.zig").tapN(dk, s, src, dst, rows, channel, taps_n, h);
        if (k.dflash2) |*dfk| return dflash2_ops.miniTap(dfk, s, src, dst, rows, channel, h);
        return error.DSparkKernelsMissing;
    }

    pub fn load(ctx: *const cuda.Context) !Kernels {
        return loadWith(ctx, false, false, 0, 0, 0);
    }

    pub fn loadWith(ctx: *const cuda.Context, has_tfq3: bool, with_fitq: bool, hidden: usize, topk: usize, expert_inter: usize) !Kernels {
        const d = ctx.d;
        var glue = try ops.Kernels.load(d);
        errdefer glue.unload();
        var attn = try attention.Kernels.load(d);
        errdefer attn.unload();
        const sms: usize = @intCast(try ctx.attribute(.multiprocessor_count));
        var moe = try modelopt.Kernels.load(d, sms);
        errdefer moe.unload();
        var lm = try loop_math.Kernels.load(d);
        errdefer lm.unload();
        var sample_mod = try cuda.Module.load(d, cuda.kernels.sample);
        errdefer sample_mod.unload();
        var tfq3: ?cuda.tfq3.Kernels = null;
        errdefer if (tfq3) |*tk| tk.unload();
        if (has_tfq3) {
            var tk = try cuda.tfq3.Kernels.load(d);
            errdefer tk.unload();
            try tk.reserve(256 * hidden, 0, 256 * topk * expert_inter);
            tfq3 = tk;
        }
        var fitq_k: ?loop_fitq.Kernels = if (with_fitq) try loop_fitq.Kernels.load(d) else null;
        errdefer if (fitq_k) |*fk| fk.unload();
        return .{ .glue = glue, .attn = attn, .moe = moe, .loop = lm, .sample_mod = sample_mod, .draws = try cuda.sample.Draws.resolve(sample_mod), .tfq3 = tfq3, .fitq = fitq_k };
    }

    pub fn deinit(k: *Kernels) void {
        if (k.fitq) |*fk| fk.unload();
        if (k.tfq3) |*tk| tk.unload();
        k.sample_mod.unload();
        if (k.draft) |*draft| draft.unload();
        if (k.dflash2) |*df2| df2.unload();
        k.loop.unload();
        k.moe.unload();
        k.attn.unload();
        k.glue.unload();
        k.* = undefined;
    }
};

const Scratch = struct {
    ids: u64, pos: u64, seg_of: u64, segs: u64, conv_segs: u64, tiles: u64,
    blocks: [ops.max_blocks]u64 = @splat(0),
    partial_a: u64, partial_b: u64, prelude: u64, bank0: u64, bank1: u64,
    raw: u64, // three FP32 AR/gate rows per token
    zeta: u64, // three roles' 64 BF16 bottleneck values per token
    messages: u64, // four FP32 message rows per token
    normalized: u64, // three BF16 rows per token
    t: u64, q_raw: u64, rel_raw: u64, sink: u64, gate: u64,
    k_raw: u64, v_raw: u64, k_conv: u64, v_conv: u64, k_dynamic: u64, v_dynamic: u64,
    q_prepared: u64, rel_prepared: u64, rel_table: u64, part_o: u64, part_ml: u64,
    attn_heads: u64, attn_out: u64, route_scores: u64, route_pick: u64, route_weights: u64, router_done: u64, mix_scratch: u64,
    moe_out: u64, moe_scratch: u64, hidden: u64, logits: u64,
    taps: u64 = 0, // allocated only when a DSpark drafter attaches
};

/// A stream's state (every visit's K/V rows and conv states, its rewind sites, its window's backup and history).
pub const Slot = struct { cache: cuda.DeviceBuffer, sites: cuda.DeviceBuffer, round_sites: ?cuda.DeviceBuffer = null, backup: cuda.DeviceBuffer, hist: cuda.DeviceBuffer, owned_cache: bool = true };
pub const max_slots = 16;

/// A slot's allocation sizes: its cache layout, four rewind sites a visit, its window's backup and history.
pub fn slotAllocs(layout: *const loop.CacheLayout, w: *const weights_.Weights) [4]usize {
    const c = w.c.text;
    const kv: usize = @as(usize, c.local.kv) * c.local.dim;
    const visits: usize = w.p.n_visits;
    const cache: usize = @intCast(layout.bytes);
    const backup: usize = @intCast(layout.bytes - layout.at(0).conv_offset);
    return .{ cache, visits * 4 * @sizeOf(ops.RewindSite), backup, visits * (2 * kv + 2 * c.hidden) * window_rows * 4 };
}

pub fn roundHistBytes(w: *const weights_.Weights) usize {
    const c = w.c.text;
    const kv: usize = @as(usize, c.local.kv) * c.local.dim;
    return @as(usize, w.p.n_visits) * (2 * kv + 2 * c.hidden) * round_rows * 4;
}

pub const Model = struct {
    gpa: std.mem.Allocator,
    d: *const cuda.Driver,
    w: *const weights_.Weights,
    tp: ?*const cuda.tp_group.Group = null,
    tp_sync: ?*@import("tp_sync.zig").Sync = null,
    tp_leader: bool = false,
    context: usize,
    prompt_rows: usize = prompt_rows,
    kv_int8: bool = false,
    layout: loop.CacheLayout,
    slots: [max_slots]Slot = undefined,
    slot_pool: ?cuda.DeviceBuffer = null,
    round_hist: ?cuda.DeviceBuffer = null,
    slot_stride: usize = 0,
    n_slots: usize = 0,
    slot: usize = 0, // the slot snapshots and rewinds use; forwards share the scratch
    recorded: [max_slots]bool = @splat(false), // slots whose `backup` and `hist` hold their last window
    recorded_round: [max_slots]bool = @splat(false), // slots whose last window history lives in `round_hist`
    recorded_row0: [max_slots]usize = @splat(0),
    s: Scratch = undefined,
    taps_buf: ?cuda.DeviceBuffer = null,
    fitq: ?loop_fitq.Scratch = null,
    graphs: cuda.step_graph.Cache(GraphKind, "inkling2") = .{},
    reserve_stride: u32 = 0,
    reserve_decode_splitk: bool = false,
    buffers: std.ArrayList(cuda.DeviceBuffer) = .empty,

    pub fn slotBaseAt(m: *const Model, slot_idx: usize) u64 {
        return m.slots[slot_idx].cache.ptr;
    }

    pub fn slotBase(m: *const Model) u64 {
        return m.slotBaseAt(m.slot);
    }

    /// Allocates slots until `n` exist (contiguous pool when `n > 1` so multi-stream attention/conv address by stride).
    pub fn addSlots(m: *Model, s: cuda.Stream, n: usize) !void {
        if (m.tp_leader) if (m.tp_sync) |sy| try sy.sendAddSlots(s, n);
        return loop_slots.addSlots(m, s, n);
    }

    /// A slot's four allocations, sized by slotAllocs: its cache, rewind-site table, window backup and history.
    pub fn newSlot(m: *const Model) !Slot {
        const sizes = slotAllocs(&m.layout, m.w);
        var cache = try cuda.DeviceBuffer.alloc(m.d, sizes[0]);
        errdefer cache.free();
        var sites = try cuda.DeviceBuffer.alloc(m.d, sizes[1]);
        errdefer sites.free();
        var backup = try cuda.DeviceBuffer.alloc(m.d, sizes[2]);
        errdefer backup.free();
        const hist = try cuda.DeviceBuffer.alloc(m.d, sizes[3]);
        return .{ .cache = cache, .sites = sites, .backup = backup, .hist = hist };
    }

    fn alloc(m: *Model, bytes: usize) !u64 {
        var b = try cuda.DeviceBuffer.alloc(m.d, @max(bytes, 256));
        errdefer b.free();
        try m.buffers.append(m.gpa, b);
        return b.ptr;
    }

    pub fn upload(m: *const Model, s: cuda.Stream, dst: u64, bytes: []const u8) !void {
        try cuda.copy_source.enqueue(m.d, dst, bytes, s);
    }

    pub fn copy(m: *const Model, s: cuda.Stream, dst: u64, src: u64, bytes: usize) !void {
        try m.d.check(m.d.api.cuMemcpyDtoDAsync_v2(dst, src, bytes, s.handle), "cuMemcpyDtoDAsync");
    }

    fn zeros(m: *const Model, s: cuda.Stream, ptr: u64, bytes: usize) !void {
        try m.d.check(m.d.api.cuMemsetD8Async(ptr, 0, bytes, s.handle), "cuMemsetD8Async");
    }

    pub fn layerGeometry(m: *const Model, layer: u32) attention.Layer {
        return if (config.isGlobal(layer))
            attention.Layer.global(@intCast(m.context))
        else
            attention.Layer.sliding(m.w.c.text.window, @intCast(@min(m.prompt_rows, m.context)));
    }

    pub fn cacheOfSlot(m: *const Model, slot_idx: usize, visit: u32) attention.Cache {
        const slot = m.layout.at(visit);
        const base = m.slotBaseAt(slot_idx) + slot.kv_offset;
        return .{ .k = base, .v = base + slot.kv_bytes / 2 };
    }

    pub fn cacheOf(m: *const Model, visit: u32) attention.Cache {
        return m.cacheOfSlot(m.slot, visit);
    }

    pub fn convOfSlot(m: *const Model, slot_idx: usize, visit: u32, site: usize) u64 {
        const c = m.w.c.text;
        const kv: usize = @as(usize, c.local.kv) * c.local.dim;
        const widths = [4]usize{ kv, kv, c.hidden, c.hidden };
        var at = m.slotBaseAt(slot_idx) + m.layout.at(visit).conv_offset;
        for (0..site) |i| at += 3 * widths[i] * 4;
        return at;
    }

    pub fn convOf(m: *const Model, visit: u32, site: usize) u64 {
        return m.convOfSlot(m.slot, visit, site);
    }

    pub fn histOf(m: *const Model, visit: u32, site: usize) u64 {
        const c = m.w.c.text;
        const kv: usize = @as(usize, c.local.kv) * c.local.dim;
        const h: usize = c.hidden;
        const widths = [4]usize{ kv, kv, h, h };
        var at = m.slots[m.slot].hist.ptr + visit * window_rows * (2 * kv + 2 * h) * 4;
        for (0..site) |i| at += window_rows * widths[i] * 4;
        return at;
    }

    pub fn roundHistOf(m: *const Model, visit: u32, site: usize) u64 {
        const c = m.w.c.text;
        const kv: usize = @as(usize, c.local.kv) * c.local.dim;
        const h: usize = c.hidden;
        const widths = [4]usize{ kv, kv, h, h };
        var at = m.round_hist.?.ptr + visit * round_rows * (2 * kv + 2 * h) * 4;
        for (0..site) |i| at += round_rows * widths[i] * 4;
        return at;
    }

    pub fn backupOf(m: *const Model, visit: u32, site: usize) usize {
        return m.convOf(visit, site) - (m.slotBase() + m.layout.at(0).conv_offset);
    }

    pub fn init(gpa: std.mem.Allocator, d: *const cuda.Driver, s: cuda.Stream, w: *const weights_.Weights, k: *const Kernels, context: usize) !Model {
        return initWithRows(gpa, d, s, w, k, context, prompt_rows);
    }

    /// Initialize Inkling-2-Mini device scratch and slot 0 for prompt passes of up to `max_rows` tokens.
    pub fn initWithRows(gpa: std.mem.Allocator, d: *const cuda.Driver, s: cuda.Stream, w: *const weights_.Weights, k: *const Kernels, context: usize, max_rows: usize) !Model {
        return initWithOpts(gpa, d, s, w, k, context, max_rows, false);
    }

    /// Initialize Inkling-2-Mini device scratch and slot 0; `kv_int8` halves global KV bytes via symmetric INT8.
    pub fn initWithOpts(gpa: std.mem.Allocator, d: *const cuda.Driver, s: cuda.Stream, w: *const weights_.Weights, k: *const Kernels, context: usize, max_rows: usize, kv_int8: bool) !Model {
        if (max_rows < round_rows or max_rows > prompt_rows) return error.BadLoopRows;
        const layout = try loop.CacheLayout.initWithOpts(&w.c.text, &w.p, @intCast(context), @intCast(max_rows), kv_int8);
        var m: Model = .{ .gpa = gpa, .d = d, .w = w, .context = context, .prompt_rows = max_rows, .kv_int8 = kv_int8, .layout = layout };
        errdefer m.deinitBuffers();
        const c = w.c.text;
        const h: usize = c.hidden;
        const q: usize = @as(usize, c.global.q) * c.global.dim;
        const kv: usize = @as(usize, c.local.kv) * c.local.dim;
        const rows = max_rows;
        const rel_rows = rows * c.global.q * attention.extent;
        const local = attention.Layer.sliding(c.window, @intCast(@min(rows, context)));
        const global = attention.Layer.global(@intCast(context));
        const local_slots = attention.slotsFor(local, context);
        const global_slots = attention.slotsFor(global, context);
        const part_slots = @max(rows * c.local.q * local_slots, rows * c.global.q * global_slots);
        var off: usize = 0;
        const take = struct {
            fn f(p: *usize, n: usize) usize {
                const at = std.mem.alignForward(usize, p.*, 256);
                p.* = at + n;
                return at;
            }
        }.f;
        const o_ids = take(&off, rows * 4);
        const o_pos = take(&off, rows * 4);
        const o_seg_of = take(&off, rows * 4);
        const o_segs = take(&off, max_slots * @sizeOf(attention.Seg));
        const o_conv_segs = take(&off, max_slots * 16);
        const o_tiles = take(&off, max_slots * 2 * 128 * @sizeOf(attention.Tile));
        const o_partial_a = take(&off, rows * h * 2);
        const o_partial_b = take(&off, rows * h * 2);
        const o_prelude = take(&off, rows * h * 2);
        const o_bank0 = take(&off, rows * h * 2);
        const o_bank1 = take(&off, rows * h * 2);
        const o_raw = take(&off, 3 * rows * h * 4);
        const o_zeta = take(&off, 3 * rows * loop_math.rank * 2);
        const o_messages = take(&off, 4 * rows * h * 4);
        const o_normalized = take(&off, 3 * rows * h * 2);
        const o_t = take(&off, rows * h * 4);
        const o_q_raw = take(&off, rows * q * 2);
        const o_rel_raw = take(&off, rows * c.global.q * c.d_rel * 2);
        const o_sink = take(&off, rows * c.global.q * 2);
        const o_gate = take(&off, rows * q * 2);
        const o_k_raw = take(&off, rows * kv * 2);
        const o_v_raw = take(&off, rows * kv * 2);
        const o_k_conv = take(&off, rows * kv * 2);
        const o_v_conv = take(&off, rows * kv * 2);
        const o_k_dynamic = take(&off, rows * c.global.kv * config.conv_taps * 4);
        const o_v_dynamic = take(&off, rows * c.global.kv * config.conv_taps * 4);
        const o_q_prepared = take(&off, rows * q * 2);
        const o_rel_prepared = take(&off, rows * c.global.q * c.d_rel * 2);
        const o_rel_table = take(&off, rel_rows * 2);
        const o_part_o = take(&off, part_slots * attention.head_dim * 4);
        const o_part_ml = take(&off, part_slots * 8);
        const o_attn_heads = take(&off, rows * q * 2);
        const o_attn_out = take(&off, rows * h * 2);
        const o_route_scores = take(&off, rows * c.experts * 4);
        const o_route_pick = take(&off, rows * c.experts * 4);
        const o_route_weights = take(&off, rows * c.experts * 4);
        const o_router_done = take(&off, 256);
        const o_mix_scratch = take(&off, 32768);
        const o_moe_out = take(&off, rows * h * 2);
        const o_moe_scratch = if (w.fitq != null) 0 else take(&off, try modelopt.scratchBytes(rows, c.topk, h, c.expert_inter));
        const o_hidden = take(&off, rows * h * 2);
        const o_logits = take(&off, round_rows * c.unpadded_vocab * 4);
        var o_blocks: [ops.max_blocks]usize = undefined;
        for (0..ops.max_blocks) |i| o_blocks[i] = take(&off, rows * h * 2);
        const base = try m.alloc(off);
        m.s = .{
            .ids = base + o_ids, .pos = base + o_pos, .seg_of = base + o_seg_of,
            .segs = base + o_segs, .conv_segs = base + o_conv_segs, .tiles = base + o_tiles,
            .partial_a = base + o_partial_a, .partial_b = base + o_partial_b, .prelude = base + o_prelude,
            .bank0 = base + o_bank0, .bank1 = base + o_bank1, .raw = base + o_raw,
            .zeta = base + o_zeta, .messages = base + o_messages, .normalized = base + o_normalized,
            .t = base + o_t, .q_raw = base + o_q_raw, .rel_raw = base + o_rel_raw,
            .sink = base + o_sink, .gate = base + o_gate, .k_raw = base + o_k_raw,
            .v_raw = base + o_v_raw, .k_conv = base + o_k_conv, .v_conv = base + o_v_conv,
            .k_dynamic = base + o_k_dynamic, .v_dynamic = base + o_v_dynamic,
            .q_prepared = base + o_q_prepared, .rel_prepared = base + o_rel_prepared,
            .rel_table = base + o_rel_table, .part_o = base + o_part_o, .part_ml = base + o_part_ml,
            .attn_heads = base + o_attn_heads, .attn_out = base + o_attn_out,
            .route_scores = base + o_route_scores, .route_pick = base + o_route_pick,
            .route_weights = base + o_route_weights, .router_done = base + o_router_done, .mix_scratch = base + o_mix_scratch,
            .moe_out = base + o_moe_out, .moe_scratch = if (w.fitq != null) 0 else base + o_moe_scratch,
            .hidden = base + o_hidden, .logits = base + o_logits,
        };
        try m.zeros(s, m.s.router_done, 256);
        try m.zeros(s, m.s.mix_scratch, 32768);
        for (0..ops.max_blocks) |i| m.s.blocks[i] = base + o_blocks[i];
        if (w.fitq) |*fw| {
            m.fitq = try loop_fitq.Scratch.initTp(gpa, d, &k.fitq.?.fitq, fw, &c, .{ .q_raw = m.s.q_raw, .k_raw = m.s.k_raw, .v_raw = m.s.v_raw, .rel_raw = m.s.rel_raw, .gate = m.s.gate, .attn_out = m.s.attn_out }, @intCast(rows), round_rows, w.tp);
        }
        errdefer if (m.fitq) |*fs| fs.deinit();
        try m.addSlots(s, 1);
        return m;
    }

    pub fn tapSlice(m: *const Model) []const u32 {
        return if (m.w.c.mtp) |*mtp| mtp.taps[0..mtp.taps_n] else &dspark.taps;
    }

    pub fn prepareTaps(m: *Model) !void {
        if (m.taps_buf == null) {
            const tn = m.tapSlice().len;
            m.taps_buf = try cuda.DeviceBuffer.alloc(m.d, m.prompt_rows * tn * m.w.c.text.hidden * 2);
        }
        m.s.taps = m.taps_buf.?.ptr;
    }

    pub fn clearTaps(m: *Model) void {
        m.s.taps = 0;
        if (m.taps_buf) |*buf| {
            buf.free();
            m.taps_buf = null;
        }
    }

    fn deinitBuffers(m: *Model) void {
        for (m.buffers.items) |*b| b.free();
        m.buffers.deinit(m.gpa);
    }

    pub fn deinit(m: *Model) void {
        m.graphs.clear();
        m.clearTaps();
        if (m.fitq) |*fs| fs.deinit();
        m.deinitBuffers();
        for (m.slots[0..m.n_slots]) |*slot| {
            slot.hist.free();
            slot.backup.free();
            if (slot.round_sites) |*rs| rs.free();
            slot.sites.free();
            if (slot.owned_cache) slot.cache.free();
        }
        if (m.round_hist) |*rh| rh.free();
        if (m.slot_pool) |*pool| pool.free();
        m.* = undefined;
    }

    pub fn reset(m: *const Model, s: cuda.Stream) !void {
        if (m.tp_leader) if (m.tp_sync) |sy| try sy.sendReset(s, m.slot);
        try m.zeros(s, m.slotBase() + m.layout.at(0).conv_offset, m.layout.bytes - m.layout.at(0).conv_offset);
    }

    pub fn rewind(m: *const Model, k: *const Kernels, s: cuda.Stream, kept: usize) !void {
        if (kept > window_rows) return error.WindowTooWide;
        if (!m.recorded[m.slot]) return error.RewindOfAnotherSlot;
        if (m.tp_leader) if (m.tp_sync) |sy| try sy.sendRewind(s, m.slot, kept);
        const slot = &m.slots[m.slot];
        if (m.recorded_round[m.slot]) {
            try ops.rewind(&k.glue, s, slot.round_sites.?.ptr, m.w.p.n_visits * 4, m.w.c.text.hidden, slot.backup.ptr, m.round_hist.?.ptr, 0, m.recorded_row0[m.slot], kept);
        } else {
            try ops.rewind(&k.glue, s, slot.sites.ptr, m.w.p.n_visits * 4, m.w.c.text.hidden, slot.backup.ptr, slot.hist.ptr, 0, 0, kept);
        }
    }

    pub fn arBlocks(m: *const Model, blocks: []const u64, partial: u64, query: u64, out: u64, nq: usize, partial_bf16: bool, rows: usize) loop_math.ArArgs {
        var a: loop_math.ArArgs = .{ .partial = partial, .query = query, .out = out, .n_blocks = @intCast(blocks.len), .partial_bf16 = @intFromBool(partial_bf16), .nq = @intCast(nq), .rows = @intCast(rows), .c = @intCast(m.w.c.text.hidden), .eps = m.w.c.text.eps };
        for (blocks, 0..) |b, i| a.blocks[i] = b;
        return a;
    }

    pub fn mixArgs(m: *const Model, blocks: []const u64, partial: u64, query: u64, norms: [3]u64, out: u64, nq: usize, partial_bf16: bool, rows: usize) ops.MixArgs {
        var a: ops.MixArgs = .{ .partial = partial, .query = query, .out = out, .n_blocks = @intCast(blocks.len), .partial_bf16 = @intFromBool(partial_bf16), .nq = @intCast(nq), .rows = @intCast(rows), .c = @intCast(m.w.c.text.hidden), .eps = m.w.c.text.eps };
        for (blocks, 0..) |b, i| a.blocks[i] = b;
        a.norm = norms;
        return a;
    }

    /// One prompt chunk or one decode window of the current slot. `record` keeps every convolution input for rollback.
    pub fn forward(m: *Model, k: *const Kernels, s: cuda.Stream, tokens: []const u32, p0: usize, head0: usize, heads: usize, record: bool) !void {
        const c = m.w.c.text;
        const rows = tokens.len;
        if (rows == 0 or rows > m.prompt_rows or p0 + rows > m.context or (!record and heads > window_rows) or head0 + heads > rows) return error.BadLoopRows;
        if (record and rows > window_rows) return error.WindowTooWide;
        for (tokens) |token| if (token >= c.vocab) return error.InvalidToken;
        if (m.tp_leader) if (m.tp_sync) |sy| try sy.sendForward(s, m.slot, tokens, p0, head0, heads, record);
        const loop_opt = loopOptOn();
        const longctx_opt = loop_opt and longctxOptOn();
        const hoist_tiles = loop_opt and (c.global.q / c.global.kv) == (c.local.q / c.local.kv);
        const global_geom = attention.Layer.global(@intCast(m.context));
        const cap_stride = attention.slotsFor(global_geom, m.context);
        const raw_stride = if (loop_opt) attention.slotsFor(global_geom, p0 + rows) else cap_stride;
        const global_stride = if (m.reserve_stride != 0) m.reserve_stride else if (longctx_opt and rows <= window_rows) globalStrideBucket(raw_stride, cap_stride) else raw_stride;
        const hoisted_tiles: u32 = if (hoist_tiles) @intCast(attention.tileCount(rows, c.local.q / c.local.kv)) else 0;
        m.recorded[m.slot] = record;
        m.recorded_round[m.slot] = false;
        const Step = struct {
            m: *Model, k: *const Kernels, s: cuda.Stream, tokens: []const u32, p0: usize, head0: usize, heads: usize,
            record: bool, hoist_tiles: bool, hoisted_tiles: u32, global_stride: u32, loop_opt: bool,
            pub fn prepare(st: @This()) !void { _ = try loop_slots.prepareInputs(st.m, st.s, st.tokens, st.p0, st.hoist_tiles); }
            pub fn body(st: @This()) !void { try st.m.forwardBody(st.k, st.s, st.tokens.len, 1, st.tokens.len, st.p0 + st.tokens.len - 1, st.head0, st.heads, st.record, st.hoisted_tiles, st.global_stride, st.loop_opt); }
        };
        const step: Step = .{ .m = m, .k = k, .s = s, .tokens = tokens, .p0 = p0, .head0 = head0, .heads = heads, .record = record, .hoist_tiles = hoist_tiles, .hoisted_tiles = hoisted_tiles, .global_stride = global_stride, .loop_opt = loop_opt };
        const p3_opt = loop_opt and p3OptOn();
        const p5_opt = p3_opt and p4OptOn() and p5OptOn();
        const max_pos = p0 + rows - 1;
        const decode_global = (rows == 1 or (p5_opt and rows <= window_rows)) and (if (m.reserve_stride != 0) !m.reserve_decode_splitk else if (longctx_opt) max_pos < attention.global_sub else global_stride == 1);
        if ((decodeGraphOn() and (m.tp == null or tpGraphOn())) and hoist_tiles and rows <= window_rows) {
            try m.graphs.begin(m.gpa, if (rows == 1) .decode else .window);
            for ([_]u64{ rows, head0, heads, @intFromBool(record), m.slot, global_stride, @intFromBool(p3_opt), @intFromBool(m.s.taps != 0), @intFromBool(longctx_opt), @intFromBool(decode_global), @intFromBool(p5_opt), @intFromBool(m.kv_int8) }) |w| try m.graphs.word(w);
            if (try m.graphs.run(s, step)) return;
        }
        try step.prepare();
        try step.body();
    }

    pub const Chain = round.Chain;
    pub const forwardChains = round.forward;

    /// Multi-stream batched forward over `batch` in `slot_pool` (rows <= window_rows); emits logits for all rows.
    pub fn forwardBatch(m: *Model, k: *const Kernels, s: cuda.Stream, batch: []const BatchSeg) !void {
        if (batch.len == 0 or batch.len > max_slots) return error.BadLoopRows;
        if (batch.len == 1) {
            m.slot = batch[0].slot;
            return m.forward(k, s, batch[0].tokens, batch[0].p0, 0, batch[0].tokens.len, false);
        }
        if (m.slot_pool == null) return error.BadLoopCache;
        if (m.tp_leader) if (m.tp_sync) |sy| try sy.sendForwardBatch(s, batch);
        const c = m.w.c.text;
        const group = c.local.q / c.local.kv;
        if ((c.global.q / c.global.kv) != group) return error.BadLoopRows;
        var rows: usize = 0;
        var max_seg_rows: usize = 0;
        var max_pos: usize = 0;
        var n_tiles: usize = 0;
        for (batch) |bs| {
            if (bs.slot >= m.n_slots or bs.tokens.len == 0 or bs.p0 + bs.tokens.len > m.context) return error.BadLoopRows;
            for (bs.tokens) |token| if (token >= c.vocab) return error.InvalidToken;
            rows += bs.tokens.len;
            max_seg_rows = @max(max_seg_rows, bs.tokens.len);
            max_pos = @max(max_pos, bs.p0 + bs.tokens.len - 1);
            n_tiles += attention.tileCount(bs.tokens.len, group);
        }
        if (rows > window_rows) return error.WindowTooWide;
        const loop_opt = loopOptOn();
        const longctx_opt = loop_opt and longctxOptOn();
        const global_geom = attention.Layer.global(@intCast(m.context));
        const cap_stride = attention.slotsFor(global_geom, m.context);
        const raw_stride = if (loop_opt) attention.slotsFor(global_geom, max_pos + 1) else cap_stride;
        const global_stride = if (longctx_opt) globalStrideBucket(raw_stride, cap_stride) else raw_stride;
        for (batch) |bs| m.recorded[bs.slot] = false;
        const Step = struct {
            m: *Model, k: *const Kernels, s: cuda.Stream, batch: []const BatchSeg, rows: usize, max_seg_rows: usize,
            max_pos: usize, n_tiles: u32, global_stride: u32, loop_opt: bool,
            pub fn prepare(st: @This()) !void { _ = try loop_slots.prepareBatchInputs(st.m, st.s, st.batch); }
            pub fn body(st: @This()) !void { try st.m.forwardBody(st.k, st.s, st.rows, st.batch.len, st.max_seg_rows, st.max_pos, 0, st.rows, false, st.n_tiles, st.global_stride, st.loop_opt); }
        };
        const step: Step = .{ .m = m, .k = k, .s = s, .batch = batch, .rows = rows, .max_seg_rows = max_seg_rows, .max_pos = max_pos, .n_tiles = @intCast(n_tiles), .global_stride = global_stride, .loop_opt = loop_opt };
        const p3_opt = loop_opt and p3OptOn();
        const p5_opt = p3_opt and p4OptOn() and p5OptOn();
        const decode_global = (rows == batch.len) and (if (longctx_opt) max_pos < attention.global_sub else global_stride == 1);
        if ((decodeGraphOn() and (m.tp == null or tpGraphOn()))) {
            try m.graphs.begin(m.gpa, .batch);
            for ([_]u64{ rows, batch.len, n_tiles, max_seg_rows, global_stride, @intFromBool(loop_opt), @intFromBool(p3_opt), @intFromBool(m.s.taps != 0), @intFromBool(longctx_opt), @intFromBool(decode_global), @intFromBool(p5_opt), @intFromBool(m.kv_int8) }) |w| try m.graphs.word(w);
            if (try m.graphs.run(s, step)) return;
        }
        try step.prepare();
        try step.body();
    }

    fn forwardBody(m: *const Model, k: *const Kernels, s: cuda.Stream, rows: usize, streams: usize, max_seg_rows: usize, max_pos: usize, head0: usize, heads: usize, record: bool, hoisted_tiles: u32, global_stride: u32, loop_opt: bool) !void {
        return @import("loop_forward.zig").body(m, k, s, rows, streams, max_seg_rows, max_pos, head0, heads, record, hoisted_tiles, global_stride, loop_opt);
    }

    pub const Saved = loop_snapshot.Saved;
    pub fn snapshotBytes(m: *const Model, at: usize) u64 { return loop_snapshot.snapshotBytes(m, at); }
    pub fn save(m: *const Model, s: cuda.Stream, at: u32) !*Saved {
        const saved = try loop_snapshot.save(m, s, at);
        if (m.tp_leader) if (m.tp_sync) |sy| {
            errdefer loop_snapshot.drop(m, s, saved);
            const id = sy.nextSnapId();
            try sy.sendSnapSave(s, m.slot, at, id);
            saved.tp_id = id;
        };
        return saved;
    }
    pub fn restore(m: *const Model, s: cuda.Stream, saved: *const Saved) !void {
        if (m.tp_leader) if (m.tp_sync) |sy| if (saved.tp_id != 0) try sy.sendSnapRestore(s, m.slot, saved.tp_id);
        return loop_snapshot.restore(m, s, saved);
    }
    pub fn drop(m: *const Model, s: cuda.Stream, saved: *Saved) void {
        if (m.tp_leader) if (m.tp_sync) |sy| if (saved.tp_id != 0) sy.sendSnapDrop(s, saved.tp_id);
        loop_snapshot.drop(m, s, saved);
    }
};

test "inkling2 globalStrideBucket rounds to coarse power-of-two buckets clamped to capacity" {
    try std.testing.expectEqual(@as(u32, 1), globalStrideBucket(1, 9));
    try std.testing.expectEqual(@as(u32, 2), globalStrideBucket(2, 9));
    try std.testing.expectEqual(@as(u32, 4), globalStrideBucket(3, 9));
    try std.testing.expectEqual(@as(u32, 4), globalStrideBucket(4, 9));
    try std.testing.expectEqual(@as(u32, 8), globalStrideBucket(5, 9));
    try std.testing.expectEqual(@as(u32, 8), globalStrideBucket(7, 9));
    try std.testing.expectEqual(@as(u32, 8), globalStrideBucket(8, 9));
    try std.testing.expectEqual(@as(u32, 9), globalStrideBucket(9, 9));
    try std.testing.expectEqual(@as(u32, 16), globalStrideBucket(12, 64));
}
