//! Llama/Nanbeige4.3-33B DFlash2 drafter on Metal: 3-layer full-attention block drafter + top-32 selector.
const std = @import("std");
const mtl = @import("metal");
const lanes = @import("lanes");
const dc = @import("dflash2_config.zig");
const mw = @import("metal_dflash2_weights.zig");
const mh = @import("metal_dflash2_head.zig");
const Model = @import("model.zig").Model;
const fwd = @import("forward.zig");

const dr = lanes.drafter;
const Stream = lanes.Stream;

pub const shader_source: []const u8 = @embedFile("dflash2.metal");
pub const absorb_rows: usize = 256;
const attn_chunk: usize = 128;
const attn_part_stride: usize = 132;
const max_attn_chunks: usize = 4096; // supports up to 524,288 tokens in full attention
const topk_width: usize = 32;

const TapArgs = extern struct { rows: u32, width: u32, ntaps: u32, slot: u32 };
const NormArgs = extern struct { rows: u32, width: u32, eps: f32, add: u32 };
const ConvArgs = extern struct { rows: u32, width: u32, block: u32, gs: u32, side: u32, add: u32 };
const CtxArgs = extern struct { rows: u32, pos0: u32, kv_heads: u32, cap: u32, win: u32, eps: f32 };
const BlockQkvArgs = extern struct { rows: u32, block: u32, pos0: u32, q_heads: u32, kv_heads: u32, eps: f32 };
const AttendArgs = extern struct { rows: u32, anchor: u32, lo: u32, retained: u32, keys: u32, q_heads: u32, kv_heads: u32, cap: u32, win: u32, chunks: u32, scale: f32 };
const ActArgs = extern struct { count: u32 };
const TopkArgs = extern struct { rows: u32, vocab: u32, use_hot: u32 };
const WalkArgs = extern struct { slots: u32, rank: u32, top_k: u32, vocab: u32, out_mult: f32 };

pub const Pipelines = struct {
    tap: mtl.Pipeline,
    norm: mtl.Pipeline,
    conv: mtl.Pipeline,
    ctx_kv: mtl.Pipeline,
    block_qkv: mtl.Pipeline,
    attend: mtl.Pipeline,
    attend_merge: mtl.Pipeline,
    silu_mul: mtl.Pipeline,
    topk32: mtl.Pipeline,
    walk32: mtl.Pipeline,

    pub fn load(device: mtl.Device) !Pipelines {
        const lib = try mtl.Library.fromSource(device, shader_source, .{
            .language = mtl.CompileOptions.mlx().language,
            .math_functions = .precise,
        });
        defer lib.deinit();
        return .{
            .tap = try mtl.Pipeline.init(device, lib, "ll_df2_tap", false),
            .norm = try mtl.Pipeline.init(device, lib, "ll_df2_norm", false),
            .conv = try mtl.Pipeline.init(device, lib, "ll_df2_conv", false),
            .ctx_kv = try mtl.Pipeline.init(device, lib, "ll_df2_ctx_kv", false),
            .block_qkv = try mtl.Pipeline.init(device, lib, "ll_df2_block_qkv", false),
            .attend = try mtl.Pipeline.init(device, lib, "ll_df2_attend", false),
            .attend_merge = try mtl.Pipeline.init(device, lib, "ll_df2_attend_merge", false),
            .silu_mul = try mtl.Pipeline.init(device, lib, "ll_df2_silu_mul", false),
            .topk32 = try mtl.Pipeline.init(device, lib, "ll_df2_topk32", false),
            .walk32 = try mtl.Pipeline.init(device, lib, "ll_df2_walk32", false),
        };
    }

    pub fn deinit(p: *Pipelines) void {
        inline for (@typeInfo(Pipelines).@"struct".fields) |f| @field(p, f.name).deinit();
    }
};

pub const SlotState = struct {
    kv: ?mtl.Buffer = null, // [layers][2][capacity][kv_heads][128] bf16
    capacity: usize = 0,
    end: usize = 0,
    verify_buf: ?mtl.Buffer = null,
    verify_row0: usize = 0,
    verify_start: usize = 0,
    verify_rows: usize = 0,
    held: [16]u32 = @splat(0),
    held_len: u32 = 0,

    pub fn deinit(s: *SlotState) void {
        if (s.kv) |b| b.deinit();
        s.kv = null;
        s.capacity = 0;
        s.end = 0;
        s.verify_buf = null;
        s.verify_rows = 0;
        s.held_len = 0;
    }

    pub fn layerOff(s: *const SlotState, c: dc.Config, layer: usize, is_val: bool) usize {
        const stride = s.capacity * c.kvWidth() * 2;
        return (2 * layer + @intFromBool(is_val)) * stride;
    }
};

const Scratch = struct {
    inv: mtl.Buffer,
    ids: mtl.Buffer,
    seq: mtl.Buffer,
    fcx: mtl.Buffer,
    hctx: mtl.Buffer,
    ck: mtl.Buffer,
    cv: mtl.Buffer,
    resid: mtl.Buffer,
    x: mtl.Buffer,
    xc: mtl.Buffer,
    y: mtl.Buffer,
    dyn: mtl.Buffer,
    q_raw: mtl.Buffer,
    q: mtl.Buffer,
    kb: mtl.Buffer,
    vb: mtl.Buffer,
    part: mtl.Buffer,
    att: mtl.Buffer,
    gate: mtl.Buffer,
    up: mtl.Buffer,
    act: mtl.Buffer,
    logits: mtl.Buffer,
    hid: mtl.Buffer,
    tval: mtl.Buffer,
    tid: mtl.Buffer,

    fn init(device: mtl.Device, c: dc.Config, head_vocab: usize) !Scratch {
        const B = c.block;
        const n1 = B - 1;
        const h = c.hidden;
        const qw = c.queryWidth();
        const kvw = c.kvWidth();
        const ar = @max(B, absorb_rows);
        const opt = mtl.ResourceOptions.shared;
        var s: Scratch = .{
            .inv = try device.buffer((c.head_dim / 2) * 4, opt),
            .ids = try device.buffer(B * 4, opt),
            .seq = try device.buffer(B * 4, opt),
            .fcx = try device.buffer(absorb_rows * h * 2, opt),
            .hctx = try device.buffer(absorb_rows * h * 2, opt),
            .ck = try device.buffer(ar * kvw * 2, opt),
            .cv = try device.buffer(ar * kvw * 2, opt),
            .resid = try device.buffer(B * h * 2, opt),
            .x = try device.buffer(B * h * 2, opt),
            .xc = try device.buffer(B * h * 2, opt),
            .y = try device.buffer(B * h * 2, opt),
            .dyn = try device.buffer(B * c.convProjWidth() * 2, opt),
            .q_raw = try device.buffer(B * qw * 2, opt),
            .q = try device.buffer(B * qw * 2, opt),
            .kb = try device.buffer(B * kvw * 2, opt),
            .vb = try device.buffer(B * kvw * 2, opt),
            .part = try device.buffer(B * c.heads * max_attn_chunks * attn_part_stride * 4, opt),
            .att = try device.buffer(B * qw * 2, opt),
            .gate = try device.buffer(B * c.intermediate * 2, opt),
            .up = try device.buffer(B * c.intermediate * 2, opt),
            .act = try device.buffer(B * c.intermediate * 2, opt),
            .logits = try device.buffer(n1 * head_vocab * 2, opt),
            .hid = try device.buffer(n1 * c.sel_rank * 2, opt),
            .tval = try device.buffer(n1 * topk_width * 4, opt),
            .tid = try device.buffer(n1 * topk_width * 4, opt),
        };
        c.inverseFrequencies(s.inv.slice(f32, c.head_dim / 2));
        return s;
    }

    fn deinit(s: *Scratch) void {
        inline for (@typeInfo(Scratch).@"struct".fields) |f| @field(s, f.name).deinit();
    }
};

fn waitCb(cb: mtl.CommandBuffer, what: []const u8) !void {
    cb.wait();
    if (cb.failure()) |msg| {
        std.log.err("llama Metal DFlash2 {s}: {s}", .{ what, msg });
        return error.GpuFailed;
    }
}

pub const Drafter = struct {
    gpa: std.mem.Allocator,
    target: *const Model,
    loaded: mw.Loaded,
    owns_loaded: bool = true,
    pipes: Pipelines,
    scratch: Scratch,
    slots: []SlotState,
    streams: std.AutoHashMapUnmanaged(*Stream, usize) = .empty,
    step_ms: f64 = 0,

    pub fn init(gpa: std.mem.Allocator, io: std.Io, target: *const Model, dir: []const u8, max_streams: usize) !*Drafter {
        const pool = mtl.objc.Pool.push();
        defer pool.pop();
        const c = try dc.Config.read(gpa, io, dir);
        const loaded = try mw.load(gpa, io, target.device, dir, c);
        return initFromLoaded(gpa, target, loaded, true, max_streams);
    }

    /// Initialize a Metal DFlash2 drafter from pre-loaded weights (auto-detected by `Model.loadOn`).
    pub fn initFromLoaded(gpa: std.mem.Allocator, target: *const Model, loaded: mw.Loaded, owns_loaded: bool, max_streams: usize) !*Drafter {
        var owned = loaded;
        errdefer if (owns_loaded) owned.deinit();
        try owned.config.admitTarget(target.config.hidden, target.config.vocab, target.config.layers);
        const d = try gpa.create(Drafter);
        errdefer gpa.destroy(d);
        d.* = .{
            .gpa = gpa,
            .target = target,
            .loaded = owned,
            .owns_loaded = owns_loaded,
            .pipes = undefined,
            .scratch = undefined,
            .slots = undefined,
        };
        d.pipes = try Pipelines.load(target.device);
        errdefer d.pipes.deinit();
        d.scratch = try Scratch.init(target.device, owned.config, owned.config.vocab);
        errdefer d.scratch.deinit();
        d.slots = try gpa.alloc(SlotState, @max(max_streams, 1));
        for (d.slots) |*s| s.* = .{};
        return d;
    }

    pub fn deinit(d: *Drafter) void {
        for (d.slots) |*s| s.deinit();
        d.gpa.free(d.slots);
        d.streams.deinit(d.gpa);
        d.scratch.deinit();
        d.pipes.deinit();
        if (d.owns_loaded) d.loaded.deinit();
        d.gpa.destroy(d);
    }

    pub fn tapList(d: *const Drafter) []const u32 {
        return d.loaded.config.tapList();
    }

    pub fn ensureSlotCap(d: *Drafter, slot_idx: usize, capacity: usize) !void {
        const s = &d.slots[slot_idx];
        const c = d.loaded.config;
        const need_cap = if (c.window > 0) c.window else std.mem.alignForward(usize, capacity + 2 * c.block, 64);
        if (s.kv != null and s.capacity >= need_cap) return;
        s.deinit();
        const bytes = c.layers * 2 * need_cap * c.kvWidth() * 2;
        s.kv = try d.target.device.buffer(@max(bytes, 256), mtl.ResourceOptions.private);
        s.capacity = need_cap;
    }

    fn encodeAbsorb(d: *Drafter, e: mtl.ComputeEncoder, s: *const SlotState, tap_buf: mtl.Buffer, tap_off: usize, start: usize, rows: usize) void {
        const c = d.loaded.config;
        const sc = &d.scratch;
        const w = &d.loaded;
        const kv = s.kv.?;
        if (w.fitq) |fq| fq.useArenas(e);
        mh.dispatchLinear(w, d.target, e, w.fc, tap_buf, tap_off, sc.fcx, 0, rows, c.hidden);
        e.setPipeline(d.pipes.norm);
        e.setBuffer(sc.fcx, 0, 0);
        e.setBuffer(sc.fcx, 0, 1);
        e.setBuffer(w.hidden_norm.buffer, w.hidden_norm.offset, 2);
        e.setValue(NormArgs{ .rows = @intCast(rows), .width = @intCast(c.hidden), .eps = c.eps, .add = 0 }, 3);
        e.setBuffer(sc.hctx, 0, 4);
        e.dispatchGroups(mtl.Size.of(rows, 1, 1), mtl.Size.of(256, 1, 1));
        for (w.layers, 0..) |ly, i| {
            mh.dispatchLinear(w, d.target, e, ly.k, sc.hctx, 0, sc.ck, 0, rows, c.kvWidth());
            mh.dispatchLinear(w, d.target, e, ly.v, sc.hctx, 0, sc.cv, 0, rows, c.kvWidth());
            e.setPipeline(d.pipes.ctx_kv);
            e.setBuffer(sc.ck, 0, 0);
            e.setBuffer(sc.cv, 0, 1);
            e.setBuffer(ly.k_norm.buffer, ly.k_norm.offset, 2);
            e.setBuffer(sc.inv, 0, 3);
            e.setValue(CtxArgs{ .rows = @intCast(rows), .pos0 = @intCast(start), .kv_heads = @intCast(c.kv_heads), .cap = @intCast(s.capacity), .win = @intCast(c.window), .eps = c.eps }, 4);
            e.setBuffer(kv, s.layerOff(c, i, false), 5);
            e.setBuffer(kv, s.layerOff(c, i, true), 6);
            e.dispatchGroups(mtl.Size.of(c.kv_heads, rows, 1), mtl.Size.of(32, 1, 1));
        }
    }

    /// Absorb `rows` packed target tap rows starting at `start` into `slot_idx`.
    pub fn absorbTaps(d: *Drafter, slot_idx: usize, tap_buf: mtl.Buffer, base_row: usize, start: usize, rows: usize) !void {
        if (rows == 0) return;
        const c = d.loaded.config;
        try d.ensureSlotCap(slot_idx, start + rows);
        const s = &d.slots[slot_idx];
        const rb = c.tap_count * c.hidden * 2;
        const pool = mtl.objc.Pool.push();
        defer pool.pop();
        const cb = d.target.queue.commandBuffer();
        const e = cb.compute(.serial);
        var at: usize = 0;
        while (at < rows) : (at += absorb_rows) {
            const n = @min(absorb_rows, rows - at);
            d.encodeAbsorb(e, s, tap_buf, (base_row + at) * rb, start + at, n);
        }
        e.end();
        cb.commit();
        try waitCb(cb, "absorb");
        s.end = start + rows;
        s.held_len = 0;
    }

    pub fn noteVerify(d: *Drafter, slot_idx: usize, tap_buf: mtl.Buffer, row0: usize, start: usize, rows: usize) void {
        const s = &d.slots[slot_idx];
        s.verify_buf = tap_buf;
        s.verify_row0 = row0;
        s.verify_start = start;
        s.verify_rows = rows;
    }

    /// Commit `kept` accepted verify rows and roll back rejected positions cleanly (`s.end = verify_start + kept`).
    pub fn commitKeep(d: *Drafter, slot_idx: usize, kept: usize) !void {
        const s = &d.slots[slot_idx];
        const buf = s.verify_buf orelse return;
        const n = @min(kept, s.verify_rows);
        s.verify_buf = null;
        s.verify_rows = 0;
        if (n > 0) try d.absorbTaps(slot_idx, buf, s.verify_row0, s.verify_start, n);
    }

    pub fn resetSlot(d: *Drafter, slot_idx: usize) void {
        const s = &d.slots[slot_idx];
        s.end = 0;
        s.verify_buf = null;
        s.verify_rows = 0;
        s.held_len = 0;
    }

    /// Run one 8-token DFlash2 block pass for `slot_idx` anchored at `pending` at position `anchor`.
    pub fn proposeBlock(d: *Drafter, slot_idx: usize, pending: u32, anchor: usize, out: []u32) !usize {
        const c = d.loaded.config;
        const sc = &d.scratch;
        const w = &d.loaded;
        const s = &d.slots[slot_idx];
        if (s.kv == null or s.end != anchor) return 0;
        const B = c.block;
        const slots_n = B - 1;
        const depth = @min(out.len, slots_n);
        if (depth == 0) return 0;
        const h = c.hidden;
        const qw = c.queryWidth();
        const kvw = c.kvWidth();
        const kv = s.kv.?;

        const ids = sc.ids.slice(u32, B);
        ids[0] = pending;
        for (1..B) |j| ids[j] = c.mask_id;
        sc.seq.slice(u32, B)[0] = pending;

        const lo: usize = if (c.window > 0 and anchor + 1 > c.window) (anchor + 1 - c.window) else 0;
        const retained = anchor - lo;
        const keys = retained + B;
        const chunks = (keys + attn_chunk - 1) / attn_chunk;
        if (chunks > max_attn_chunks) return error.DFlash2ContextTooLong;

        const pool = mtl.objc.Pool.push();
        defer pool.pop();
        const cb = d.target.queue.commandBuffer();
        const e = cb.compute(.serial);
        if (d.target.fitq) |fq| fq.useArenas(e);
        if (w.fitq) |fq| fq.useArenas(e);
        // Shared target embedding: FITQ int8row or BF16.
        if (d.target.fitq) |fq| if (fq.embed_u8 != null) {
            fq.embed(e, sc.ids, 0, sc.resid, B, h);
        } else encodeBf16Embed(d.target, e, sc.ids, sc.resid, B, h) else {
            encodeBf16Embed(d.target, e, sc.ids, sc.resid, B, h);
        }

        const aa = AttendArgs{
            .rows = @intCast(B),
            .anchor = @intCast(anchor),
            .lo = @intCast(lo),
            .retained = @intCast(retained),
            .keys = @intCast(keys),
            .q_heads = @intCast(c.heads),
            .kv_heads = @intCast(c.kv_heads),
            .cap = @intCast(s.capacity),
            .win = @intCast(c.window),
            .chunks = @intCast(chunks),
            .scale = c.scale(),
        };
        for (w.layers, 0..) |ly, i| {
            d.encodeNorm(e, sc.resid, sc.resid, ly.in_norm, sc.x, B, false);
            mh.dispatchLinear(w, d.target, e, ly.aconv_proj, sc.x, 0, sc.dyn, 0, B, c.convProjWidth());
            d.encodeConv(e, sc.x, sc.dyn, ly.aconv_base, sc.xc, B, 0, false);
            mh.dispatchLinear(w, d.target, e, ly.q, sc.xc, 0, sc.q_raw, 0, B, qw);
            mh.dispatchLinear(w, d.target, e, ly.k, sc.xc, 0, sc.ck, 0, B, kvw);
            mh.dispatchLinear(w, d.target, e, ly.v, sc.xc, 0, sc.cv, 0, B, kvw);
            e.setPipeline(d.pipes.block_qkv);
            e.setBuffer(sc.q_raw, 0, 0);
            e.setBuffer(sc.ck, 0, 1);
            e.setBuffer(sc.cv, 0, 2);
            e.setBuffer(ly.q_norm.buffer, ly.q_norm.offset, 3);
            e.setBuffer(ly.k_norm.buffer, ly.k_norm.offset, 4);
            e.setBuffer(sc.inv, 0, 5);
            e.setValue(BlockQkvArgs{ .rows = @intCast(B), .block = @intCast(B), .pos0 = @intCast(anchor), .q_heads = @intCast(c.heads), .kv_heads = @intCast(c.kv_heads), .eps = c.eps }, 6);
            e.setBuffer(sc.q, 0, 7);
            e.setBuffer(sc.kb, 0, 8);
            e.setBuffer(sc.vb, 0, 9);
            e.dispatchGroups(mtl.Size.of(c.heads + c.kv_heads, B, 1), mtl.Size.of(32, 1, 1));

            e.setPipeline(d.pipes.attend);
            e.setBuffer(sc.q, 0, 0);
            e.setBuffer(sc.kb, 0, 1);
            e.setBuffer(sc.vb, 0, 2);
            e.setBuffer(kv, s.layerOff(c, i, false), 3);
            e.setBuffer(kv, s.layerOff(c, i, true), 4);
            e.setValue(aa, 5);
            e.setBuffer(sc.part, 0, 6);
            e.dispatchGroups(mtl.Size.of(c.kv_heads, B, chunks), mtl.Size.of(32, 1, 1));

            e.setPipeline(d.pipes.attend_merge);
            e.setBuffer(sc.part, 0, 0);
            e.setValue(aa, 1);
            e.setBuffer(sc.att, 0, 2);
            e.dispatchGroups(mtl.Size.of(c.heads, B, 1), mtl.Size.of(32, 1, 1));

            mh.dispatchLinear(w, d.target, e, ly.o, sc.att, 0, sc.y, 0, B, h);
            d.encodeConv(e, sc.y, sc.dyn, ly.aconv_base, sc.resid, B, 1, true);

            d.encodeNorm(e, sc.resid, sc.resid, ly.post_norm, sc.x, B, false);
            mh.dispatchLinear(w, d.target, e, ly.mconv_proj, sc.x, 0, sc.dyn, 0, B, c.convProjWidth());
            d.encodeConv(e, sc.x, sc.dyn, ly.mconv_base, sc.xc, B, 0, false);
            mh.dispatchLinear(w, d.target, e, ly.gate, sc.xc, 0, sc.gate, 0, B, c.intermediate);
            mh.dispatchLinear(w, d.target, e, ly.up, sc.xc, 0, sc.up, 0, B, c.intermediate);
            e.setPipeline(d.pipes.silu_mul);
            e.setBuffer(sc.gate, 0, 0);
            e.setBuffer(sc.up, 0, 1);
            e.setValue(ActArgs{ .count = @intCast(B * c.intermediate) }, 2);
            e.setBuffer(sc.act, 0, 3);
            e.dispatchThreads(mtl.Size.of(B * c.intermediate, 1, 1), mtl.Size.of(256, 1, 1));
            mh.dispatchLinear(w, d.target, e, ly.down, sc.act, 0, sc.y, 0, B, h);
            d.encodeConv(e, sc.y, sc.dyn, ly.mconv_base, sc.resid, B, 1, true);
        }
        d.encodeNorm(e, sc.resid, sc.resid, w.norm, sc.x, B, false);
        const draft_off = h * 2;
        d.encodeTapSlice(e, sc.x, draft_off, sc.xc, depth, h);
        if (d.target.fitq) |fq| if (fq.head) |hd| {
            fq.dense(e, hd, sc.xc, sc.logits, 0, depth, c.vocab);
        } else fwd.denseBf16Off(d.target, e, d.target.weights.head, sc.xc, 0, sc.logits, 0, depth, c.vocab) else {
            fwd.denseBf16Off(d.target, e, d.target.weights.head, sc.xc, 0, sc.logits, 0, depth, c.vocab);
        }
        mh.dispatchLinear(w, d.target, e, w.hidden_proj, sc.xc, 0, sc.hid, 0, depth, c.sel_rank);

        e.setPipeline(d.pipes.topk32);
        e.setBuffer(sc.logits, 0, 0);
        e.setValue(TopkArgs{ .rows = @intCast(depth), .vocab = @intCast(c.vocab), .use_hot = 0 }, 1);
        e.setBuffer(sc.tval, 0, 2);
        e.setBuffer(sc.tid, 0, 3);
        e.setBuffer(sc.ids, 0, 4);
        e.dispatchGroups(mtl.Size.of(depth, 1, 1), mtl.Size.of(256, 1, 1));

        e.setPipeline(d.pipes.walk32);
        e.setBuffer(sc.tval, 0, 0);
        e.setBuffer(sc.tid, 0, 1);
        e.setBuffer(sc.hid, 0, 2);
        e.setBuffer(w.pred_cb.buffer, w.pred_cb.offset, 3);
        e.setBuffer(w.succ_cb.buffer, w.succ_cb.offset, 4);
        e.setValue(WalkArgs{ .slots = @intCast(depth), .rank = @intCast(c.sel_rank), .top_k = @intCast(c.sel_top_k), .vocab = @intCast(c.vocab), .out_mult = c.out_mult }, 5);
        e.setBuffer(sc.seq, 0, 6);
        e.dispatchGroups(mtl.Size.of(1, 1, 1), mtl.Size.of(128, 1, 1));
        e.end();
        cb.commit();
        try waitCb(cb, "propose");

        const seq = sc.seq.slice(u32, B);
        for (0..depth) |j| {
            if (seq[1 + j] >= c.vocab) return error.DraftNonfinite;
            out[j] = seq[1 + j];
            s.held[j] = seq[1 + j];
        }
        s.held_len = @intCast(depth);
        return depth;
    }

    fn encodeNorm(d: *const Drafter, e: mtl.ComputeEncoder, h_buf: mtl.Buffer, r_buf: mtl.Buffer, w_t: anytype, out: mtl.Buffer, rows: usize, add: bool) void {
        const c = d.loaded.config;
        e.setPipeline(d.pipes.norm);
        e.setBuffer(h_buf, 0, 0);
        e.setBuffer(r_buf, 0, 1);
        e.setBuffer(w_t.buffer, w_t.offset, 2);
        e.setValue(NormArgs{ .rows = @intCast(rows), .width = @intCast(c.hidden), .eps = c.eps, .add = @intFromBool(add) }, 3);
        e.setBuffer(out, 0, 4);
        e.dispatchGroups(mtl.Size.of(rows, 1, 1), mtl.Size.of(256, 1, 1));
    }

    fn encodeConv(d: *const Drafter, e: mtl.ComputeEncoder, x_buf: mtl.Buffer, dyn_buf: mtl.Buffer, base_t: anytype, out: mtl.Buffer, rows: usize, side: u32, add: bool) void {
        const c = d.loaded.config;
        e.setPipeline(d.pipes.conv);
        e.setBuffer(x_buf, 0, 0);
        e.setBuffer(dyn_buf, 0, 1);
        e.setBuffer(base_t.buffer, base_t.offset, 2);
        e.setValue(ConvArgs{ .rows = @intCast(rows), .width = @intCast(c.hidden), .block = @intCast(c.block), .gs = @intCast(c.conv_g), .side = side, .add = @intFromBool(add) }, 3);
        e.setBuffer(out, 0, 4);
        e.dispatchThreads(mtl.Size.of(c.hidden, rows, 1), mtl.Size.of(256, 1, 1));
    }

    fn encodeTapSlice(d: *const Drafter, e: mtl.ComputeEncoder, src: mtl.Buffer, src_off: usize, dst: mtl.Buffer, rows: usize, width: usize) void {
        e.setPipeline(d.pipes.tap);
        e.setBuffer(src, src_off, 0);
        e.setValue(TapArgs{ .rows = @intCast(rows), .width = @intCast(width), .ntaps = 1, .slot = 0 }, 1);
        e.setBuffer(dst, 0, 2);
        e.dispatchThreads(mtl.Size.of(width, rows, 1), mtl.Size.of(256, 1, 1));
    }

    /// Expose a `lanes.drafter.Drafter` interface backed by this Metal DFlash2 engine.
    pub fn drafter(d: *Drafter) dr.Drafter {
        return .{ .kind = "DFlash2", .ptr = d, .vtable = &.{ .taps = tapsFn, .facts = factsFn, .open = openFn, .absorb = absorbFn, .hold = holdFn, .held = heldFn, .release = releaseFn } };
    }

    fn cast(ptr: *anyopaque) *Drafter {
        return @ptrCast(@alignCast(ptr));
    }

    fn tapsFn(ptr: *anyopaque) []const u32 {
        return cast(ptr).tapList();
    }

    fn factsFn(ptr: *anyopaque) dr.Facts {
        const d = cast(ptr);
        return .{ .fixed_block = true, .depth = @intCast(d.loaded.config.block - 1), .step_ms = d.step_ms, .plain_guard = false };
    }

    fn openFn(ptr: *anyopaque, stream: *Stream) anyerror!void {
        const d = cast(ptr);
        if (d.streams.contains(stream)) return error.DraftStreamOpen;
        var slot: usize = 0;
        while (slot < d.slots.len) : (slot += 1) {
            var taken = false;
            var it = d.streams.valueIterator();
            while (it.next()) |v| if (v.* == slot) {
                taken = true;
            };
            if (!taken) break;
        }
        if (slot >= d.slots.len) return error.LlamaDrafterBusy;
        d.resetSlot(slot);
        try d.streams.put(d.gpa, stream, slot);
    }

    fn absorbFn(ptr: *anyopaque, items: []const dr.Absorb) anyerror!void {
        const d = cast(ptr);
        for (items) |it| {
            const slot = d.streams.get(it.stream) orelse return error.DraftStreamUnknown;
            const buf = mtl.Buffer{ .id = @ptrFromInt(it.features.buffer) };
            const base_row = it.features.offset / it.features.row_bytes;
            try d.absorbTaps(slot, buf, base_row, @intCast(it.start), it.features.rows);
        }
    }

    fn holdFn(ptr: *anyopaque, items: []const dr.Hold) anyerror!void {
        const d = cast(ptr);
        for (items) |it| {
            const slot = d.streams.get(it.stream) orelse return error.DraftStreamUnknown;
            var tmp: [16]u32 = undefined;
            _ = try d.proposeBlock(slot, it.pending, @intCast(it.position - 1), tmp[0..it.depth]);
        }
    }

    fn heldFn(ptr: *anyopaque, streams: []const *Stream, out: []const []u32) anyerror!void {
        const d = cast(ptr);
        for (streams, out) |stream, tokens| {
            const slot = d.streams.get(stream) orelse return error.DraftStreamUnknown;
            if (tokens.len > d.slots[slot].held_len) return error.DraftHeldFewer;
            @memcpy(tokens, d.slots[slot].held[0..tokens.len]);
        }
    }

    fn releaseFn(ptr: *anyopaque, stream: *Stream) void {
        const d = cast(ptr);
        if (d.streams.fetchRemove(stream)) |e| d.resetSlot(e.value);
    }
};

fn encodeBf16Embed(target: *const Model, e: mtl.ComputeEncoder, ids: mtl.Buffer, out: mtl.Buffer, rows: usize, width: usize) void {
    const Args = extern struct { rows: u32 = 0, width: u32 = 0, heads: u32 = 0, eps: f32 = 0 };
    e.setPipeline(target.pipe(.embed));
    e.setBuffer(ids, 0, 0);
    e.setBuffer(target.weights.embed.buf, target.weights.embed.off, 1);
    e.setValue(Args{ .rows = @intCast(rows), .width = @intCast(width) }, 2);
    e.setBuffer(out, 0, 3);
    e.dispatchThreads(mtl.Size.of(width, rows, 1), mtl.Size.of(256, 1, 1));
}
