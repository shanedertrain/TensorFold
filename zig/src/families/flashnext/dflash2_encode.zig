//! The DFlash2 drafter's passes on Flash Next's encoder: taps into its context ring, and the 8-row block whose
const std = @import("std");
const mtl = @import("metal");
const fz = @import("replay.zig");
const df = @import("dflash2.zig");
const variants = fz.variants;
const Buf = fz.Buf;
const Run = fz.Run;
const Model = fz.Model;
const Drafter = df.Drafter;
const Linear = df.Linear;
const D = fz.D;
const VOCAB = fz.VOCAB;
const BLOCK = df.BLOCK;

/// Arena words the verdict leaves for the next round: the kept rows, the cache length, the last window's first row.
const AR_KEEP = 0;
const AR_END = 1;
const AR_LAST = fz.AR_ABS_KV;

fn fence(r: *Run) void {
    if (!r.serial) r.enc.barrier();
}

fn bind(e: mtl.ComputeEncoder, bufs: []const Buf) void {
    for (bufs, 0..) |x, i| e.setBuffer(x.b, x.off, i);
}

const LinArgs = extern struct { rows: u32, n: u32, k: u32, x_stride: u32, y_stride: u32 };

/// y [rows][l.n] = x [rows][l.k] times l's rows; every weight read once for up to CHUNK rows.
pub fn linear(d: *const Drafter, l: Linear, x: Buf, y: Buf, rows: usize) void {
    product(d, l, x, y, rows, false);
}

/// `linear`, with `wide` y in fp32 (bf16 weights, 8 rows at most).
fn product(d: *const Drafter, l: Linear, x: Buf, y: Buf, rows: usize, wide: bool) void {
    std.debug.assert(rows >= 1 and rows <= df.CHUNK and (!wide or (rows <= 8 and !l.q4)));
    const e = d.r.enc;
    const a: LinArgs = .{ .rows = @intCast(rows), .n = l.n, .k = l.k, .x_stride = l.k, .y_stride = l.n };
    if (l.q4) {
        e.setPipeline(d.pipe(if (rows <= 8) .q4_8 else .q4_32));
        bind(e, &.{ x, l.w, l.s, l.b });
        e.setValue(a, 4);
        e.setBuffer(y.b, y.off, 5);
    } else {
        e.setPipeline(d.pipe(if (wide) .linear8f else if (rows <= 8) .linear8 else .linear32));
        bind(e, &.{ x, l.w });
        e.setValue(a, 2);
        e.setBuffer(y.b, y.off, 3);
    }
    e.dispatchGroups(mtl.Size.of((l.n + 7) / 8, 1, 1), mtl.Size.of(256, 1, 1));
    fence(d.r);
}

fn norm(d: *const Drafter, x: Buf, w: Buf, y: Buf, rows: usize) void {
    const e = d.r.enc;
    e.setPipeline(d.pipe(.norm));
    bind(e, &.{ x, w });
    e.setValue(extern struct { width: u32, eps: f32 }{ .width = d.c.hidden, .eps = d.c.eps }, 2);
    e.setBuffer(y.b, y.off, 3);
    e.dispatchGroups(mtl.Size.of(rows, 1, 1), mtl.Size.of(256, 1, 1));
    fence(d.r);
}

/// A block's convolution: branch 0 (the sublayer's input) or 1 (its output, `residual` added).
fn conv(d: *const Drafter, x: Buf, dyn: Buf, base: Buf, residual: ?Buf, y: Buf, branch: u32) void {
    const e = d.r.enc;
    e.setPipeline(d.pipe(.conv));
    bind(e, &.{ x, dyn, base, residual orelse x });
    const a = extern struct { rows: u32, width: u32, group: u32, block: u32, branch: u32, residual: u32 }{ .rows = BLOCK, .width = d.c.hidden, .group = d.c.group, .block = BLOCK, .branch = branch, .residual = @intFromBool(residual != null) };
    e.setValue(a, 4);
    e.setBuffer(y.b, y.off, 5);
    e.dispatchThreads(mtl.Size.of(d.c.hidden, BLOCK, 1), mtl.Size.of(256, 1, 1));
    fence(d.r);
}

/// Where rows' positions and kept count come from: an arena word (-1: the given value).
const At = struct { word: i32 = -1, value: u32 = 0 };

const QkArgs = extern struct { rows: u32, heads: u32, x_stride: u32, v_stride: u32, ring: u32, kv: u32, eps: f32, theta: f32, pos_word: i32, keep_word: i32, pos0: u32, keep0: u32 };

/// Heads of `x` normed and rotated at their positions: queries into `y`, or keys into layer `l`'s ring with v's rows.
fn qk(d: *const Drafter, x: Buf, w: Buf, v: ?Buf, l: ?*const df.Layer, y: Buf, rows: usize, pos: At, keep: At) void {
    const c = &d.c;
    const r = d.r;
    const e = r.enc;
    const kv = l != null;
    const heads = if (kv) c.kv_heads else c.heads;
    const a: QkArgs = .{ .rows = @intCast(rows), .heads = heads, .x_stride = heads * c.head_dim, .v_stride = c.kv_heads * c.head_dim, .ring = df.RING, .kv = @intFromBool(kv), .eps = c.eps, .theta = c.theta, .pos_word = pos.word, .keep_word = keep.word, .pos0 = pos.value, .keep0 = keep.value };
    e.setPipeline(d.pipe(.qk));
    bind(e, &.{ x, w, v orelse x, r.ar });
    e.setValue(a, 4);
    const out = if (l) |layer| layer.keys else y;
    const vout = if (l) |layer| layer.vals else y;
    e.setBuffer(out.b, out.off, 5);
    e.setBuffer(vout.b, vout.off, 6);
    e.dispatchGroups(mtl.Size.of(heads, rows, 1), mtl.Size.of(32, 1, 1));
    fence(r);
}

/// Context rows from `src` (taps, CHUNK at most) into every layer's ring: fused, normed, each layer's keys and
fn absorbRows(d: *const Drafter, src: Buf, rows: usize, pos: At, keep: At) void {
    const s = &d.s;
    linear(d, d.fc, src, s.fcx, rows);
    norm(d, s.fcx, d.hidden_norm, s.hn, rows);
    for (&d.layers) |*l| {
        linear(d, l.k, s.hn, s.kr, rows);
        linear(d, l.v, s.hn, s.vr, rows);
        qk(d, s.kr, l.k_norm, s.vr, l, s.kr, rows, pos, keep);
    }
}

/// The last window's `rows` taps into the context at the positions it verified, its kept rows only (the verdict's).
pub fn absorbWindow(d: *const Drafter, rows: usize) void {
    absorbRows(d, d.taps.win, rows, .{ .word = AR_LAST }, .{ .word = AR_KEEP });
}

/// The prompt's kept taps, positions taps.lo to `end`, into the context in their own command buffer; the reply's
pub fn absorbPrompt(d: *Drafter, m: *Model, end: usize) !void {
    const r = d.r;
    const lo = d.taps.lo;
    d.begin = @intCast(lo);
    if (end <= lo) return;
    const row_bytes = @as(usize, d.c.tapWidth()) * 2;
    const cb = r.queue.commandBuffer();
    r.begin(cb, .serial);
    errdefer if (r.fsr != null) r.abort();
    var at = lo;
    while (at < end) {
        const n = @min(df.CHUNK, end - at);
        absorbRows(d, d.taps.pre.at((at - lo) * row_bytes), n, .{ .value = @intCast(at) }, .{ .value = @intCast(n) });
        at += n;
    }
    try m.finish(cb);
}

/// The block after wids[0] at cache length: `slots` (1..BLOCK-1) mask rows' selector path into wids.
pub fn block(d: *const Drafter, m: *Model, wids: Buf, md: Buf, slots_in: usize) !void {
    const r = d.r; // r.enc read at each launch: the head's lane encodes between them
    const c = &d.c;
    const s = &d.s;
    const slots = @max(@as(usize, 1), @min(slots_in, BLOCK - 1));
    r.enc.setPipeline(d.pipe(.ids));
    r.enc.setBuffer(wids.b, wids.off, 0);
    r.enc.setValue(c.mask, 1);
    r.enc.setBuffer(s.ids.b, s.ids.off, 2);
    r.enc.dispatchThreads(mtl.Size.of(BLOCK, 1, 1), mtl.Size.of(BLOCK, 1, 1));
    fence(r);
    if (m.fitq_embed) |fe| r.fitq.?.embed(r, fe, s.ids, BLOCK, s.h[0]) else { // a FITQ target's embedding rows
        var ce: [2]variants.Const = undefined;
        try variants.callAs(r, "mtp:qa_embed_rows@embed", BLOCK, &.{ s.ids, m.embed[0], m.embed[1], m.embed[2] }, &.{s.h[0]}, variants.width(&ce, "BITS", "GS", m.embed_w));
    }
    const here: At = .{ .word = AR_END };
    const a = s.h[0];
    const b = s.h[1];
    for (&d.layers) |*l| {
        norm(d, a, l.in_norm, s.xn, BLOCK);
        linear(d, l.attn_conv.proj, s.xn, s.dyn, BLOCK);
        conv(d, s.xn, s.dyn, l.attn_conv.base, null, s.xc, 0);
        linear(d, l.q, s.xc, s.q, BLOCK);
        linear(d, l.k, s.xc, s.kr, BLOCK);
        linear(d, l.v, s.xc, s.vr, BLOCK);
        qk(d, s.q, l.q_norm, null, null, s.qr, BLOCK, here, .{ .value = BLOCK });
        qk(d, s.kr, l.k_norm, s.vr, l, s.kr, BLOCK, here, .{ .value = BLOCK });
        attend(d, l);
        linear(d, l.o, s.attn, s.ob, BLOCK);
        conv(d, s.ob, s.dyn, l.attn_conv.base, a, b, 1);
        norm(d, b, l.post_norm, s.xn, BLOCK);
        linear(d, l.mlp_conv.proj, s.xn, s.dyn, BLOCK);
        conv(d, s.xn, s.dyn, l.mlp_conv.base, null, s.xc, 0);
        linear(d, l.gate, s.xc, s.g, BLOCK);
        linear(d, l.up, s.xc, s.u, BLOCK);
        r.enc.setPipeline(d.pipe(.swiglu));
        bind(r.enc, &.{ s.g, s.u });
        r.enc.setValue(extern struct { rows: u32, width: u32 }{ .rows = BLOCK, .width = c.intermediate }, 2);
        r.enc.setBuffer(s.act.b, s.act.off, 3);
        r.enc.dispatchThreads(mtl.Size.of(c.intermediate, BLOCK, 1), mtl.Size.of(256, 1, 1));
        fence(r);
        linear(d, l.down, s.act, s.ob, BLOCK);
        conv(d, s.ob, s.dyn, l.mlp_conv.base, b, a, 1);
    }
    norm(d, a.at(@as(usize, c.hidden) * 2), d.norm, s.fin, slots);
    try head(m, m.head, slots, s.fin, md, s.logits);
    product(d, d.hproj, s.fin, s.proj, slots, true); // the selector's projection stays fp32
    topk(d, slots, VOCAB);
    r.enc.setPipeline(d.pipe(.walk));
    bind(r.enc, &.{ s.uv, s.ui, s.proj, d.pred, d.succ });
    r.enc.setValue(extern struct { slots: u32, rank: u32, top: u32, vocab: u32, hot_n: u32 }{ .slots = @intCast(slots), .rank = c.rank, .top = c.topk, .vocab = c.vocab, .hot_n = 0 }, 5);
    r.enc.setBuffer(wids.b, wids.off, 6);
    r.enc.setBuffer(s.ui.b, s.ui.off, 7);
    r.enc.dispatchGroups(mtl.Size.of(1, 1, 1), mtl.Size.of(c.rank, 1, 1));
    fence(r);
}

const AttnArgs = extern struct { heads: u32, kv_heads: u32, ring: u32, window: u32, block: u32, begin: u32, pos_word: i32, pos0: u32, scale: f32 };

/// Every block row's heads over its sliding window of context and the whole block.
fn attend(d: *const Drafter, l: *const df.Layer) void {
    const c = &d.c;
    const r = d.r;
    const e = r.enc;
    e.setPipeline(d.pipe(.attn));
    bind(e, &.{ d.s.qr, l.keys, l.vals, r.ar });
    const a: AttnArgs = .{ .heads = c.heads, .kv_heads = c.kv_heads, .ring = df.RING, .window = c.window, .block = BLOCK, .begin = d.begin, .pos_word = AR_END, .pos0 = 0, .scale = 1.0 / @sqrt(@as(f32, @floatFromInt(c.head_dim))) };
    e.setValue(a, 4);
    e.setBuffer(d.s.attn.b, d.s.attn.off, 5);
    e.dispatchGroups(mtl.Size.of(c.heads, BLOCK, 1), mtl.Size.of(128, 1, 1));
    fence(r);
}

/// The target's output head over the `slots` mask rows.
fn head(m: *Model, lane: fz.Lane, slots: usize, x: Buf, md: Buf, logits: Buf) !void {
    const r = m.r;
    const rows = r.rows;
    const dims = m.t.mdims;
    defer {
        r.rows = rows;
        m.t.mdims = dims;
    }
    r.rows = slots;
    m.t.mdims = md;
    try m.lane(x, D, lane, "lane_qmm_bytes_grouped@head", logits);
}

const TopArgs = extern struct { n: u32, stride: u32, chunks: u32, from_ids: u32, k: u32 };

/// Each mask row's best `topk` logits over `vocab_n`: the best of each 2048, then the best of those.
fn topk(d: *const Drafter, rows: usize, vocab_n: u32) void {
    const s = &d.s;
    const e = d.r.enc;
    const k = d.c.topk;
    const chunks: u32 = (vocab_n + 2047) / 2048;
    e.setPipeline(d.pipe(.topk));
    bind(e, &.{ s.logits, s.tv, s.ti });
    e.setValue(TopArgs{ .n = vocab_n, .stride = vocab_n, .chunks = chunks, .from_ids = 0, .k = k }, 3);
    bind4(e, s.tv, s.ti);
    e.dispatchGroups(mtl.Size.of(chunks, rows, 1), mtl.Size.of(1024, 1, 1));
    fence(d.r);
    bind(e, &.{ s.logits, s.tv, s.ti });
    e.setValue(TopArgs{ .n = chunks * k, .stride = chunks * k, .chunks = 1, .from_ids = 1, .k = k }, 3);
    bind4(e, s.uv, s.ui);
    e.dispatchGroups(mtl.Size.of(1, rows, 1), mtl.Size.of(1024, 1, 1));
    fence(d.r);
}

fn bind4(e: mtl.ComputeEncoder, v: Buf, i: Buf) void {
    e.setBuffer(v.b, v.off, 4);
    e.setBuffer(i.b, i.off, 5);
}
