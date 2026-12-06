//! Concurrent Metal FITQ 1.0 forward pass for Inkling 2 Mini (dispatched by forward.runShared when model.fitq != null).
const std = @import("std");
const mtl = @import("metal");
const ck = @import("../../../core/checkpoint_metal.zig");
const layer_plan = @import("../plan.zig");
const ap = @import("attention_plan.zig");
const attention = @import("attention.zig");
const glue = @import("glue.zig");
const loop = @import("loop.zig");
const state = @import("state.zig");
const tree = @import("tree.zig");
const sample = @import("sample.zig");
const model_file = @import("model.zig");
const fitq_w = @import("fitq_weights.zig");
const fwd = @import("forward.zig");
const Model = model_file.Model;
const Ref = state.Ref;

const RArgs = extern struct { count: u32, boundary: u32 = 0 };
const NormArgs = extern struct { rows: u32, width: u32, heads: u32 = 0, bits: u32 = 0, group: u32 = 0, eps: f32 };
const AttnRefs = struct { q: Ref, rel: Ref, gate: Ref, k: Ref, v: Ref };

fn r(t: ck.Tensor) Ref {
    return .{ .buf = t.buffer, .off = t.offset };
}
fn at(buf: mtl.Buffer, off: usize) Ref {
    return .{ .buf = buf, .off = off };
}
fn row(buf: mtl.Buffer, i: usize, row_bytes: usize) Ref {
    return at(buf, i * row_bytes);
}
fn a(x_: Ref) attention.Ref {
    return .{ .buf = x_.buf, .off = x_.off };
}
fn l(x_: Ref) loop.Ref {
    return .{ .buf = x_.buf, .off = x_.off };
}
fn arRow(s: *state.Scratch, role: usize, rows: usize, i: usize, gated: bool) Ref {
    return at(if (gated) s.gated else s.ar, (role * rows + i) * state.hidden * 4);
}
fn messageRow(s: *state.Scratch, core: usize, role: usize, i: usize) Ref {
    return at(s.messages, ((i * state.message_entries + core * 4 + role) * state.hidden) * 4);
}

fn runtime(m: *const Model, e: mtl.ComputeEncoder, op: model_file.RuntimeOp, refs: []const Ref, count: usize, boundary: usize) void {
    e.setPipeline(m.runtime[@backingInt(op)]);
    for (refs, 0..) |r_, i| e.setBuffer(r_.buf, r_.off, i);
    e.setValue(RArgs{ .count = @intCast(count), .boundary = @intCast(boundary) }, refs.len);
    e.dispatchThreads(mtl.Size.of(count, 1, 1), mtl.Size.of(256, 1, 1));
}

fn copyBf16(m: *const Model, e: mtl.ComputeEncoder, from: Ref, to: Ref, count: usize) void {
    runtime(m, e, .copy_bf16, &.{ from, to }, count, 0);
}
fn captureTap(m: *const Model, e: mtl.ComputeEncoder, from: Ref, to: Ref, rows: usize, channel: usize) void {
    std.debug.assert(channel < state.feature_taps);
    runtime(m, e, .capture_tap, &.{ from, to }, rows * state.hidden, channel);
}
fn widen(m: *const Model, e: mtl.ComputeEncoder, from: Ref, to: Ref, count: usize) void {
    runtime(m, e, .widen, &.{ from, to }, count, 0);
}

fn norm(m: *const Model, e: mtl.ComputeEncoder, input: Ref, weight: ck.Tensor, out: Ref, rows: usize) void {
    e.setPipeline(m.norm);
    e.setBuffer(input.buf, input.off, 0);
    e.setBuffer(weight.buffer, weight.offset, 1);
    e.setValue(NormArgs{ .rows = @intCast(rows), .width = state.hidden, .eps = 1e-6 }, 2);
    e.setBuffer(out.buf, out.off, 3);
    e.dispatchGroups(mtl.Size.of(rows, 1, 1), mtl.Size.of(256, 1, 1));
}

fn bankAndReset(m: *const Model, e: mtl.ComputeEncoder, s: *state.Scratch, rows: usize) void {
    for (0..rows) |i| {
        copyBf16(m, e, at(s.blocks, (i * state.block_slots + 2) * state.hidden * 2), row(s.bank0, i, state.hidden * 2), state.hidden);
    }
    copyBf16(m, e, at(s.p, 0), at(s.bank1, 0), rows * state.hidden);
    e.barrier();
    loop.crossPassMessageAttention(&m.loop, e, l(at(s.bank0, 0)), l(at(s.bank1, 0)), l(r(m.weights.cross_queries)), l(r(m.weights.cross_kv_queries)), l(at(s.messages, 0)), @intCast(rows));
    copyBf16(m, e, at(s.prelude, 0), at(s.p, 0), rows * state.hidden);
    e.barrier();
}

fn prepareAttentionInputs(m: *const Model, fq: *fitq_w.State, e: mtl.ComputeEncoder, s: *state.Scratch, v: *const layer_plan.Visit, rows: usize) void {
    const lp = m.weight_plan.at(v.layer);
    const w = &m.weights.layers[v.layer];
    if (v.layer == 0) {
        widen(m, e, at(s.p, 0), at(s.ar, 0), rows * state.hidden);
    } else {
        const q = m.weights.attn_queries[v.layer - 1];
        glue.arRows(&m.glue, e, at(s.blocks, 0), at(s.partial, 0), r(q), at(s.ar, 0), lp.attn_sources, lp.attn_queries, @intCast(rows));
    }
    e.barrier();
    if (v.hasMessages()) {
        const controllers = w.controllers.?;
        const core = v.layer - 6;
        var hs: [3]Ref = undefined;
        var ms: [3]Ref = undefined;
        var downs: [3]Ref = undefined;
        var forgets: [3]Ref = undefined;
        var gains: [3]Ref = undefined;
        var outs: [3]Ref = undefined;
        var norms: [3]Ref = undefined;
        var zetas: [3]Ref = undefined;
        for (0..3) |role| {
            const c = controllers[role];
            const source_role = if (lp.kind == .local) 0 else role;
            hs[role] = arRow(s, source_role, rows, 0, false);
            ms[role] = messageRow(s, core, role, 0);
            downs[role] = r(c.down);
            forgets[role] = r(c.forget);
            gains[role] = r(c.gain);
            outs[role] = arRow(s, role, rows, 0, true);
            norms[role] = at(fq.gate_norm3, role * state.max_rows * 2 * state.hidden * 2);
            zetas[role] = at(fq.gate_zeta3, role * state.max_rows * 64 * 4);
        }
        glue.fitqLoopGates3(&m.glue, m.loop.norm, e, hs, ms, state.message_entries * state.hidden, downs, forgets, gains, outs, norms, zetas, @intCast(rows));
        e.barrier();
    }
    const gated = v.hasMessages();
    if (!gated and lp.kind == .local) {
        norm(m, e, arRow(s, 0, rows, 0, false), w.attn.q_norm, at(s.q_norm, 0), rows);
    } else {
        norm(m, e, arRow(s, 0, rows, 0, gated), w.attn.q_norm, at(s.q_norm, 0), rows);
        norm(m, e, arRow(s, 1, rows, 0, gated), w.attn.k_norm, at(s.k_norm, 0), rows);
        norm(m, e, arRow(s, 2, rows, 0, gated), w.attn.v_norm, at(s.v_norm, 0), rows);
    }
    e.barrier();
}

fn staticPostConv(m: *const Model, e: mtl.ComputeEncoder, s: *state.Scratch, cache: *state.Cache, slot: usize, conv_state: usize, raw: Ref, weight: ck.Tensor, out: Ref, base: usize, rows: usize, is_tree: bool) void {
    const channels = state.convWidth(conv_state);
    if (cache.pending == null and !is_tree) {
        glue.fitqConvStatic(&m.glue, e, cache.history(slot, conv_state), at(raw.buf, raw.off + base * channels * 2), r(weight), at(out.buf, out.off + base * channels * 2), @intCast(rows), @intCast(channels));
        return;
    }
    const taps = cache.staged(slot, conv_state, 0);
    copyBf16(m, e, cache.history(slot, conv_state), taps, 3 * channels);
    copyBf16(m, e, at(raw.buf, raw.off + base * channels * 2), cache.staged(slot, conv_state, 3), rows * channels);
    e.barrier();
    if (is_tree) {
        tree.convStatic(&m.tree, e, taps, r(weight), at(s.conv_src, base * 4 * 4), at(out.buf, out.off + base * channels * 2), @intCast(rows), @intCast(channels));
    } else {
        glue.convStatic(&m.glue, e, taps, r(weight), at(out.buf, out.off + base * channels * 2), @intCast(rows), @intCast(channels));
    }
}

fn convInputForAttention(m: *const Model, e: mtl.ComputeEncoder, s: *state.Scratch, cache: *state.Cache, v: *const layer_plan.Visit, base: usize, rows: usize, key: bool, raw_src: Ref, is_tree: bool) void {
    const lp = m.weight_plan.at(v.layer);
    const w = &m.weights.layers[v.layer];
    const raw = if (key) at(s.k_conv, base * state.kv_width * 2) else at(s.v_conv, base * state.kv_width * 2);
    const projected = at(raw_src.buf, raw_src.off + base * state.kv_width * 2);
    const normalized = if (key) at(s.k_norm, 0) else if (v.hasMessages() or lp.kind == .global) at(s.v_norm, 0) else at(s.q_norm, 0);
    if (cache.pending == null and !is_tree) {
        const hist = cache.history(v.cache_slot, if (key) 0 else 1);
        switch (if (key) w.attn.k_conv else w.attn.v_conv) {
            .static => |weight| glue.fitqConvStatic(&m.glue, e, hist, projected, r(weight), raw, @intCast(rows), state.kv_width),
            .dynamic => |d| glue.fitqConvDynamic(&m.glue, e, hist, projected, at(normalized.buf, normalized.off + base * state.hidden * 2), r(d.static_w), r(d.projection), at(s.gate_zeta, 0), raw, @intCast(rows), state.kv_width),
        }
        return;
    }
    const taps = cache.staged(v.cache_slot, if (key) 0 else 1, 0);
    copyBf16(m, e, cache.history(v.cache_slot, if (key) 0 else 1), taps, 3 * state.kv_width);
    copyBf16(m, e, projected, cache.staged(v.cache_slot, if (key) 0 else 1, 3), rows * state.kv_width);
    e.barrier();
    switch (if (key) w.attn.k_conv else w.attn.v_conv) {
        .static => |weight| if (is_tree) tree.convStatic(&m.tree, e, taps, r(weight), at(s.conv_src, base * 4 * 4), raw, @intCast(rows), state.kv_width) else glue.convStatic(&m.glue, e, taps, r(weight), raw, @intCast(rows), state.kv_width),
        .dynamic => |d| if (is_tree) tree.convDynamic(&m.tree, e, taps, at(normalized.buf, normalized.off + base * state.hidden * 2), r(d.static_w), r(d.projection), at(s.conv_src, base * 4 * 4), raw, @intCast(rows), state.kv_width) else glue.convDynamic(&m.glue, e, taps, at(normalized.buf, normalized.off + base * state.hidden * 2), r(d.static_w), r(d.projection), raw, @intCast(rows), state.kv_width),
    }
}

fn attendSegments(m: *const Model, fq: *fitq_w.State, e: mtl.ComputeEncoder, s: *state.Scratch, v: *const layer_plan.Visit, segments: []const fwd.Segment, seg_meta: []const fwd.SegMeta, meta_override: ?attention.RowMeta, ar: AttnRefs) !void {
    const w = &m.weights.layers[v.layer];
    const lp = m.weight_plan.at(v.layer);
    const prep = ap.Prep{ .qk_clip = m.config.text.qk_clip, .rel_clip = m.config.text.rel_clip, .floor = @floatFromInt(m.config.text.log_floor), .alpha = m.config.text.log_alpha, .eps = m.config.text.eps };
    const proj_ref = a(r(w.attn.rel_projection));
    const all_inplace = blk: {
        for (segments, seg_meta) |seg, sm| if (seg.cache.pending != null or sm.is_tree) break :blk false;
        break :blk true;
    };
    const vn = if (v.hasMessages() or lp.kind == .global) at(s.v_norm, 0) else at(s.q_norm, 0);
    if (all_inplace and w.attn.k_conv == .dynamic and w.attn.v_conv == .dynamic) {
        const kd = w.attn.k_conv.dynamic;
        const vd = w.attn.v_conv.dynamic;
        var base: usize = 0;
        e.setPipeline(m.glue.fitq_conv_dyn_proj);
        for (segments) |seg| {
            const args: extern struct { rows: u32 } = .{ .rows = @intCast(seg.rows) };
            inline for (.{ .{ at(s.k_norm, base * state.hidden * 2), r(kd.projection), at(fq.gate_zeta3, base * 32 * 4) }, .{ at(vn.buf, vn.off + base * state.hidden * 2), r(vd.projection), at(fq.gate_zeta3, (state.max_rows + base) * 32 * 4) } }) |pair| {
                inline for (pair, 0..) |rf, i| e.setBuffer(rf.buf, rf.off, i);
                e.setValue(args, 3);
                e.dispatchGroups(mtl.Size.of(32, @intCast(seg.rows), 1), mtl.Size.of(128, 1, 1));
            }
            base += seg.rows;
        }
        e.barrier();
        base = 0;
        e.setPipeline(m.glue.fitq_conv_dyn_apply);
        for (segments) |seg| {
            const args: extern struct { rows: u32, channels: u32 } = .{ .rows = @intCast(seg.rows), .channels = state.kv_width };
            inline for (.{
                .{ seg.cache.history(v.cache_slot, 0), at(ar.k.buf, ar.k.off + base * state.kv_width * 2), r(kd.static_w), at(fq.gate_zeta3, base * 32 * 4), at(s.k_conv, base * state.kv_width * 2) },
                .{ seg.cache.history(v.cache_slot, 1), at(ar.v.buf, ar.v.off + base * state.kv_width * 2), r(vd.static_w), at(fq.gate_zeta3, (state.max_rows + base) * 32 * 4), at(s.v_conv, base * state.kv_width * 2) },
            }) |tup| {
                inline for (tup, 0..) |rf, i| e.setBuffer(rf.buf, rf.off, i);
                e.setValue(args, 5);
                e.dispatchThreads(mtl.Size.of(state.kv_width, 1, 1), mtl.Size.of(256, 1, 1));
            }
            base += seg.rows;
        }
    } else {
        var base: usize = 0;
        for (segments, seg_meta) |seg, sm| {
            convInputForAttention(m, e, s, seg.cache, v, base, seg.rows, true, ar.k, sm.is_tree);
            convInputForAttention(m, e, s, seg.cache, v, base, seg.rows, false, ar.v, sm.is_tree);
            base += seg.rows;
        }
    }
    e.barrier();
    var any_tree = false;
    for (seg_meta) |sm| if (sm.is_tree) {
        any_tree = true;
    };
    var layers: [state.max_segments]ap.Layer = undefined;
    var rrs: [state.max_segments]ap.Rows = undefined;
    var metas: [state.max_segments]attention.RowMeta = undefined;
    var kvs: [state.max_segments]attention.Cache = undefined;
    var bases: [state.max_segments]usize = undefined;
    var launches: [state.max_segments]ap.Launch = undefined;
    var base: usize = 0;
    for (segments, seg_meta, 0..) |seg, sm, si| {
        const rows = seg.rows;
        const l0 = seg.cache.attentionLayer(&m.weight_plan, v.cache_slot, rows);
        layers[si] = .{ .window = l0.window, .ring = @intCast(seg.cache.ring(v.cache_slot)), .chunk = l0.chunk, .tau = l0.tau };
        rrs[si] = .{ .rows = @intCast(rows), .heads = 24, .kv_heads = 8, .last_pos = @intCast(seg.cache.len + sm.max_depth), .streams = 1 };
        metas[si] = meta_override orelse attention.RowMeta{ .pos = a(at(s.pos, base * 4)), .seg_of = a(at(s.seg_of, base * 4)), .segs = a(at(s.segs, 0)), .prompt_segs = a(at(s.segs, si * @sizeOf(ap.Seg))) };
        kvs[si] = .{ .k = a(seg.cache.keys(v.cache_slot)), .v = a(seg.cache.values(v.cache_slot)) };
        bases[si] = base;
        const raw_refs = [4]attention.Ref{ a(at(ar.q.buf, ar.q.off + base * state.query_width * 2)), a(at(s.k_conv, base * state.kv_width * 2)), a(at(s.v_conv, base * state.kv_width * 2)), a(at(ar.rel.buf, ar.rel.off + base * state.rel_width * 2)) };
        if (sm.is_tree) {
            attention.prepTree(&m.attention, e, rrs[si], layers[si], prep, metas[si], raw_refs, .{ a(r(w.attn.q_scale)), a(r(w.attn.rel_scale)) }, a(at(s.q_prep, base * state.query_width * 2)), a(at(s.rel_prep, base * state.rel_width * 2)), kvs[si]);
        } else {
            attention.prep(&m.attention, e, rrs[si], layers[si], prep, metas[si], raw_refs, .{ a(r(w.attn.q_scale)), a(r(w.attn.rel_scale)) }, a(at(s.q_prep, base * state.query_width * 2)), a(at(s.rel_prep, base * state.rel_width * 2)), kvs[si]);
        }
        base += rows;
    }
    e.barrier();
    if (any_tree) {
        for (segments, seg_meta, 0..) |seg, sm, si| {
            const b0 = bases[si];
            if (sm.is_tree) {
                try attention.attendTree(&m.attention, e, rrs[si], layers[si], state.max_attention_stride, @intCast(seg.cache.len), metas[si], a(at(s.tree_paths, b0 * state.window_rows * 4)), a(at(s.tree_tail_o, b0 * 24 * ap.head_dim * 4)), a(at(s.tree_tail_ml, b0 * 24 * 8)), a(at(s.q_prep, b0 * state.query_width * 2)), kvs[si], a(at(s.rel_prep, b0 * state.rel_width * 2)), proj_ref, a(at(s.part_o, b0 * 24 * state.max_attention_stride * ap.head_dim * 4)), a(at(s.part_ml, b0 * 24 * state.max_attention_stride * 8)), a(at(s.sink, b0 * 24 * 2)), a(at(ar.gate.buf, ar.gate.off + b0 * state.query_width * 2)), a(at(s.att, b0 * state.query_width * 2)));
            } else {
                try attention.attend(&m.attention, e, rrs[si], layers[si], state.max_attention_stride, 0, metas[si], a(at(s.q_prep, b0 * state.query_width * 2)), kvs[si], a(at(s.rel_prep, b0 * state.rel_width * 2)), proj_ref, a(at(s.part_o, b0 * 24 * state.max_attention_stride * ap.head_dim * 4)), a(at(s.part_ml, b0 * 24 * state.max_attention_stride * 8)), a(at(s.sink, b0 * 24 * 2)), a(at(ar.gate.buf, ar.gate.off + b0 * state.query_width * 2)), a(at(s.att, b0 * state.query_width * 2)));
            }
            e.barrier();
        }
        return;
    }
    for (segments, 0..) |_, si| {
        const b0 = bases[si];
        launches[si] = try attention.attendScores(&m.attention, e, rrs[si], layers[si], state.max_attention_stride, 0, metas[si], a(at(s.q_prep, b0 * state.query_width * 2)), kvs[si], a(at(s.rel_prep, b0 * state.rel_width * 2)), proj_ref, a(at(s.part_o, b0 * 24 * state.max_attention_stride * ap.head_dim * 4)), a(at(s.part_ml, b0 * 24 * state.max_attention_stride * 8)));
    }
    e.barrier();
    for (segments, 0..) |_, si| {
        const b0 = bases[si];
        attention.attendMerge(&m.attention, e, rrs[si], layers[si], launches[si], a(at(s.part_o, b0 * 24 * state.max_attention_stride * ap.head_dim * 4)), a(at(s.part_ml, b0 * 24 * state.max_attention_stride * 8)), a(at(s.sink, b0 * 24 * 2)), a(at(ar.gate.buf, ar.gate.off + b0 * state.query_width * 2)), metas[si].pos, a(at(s.att, b0 * state.query_width * 2)));
    }
    e.barrier();
}

fn visit(m: *const Model, fq: *fitq_w.State, e: mtl.ComputeEncoder, s: *state.Scratch, v: *const layer_plan.Visit, segments: []const fwd.Segment, seg_meta: []const fwd.SegMeta, rows: usize, taps: ?state.Ref, meta_override: ?attention.RowMeta) !void {
    const lp = m.weight_plan.at(v.layer);
    const gated = v.hasMessages();
    if (taps) |to| {
        const channel: ?usize = switch (v.cache_slot) { 5 => 0, 23 => 1, 41 => 2, else => null };
        if (channel) |ch| captureTap(m, e, at(s.p, 0), to, rows, ch);
    }
    if (v.pass > 1 and v.layer == 6) bankAndReset(m, e, s, rows);
    const w = &m.weights.layers[v.layer];
    widen(m, e, at(s.p, 0), at(s.partial, 0), rows * state.hidden);
    e.barrier();
    prepareAttentionInputs(m, fq, e, s, v, rows);
    const knorm = if (gated or lp.kind == .global) at(s.k_norm, 0) else at(s.q_norm, 0);
    const vnorm = if (gated or lp.kind == .global) at(s.v_norm, 0) else at(s.q_norm, 0);
    const fl = &fq.layers[v.layer];
    const shared_kv = !gated and lp.kind == .local;
    var ar: AttnRefs = .{ .q = at(s.q_raw, 0), .rel = at(s.rel_raw, 0), .gate = at(s.gate, 0), .k = at(s.k_raw, 0), .v = at(s.v_raw, 0) };
    var prev_q: ?fitq_w.Dense = null;
    fwd.dense(m, e, w.attn.sink, at(s.q_norm, 0), at(s.sink, 0), rows);
    if (fl.qrg != null and fl.wk != null and fl.wv != null) {
        fitq_w.dense3(fq, e, .{ fl.qrg.?, fl.wk.?, fl.wv.? }, .{ at(s.q_norm, 0), knorm, vnorm }, .{ at(fq.qrg_buf, 0), at(s.k_raw, 0), at(s.v_raw, 0) }, rows);
        e.barrier();
        if (rows == 1) {
            ar.q = at(fq.qrg_buf, 0);
            ar.rel = at(fq.qrg_buf, state.query_width * 2);
            ar.gate = at(fq.qrg_buf, (state.query_width + state.rel_width) * 2);
        } else {
            glue.fitqSplit3(&m.glue, e, at(fq.qrg_buf, 0), ar.q, ar.rel, ar.gate, @intCast(rows), state.query_width, state.rel_width, state.query_width);
            e.barrier();
        }
    } else {
        if (fl.qrg) |d| {
            fitq_w.dense(fq, e, d, at(s.q_norm, 0), at(fq.qrg_buf, 0), rows);
            prev_q = d;
            e.barrier();
            if (rows == 1) {
                ar.q = at(fq.qrg_buf, 0);
                ar.rel = at(fq.qrg_buf, state.query_width * 2);
                ar.gate = at(fq.qrg_buf, (state.query_width + state.rel_width) * 2);
            } else glue.fitqSplit3(&m.glue, e, at(fq.qrg_buf, 0), ar.q, ar.rel, ar.gate, @intCast(rows), state.query_width, state.rel_width, state.query_width);
        } else {
            if (fl.wq) |d| { fitq_w.dense(fq, e, d, at(s.q_norm, 0), at(s.q_raw, 0), rows); prev_q = d; e.barrier(); } else fwd.dense(m, e, w.attn.wq, at(s.q_norm, 0), at(s.q_raw, 0), rows);
            if (fl.wr) |d| { if (prev_q) |dq| fitq_w.denseReuse(fq, e, dq, d, at(s.q_norm, 0), at(s.rel_raw, 0), rows) else fitq_w.dense(fq, e, d, at(s.q_norm, 0), at(s.rel_raw, 0), rows); e.barrier(); } else fwd.dense(m, e, w.attn.wr, at(s.q_norm, 0), at(s.rel_raw, 0), rows);
            if (fl.gate) |d| { if (prev_q) |dq| fitq_w.denseReuse(fq, e, dq, d, at(s.q_norm, 0), at(s.gate, 0), rows) else fitq_w.dense(fq, e, d, at(s.q_norm, 0), at(s.gate, 0), rows); e.barrier(); } else fwd.dense(m, e, w.attn.gate, at(s.q_norm, 0), at(s.gate, 0), rows);
        }
        if (fl.kv) |d| {
            if (shared_kv and prev_q != null) fitq_w.denseReuse(fq, e, prev_q.?, d, knorm, at(fq.kv_buf, 0), rows) else fitq_w.dense(fq, e, d, knorm, at(fq.kv_buf, 0), rows);
            e.barrier();
            if (rows == 1) { ar.k = at(fq.kv_buf, 0); ar.v = at(fq.kv_buf, state.kv_width * 2); } else { glue.fitqSplit2(&m.glue, e, at(fq.kv_buf, 0), ar.k, ar.v, @intCast(rows), state.kv_width, state.kv_width); e.barrier(); }
        } else {
            if (fl.wk) |d| { if (shared_kv and prev_q != null) fitq_w.denseReuse(fq, e, prev_q.?, d, knorm, at(s.k_raw, 0), rows) else fitq_w.dense(fq, e, d, knorm, at(s.k_raw, 0), rows); e.barrier(); } else fwd.dense(m, e, w.attn.wk, knorm, at(s.k_raw, 0), rows);
            if (fl.wv) |d| { if (shared_kv and prev_q != null) fitq_w.denseReuse(fq, e, prev_q.?, d, vnorm, at(s.v_raw, 0), rows) else fitq_w.dense(fq, e, d, vnorm, at(s.v_raw, 0), rows); } else fwd.dense(m, e, w.attn.wv, vnorm, at(s.v_raw, 0), rows);
            e.barrier();
        }
    }
    try attendSegments(m, fq, e, s, v, segments, seg_meta, meta_override, ar);
    if (fl.wo) |d| fitq_w.dense(fq, e, d, at(s.att, 0), at(s.attn_dense, 0), rows) else fwd.dense(m, e, w.attn.wo, at(s.att, 0), at(s.attn_dense, 0), rows);
    e.barrier();
    var base: usize = 0;
    for (segments, seg_meta) |seg, sm| {
        staticPostConv(m, e, s, seg.cache, v.cache_slot, 2, at(s.attn_dense, 0), w.attn_conv, at(s.attn_conv, 0), base, seg.rows, sm.is_tree);
        base += seg.rows;
    }
    e.barrier();
    runtime(m, e, .attention_partial, &.{ at(s.p, 0), at(s.attn_conv, 0), at(s.blocks, 0), at(s.partial, 0) }, rows * state.hidden, if (lp.boundary) lp.blocks_in + 1 else 0);
    e.barrier();
    glue.arRows(&m.glue, e, at(s.blocks, 0), at(s.partial, 0), r(m.weights.mlp_queries[v.layer]), at(s.mlp_ar, 0), lp.mlp_sources, 1, @intCast(rows));
    e.barrier();
    if (gated) {
        const c = w.controllers.?[3];
        glue.fitqLoopGates(&m.glue, m.loop.norm, e, at(s.mlp_ar, 0), messageRow(s, v.layer - 6, 3, 0), state.message_entries * state.hidden, r(c.down), r(c.forget), r(c.gain), at(s.mlp_gated, 0), at(s.gate_norm, 0), at(s.gate_zeta, 0), @intCast(rows));
        e.barrier();
        norm(m, e, at(s.mlp_gated, 0), w.mlp_norm, at(s.mlp_normed, 0), rows);
    } else norm(m, e, at(s.mlp_ar, 0), w.mlp_norm, at(s.mlp_normed, 0), rows);
    e.barrier();
    glue.fitqRouter(&m.glue, e, at(s.mlp_normed, 0), r(w.router_weight), r(w.router_bias), at(s.route_scores, 0), at(s.route_ids, 0), at(s.route_weights, 0), @intCast(rows));
    e.barrier();
    try fitq_w.routedExperts(fq, &m.glue, &m.experts, e, s, v.layer, rows);
    e.barrier();
    base = 0;
    for (segments, seg_meta) |seg, sm| {
        staticPostConv(m, e, s, seg.cache, v.cache_slot, 3, at(s.mlp_out, 0), w.mlp_conv, at(s.mlp_conv, 0), base, seg.rows, sm.is_tree);
        base += seg.rows;
    }
    e.barrier();
    runtime(m, e, .mlp_partial, &.{ at(s.partial, 0), at(s.mlp_conv, 0), at(s.p, 0) }, rows * state.hidden, 0);
    e.barrier();
    if (v.cache_slot == 5) copyBf16(m, e, at(s.p, 0), at(s.prelude, 0), rows * state.hidden);
}

pub fn encode(m: *const Model, cb: mtl.CommandBuffer, s: *state.Scratch, segments: []const fwd.Segment, seg_meta: []const fwd.SegMeta, rows: usize, final: fwd.FinalPlan, options: fwd.Options) !void {
    const fq = m.fitq.?;
    const e = cb.compute(.concurrent);
    fq.useArenas(e);
    if (fq.embed_u8) |u8v| {
        const scv = fq.embed_scale.?;
        glue.fitqEmbedNorm(&m.glue, e, options.ids orelse at(s.ids, 0), at(u8v.buffer, u8v.offset), at(scv.buffer, scv.offset), r(m.weights.embed_norm), at(s.p, 0), @intCast(rows));
    } else glue.embedNorm(&m.glue, e, options.ids orelse at(s.ids, 0), r(m.weights.embed), r(m.weights.embed_norm), at(s.p, 0), @intCast(rows));
    if (options.images.len > 0) {
        e.barrier();
        for (options.images) |im| copyBf16(m, e, at(im.buf, im.off), at(s.p, im.row * state.hidden * 2), im.rows * state.hidden);
    }
    e.barrier();
    for (m.weight_plan.visits[0..m.weight_plan.n_visits]) |*v| try visit(m, fq, e, s, v, segments, seg_meta, rows, options.taps, options.meta);
    widen(m, e, at(s.p, 0), at(s.partial, 0), rows * state.hidden);
    e.barrier();
    if (final.work_rows == rows) {
        glue.arRows(&m.glue, e, at(s.blocks, 0), at(s.partial, 0), r(m.weights.output_query), at(s.mlp_ar, 0), m.weight_plan.final_sources, 1, @intCast(rows));
    } else {
        const i = rows - 1;
        glue.ar(&m.glue, e, at(s.blocks, i * state.block_slots * state.hidden * 2), row(s.partial, i, state.hidden * 4), r(m.weights.output_query), at(s.mlp_ar, 0), m.weight_plan.final_sources, 1, .{});
    }
    e.barrier();
    norm(m, e, at(s.mlp_ar, 0), m.weights.norm, at(s.mlp_normed, 0), final.work_rows);
    e.barrier();
    if (options.taps) |to| captureTap(m, e, at(s.mlp_normed, 0), to, final.capture_rows, 3);
    const logits = if (options.all) at(s.logits_all, 0) else at(segments[0].cache.logits, 0);
    if (fq.unembed) |ud| {
        fitq_w.dense(fq, e, ud, at(s.mlp_normed, final.logits_row * state.hidden * 2), at(fq.logits_bf16, 0), final.logits_rows);
        e.barrier();
        glue.fitqSoftcap30(&m.glue, e, at(fq.logits_bf16, 0), logits, @intCast(final.logits_rows), m.config.text.unpadded_vocab, m.config.text.vocab);
    } else glue.logits(&m.glue, e, at(s.mlp_normed, final.logits_row * state.hidden * 2), r(m.weights.unembed), logits, @intCast(final.logits_rows), m.config.text.unpadded_vocab);
    e.barrier();
    sample.encodeForwardDraw(m, e, s, logits, options.draw, options.draws, m.config.text.unpadded_vocab);
    for (segments, seg_meta) |seg, sm| {
        if (seg.cache.pending == null and !sm.is_tree) continue;
        glue.commitHistories(&m.glue, e, at(seg.cache.taps, 0), at(seg.cache.conv, 0), @intCast(seg.rows), 3 + state.max_rows);
    }
    e.end();
}
