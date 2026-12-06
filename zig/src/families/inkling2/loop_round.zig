//! Inkling 2 Mini's forward over several streams' rows: row-wise kernels once, each slot's conv and attention alone.
const std = @import("std");
const cuda = @import("cuda");
const config = @import("config.zig");
const ops = @import("ops.zig");
const attention = @import("kernels.zig");
const modelopt = @import("modelopt.zig");
const loop_math = @import("loop_math_cuda.zig");
const loop_w3 = @import("loop_w3_cuda.zig");
const engine = @import("loop_engine.zig");
const loop_fitq = @import("loop_fitq.zig");
const fitq_fuse = @import("loop_fitq_fuse.zig");
const dspark = @import("dspark.zig");

const Model = engine.Model;
const Kernels = engine.Kernels;
const prompt_rows = engine.prompt_rows;
const window_rows = engine.window_rows;
const max_slots = engine.max_slots;

/// One stream's rows in a shared forward: its slot, the position of its first row, its tokens.
pub const Chain = struct { slot: usize, p0: usize, tokens: []const u32 };

const max_tiles = 128;

/// A stream's rows of the shared scratch and its staged attention metadata.
const Part = struct {
    slot: usize,
    p0: usize,
    row0: usize,
    n: usize,
    n_tiles: [2]usize, // sliding, global
};

/// Every chain's rows in one pass; logits of rows [head0, head0 + heads). Each stream's bits are its solo forward's.
pub fn forward(m: *Model, k: *const Kernels, s: cuda.Stream, chains: []const Chain, head0: usize, heads: usize, record: bool) !void {
    const c = m.w.c.text;
    const h: usize = c.hidden;
    if (chains.len == 0 or chains.len > max_slots) return error.BadLoopRows;
    for (chains) |ch| for (ch.tokens) |token| if (token >= c.vocab) return error.InvalidToken; // every stream, before any launch
    if (m.tp_leader) if (m.tp_sync) |sy| try sy.sendForwardRound(s, chains, head0, heads, record);
    var parts: [max_slots]Part = undefined;
    var ids: [prompt_rows]i32 = undefined;
    var pos: [prompt_rows]i32 = undefined;
    var seg_of: [prompt_rows]i32 = @splat(0);
    var segs: [max_slots]attention.Seg = undefined;
    var csegs: [max_slots][4]i32 = undefined;
    var tiles: [max_slots * 2 * max_tiles]attention.Tile = undefined;
    var batch_attn = m.slot_pool != null and chains.len > 1 and (c.global.q / c.global.kv) == (c.local.q / c.local.kv);
    if (batch_attn) for (chains) |ch| if (ch.slot >= m.n_slots or m.slots[ch.slot].owned_cache) {
        batch_attn = false;
        break;
    };
    const batch_conv = batch_attn and m.round_hist != null;
    const cstride: i64 = if (batch_conv) @intCast(m.slot_stride / 4) else 0;
    var rows: usize = 0;
    var max_seg_rows: usize = 0;
    var max_pos: usize = 0;
    for (chains, 0..) |ch, i| {
        const n = ch.tokens.len;
        if (n == 0 or ch.slot >= m.n_slots or ch.p0 + n > m.context or (record and n > window_rows)) return error.BadLoopRows;
        for (chains[0..i]) |o| if (o.slot == ch.slot) return error.BadLoopRows;
        if (rows + n > m.prompt_rows or (chains.len > 1 and rows + n > engine.round_rows)) return error.BadLoopRows;
        for (ch.tokens, 0..) |token, j| {
            ids[rows + j] = @intCast(token);
            pos[rows + j] = @intCast(ch.p0 + j);
            if (batch_attn) seg_of[rows + j] = @intCast(i);
        }
        max_pos = @max(max_pos, ch.p0 + n - 1);
        max_seg_rows = @max(max_seg_rows, n);
        segs[i] = if (batch_attn)
            .{ .row0 = @intCast(rows), .n = @intCast(n), .p0 = @intCast(ch.p0), .off = @intCast(ch.slot * (m.slot_stride / 2)) }
        else
            .{ .row0 = 0, .n = @intCast(n), .p0 = @intCast(ch.p0), .off = 0 };
        csegs[i] = .{ @intCast(rows), @intCast(n), @intCast(ch.slot), 0 };
        parts[i] = .{ .slot = ch.slot, .p0 = ch.p0, .row0 = rows, .n = n, .n_tiles = undefined };
        if (!batch_attn) {
            for (0..2) |kind| {
                const layer = if (kind == 0) c.local else c.global;
                const at = (i * 2 + kind) * max_tiles;
                parts[i].n_tiles[kind] = try attention.tiles(segs[i .. i + 1], layer.q / layer.kv, tiles[at..][0..max_tiles]);
            }
        }
        rows += n;
    }
    if (!record and heads > window_rows * chains.len) return error.BadLoopRows;
    if (head0 + heads > rows) return error.BadLoopRows;
    const ps = parts[0..chains.len];
    const keep = m.slot;
    defer m.slot = keep;
    const batch_n_tiles: usize = if (batch_attn) try attention.tiles(segs[0..chains.len], c.local.q / c.local.kv, &tiles) else 0;
    try m.upload(s, m.s.ids, std.mem.sliceAsBytes(ids[0..rows]));
    try m.upload(s, m.s.pos, std.mem.sliceAsBytes(pos[0..rows]));
    try m.upload(s, m.s.seg_of, std.mem.sliceAsBytes(seg_of[0..rows]));
    try m.upload(s, m.s.segs, std.mem.sliceAsBytes(segs[0..chains.len]));
    if (batch_conv) try m.upload(s, m.s.conv_segs, std.mem.sliceAsBytes(csegs[0..chains.len]));
    const tiles_upload = if (batch_attn) batch_n_tiles else chains.len * 2 * max_tiles;
    try m.upload(s, m.s.tiles, std.mem.sliceAsBytes(tiles[0..tiles_upload]));
    for (ps) |p| {
        const rec_p = record and p.n > 1;
        m.recorded[p.slot] = rec_p;
        m.recorded_round[p.slot] = rec_p and batch_conv;
        m.recorded_row0[p.slot] = p.row0;
        m.slot = p.slot;
        if (rec_p) try m.copy(s, m.slots[p.slot].backup.ptr, m.slotBase() + m.layout.at(0).conv_offset, m.layout.bytes - m.layout.at(0).conv_offset);
    }

    if (m.w.fitq) |*fw| {
        try loop_fitq.forwardEmbed(&k.fitq.?.fitq, &k.glue, s, fw.embed, m.s.ids, m.w.embed_norm, m.s.normalized, m.s.partial_a, rows, h, c.eps);
    } else try ops.embed(&k.glue, s, m.s.ids, rows, m.w.embed, m.w.embed_norm, m.s.partial_a, h, c.eps);
    var partial = m.s.partial_a;
    var next = m.s.partial_b;
    var n_blocks: usize = 0;
    const lp_opt = c.loop;
    const core_layers: usize = if (lp_opt) |lp| lp.core_end - lp.core_start else 0;
    const loop_opt = engine.loopOptOn();
    const p3_opt = loop_opt and engine.p3OptOn();
    const p4_opt = p3_opt and engine.p4OptOn();
    const p5_opt = p4_opt and engine.p5OptOn();
    const longctx_opt = loop_opt and engine.longctxOptOn();
    const batch_msgs = loop_opt and rows * core_layers <= m.prompt_rows;
    const global_cap_stride = attention.slotsFor(attention.Layer.global(@intCast(m.context)), m.context);

    for (m.w.p.visits[0..m.w.p.n_visits], 0..) |visit, vi| {
        if (m.s.taps != 0) {
            const ts = m.tapSlice();
            for (ts[0 .. ts.len - 1], 0..) |tap, channel| {
                if (vi == tap) try k.captureTap(s, partial, m.s.taps, rows, channel, ts.len, h);
            }
        }
        const layer = m.w.p.at(visit.layer);
        const lw = &m.w.layers[visit.layer];
        if (lp_opt) |lp| {
            if (visit.pass >= 2 and visit.layer == lp.core_start) {
                try m.copy(s, partial, m.s.prelude, rows * h * 2);
                n_blocks = 1; // block zero is the embedding; later passes never inherit completed blocks
                if (batch_msgs) {
                    if (p5_opt and h == 2304) try loop_math.messagesP5(&k.loop, s, m.s.bank0, m.s.bank1, m.w.cross_qm, m.w.cross_kv, m.s.messages, rows, core_layers, h, c.eps)
                    else try loop_math.messagesOpt(&k.loop, s, m.s.bank0, m.s.bank1, m.w.cross_qm, m.w.cross_kv, m.s.messages, rows, core_layers, h, c.eps, p3_opt);
                }
            }
        }
        const messages = visit.hasMessages();
        const raw_stride = rows * h * 4;
        const norm_stride = rows * h * 2;
        const core_j: usize = if (messages) visit.layer - lp_opt.?.core_start else 0;
        if (messages and !batch_msgs) {
            if (p5_opt and h == 2304) try loop_math.messagesP5(&k.loop, s, m.s.bank0, m.s.bank1, m.w.cross_qm + 2 * core_j * h * 4, m.w.cross_kv + 2 * core_j * h * 4, m.s.messages, rows, 1, h, c.eps)
            else try loop_math.messagesOpt(&k.loop, s, m.s.bank0, m.s.bank1, m.w.cross_qm + 2 * core_j * h * 4, m.w.cross_kv + 2 * core_j * h * 4, m.s.messages, rows, 1, h, c.eps, p3_opt);
        }
        const msg_base = if (batch_msgs) m.s.messages + core_j * 4 * raw_stride else m.s.messages;
        const nq: usize = if (layer.kind == .global) 3 else 1;
        const query = m.w.attn_queries[visit.layer];
        const blocks = m.s.blocks[0..n_blocks];
        var attn_fed: loop_fitq.AttnFed = .none;
        if (messages) {
            if (loop_opt) {
                const role0_out = if (nq == 3) m.s.raw else m.s.t;
                const zs = rows * loop_math.rank * 2;
                var g3: loop_math.Gate3Args = .{ .c = @intCast(h), .eps = c.eps };
                for (0..3) |role| {
                    const ctl = lw.controllers[role];
                    g3.h[role] = if (nq == 3) m.s.raw + role * raw_stride else m.s.raw;
                    g3.m[role] = msg_base + role * raw_stride;
                    g3.down[role] = ctl.down; g3.forget[role] = ctl.forget; g3.gain[role] = ctl.gain;
                    g3.zeta[role] = m.s.zeta + role * zs; g3.out[role] = if (role == 0) role0_out else m.s.raw + role * raw_stride;
                }
                if (p5_opt and h == 2304 and blocks.len + 1 <= 5 and (nq == 1 or nq == 3)) {
                    const j_stride: u64 = rows * 2 * h * 2;
                    const joined = [3]u64{ m.s.rel_table, m.s.rel_table + j_stride, m.s.rel_table + 2 * j_stride };
                    if (rows >= 32 and nq == 1) {
                        try loop_w3.arJoinNq1(&k.loop.w3, s, m.arBlocks(blocks, partial, query, m.s.raw, 1, true, rows), g3.m, joined);
                    } else {
                        try loop_math.arJoinP5(&k.loop, s, .{ .ar = m.arBlocks(blocks, partial, query, m.s.raw, nq, true, rows), .m = g3.m, .joined = joined }, 3);
                    }
                    try loop_w3.gateP5Exact(&k.loop, s, g3, m.s.rel_table, m.s.router_done + 4, rows, 3, true);
                } else {
                    try loop_math.arP4Exact(&k.loop, s, m.arBlocks(blocks, partial, query, m.s.raw, nq, true, rows), p3_opt, p4_opt);
                    if (p3_opt and h == 2304 and rows <= 16) {
                        try loop_math.gateP4(&k.loop, s, g3, m.s.rel_table, rows, 3, p4_opt);
                    } else try loop_math.gate3(&k.loop, s, g3, rows);
                }
                var rn: loop_math.RmsNormArgs = .{ .c = @intCast(h), .eps = c.eps };
                for (0..3) |role| { rn.in[role] = if (role == 0) role0_out else m.s.raw + role * raw_stride; rn.w[role] = lw.attn.norms[role]; rn.out[role] = m.s.normalized + role * norm_stride; }
                if (p3_opt and m.fitq != null) attn_fed = if (p5_opt) try fitq_fuse.tryAttnRmsRot(&k.moe, &m.fitq.?, s, visit.layer, rn, rows, h, p4_opt) else try fitq_fuse.tryAttnRmsRotExact(&k.moe, &m.fitq.?, s, visit.layer, rn, rows, h, p4_opt);
                if (attn_fed == .none) try loop_math.rmsNorm(&k.loop, s, rn, rows, 3);
            } else {
                if (nq == 3) {
                    try loop_math.ar(&k.loop, s, m.arBlocks(blocks, partial, query, m.s.raw, 3, true, rows));
                } else {
                    for (0..3) |role| try loop_math.ar(&k.loop, s, m.arBlocks(blocks, partial, query, m.s.raw + role * raw_stride, 1, true, rows));
                }
                for (0..3) |role| {
                    const ctl = lw.controllers[role];
                    try loop_math.gate(&k.loop, s, m.s.raw + role * raw_stride, msg_base + role * raw_stride, ctl.down, ctl.forget, ctl.gain, m.s.zeta, m.s.raw + role * raw_stride, rows, h, c.eps);
                    const norms = [3]u64{ lw.attn.norms[role], lw.attn.norms[role], lw.attn.norms[role] };
                    try ops.mix(&k.glue, s, m.mixArgs(&.{}, m.s.raw + role * raw_stride, 0, norms, m.s.normalized + role * norm_stride, 1, false, rows));
                }
            }
        } else {
            const ma = m.mixArgs(blocks, partial, query, lw.attn.norms, m.s.normalized, nq, true, rows);
            if (p3_opt and m.fitq != null) attn_fed = if (p5_opt) try fitq_fuse.tryAttnMixRot(&k.moe, &m.fitq.?, s, visit.layer, ma, nq, h, p4_opt) else try fitq_fuse.tryAttnMixRotExact(&k.moe, &m.fitq.?, s, visit.layer, ma, nq, h, p4_opt);
            if (attn_fed == .none) try ops.mixOpt(&k.glue, s, ma, loop_opt);
        }
        const u_q = m.s.normalized;
        const u_k = if (layer.kind == .global or messages) m.s.normalized + norm_stride else u_q;
        const u_v = if (layer.kind == .global or messages) m.s.normalized + 2 * norm_stride else u_q;
        const q_width: usize = @as(usize, layer.heads.q) * layer.heads.dim;
        const kv_width: usize = @as(usize, layer.heads.kv) * layer.heads.dim;
        const rel_width: usize = @as(usize, layer.heads.q) * c.d_rel;
        const taps: usize = @as(usize, layer.heads.kv) * config.conv_taps;
        var sink_done = false;
        if (m.w.fitq) |*fw| {
            sink_done = try loop_fitq.forwardAttnIn(&k.fitq.?.fitq, &k.glue, s, &m.fitq.?, visit.layer, &fw.layers[visit.layer], u_q, u_k, u_v, m.s.q_raw, m.s.k_raw, m.s.v_raw, m.s.rel_raw, m.s.gate, rows, h, q_width, kv_width, rel_width, p3_opt, p4_opt, attn_fed, lw.attn.sink, m.s.sink, layer.heads.q);
        } else {
            try loop_math.projectQkv(&k.loop, s, u_q, u_k, u_v, lw.attn.wq, lw.attn.wk, lw.attn.wv, m.s.q_raw, m.s.k_raw, m.s.v_raw, rows, h, q_width, kv_width);
            try ops.rowdot(&k.glue, s, u_q, lw.attn.wr, m.s.rel_raw, rows, rel_width, h, true, false);
            try ops.rowdot(&k.glue, s, u_q, lw.attn.gate, m.s.gate, rows, q_width, h, true, false);
        }
        if (!sink_done) {
            if (p4_opt and rows <= window_rows) try ops.rowdotP4(&k.glue, s, u_q, lw.attn.sink, m.s.sink, rows, layer.heads.q, h, true, 0)
            else if (p3_opt and rows <= window_rows) try ops.rowdotP3(&k.glue, s, u_q, lw.attn.sink, m.s.sink, rows, layer.heads.q, h, true, 0)
            else try ops.rowdotOpt(&k.glue, s, u_q, lw.attn.sink, m.s.sink, rows, layer.heads.q, h, true, false, loop_opt);
        }

        const geometry = m.layerGeometry(visit.layer);
        const dynamic = layer.kind == .global;
        if (dynamic) {
            if (p4_opt and rows <= window_rows and (h == 2304 or h == 4608)) {
                try ops.rowdotPairP4(&k.glue, s, u_k, lw.attn.k_dynamic, m.s.k_dynamic, u_v, lw.attn.v_dynamic, m.s.v_dynamic, rows, taps, h, false, 2);
            } else if (p3_opt and rows <= window_rows and h % 256 == 0) {
                try ops.rowdotPair(&k.glue, s, u_k, lw.attn.k_dynamic, m.s.k_dynamic, u_v, lw.attn.v_dynamic, m.s.v_dynamic, rows, taps, h, false, 2);
            } else for (0..2) |kind| {
                const input = if (kind == 0) u_k else u_v;
                const dyn_out = if (kind == 0) m.s.k_dynamic else m.s.v_dynamic;
                const dyn_w = if (kind == 0) lw.attn.k_dynamic else lw.attn.v_dynamic;
                if (loop_opt and (rows >= 32 or (rows <= 16 and h % 256 == 0))) {
                    try ops.rowdotActOpt(&k.glue, s, input, dyn_w, dyn_out, rows, taps, h, false, 2, true);
                } else {
                    try ops.rowdot(&k.glue, s, input, dyn_w, dyn_out, rows, taps, h, false, false);
                    try loop_math.roundBf16(&k.loop, s, dyn_out, dyn_out, rows * taps);
                }
            }
        }
        const kind_i: usize = @intFromBool(dynamic);
        const base_stride = attention.slotsFor(geometry, m.context);
        const part_capacity = m.prompt_rows * layer.heads.q * (if (layer.kind == .global) global_cap_stride else base_stride);
        const prep: attention.Prep = .{ .qk_clip = c.qk_clip, .rel_clip = c.rel_clip, .floor = @floatFromInt(c.log_floor), .alpha = c.log_alpha, .eps = c.eps };
        if (batch_conv) {
            const k_ca: ops.ConvArgs = .{ .x = m.s.k_raw, .state = m.convOfSlot(0, visit.cache_slot, 0), .w = lw.attn.k_conv, .dyn = if (dynamic) m.s.k_dynamic else 0, .out = m.s.k_conv, .segs = m.s.conv_segs, .hist = if (record) m.roundHistOf(visit.cache_slot, 0) else 0, .state_stride = cstride, .x_bf16 = 1, .heads = @intCast(layer.heads.kv), .c = @intCast(kv_width), .rows = @intCast(max_seg_rows), .mode = 0 };
            const v_ca: ops.ConvArgs = .{ .x = m.s.v_raw, .state = m.convOfSlot(0, visit.cache_slot, 1), .w = lw.attn.v_conv, .dyn = if (dynamic) m.s.v_dynamic else 0, .out = m.s.v_conv, .segs = m.s.conv_segs, .hist = if (record) m.roundHistOf(visit.cache_slot, 1) else 0, .state_stride = cstride, .x_bf16 = 1, .heads = @intCast(layer.heads.kv), .c = @intCast(kv_width), .rows = @intCast(max_seg_rows), .mode = 0 };
            if (loop_opt) try ops.convKv(&k.glue, s, k_ca, v_ca, ps.len) else { try ops.conv(&k.glue, s, k_ca, ps.len); try ops.conv(&k.glue, s, v_ca, ps.len); }
        } else for (ps) |p| {
            m.slot = p.slot;
            const r0 = p.row0;
            const rec_p = record and p.n > 1;
            const k_ca: ops.ConvArgs = .{ .x = m.s.k_raw + r0 * kv_width * 2, .state = m.convOf(visit.cache_slot, 0), .w = lw.attn.k_conv, .dyn = if (dynamic) m.s.k_dynamic + r0 * taps * 4 else 0, .out = m.s.k_conv + r0 * kv_width * 2, .hist = if (rec_p) m.histOf(visit.cache_slot, 0) else 0, .x_bf16 = 1, .heads = @intCast(layer.heads.kv), .c = @intCast(kv_width), .rows = @intCast(p.n), .mode = 0 };
            const v_ca: ops.ConvArgs = .{ .x = m.s.v_raw + r0 * kv_width * 2, .state = m.convOf(visit.cache_slot, 1), .w = lw.attn.v_conv, .dyn = if (dynamic) m.s.v_dynamic + r0 * taps * 4 else 0, .out = m.s.v_conv + r0 * kv_width * 2, .hist = if (rec_p) m.histOf(visit.cache_slot, 1) else 0, .x_bf16 = 1, .heads = @intCast(layer.heads.kv), .c = @intCast(kv_width), .rows = @intCast(p.n), .mode = 0 };
            if (loop_opt) try ops.convKv(&k.glue, s, k_ca, v_ca, 1) else { try ops.conv(&k.glue, s, k_ca, 1); try ops.conv(&k.glue, s, v_ca, 1); }
        }
        if (batch_attn) {
            const r: attention.Rows = .{
                .rows = @intCast(rows),
                .heads = layer.heads.q,
                .kv_heads = layer.heads.kv,
                .pos = m.s.pos,
                .seg_of = m.s.seg_of,
                .segs = m.s.segs,
                .tiles = m.s.tiles,
                .n_tiles = @intCast(batch_n_tiles),
                .last_pos = @intCast(max_pos),
                .streams = @intCast(chains.len),
                .max_seg_rows = @intCast(max_seg_rows),
                .kv_i8 = m.kv_int8 and layer.kind == .global,
            };
            const cache = m.cacheOfSlot(0, visit.cache_slot);
            const stride = if (loop_opt and layer.kind == .global) attention.slotsFor(geometry, max_pos + 1) else base_stride;
            try attention.prep(&k.attn, s, r, geometry, prep, .{ m.s.q_raw, m.s.k_conv, m.s.v_conv, m.s.rel_raw }, .{ lw.attn.q_scale, lw.attn.rel_scale }, m.s.q_prepared, m.s.rel_prepared, cache);
            const decode_global_ok = if (longctx_opt) max_pos < attention.global_sub else stride == 1;
            if (p5_opt and (layer.heads.q / layer.heads.kv) <= 8 and (layer.kind != .global or decode_global_ok)) {
                try attention.attendDecodeP5(&k.attn, s, r, geometry, m.s.q_prepared, cache, m.s.rel_prepared, lw.attn.rel_proj, m.s.sink, m.s.gate, m.s.attn_heads);
            } else {
                if (loop_opt) {
                    try attention.relTableOpt(&k.attn, s, r, m.s.rel_prepared, lw.attn.rel_proj, m.s.rel_table, false);
                } else try attention.relTable(&k.attn, s, r, m.s.rel_prepared, lw.attn.rel_proj, m.s.rel_table);
                try attention.attendP3SplitK(&k.attn, s, r, geometry, stride, part_capacity, m.s.q_prepared, cache, m.s.rel_table, m.s.part_o, m.s.part_ml, m.s.sink, m.s.gate, m.s.attn_heads, loop_opt, false, longctx_opt);
            }
        } else for (ps, 0..) |p, i| {
            m.slot = p.slot;
            const r0 = p.row0;
            const r: attention.Rows = .{
                .rows = @intCast(p.n),
                .heads = layer.heads.q,
                .kv_heads = layer.heads.kv,
                .pos = m.s.pos + r0 * 4,
                .seg_of = m.s.seg_of + r0 * 4,
                .segs = m.s.segs + i * @sizeOf(attention.Seg),
                .tiles = m.s.tiles + (i * 2 + kind_i) * max_tiles * @sizeOf(attention.Tile),
                .n_tiles = @intCast(p.n_tiles[kind_i]),
                .last_pos = @intCast(p.p0 + p.n - 1),
                .kv_i8 = m.kv_int8 and layer.kind == .global,
            };
            const cache = m.cacheOf(visit.cache_slot);
            const q_prepared = m.s.q_prepared + r0 * q_width * 2;
            const rel_prepared = m.s.rel_prepared + r0 * rel_width * 2;
            const stride = if (loop_opt and layer.kind == .global) attention.slotsFor(geometry, p.p0 + p.n) else base_stride;
            try attention.prep(&k.attn, s, r, geometry, prep, .{ m.s.q_raw + r0 * q_width * 2, m.s.k_conv + r0 * kv_width * 2, m.s.v_conv + r0 * kv_width * 2, m.s.rel_raw + r0 * rel_width * 2 }, .{ lw.attn.q_scale, lw.attn.rel_scale }, q_prepared, rel_prepared, cache);
            const decode_global_ok = if (longctx_opt) (p.p0 + p.n - 1) < attention.global_sub else stride == 1;
            if (p5_opt and (layer.heads.q / layer.heads.kv) <= 8 and (layer.kind != .global or decode_global_ok)) {
                try attention.attendDecodeP5(&k.attn, s, r, geometry, q_prepared, cache, rel_prepared, lw.attn.rel_proj, m.s.sink + r0 * layer.heads.q * 2, m.s.gate + r0 * q_width * 2, m.s.attn_heads + r0 * q_width * 2);
            } else {
                if (loop_opt) {
                    try attention.relTableOpt(&k.attn, s, r, rel_prepared, lw.attn.rel_proj, m.s.rel_table, false);
                } else try attention.relTable(&k.attn, s, r, rel_prepared, lw.attn.rel_proj, m.s.rel_table);
                try attention.attendP3SplitK(&k.attn, s, r, geometry, stride, part_capacity, q_prepared, cache, m.s.rel_table, m.s.part_o, m.s.part_ml, m.s.sink + r0 * layer.heads.q * 2, m.s.gate + r0 * q_width * 2, m.s.attn_heads + r0 * q_width * 2, loop_opt, false, longctx_opt);
            }
        }
        if (m.w.fitq) |*fw| {
            try loop_fitq.forwardWo(&k.fitq.?.fitq, &k.glue, s, &m.fitq.?, visit.layer, fw.layers[visit.layer].wo, m.s.attn_heads, m.s.attn_out, rows, h, q_width, p4_opt);
        } else try ops.rowdot(&k.glue, s, m.s.attn_heads, lw.attn.wo, m.s.attn_out, rows, h, q_width, true, false);
        if (m.tp) |g| try g.allReduceBf16Sum(s, m.s.attn_out, rows * h);

        if (layer.boundary) {
            try m.copy(s, m.s.blocks[n_blocks], partial, rows * h * 2);
            n_blocks += 1;
        }
        if (batch_conv) {
            try ops.convP5(&k.glue, s, .{
                .x = m.s.attn_out,
                .state = m.convOfSlot(0, visit.cache_slot, 2),
                .w = lw.attn_conv,
                .base = if (layer.boundary) 0 else partial,
                .resid = m.s.t,
                .segs = m.s.conv_segs,
                .hist = if (record) m.roundHistOf(visit.cache_slot, 2) else 0,
                .state_stride = cstride,
                .x_bf16 = 1,
                .c = @intCast(h),
                .rows = @intCast(max_seg_rows),
                .mode = 1,
            }, ps.len, p3_opt, p5_opt);
        } else for (ps) |p| {
            m.slot = p.slot;
            try ops.convOpt(&k.glue, s, .{
                .x = m.s.attn_out + p.row0 * h * 2,
                .state = m.convOf(visit.cache_slot, 2),
                .w = lw.attn_conv,
                .base = if (layer.boundary) 0 else partial + p.row0 * h * 2,
                .resid = m.s.t + p.row0 * h * 4,
                .hist = if (record and p.n > 1) m.histOf(visit.cache_slot, 2) else 0,
                .x_bf16 = 1,
                .c = @intCast(h),
                .rows = @intCast(p.n),
                .mode = 1,
            }, 1, p3_opt);
        }

        const mlp_query = m.w.mlp_queries[visit.layer];
        const mlp_blocks = m.s.blocks[0..n_blocks];
        const fuse_rot = loop_opt and if (m.w.fitq) |*fw| (loop_fitq.canFuseMlpRot(fw.layers[visit.layer].experts.layer, h) and (messages or n_blocks + 1 <= 5)) else false;
        if (messages) {
            const ctl = lw.controllers[3];
            if (loop_opt) {
                if (p5_opt and h == 2304 and mlp_blocks.len + 1 <= 5) {
                    try loop_math.arJoinP5(&k.loop, s, .{
                        .ar = m.arBlocks(mlp_blocks, m.s.t, mlp_query, m.s.raw, 1, false, rows),
                        .m = .{ msg_base + 3 * raw_stride, 0, 0 },
                        .joined = .{ m.s.rel_table, 0, 0 },
                    }, 1);
                    var g1: loop_math.Gate3Args = .{ .c = @intCast(h), .eps = c.eps };
                    g1.h[0] = m.s.raw; g1.m[0] = msg_base + 3 * raw_stride; g1.down[0] = ctl.down;
                    g1.forget[0] = ctl.forget; g1.gain[0] = ctl.gain; g1.zeta[0] = m.s.zeta; g1.out[0] = m.s.raw;
                    try loop_w3.gateP5Exact(&k.loop, s, g1, m.s.rel_table, m.s.router_done + 4, rows, 1, true);
                } else {
                    try loop_math.arP4Exact(&k.loop, s, m.arBlocks(mlp_blocks, m.s.t, mlp_query, m.s.raw, 1, false, rows), p3_opt, p4_opt);
                    if (p3_opt and h == 2304 and rows <= 16) {
                        var g1: loop_math.Gate3Args = .{ .c = @intCast(h), .eps = c.eps };
                        g1.h[0] = m.s.raw; g1.m[0] = msg_base + 3 * raw_stride; g1.down[0] = ctl.down;
                        g1.forget[0] = ctl.forget; g1.gain[0] = ctl.gain; g1.zeta[0] = m.s.zeta; g1.out[0] = m.s.raw;
                        try loop_math.gateP4(&k.loop, s, g1, m.s.rel_table, rows, 1, p4_opt);
                    } else try loop_math.gate(&k.loop, s, m.s.raw, msg_base + 3 * raw_stride, ctl.down, ctl.forget, ctl.gain, m.s.zeta, m.s.raw, rows, h, c.eps);
                }
                if (fuse_rot) {
                    if (p5_opt) try fitq_fuse.runMlpRmsRot(&k.moe, &m.fitq.?, m.w.fitq.?.layers[visit.layer].experts.layer, s, m.s.raw, lw.mlp_norm, m.s.normalized, rows, h, c.eps, p3_opt, p4_opt)
                    else try fitq_fuse.runMlpRmsRotExact(&k.moe, &m.fitq.?, m.w.fitq.?.layers[visit.layer].experts.layer, s, m.s.raw, lw.mlp_norm, m.s.normalized, rows, h, c.eps, p3_opt, p4_opt);
                } else {
                    var rn: loop_math.RmsNormArgs = .{ .c = @intCast(h), .eps = c.eps };
                    rn.in[0] = m.s.raw; rn.w[0] = lw.mlp_norm; rn.out[0] = m.s.normalized;
                    try loop_math.rmsNorm(&k.loop, s, rn, rows, 1);
                }
            } else {
                try loop_math.arP4Exact(&k.loop, s, m.arBlocks(mlp_blocks, m.s.t, mlp_query, m.s.raw, 1, false, rows), p3_opt, p4_opt);
                try loop_math.gate(&k.loop, s, m.s.raw, msg_base + 3 * raw_stride, ctl.down, ctl.forget, ctl.gain, m.s.zeta, m.s.raw, rows, h, c.eps);
                try ops.mix(&k.glue, s, m.mixArgs(&.{}, m.s.raw, 0, .{ lw.mlp_norm, lw.mlp_norm, lw.mlp_norm }, m.s.normalized, 1, false, rows));
            }
        } else if (fuse_rot) {
            const ma = m.mixArgs(mlp_blocks, m.s.t, mlp_query, .{ lw.mlp_norm, lw.mlp_norm, lw.mlp_norm }, m.s.normalized, 1, false, rows);
            if (p5_opt) try fitq_fuse.runMlpMixRot(&k.moe, &m.fitq.?, m.w.fitq.?.layers[visit.layer].experts.layer, s, ma, h, p3_opt, p4_opt)
            else try fitq_fuse.runMlpMixRotExact(&k.moe, &m.fitq.?, m.w.fitq.?.layers[visit.layer].experts.layer, s, ma, h, p3_opt, p4_opt);
        } else {
            try ops.mixOpt(&k.glue, s, m.mixArgs(mlp_blocks, m.s.t, mlp_query, .{ lw.mlp_norm, lw.mlp_norm, lw.mlp_norm }, m.s.normalized, 1, false, rows), loop_opt);
        }
        const fitq_pad = p3_opt and m.fitq != null and c.experts <= 512;
        var ep_remapped = false;
        if (p5_opt and rows <= 32 and c.experts == 384 and c.topk == 8 and h == 4608) {
            const pk = if (fitq_pad) m.fitq.?.picks_pad else m.s.route_pick;
            const wt = if (fitq_pad) m.fitq.?.wts_pad else m.s.route_weights;
            const sent: i32 = if (fitq_pad) @intCast(c.experts) else -1;
            const has_ep = m.tp != null and m.w.tp.world > 1;
            const ep_loc: i32 = if (has_ep) @intCast(m.w.local_experts) else 0;
            const ep_e0: i32 = if (has_ep) @intCast(@as(usize, m.w.tp.rank) * m.w.local_experts) else 0;
            const ep_e1: i32 = ep_e0 + ep_loc;
            if (rows == 1) {
                try ops.routerTopkP5Small(&k.glue, s, m.s.normalized, lw.router, lw.router_bias, m.s.route_scores, pk, wt, m.s.router_done, h, c.route_scale, sent, ep_e0, ep_e1, ep_loc);
            } else {
                try ops.routerTopkP5SmallNr(&k.glue, s, m.s.normalized, lw.router, lw.router_bias, m.s.route_scores, pk, wt, m.s.router_done, rows, h, c.route_scale, sent, ep_e0, ep_e1, ep_loc);
            }
            ep_remapped = has_ep;
        } else if (p4_opt and rows <= window_rows and c.experts == 128 and c.topk == 8 and h == 2304) {
            const pk = if (fitq_pad) m.fitq.?.picks_pad else m.s.route_pick;
            const wt = if (fitq_pad) m.fitq.?.wts_pad else m.s.route_weights;
            const sent: i32 = if (fitq_pad) @intCast(c.experts) else -1;
            try ops.routerTopkP4(&k.glue, s, m.s.normalized, lw.router, lw.router_bias, m.s.route_scores, pk, wt, m.s.router_done, rows, h, c.route_scale, sent);
        } else {
            if (p3_opt and rows <= window_rows) try ops.rowdotP3(&k.glue, s, m.s.normalized, lw.router, m.s.route_scores, rows, c.experts, h, false, 1)
            else try ops.rowdotOpt(&k.glue, s, m.s.normalized, lw.router, m.s.route_scores, rows, c.experts, h, false, true, loop_opt);
            if (fitq_pad) {
                try ops.topkPad(&k.glue, s, m.s.route_scores, lw.router_bias, m.fitq.?.picks_pad, m.fitq.?.wts_pad, rows, c.experts, c.topk, c.route_scale, @intCast(c.experts));
            } else if (p3_opt and c.experts <= 512) {
                try ops.topkPad(&k.glue, s, m.s.route_scores, lw.router_bias, m.s.route_pick, m.s.route_weights, rows, c.experts, c.topk, c.route_scale, -1);
            } else try ops.topkOpt(&k.glue, s, m.s.route_scores, lw.router_bias, m.s.route_pick, m.s.route_weights, rows, c.experts, c.topk, c.route_scale, loop_opt);
        }
        if (!ep_remapped and m.tp != null and m.w.tp.world > 1) {
            const e_loc: usize = m.w.local_experts;
            const e0: usize = @as(usize, m.w.tp.rank) * e_loc;
            const e1: usize = e0 + e_loc;
            const pk = if (fitq_pad) m.fitq.?.picks_pad else m.s.route_pick;
            const wt = if (fitq_pad) m.fitq.?.wts_pad else m.s.route_weights;
            const total: usize = rows * (if (fitq_pad) c.topk + 1 else c.topk);
            try ops.epRemap(&k.glue, s, pk, wt, total, e0, e1, e_loc);
        }
        if (m.w.fitq) |*fw| {
            try loop_fitq.runExperts(&k.fitq.?, &k.moe, s, &m.fitq.?, fw.layers[visit.layer].experts.layer, fw.prefillLayer(visit.layer, rows, p4_opt and engine.p5OptOn()), .{ .gate = c.gate_cap, .up = c.up_cap }, m.s.normalized, m.s.route_pick, m.s.route_weights, rows, m.s.moe_out, fuse_rot, fitq_pad, null, p4_opt);
            if (m.tp) |g| try g.allReduceBf16Sum(s, m.s.moe_out, rows * h);
        } else if (lw.tfq3_experts) |tl| {
            const tk = if (k.tfq3) |*t| t else return error.Tfq3NotLoaded;
            const b = modelopt.layout(m.s.moe_scratch, rows, c.topk, h, c.expert_inter);
            try tk.moeSoftcap(s, tl, m.s.normalized, h, m.s.route_pick, c.topk, b.down, c.topk, rows, c.topk, c.gate_cap, c.up_cap, false);
            try modelopt.combine(&k.moe, s, m.s.route_pick, m.s.route_weights, b.down, m.s.moe_out, rows, h, c.topk, c.experts);
        } else {
            try modelopt.run(&k.moe, s, lw.experts, .{ .gate = c.gate_cap, .up = c.up_cap }, m.s.normalized, h, m.s.route_pick, m.s.route_weights, rows, c.topk, m.s.moe_out, m.s.moe_scratch);
        }
        if (batch_conv) {
            try ops.convP5(&k.glue, s, .{
                .x = m.s.moe_out,
                .state = m.convOfSlot(0, visit.cache_slot, 3),
                .w = lw.mlp_conv,
                .resid = m.s.t,
                .out = next,
                .segs = m.s.conv_segs,
                .hist = if (record) m.roundHistOf(visit.cache_slot, 3) else 0,
                .state_stride = cstride,
                .x_bf16 = 1,
                .c = @intCast(h),
                .rows = @intCast(max_seg_rows),
                .mode = 2,
            }, ps.len, p3_opt, p5_opt);
        } else for (ps) |p| {
            m.slot = p.slot;
            try ops.convOpt(&k.glue, s, .{
                .x = m.s.moe_out + p.row0 * h * 2,
                .state = m.convOf(visit.cache_slot, 3),
                .w = lw.mlp_conv,
                .resid = m.s.t + p.row0 * h * 4,
                .out = next + p.row0 * h * 2,
                .hist = if (record and p.n > 1) m.histOf(visit.cache_slot, 3) else 0,
                .x_bf16 = 1,
                .c = @intCast(h),
                .rows = @intCast(p.n),
                .mode = 2,
            }, 1, p3_opt);
        }
        std.mem.swap(u64, &partial, &next);

        if (lp_opt) |lp| {
            if (visit.layer + 1 == lp.core_start) try m.copy(s, m.s.prelude, partial, rows * h * 2);
            if (visit.pass > 0 and visit.pass < lp.passes and visit.layer + 1 == lp.core_end) {
                try m.copy(s, m.s.bank0, m.s.blocks[n_blocks - 1], rows * h * 2);
                try m.copy(s, m.s.bank1, partial, rows * h * 2);
            }
        }
    }

    if (m.tp != null and m.w.tp.rank != 0) return;
    if (heads == 0 and m.s.taps == 0) return;
    try ops.mixOpt(&k.glue, s, m.mixArgs(m.s.blocks[0..n_blocks], partial, m.w.output_query, .{ m.w.norm, m.w.norm, m.w.norm }, m.s.hidden, 1, true, rows), loop_opt);
    if (m.s.taps != 0) {
        const ts = m.tapSlice();
        try k.captureTap(s, m.s.hidden, m.s.taps, rows, ts.len - 1, ts.len, h);
    }
    if (heads == 0) return;
    if (m.w.fitq) |*fw| {
        try loop_fitq.forwardUnembed(&k.fitq.?.fitq, &k.glue, &k.loop, s, &m.fitq.?, fw.unembed, m.s.hidden + head0 * h * 2, m.s.logits, heads, c.vocab, c.unpadded_vocab, h);
    } else {
        try ops.rowdot(&k.glue, s, m.s.hidden + head0 * h * 2, m.w.unembed, m.s.logits, heads, c.unpadded_vocab, h, false, false);
        try loop_math.roundBf16(&k.loop, s, m.s.logits, m.s.logits, heads * c.unpadded_vocab);
    }
    try ops.softcap(&k.glue, s, m.s.logits, heads * c.unpadded_vocab, c.logit_cap);
}
