//! Inkling 2 Mini single/batched forward body (extracted from loop_engine.zig to stay <= 600 lines).
const std = @import("std");
const cuda = @import("cuda");
const config = @import("config.zig");
const ops = @import("ops.zig");
const attention = @import("kernels.zig");
const modelopt = @import("modelopt.zig");
const loop_math = @import("loop_math_cuda.zig");
const loop_w3 = @import("loop_w3_cuda.zig");
const dspark = @import("dspark.zig");
const loop_fitq = @import("loop_fitq.zig");
const fitq_fuse = @import("loop_fitq_fuse.zig");
const engine = @import("loop_engine.zig");

const Model = engine.Model;
const Kernels = engine.Kernels;
const window_rows = engine.window_rows;
const p3OptOn = engine.p3OptOn;

pub fn body(m: *const Model, k: *const Kernels, s: cuda.Stream, rows: usize, streams: usize, max_seg_rows: usize, max_pos: usize, head0: usize, heads: usize, record: bool, hoisted_tiles: u32, global_stride: u32, loop_opt: bool) !void {
    const c = m.w.c.text;
    const h: usize = c.hidden;
    const multi = streams > 1;
    const csegs: u64 = if (multi) m.s.conv_segs else 0;
    const cstride: i64 = if (multi) @intCast(m.slot_stride / 4) else 0;
    const seg: attention.Seg = .{ .row0 = 0, .n = @intCast(rows), .p0 = @intCast(max_pos + 1 - rows), .off = 0 };
    if (record) try m.copy(s, m.slots[m.slot].backup.ptr, m.slotBase() + m.layout.at(0).conv_offset, m.layout.bytes - m.layout.at(0).conv_offset);

    if (m.w.fitq) |*fw| {
        try loop_fitq.forwardEmbed(&k.fitq.?.fitq, &k.glue, s, fw.embed, m.s.ids, m.w.embed_norm, m.s.normalized, m.s.partial_a, rows, h, c.eps);
    } else try ops.embed(&k.glue, s, m.s.ids, rows, m.w.embed, m.w.embed_norm, m.s.partial_a, h, c.eps);
    var partial = m.s.partial_a;
    var next = m.s.partial_b;
    var n_blocks: usize = 0;
    const lp_opt = c.loop;
    const core_layers: usize = if (lp_opt) |lp| lp.core_end - lp.core_start else 0;
    const batch_msgs = loop_opt and rows * core_layers <= m.prompt_rows;
    const global_cap_stride = attention.slotsFor(attention.Layer.global(@intCast(m.context)), m.context);

    const p3_opt = loop_opt and p3OptOn();
    const p4_opt = p3_opt and engine.p4OptOn();
    const p5_opt = p4_opt and engine.p5OptOn();
    const longctx_opt = loop_opt and engine.longctxOptOn();
    const single_stream_win = p5_opt and streams == 1 and rows > 1 and rows <= window_rows and record;
    const PendingMlpConv = struct { st_in: u64, st_out: u64, w: u64, hist: u64 };
    var pending_mc: ?PendingMlpConv = null;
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
                if (p5_opt and h == 2304 and (rows <= 16 or rows >= 32) and blocks.len + 1 <= 5 and (nq == 1 or nq == 3)) {
                    const j_stride: u64 = rows * 2 * h * 2;
                    const joined = [3]u64{ m.s.rel_table, m.s.rel_table + j_stride, m.s.rel_table + 2 * j_stride };
                    if (rows >= 32 and nq == 1) {
                        try loop_w3.arJoinNq1(&k.loop.w3, s, m.arBlocks(blocks, partial, query, m.s.raw, 1, true, rows), g3.m, joined);
                    } else {
                        try loop_math.arJoinP5(&k.loop, s, .{ .ar = m.arBlocks(blocks, partial, query, m.s.raw, nq, true, rows), .m = g3.m, .joined = joined }, 3);
                    }
                    if (rows == 1 and p3_opt and m.fitq != null) if (fitq_fuse.attnMultiGroup(&m.fitq.?, visit.layer, h)) |g| {
                        try loop_math.gateDownTc16Only(&k.loop, s, g3, m.s.rel_table, m.s.router_done + 4, 1, 3);
                        const ro = fitq_fuse.multiRotOut(g);
                        try loop_w3.gateUpRmsRot1u(&k.loop.w3, s, .{
                            .base = .{
                                .h = g3.h, .m = g3.m, .zeta = g3.zeta, .forget = g3.forget, .gain = g3.gain,
                                .norm_w = lw.attn.norms, .norm_out = .{ m.s.normalized, m.s.normalized + norm_stride, m.s.normalized + 2 * norm_stride },
                                .isign = ro.isign, .xq = ro.xq, .xamax = ro.xamax, .xsum = ro.xsum,
                                .rows = 1, .c = @intCast(h), .ldq = ro.ldq, .is_multi = 1, .eps = c.eps,
                            },
                            .tmp_raw = .{ m.s.t, m.s.t + raw_stride, m.s.t + 2 * raw_stride },
                            .done = m.s.router_done + 16,
                        });
                        attn_fed = .multi;
                    };
                    if (attn_fed == .none) try loop_math.gateP5(&k.loop, s, g3, m.s.rel_table, m.s.router_done + 4, rows, 3, true);
                } else {
                    try loop_math.arP4(&k.loop, s, m.arBlocks(blocks, partial, query, m.s.raw, nq, true, rows), p3_opt, p4_opt);
                    if (p5_opt and h == 2304 and rows >= 32) {
                        try loop_math.gateP5(&k.loop, s, g3, m.s.rel_table, m.s.router_done + 4, rows, 3, false);
                    } else if (p3_opt and h == 2304 and (rows <= 16 or rows >= 32)) {
                        try loop_math.gateP4(&k.loop, s, g3, m.s.rel_table, rows, 3, p4_opt);
                    } else if (rows >= 32 and h % 16 == 0) {
                        const roles_ord = if (nq == 3) [_]usize{ 0, 1, 2 } else [_]usize{ 2, 1, 0 };
                        for (roles_ord) |role| {
                            try loop_math.gateTc(&k.loop, s, g3.h[role], g3.m[role], g3.down[role], g3.forget[role], g3.gain[role], m.s.zeta, m.s.rel_table, g3.out[role], rows, h, c.eps);
                        }
                    } else try loop_math.gate3(&k.loop, s, g3, rows);
                }
                if (attn_fed == .none) {
                    var rn: loop_math.RmsNormArgs = .{ .c = @intCast(h), .eps = c.eps };
                    for (0..3) |role| { rn.in[role] = if (role == 0) role0_out else m.s.raw + role * raw_stride; rn.w[role] = lw.attn.norms[role]; rn.out[role] = m.s.normalized + role * norm_stride; }
                    if (p3_opt and m.fitq != null) attn_fed = try fitq_fuse.tryAttnRmsRot(&k.moe, &m.fitq.?, s, visit.layer, rn, rows, h, p4_opt);
                    if (attn_fed == .none) try loop_math.rmsNorm(&k.loop, s, rn, rows, 3);
                }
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
                    try ops.mixOpt(&k.glue, s, m.mixArgs(&.{}, m.s.raw + role * raw_stride, 0, norms, m.s.normalized + role * norm_stride, 1, false, rows), false);
                }
            }
        } else {
            const ma = m.mixArgs(blocks, partial, query, lw.attn.norms, m.s.normalized, nq, true, rows);
            if (p3_opt and m.fitq != null) attn_fed = try fitq_fuse.tryAttnMixRot(&k.moe, &m.fitq.?, s, visit.layer, ma, nq, h, p4_opt);
            if (attn_fed == .none and loop_opt and nq == 1 and h == 4608 and rows <= 8 and blocks.len + 1 <= 9 and m.fitq != null) {
                if (fitq_fuse.attnSameFuseSign512(&m.fitq.?, visit.layer, h)) |isg| {
                    const xin = m.fitq.?.dense.x;
                    if (pending_mc) |pmc| {
                        try ops.convMixMbRot512(&k.glue, s, ma, m.s.mix_scratch, isg, xin.xq, xin.ldx, xin.amax, xin.sum, m.s.moe_out, pmc.st_in, pmc.st_out, pmc.w, 0, partial, m.s.t, csegs, pmc.hist, cstride, @intFromBool(single_stream_win), 1);
                        pending_mc = null;
                    } else {
                        try ops.mixMbRot512(&k.glue, s, ma, m.s.mix_scratch, isg, xin.xq, xin.ldx, xin.amax, xin.sum);
                    }
                    attn_fed = .same;
                }
            }
            if (attn_fed == .none) try ops.mixOptMb(&k.glue, s, ma, loop_opt, m.s.mix_scratch);
        }
        const u_q = m.s.normalized;
        const u_k = if (layer.kind == .global or messages) m.s.normalized + norm_stride else u_q;
        const u_v = if (layer.kind == .global or messages) m.s.normalized + 2 * norm_stride else u_q;
        const q_width: usize = @as(usize, layer.heads.q) * layer.heads.dim;
        const kv_width: usize = @as(usize, layer.heads.kv) * layer.heads.dim;
        const g_i8 = m.kv_int8 and layer.kind == .global;
        const fuse_pkv = p3_opt and (!g_i8 or (p4_opt and p5_opt and h == 2304)) and ((!record and rows == streams) or single_stream_win) and rows <= window_rows;
        const fuse_pkv_sink = p4_opt and fuse_pkv and h == 2304 and (p5_opt or rows == 1);
        var sink_done = false;
        if (m.w.fitq) |*fw| {
            sink_done = try loop_fitq.forwardAttnIn(&k.fitq.?.fitq, &k.glue, s, &m.fitq.?, visit.layer, &fw.layers[visit.layer], u_q, u_k, u_v, m.s.q_raw, m.s.k_raw, m.s.v_raw, m.s.rel_raw, m.s.gate, rows, h, q_width, kv_width, layer.heads.q * c.d_rel, p3_opt, p4_opt, attn_fed, if (fuse_pkv_sink) 0 else lw.attn.sink, m.s.sink, layer.heads.q);
        } else {
            try loop_math.projectQkv(&k.loop, s, u_q, u_k, u_v, lw.attn.wq, lw.attn.wk, lw.attn.wv, m.s.q_raw, m.s.k_raw, m.s.v_raw, rows, h, q_width, kv_width);
            try ops.rowdot(&k.glue, s, u_q, lw.attn.wr, m.s.rel_raw, rows, layer.heads.q * c.d_rel, h, true, false);
            try ops.rowdot(&k.glue, s, u_q, lw.attn.gate, m.s.gate, rows, q_width, h, true, false);
        }
        if (!fuse_pkv_sink and !sink_done) {
            if (p5_opt and rows >= 64 and layer.heads.q <= 32 and h % 32 == 0) try ops.rowdotTcSmall(&k.glue, s, u_q, lw.attn.sink, m.s.sink, rows, layer.heads.q, h, true, 0)
            else if (p4_opt) try ops.rowdotP4(&k.glue, s, u_q, lw.attn.sink, m.s.sink, rows, layer.heads.q, h, true, 0)
            else if (p3_opt) try ops.rowdotP3(&k.glue, s, u_q, lw.attn.sink, m.s.sink, rows, layer.heads.q, h, true, 0)
            else try ops.rowdotOpt(&k.glue, s, u_q, lw.attn.sink, m.s.sink, rows, layer.heads.q, h, true, false, loop_opt);
        }

        const geometry = m.layerGeometry(visit.layer);
        const cache = if (multi) m.cacheOfSlot(0, visit.cache_slot) else m.cacheOf(visit.cache_slot);
        const dynamic = layer.kind == .global;
        if (dynamic) {
            const jw = layer.heads.kv * config.conv_taps;
            if (p4_opt and rows <= window_rows and (h == 2304 or h == 4608)) {
                try ops.rowdotPairP4(&k.glue, s, u_k, lw.attn.k_dynamic, m.s.k_dynamic, u_v, lw.attn.v_dynamic, m.s.v_dynamic, rows, jw, h, false, 2);
            } else if (p3_opt and rows <= window_rows and h % 256 == 0) {
                try ops.rowdotPair(&k.glue, s, u_k, lw.attn.k_dynamic, m.s.k_dynamic, u_v, lw.attn.v_dynamic, m.s.v_dynamic, rows, jw, h, false, 2);
            } else for (0..2) |kind| {
                const input = if (kind == 0) u_k else u_v;
                const dyn_out = if (kind == 0) m.s.k_dynamic else m.s.v_dynamic;
                const dyn_w = if (kind == 0) lw.attn.k_dynamic else lw.attn.v_dynamic;
                if (p5_opt and rows >= 64 and jw <= 32 and h % 32 == 0) try ops.rowdotTcSmall(&k.glue, s, input, dyn_w, dyn_out, rows, jw, h, false, 2)
                else if (p3_opt and rows >= 64 and h % 32 == 0) try ops.rowdotP3(&k.glue, s, input, dyn_w, dyn_out, rows, jw, h, false, 2)
                else if (loop_opt and rows >= 64 and h % 32 == 0) try ops.rowdotTc(&k.glue, s, input, dyn_w, dyn_out, rows, jw, h, 2)
                else if (loop_opt and (rows >= 32 or (rows <= 16 and h % 256 == 0))) try ops.rowdotActOpt(&k.glue, s, input, dyn_w, dyn_out, rows, jw, h, false, 2, true)
                else {
                    try ops.rowdotOpt(&k.glue, s, input, dyn_w, dyn_out, rows, jw, h, false, false, false);
                    try loop_math.roundBf16(&k.loop, s, dyn_out, dyn_out, rows * jw);
                }
            }
        }
        const k_st = if (multi) m.convOfSlot(0, visit.cache_slot, 0) else m.convOf(visit.cache_slot, 0);
        const v_st = if (multi) m.convOfSlot(0, visit.cache_slot, 1) else m.convOf(visit.cache_slot, 1);
        const fuse_pkv_pf = p5_opt and !fuse_pkv and !record and streams == 1 and rows >= 8;
        if (!fuse_pkv and !fuse_pkv_pf) {
            const k_ca: ops.ConvArgs = .{ .x = m.s.k_raw, .state = k_st, .w = lw.attn.k_conv, .dyn = if (dynamic) m.s.k_dynamic else 0, .out = m.s.k_conv, .segs = csegs, .hist = if (record) m.histOf(visit.cache_slot, 0) else 0, .state_stride = cstride, .x_bf16 = 1, .heads = @intCast(layer.heads.kv), .c = @intCast(kv_width), .rows = @intCast(max_seg_rows), .mode = 0 };
            const v_ca: ops.ConvArgs = .{ .x = m.s.v_raw, .state = v_st, .w = lw.attn.v_conv, .dyn = if (dynamic) m.s.v_dynamic else 0, .out = m.s.v_conv, .segs = csegs, .hist = if (record) m.histOf(visit.cache_slot, 1) else 0, .state_stride = cstride, .x_bf16 = 1, .heads = @intCast(layer.heads.kv), .c = @intCast(kv_width), .rows = @intCast(max_seg_rows), .mode = 0 };
            if (loop_opt) try ops.convKv(&k.glue, s, k_ca, v_ca, streams) else { try ops.conv(&k.glue, s, k_ca, streams); try ops.conv(&k.glue, s, v_ca, streams); }
        }
        var n_tiles: u32 = hoisted_tiles;
        if (hoisted_tiles == 0) {
            var tiles_buf: [128]attention.Tile = undefined;
            const nt = try attention.tiles(&.{seg}, layer.heads.q / layer.heads.kv, &tiles_buf);
            try m.upload(s, m.s.tiles, std.mem.sliceAsBytes(tiles_buf[0..nt]));
            n_tiles = @intCast(nt);
        }
        const stride = if (layer.kind == .global) global_stride else attention.slotsFor(geometry, m.context);
        const part_capacity = m.prompt_rows * layer.heads.q * (if (layer.kind == .global) global_cap_stride else stride);
        const r: attention.Rows = .{ .rows = @intCast(rows), .heads = layer.heads.q, .kv_heads = layer.heads.kv, .pos = m.s.pos, .seg_of = m.s.seg_of, .segs = m.s.segs, .tiles = m.s.tiles, .n_tiles = n_tiles, .last_pos = @intCast(max_pos), .streams = @intCast(streams), .max_seg_rows = @intCast(max_seg_rows), .kv_i8 = g_i8 };
        const prep: attention.Prep = .{ .qk_clip = c.qk_clip, .rel_clip = c.rel_clip, .floor = @floatFromInt(c.log_floor), .alpha = c.log_alpha, .eps = c.eps };
        if (fuse_pkv or fuse_pkv_pf) {
            const pka: attention.PrepConvArgs = .{ .q_raw = m.s.q_raw, .k_raw = m.s.k_raw, .v_raw = m.s.v_raw, .rel_raw = m.s.rel_raw, .q_scale = lw.attn.q_scale, .rel_scale = lw.attn.rel_scale, .k_w = lw.attn.k_conv, .v_w = lw.attn.v_conv, .k_dyn = if (dynamic) m.s.k_dynamic else 0, .v_dyn = if (dynamic) m.s.v_dynamic else 0, .k_state = k_st, .v_state = v_st, .rpos = r.pos, .rseg = r.seg_of, .segs = r.segs, .conv_segs = csegs, .q_out = m.s.q_prepared, .rel_out = m.s.rel_prepared, .kc = cache.k, .vc = cache.v, .state_stride = cstride, .heads = @intCast(r.heads), .kv_heads = @intCast(r.kv_heads), .ring = @intCast(geometry.ring), .global = @intFromBool(geometry.tau), .qk_clip = prep.qk_clip, .rel_clip = prep.rel_clip, .floor_pos = prep.floor, .alpha = prep.alpha, .eps = prep.eps };
            if (fuse_pkv_pf) {
                try attention.prepConvKvPfP5(&k.attn, s, r, .{
                    .base = pka, .k_state_in = k_st, .v_state_in = v_st, .k_hist = 0, .v_hist = 0,
                    .sink_x = 0, .sink_w = 0, .sink_out = 0, .rows = @intCast(rows), .multi_row_stream = 1,
                });
            } else if (fuse_pkv_sink and p5_opt) {
                const k_st_in = if (single_stream_win) m.slots[m.slot].backup.ptr + m.backupOf(visit.cache_slot, 0) else k_st;
                const v_st_in = if (single_stream_win) m.slots[m.slot].backup.ptr + m.backupOf(visit.cache_slot, 1) else v_st;
                try attention.prepConvKvSinkP5(&k.attn, s, r, .{
                    .base = pka,
                    .k_state_in = k_st_in,
                    .v_state_in = v_st_in,
                    .k_hist = if (single_stream_win) m.histOf(visit.cache_slot, 0) else 0,
                    .v_hist = if (single_stream_win) m.histOf(visit.cache_slot, 1) else 0,
                    .sink_x = u_q,
                    .sink_w = lw.attn.sink,
                    .sink_out = m.s.sink,
                    .rows = @intCast(rows),
                    .multi_row_stream = @intFromBool(single_stream_win),
                });
            } else if (fuse_pkv_sink) try attention.prepConvKvSink(&k.attn, s, r, pka, u_q, lw.attn.sink, m.s.sink)
            else try attention.prepConvKv(&k.attn, s, r, pka);
        } else try attention.prep(&k.attn, s, r, geometry, prep, .{ m.s.q_raw, m.s.k_conv, m.s.v_conv, m.s.rel_raw }, .{ lw.attn.q_scale, lw.attn.rel_scale }, m.s.q_prepared, m.s.rel_prepared, cache);
        const decode_global_ok = if (m.reserve_stride != 0) !m.reserve_decode_splitk else if (longctx_opt) max_pos < attention.global_sub else global_stride == 1;
        const prompt_p5_ok = p5_opt and r.streams == 1 and (r.heads / r.kv_heads) >= 3 and ((geometry.window > 0 and loop_opt and r.rows >= 64) or (geometry.window == 0 and !attention.split(r, stride, part_capacity) and (stride == 1 or r.rows >= 64)));
        if (p5_opt and ((rows == streams and rows <= window_rows) or single_stream_win or (streams > 1 and max_seg_rows <= window_rows)) and (layer.heads.q / layer.heads.kv) <= 8 and (layer.kind != .global or decode_global_ok)) {
            try attention.attendDecodeP5(&k.attn, s, r, geometry, m.s.q_prepared, cache, m.s.rel_prepared, lw.attn.rel_proj, m.s.sink, m.s.gate, m.s.attn_heads);
        } else if (!g_i8 and p3_opt and rows == streams and rows <= window_rows and (layer.heads.q / layer.heads.kv) <= 8 and (layer.kind != .global or decode_global_ok)) {
            try attention.attendDecodeOpt(&k.attn, s, r, geometry, m.s.q_prepared, cache, m.s.rel_prepared, lw.attn.rel_proj, m.s.sink, m.s.gate, m.s.attn_heads, p4_opt);
        } else if (prompt_p5_ok) {
            try attention.attendPromptP5(&k.attn, s, r, geometry, m.s.q_prepared, cache, m.s.rel_prepared, lw.attn.rel_proj, m.s.sink, m.s.gate, m.s.attn_heads);
        } else {
            if (loop_opt) {
                try attention.relTableOpt(&k.attn, s, r, m.s.rel_prepared, lw.attn.rel_proj, m.s.rel_table, p3_opt);
            } else try attention.relTable(&k.attn, s, r, m.s.rel_prepared, lw.attn.rel_proj, m.s.rel_table);
            try attention.attendP3SplitK(&k.attn, s, r, geometry, stride, part_capacity, m.s.q_prepared, cache, m.s.rel_table, m.s.part_o, m.s.part_ml, m.s.sink, m.s.gate, m.s.attn_heads, loop_opt, p3_opt, longctx_opt);
        }
        if (m.w.fitq) |*fw| {
            try loop_fitq.forwardWo(&k.fitq.?.fitq, &k.glue, s, &m.fitq.?, visit.layer, fw.layers[visit.layer].wo, m.s.attn_heads, m.s.attn_out, rows, h, q_width, p4_opt);
        } else try ops.rowdot(&k.glue, s, m.s.attn_heads, lw.attn.wo, m.s.attn_out, rows, h, q_width, true, false);
        if (m.tp) |g| try g.allReduceBf16Sum(s, m.s.attn_out, rows * h);

        const ac_st = if (multi) m.convOfSlot(0, visit.cache_slot, 2) else m.convOf(visit.cache_slot, 2);
        const mlp_query = m.w.mlp_queries[visit.layer];
        var mlp_rot512_fused = false;
        const next_blocks = n_blocks + @as(usize, @intFromBool(layer.boundary));
        const fuse_rot = loop_opt and if (m.w.fitq) |*fw| (loop_fitq.canFuseMlpRot(fw.layers[visit.layer].experts.layer, h) and (messages or next_blocks + 1 <= 5)) else false;
        const fuse_ac_mix = m.tp == null and p4_opt and !messages and fuse_rot and ((!record and rows == streams) or single_stream_win) and rows <= window_rows and h == 2304;
        const fuse_ac_mix_mb = !fuse_ac_mix and loop_opt and !messages and ((!record and rows == streams) or single_stream_win) and rows <= 8 and h == 4608 and next_blocks + 1 <= 9 and m.w.fitq != null and m.fitq != null and m.w.fitq.?.layers[visit.layer].experts.layer.gu.rot_in == 512;
        const fuse_ac_ar = m.tp == null and p4_opt and messages and ((!record and rows == streams) or single_stream_win) and rows <= window_rows and h == 2304 and next_blocks + 1 <= 5;
        if (fuse_ac_mix_mb) {
            const copy_dst: u64 = if (layer.boundary) m.s.blocks[n_blocks] else 0;
            if (layer.boundary) n_blocks += 1;
            const ex_l = m.w.fitq.?.layers[visit.layer].experts.layer;
            const xin = loop_fitq.moeInRows(ex_l, &m.fitq.?);
            const ma = m.mixArgs(m.s.blocks[0..n_blocks], m.s.t, mlp_query, .{ lw.mlp_norm, lw.mlp_norm, lw.mlp_norm }, m.s.normalized, 1, false, rows);
            const ac_st_in = if (single_stream_win) m.slots[m.slot].backup.ptr + m.backupOf(visit.cache_slot, 2) else ac_st;
            const ac_hist: u64 = if (single_stream_win) m.histOf(visit.cache_slot, 2) else 0;
            try ops.convMixMbRot512(&k.glue, s, ma, m.s.mix_scratch, ex_l.gu.signs, xin.xq, xin.ldx, xin.amax, xin.sum, m.s.attn_out, ac_st_in, ac_st, lw.attn_conv, partial, copy_dst, m.s.t, csegs, ac_hist, cstride, @intFromBool(single_stream_win), 0);
            mlp_rot512_fused = true;
        } else if (fuse_ac_mix) {
            const copy_dst: u64 = if (layer.boundary) m.s.blocks[n_blocks] else 0;
            if (layer.boundary) n_blocks += 1;
            const ma = m.mixArgs(m.s.blocks[0..n_blocks], m.s.t, mlp_query, .{ lw.mlp_norm, lw.mlp_norm, lw.mlp_norm }, m.s.normalized, 1, false, rows);
            if (p5_opt) {
                const ac_st_in = if (single_stream_win) m.slots[m.slot].backup.ptr + m.backupOf(visit.cache_slot, 2) else ac_st;
                try fitq_fuse.runMlpConvMixRotP5(&k.moe, &m.fitq.?, m.w.fitq.?.layers[visit.layer].experts.layer, s, .{
                    .mix = ma,
                    .attn_out = m.s.attn_out,
                    .state_in = ac_st_in,
                    .state_out = ac_st,
                    .conv_w = lw.attn_conv,
                    .base_in = partial,
                    .copy_dst = copy_dst,
                    .resid_out = m.s.t,
                    .segs = csegs,
                    .hist = if (single_stream_win) m.histOf(visit.cache_slot, 2) else 0,
                    .state_stride = cstride,
                    .multi_row_stream = @intFromBool(single_stream_win),
                });
            } else try fitq_fuse.runMlpConvMixRot(&k.moe, &m.fitq.?, m.w.fitq.?.layers[visit.layer].experts.layer, s, .{ .mix = ma, .attn_out = m.s.attn_out, .state = ac_st, .conv_w = lw.attn_conv, .base_in = partial, .copy_dst = copy_dst, .resid_out = m.s.t, .segs = csegs, .state_stride = cstride });
        } else {
            var mlp_prejoined = false;
            if (fuse_ac_ar) {
                const copy_dst: u64 = if (layer.boundary) m.s.blocks[n_blocks] else 0;
                if (layer.boundary) n_blocks += 1;
                if (p5_opt) {
                    const ac_st_in = if (single_stream_win) m.slots[m.slot].backup.ptr + m.backupOf(visit.cache_slot, 2) else ac_st;
                    try loop_math.convArJoinP5(&k.loop, s, .{
                        .ar = m.arBlocks(m.s.blocks[0..n_blocks], m.s.t, mlp_query, m.s.raw, 1, false, rows),
                        .attn_out = m.s.attn_out,
                        .state_in = ac_st_in,
                        .state_out = ac_st,
                        .conv_w = lw.attn_conv,
                        .base_in = partial,
                        .copy_dst = copy_dst,
                        .resid_out = m.s.t,
                        .segs = csegs,
                        .hist = if (single_stream_win) m.histOf(visit.cache_slot, 2) else 0,
                        .m = msg_base + 3 * raw_stride,
                        .joined = m.s.rel_table,
                        .state_stride = cstride,
                        .multi_row_stream = @intFromBool(single_stream_win),
                    });
                    mlp_prejoined = true;
                } else try loop_math.convArNq1(&k.loop, s, .{ .ar = m.arBlocks(m.s.blocks[0..n_blocks], m.s.t, mlp_query, m.s.raw, 1, false, rows), .attn_out = m.s.attn_out, .state = ac_st, .conv_w = lw.attn_conv, .base_in = partial, .copy_dst = copy_dst, .resid_out = m.s.t, .segs = csegs, .state_stride = cstride });
            } else {
                if (layer.boundary) {
                    try m.copy(s, m.s.blocks[n_blocks], partial, rows * h * 2);
                    n_blocks += 1;
                }
                try ops.convP5(&k.glue, s, .{ .x = m.s.attn_out, .state = ac_st, .w = lw.attn_conv, .base = if (layer.boundary) 0 else partial, .resid = m.s.t, .segs = csegs, .hist = if (record) m.histOf(visit.cache_slot, 2) else 0, .state_stride = cstride, .x_bf16 = 1, .c = @intCast(h), .rows = @intCast(max_seg_rows), .mode = 1 }, streams, p3_opt, p5_opt);
            }
            const mlp_blocks = m.s.blocks[0..n_blocks];
            if (messages) {
                if (!fuse_ac_ar) {
                    if (p5_opt and h == 2304 and (rows <= 16 or rows >= 32) and mlp_blocks.len + 1 <= 5) {
                        try loop_math.arJoinP5(&k.loop, s, .{
                            .ar = m.arBlocks(mlp_blocks, m.s.t, mlp_query, m.s.raw, 1, false, rows),
                            .m = .{ msg_base + 3 * raw_stride, 0, 0 },
                            .joined = .{ m.s.rel_table, 0, 0 },
                        }, 1);
                        mlp_prejoined = true;
                    } else try loop_math.arP4(&k.loop, s, m.arBlocks(mlp_blocks, m.s.t, mlp_query, m.s.raw, 1, false, rows), p3_opt, p4_opt);
                }
                const ctl = lw.controllers[3];
                if (loop_opt) {
                    var mlp_rms_done = false;
                    if (p5_opt and h == 2304 and rows == 1 and mlp_prejoined and fuse_rot) {
                        var g1: loop_math.Gate3Args = .{ .c = @intCast(h), .eps = c.eps };
                        g1.h[0] = m.s.raw; g1.m[0] = msg_base + 3 * raw_stride; g1.down[0] = ctl.down;
                        g1.forget[0] = ctl.forget; g1.gain[0] = ctl.gain; g1.zeta[0] = m.s.zeta; g1.out[0] = m.s.raw;
                        try loop_math.gateDownTc16Only(&k.loop, s, g1, m.s.rel_table, m.s.router_done + 4, 1, 1);
                        const ex_l = m.w.fitq.?.layers[visit.layer].experts.layer;
                        const xin = loop_fitq.moeInRows(ex_l, &m.fitq.?);
                        try loop_w3.gateUpRmsRot1u(&k.loop.w3, s, .{
                            .base = .{
                                .h = g1.h, .m = g1.m, .zeta = g1.zeta, .forget = g1.forget, .gain = g1.gain,
                                .norm_w = .{ lw.mlp_norm, 0, 0 }, .norm_out = .{ m.s.normalized, 0, 0 },
                                .isign = .{ ex_l.gu.signs, 0, 0, 0 }, .xq = .{ xin.xq, 0, 0, 0 },
                                .xamax = .{ xin.amax, 0, 0, 0 }, .xsum = .{ xin.sum, 0, 0, 0 },
                                .rows = 1, .c = @intCast(h), .ldq = @intCast(xin.ldx), .is_multi = 0, .eps = c.eps,
                            },
                            .tmp_raw = .{ m.s.raw + raw_stride, 0, 0 },
                            .done = m.s.router_done + 16,
                        });
                        mlp_rms_done = true;
                    } else if (p5_opt and h == 2304 and (rows <= 16 or rows >= 32)) {
                        var g1: loop_math.Gate3Args = .{ .c = @intCast(h), .eps = c.eps };
                        g1.h[0] = m.s.raw; g1.m[0] = msg_base + 3 * raw_stride; g1.down[0] = ctl.down;
                        g1.forget[0] = ctl.forget; g1.gain[0] = ctl.gain; g1.zeta[0] = m.s.zeta; g1.out[0] = m.s.raw;
                        try loop_math.gateP5(&k.loop, s, g1, m.s.rel_table, m.s.router_done + 4, rows, 1, mlp_prejoined);
                    } else if (p3_opt and h == 2304 and (rows <= 16 or rows >= 32)) {
                        var g1: loop_math.Gate3Args = .{ .c = @intCast(h), .eps = c.eps };
                        g1.h[0] = m.s.raw; g1.m[0] = msg_base + 3 * raw_stride; g1.down[0] = ctl.down;
                        g1.forget[0] = ctl.forget; g1.gain[0] = ctl.gain; g1.zeta[0] = m.s.zeta; g1.out[0] = m.s.raw;
                        try loop_math.gateP4(&k.loop, s, g1, m.s.rel_table, rows, 1, p4_opt);
                    } else if (rows >= 32 and h % 16 == 0) {
                        try loop_math.gateTc(&k.loop, s, m.s.raw, msg_base + 3 * raw_stride, ctl.down, ctl.forget, ctl.gain, m.s.zeta, m.s.rel_table, m.s.raw, rows, h, c.eps);
                    } else try loop_math.gate(&k.loop, s, m.s.raw, msg_base + 3 * raw_stride, ctl.down, ctl.forget, ctl.gain, m.s.zeta, m.s.raw, rows, h, c.eps);
                    if (!mlp_rms_done) {
                        if (fuse_rot) {
                            try fitq_fuse.runMlpRmsRot(&k.moe, &m.fitq.?, m.w.fitq.?.layers[visit.layer].experts.layer, s, m.s.raw, lw.mlp_norm, m.s.normalized, rows, h, c.eps, p3_opt, p4_opt);
                        } else {
                            var rn: loop_math.RmsNormArgs = .{ .c = @intCast(h), .eps = c.eps };
                            rn.in[0] = m.s.raw; rn.w[0] = lw.mlp_norm; rn.out[0] = m.s.normalized;
                            try loop_math.rmsNorm(&k.loop, s, rn, rows, 1);
                        }
                    }
                } else {
                    try loop_math.gate(&k.loop, s, m.s.raw, msg_base + 3 * raw_stride, ctl.down, ctl.forget, ctl.gain, m.s.zeta, m.s.raw, rows, h, c.eps);
                    try ops.mixOpt(&k.glue, s, m.mixArgs(&.{}, m.s.raw, 0, .{ lw.mlp_norm, lw.mlp_norm, lw.mlp_norm }, m.s.normalized, 1, false, rows), false);
                }
            } else if (fuse_rot) {
                const ma = m.mixArgs(mlp_blocks, m.s.t, mlp_query, .{ lw.mlp_norm, lw.mlp_norm, lw.mlp_norm }, m.s.normalized, 1, false, rows);
                try fitq_fuse.runMlpMixRot(&k.moe, &m.fitq.?, m.w.fitq.?.layers[visit.layer].experts.layer, s, ma, h, p3_opt, p4_opt);
            } else if (loop_opt and h == 4608 and rows <= 8 and n_blocks + 1 <= 9 and m.w.fitq != null and m.fitq != null and m.w.fitq.?.layers[visit.layer].experts.layer.gu.rot_in == 512) {
                const ex_l = m.w.fitq.?.layers[visit.layer].experts.layer;
                const xin = loop_fitq.moeInRows(ex_l, &m.fitq.?);
                const ma = m.mixArgs(mlp_blocks, m.s.t, mlp_query, .{ lw.mlp_norm, lw.mlp_norm, lw.mlp_norm }, m.s.normalized, 1, false, rows);
                try ops.mixMbRot512(&k.glue, s, ma, m.s.mix_scratch, ex_l.gu.signs, xin.xq, xin.ldx, xin.amax, xin.sum);
                mlp_rot512_fused = true;
            } else {
                try ops.mixOptMb(&k.glue, s, m.mixArgs(mlp_blocks, m.s.t, mlp_query, .{ lw.mlp_norm, lw.mlp_norm, lw.mlp_norm }, m.s.normalized, 1, false, rows), loop_opt, m.s.mix_scratch);
            }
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
        } else if (p5_opt and rows <= window_rows and c.experts == 128 and c.topk == 8 and h == 2304) {
            const pk = if (fitq_pad) m.fitq.?.picks_pad else m.s.route_pick;
            const wt = if (fitq_pad) m.fitq.?.wts_pad else m.s.route_weights;
            const sent: i32 = if (fitq_pad) @intCast(c.experts) else -1;
            try ops.routerTopkP5(&k.glue, s, m.s.normalized, lw.router, lw.router_bias, m.s.rel_table, pk, wt, m.s.router_done, rows, h, c.route_scale, sent);
        } else if (p4_opt and rows <= window_rows and c.experts == 128 and c.topk == 8 and h == 2304) {
            const pk = if (fitq_pad) m.fitq.?.picks_pad else m.s.route_pick;
            const wt = if (fitq_pad) m.fitq.?.wts_pad else m.s.route_weights;
            const sent: i32 = if (fitq_pad) @intCast(c.experts) else -1;
            try ops.routerTopkP4(&k.glue, s, m.s.normalized, lw.router, lw.router_bias, m.s.route_scores, pk, wt, m.s.router_done, rows, h, c.route_scale, sent);
        } else {
            if (p5_opt and rows >= 32 and rows < 512 and c.experts <= 256 and h % 64 == 0) {
                try ops.rowdotTcSmall(&k.glue, s, m.s.normalized, lw.router, m.s.route_scores, rows, c.experts, h, false, 1);
            } else if (p3_opt) {
                try ops.rowdotP3(&k.glue, s, m.s.normalized, lw.router, m.s.route_scores, rows, c.experts, h, false, 1);
            } else if (loop_opt and rows >= 64 and h % 32 == 0) {
                try ops.rowdotTc(&k.glue, s, m.s.normalized, lw.router, m.s.route_scores, rows, c.experts, h, 1);
            } else try ops.rowdotOpt(&k.glue, s, m.s.normalized, lw.router, m.s.route_scores, rows, c.experts, h, false, true, loop_opt);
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
        const mc_st = if (multi) m.convOfSlot(0, visit.cache_slot, 3) else m.convOf(visit.cache_slot, 3);
        const fuse_mc = m.tp == null and p3_opt and m.w.fitq != null and ((!record and rows == streams) or (single_stream_win and rows <= 8)) and rows <= window_rows and h % 4 == 0;
        if (m.w.fitq) |*fw| {
            const cc: ?fitq_fuse.CombineConv = if (fuse_mc) .{ .state = mc_st, .w = lw.mlp_conv, .resid = m.s.t, .out = next, .segs = csegs, .hist = if (single_stream_win) m.histOf(visit.cache_slot, 3) else 0, .state_stride = cstride, .mode = if (single_stream_win) 1 else 0 } else null;
            try loop_fitq.runExperts(&k.fitq.?, &k.moe, s, &m.fitq.?, fw.layers[visit.layer].experts.layer, fw.prefillLayer(visit.layer, rows, p5_opt), .{ .gate = c.gate_cap, .up = c.up_cap }, m.s.normalized, m.s.route_pick, m.s.route_weights, rows, m.s.moe_out, fuse_rot or mlp_rot512_fused, fitq_pad, cc, p4_opt);
            if (m.tp) |g| try g.allReduceBf16Sum(s, m.s.moe_out, rows * h);
        } else if (lw.tfq3_experts) |tl| {
            const tk = if (k.tfq3) |*t| t else return error.Tfq3NotLoaded;
            const b = modelopt.layout(m.s.moe_scratch, rows, c.topk, h, c.expert_inter);
            try tk.moeSoftcap(s, tl, m.s.normalized, h, m.s.route_pick, c.topk, b.down, c.topk, rows, c.topk, c.gate_cap, c.up_cap, false);
            try modelopt.combine(&k.moe, s, m.s.route_pick, m.s.route_weights, b.down, m.s.moe_out, rows, h, c.topk, c.experts);
        } else try modelopt.run(&k.moe, s, lw.experts, .{ .gate = c.gate_cap, .up = c.up_cap }, m.s.normalized, h, m.s.route_pick, m.s.route_weights, rows, c.topk, m.s.moe_out, m.s.moe_scratch);
        var defer_mc = false;
        if (!fuse_mc and lp_opt == null and loop_opt and h == 4608 and rows <= 8 and ((!record and rows == streams) or single_stream_win) and n_blocks + 1 <= 9 and m.fitq != null and vi + 1 < m.w.p.n_visits) {
            var next_is_tap = false;
            if (m.s.taps != 0) {
                const ts = m.tapSlice();
                for (ts[0 .. ts.len - 1]) |tap| if (vi + 1 == tap) { next_is_tap = true; };
            }
            if (!next_is_tap) {
                const nvisit = m.w.p.visits[vi + 1];
                const nlayer = m.w.p.at(nvisit.layer);
                if (nlayer.kind == .local and fitq_fuse.attnSameFuseSign512(&m.fitq.?, nvisit.layer, h) != null) {
                    const mc_st_in = if (single_stream_win) m.slots[m.slot].backup.ptr + m.backupOf(visit.cache_slot, 3) else mc_st;
                    pending_mc = .{ .st_in = mc_st_in, .st_out = mc_st, .w = lw.mlp_conv, .hist = if (single_stream_win) m.histOf(visit.cache_slot, 3) else 0 };
                    defer_mc = true;
                }
            }
        }
        if (!fuse_mc and !defer_mc) try ops.convP5(&k.glue, s, .{ .x = m.s.moe_out, .state = mc_st, .w = lw.mlp_conv, .resid = m.s.t, .out = next, .segs = csegs, .hist = if (record) m.histOf(visit.cache_slot, 3) else 0, .state_stride = cstride, .x_bf16 = 1, .c = @intCast(h), .rows = @intCast(max_seg_rows), .mode = 2 }, streams, p3_opt, p5_opt);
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
    try ops.mixOptMb(&k.glue, s, m.mixArgs(m.s.blocks[0..n_blocks], partial, m.w.output_query, .{ m.w.norm, m.w.norm, m.w.norm }, m.s.hidden, 1, true, rows), loop_opt, m.s.mix_scratch);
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
