//! CUDA DFlash 2 drafter for Inkling-2-Mini: FITQ/BF16 linears, variable-K, and CUDA graphs.
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const lanes = @import("lanes");
const sys = @import("sys");
const engine = @import("loop_engine.zig");
const loop_fitq = @import("loop_fitq.zig");
const ops = @import("ops.zig");
const dfw = @import("dflash2_weights.zig");
const dfo = @import("dflash2_ops.zig");
const dfq = @import("dflash2_fitq_cuda.zig");
const dfs = @import("dflash2_state_cuda.zig");

const dr = lanes.drafter;
const Stream = lanes.Stream;
const DeviceBuffer = cuda.DeviceBuffer;
const fd = cuda.fitq_dense;
const Entry = dfs.Entry;
const Scratch = dfs.Scratch;
const KitTables = dfs.KitTables;

const max_streams = dfs.max_streams;
const absorb_rows = dfs.absorb_rows;
const max_context: u64 = 1_048_576;
const draft_prior = [_]f64{ 0.85, 0.80, 0.76, 0.72, 0.68, 0.65, 0.62 };
const GraphKind = enum(u64) { block = 1, absorb = 2 };

pub const isDFlash2Dir = dfw.isDFlash2Dir;

comptime {
    if (max_streams * dfw.depth > engine.round_rows) {
        @compileError("DFlash2 max batched draft rows exceed loop_engine.round_rows");
    }
}

pub fn streamBytes() usize {
    return dfw.layers_n * 2 * dfw.ring_size * dfw.kv_width * 2;
}

fn chunkBucket(chunks: usize) usize {
    if (chunks <= 1) return 1;
    if (chunks <= 2) return 2;
    if (chunks <= 4) return 4;
    if (chunks <= 8) return 8;
    return dfw.max_chunks;
}

pub const Drafter = struct {
    gpa: std.mem.Allocator,
    d: *const cuda.Driver,
    s: cuda.Stream,
    target: *engine.Model,
    kernels: *engine.Kernels,
    own_fq: ?cuda.fitq.Kernels = null,
    lane: cuda.qmmf.Lane,
    weights: dfw.Weights,
    scratch: Scratch,
    fitq_kit: ?fd.Kit = null,
    tbls: KitTables = .{},
    graphs: cuda.step_graph.Cache(GraphKind, "inkling2_dflash2") = .{},
    entries: std.AutoHashMapUnmanaged(*Stream, *Entry) = .empty,
    costs: [8]lanes.config.Cost = undefined,
    costs_n: usize = 0,
    step_ms: f64 = 0,

    fn nowMs() f64 {
        var ts: sys.c.timespec = undefined;
        _ = sys.c.clock_gettime(sys.c.CLOCK.MONOTONIC, &ts);
        return @as(f64, @floatFromInt(ts.sec)) * 1000.0 + @as(f64, @floatFromInt(ts.nsec)) * 1e-6;
    }

    fn fqKernels(out: *const Drafter) *const cuda.fitq.Kernels {
        if (out.kernels.fitq) |*fk| return &fk.fitq;
        return &out.own_fq.?;
    }

    pub fn init(gpa: std.mem.Allocator, io: std.Io, target: *engine.Model, kernels: *engine.Kernels, s: cuda.Stream, target_dir: []const u8, target_fitq: ?core.fitq.Target, dir: []const u8) !*Drafter {
        _ = target_dir;
        const d = target.d;
        const t = target.w.c.text;
        if (t.hidden != dfw.hidden or t.vocab != dfw.padded_vocab or t.unpadded_vocab != dfw.valid_vocab)
            return error.UnsupportedDFlash2Config;
        const out = try gpa.create(Drafter);
        errdefer gpa.destroy(out);
        const coded = try dfq.isFitqDir(io, dir);
        var own_fq: ?cuda.fitq.Kernels = if (coded and kernels.fitq == null) try cuda.fitq.Kernels.load(d) else null;
        errdefer if (own_fq) |*fk| fk.unload();
        const fk_opt: ?*const cuda.fitq.Kernels = if (kernels.fitq) |*fk| &fk.fitq else if (own_fq) |*fk| fk else null;

        var weights: dfw.Weights = if (coded) blk: {
            const cfg = try dfw.readConfig(gpa, io, dir);
            break :blk try dfq.loadFitq(gpa, io, d, s, fk_opt.?, dir, cfg, target_fitq);
        } else try dfw.load(gpa, io, d, dir);
        errdefer weights.deinit(gpa);

        var lane = try cuda.qmmf.Lane.load(d, (try d.currentCapability()) / 10);
        errdefer lane.unload();
        const has_coded_unembed = if (target.w.fitq) |*fw| fw.unembed == .coded else false;
        var scratch = try Scratch.init(gpa, d, &lane, &weights, !has_coded_unembed);
        errdefer scratch.deinit(gpa);

        const planned = try KitTables.build(gpa, d, fk_opt, &weights, &scratch);
        var fitq_kit = planned.kit;
        errdefer if (fitq_kit) |*k| k.deinit();

        out.* = .{
            .gpa = gpa,
            .d = d,
            .s = s,
            .target = target,
            .kernels = kernels,
            .own_fq = own_fq,
            .lane = lane,
            .weights = weights,
            .scratch = scratch,
            .fitq_kit = fitq_kit,
            .tbls = planned.tbls,
        };
        try out.warm();
        const w1 = if (out.costs_n > 0) out.costs[0].ms else 0;
        const w8 = if (out.costs_n > 3) out.costs[3].ms else 0;
        const w_last = if (out.costs_n > 0) out.costs[out.costs_n - 1] else lanes.config.Cost{ .width = 0, .ms = 0 };
        std.log.info("inkling2_loop DFlash2 CUDA: loaded {s} (lin={s}, block={d}, w1={d:.2}ms, w8={d:.2}ms, w{d}={d:.2}ms, block={d:.2}ms)", .{
            dir, out.weights.code_name, out.weights.config.block, w1, w8, w_last.width, w_last.ms, out.step_ms * @as(f64, @floatFromInt(dfw.depth)),
        });
        return out;
    }

    pub fn deinit(out: *Drafter) void {
        out.s.synchronize() catch {};
        out.graphs.clear();
        var it = out.entries.valueIterator();
        while (it.next()) |entry| {
            entry.*.deinit();
            out.gpa.destroy(entry.*);
        }
        out.entries.deinit(out.gpa);
        if (out.fitq_kit) |*k| k.deinit();
        out.scratch.deinit(out.gpa);
        out.lane.unload();
        if (out.own_fq) |*fk| fk.unload();
        out.weights.deinit(out.gpa);
        out.gpa.destroy(out);
    }

    pub fn reserve(out: *Drafter, streams: u32) !void {
        if (streams > max_streams) return error.Inkling2TooManyStreams;
        if (!engine.decodeGraphOn() or out.target.n_slots == 0 or out.target.s.taps == 0) return;
        const saved = out.target.slot;
        out.target.slot = 0;
        defer {
            out.target.slot = saved;
            out.target.reserve_stride = 0;
            out.target.reserve_decode_splitk = false;
        }
        var ids: [dfw.block_size]u32 = undefined;
        for (&ids, 0..) |*id, i| id.* = @intCast(1000 + i);
        const attn_k = @import("kernels.zig");
        const cap_s = attn_k.slotsFor(attn_k.Layer.global(@intCast(out.target.context)), out.target.context);
        const buckets = if (engine.longctxOptOn()) [_]u32{ 1, 2, 4, 8, cap_s } else [_]u32{ 1, 0, 0, 0, 0 };
        var prev_b: u32 = 0;
        for (buckets) |raw_b| {
            if (raw_b == 0 or raw_b > cap_s or raw_b > 16) continue;
            const b = engine.globalStrideBucket(raw_b, cap_s);
            if (b == prev_b) continue;
            prev_b = b;
            out.target.reserve_stride = if (engine.longctxOptOn()) b else 0;
            if (b == 1) {
                out.target.reserve_decode_splitk = false;
                for (0..2) |_| {
                    try out.target.reset(out.s);
                    try out.target.forward(out.kernels, out.s, ids[0..1], 0, 0, 1, false);
                }
            }
            out.target.reserve_decode_splitk = engine.longctxOptOn();
            for (1..dfw.block_size + 1) |rows| {
                if (rows > out.target.context) break;
                for (0..2) |_| {
                    try out.target.reset(out.s);
                    try out.target.forward(out.kernels, out.s, ids[0..rows], 0, 0, rows, rows > 1);
                }
            }
        }
        if (engine.longctxOptOn()) {
            var entry = try Entry.init(out.d);
            defer entry.deinit();
            var desc: dfo.StreamDesc = .{ .k_ring = undefined, .v_ring = undefined, .anchor = 0, .from = 0, .lo = 0, .retained = 0 };
            for (0..dfw.layers_n) |i| { desc.k_ring[i] = entry.k[i].ptr; desc.v_ring[i] = entry.v[i].ptr; }
            var blk_ids: [dfw.block_size]u32 = @splat(out.weights.config.mask);
            blk_ids[0] = 2;
            var seq_host: [dfw.block_size]u32 = undefined;
            const d_k = dfo.maxDraftK(dfw.depth);
            for ([_]usize{ 1, dfw.max_chunks }) |pc| for (0..2) |_| {
                try out.runBlock(1, d_k + 1, d_k, pc, blk_ids[0 .. d_k + 1], &.{0}, &.{desc}, seq_host[0 .. d_k + 1]);
            };
            for (1..dfw.block_size + 1) |rows| for (0..2) |_| {
                try out.absorbRows(&entry, out.target.s.taps, 0, rows);
            };
            try out.s.synchronize();
        }
        try out.target.reset(out.s);
        try out.s.synchronize();
    }

    pub fn drafter(out: *Drafter) dr.Drafter {
        return .{ .kind = "DFlash2", .ptr = out, .vtable = &.{
            .taps = tapsFn,
            .facts = factsFn,
            .open = openFn,
            .absorb = absorbFn,
            .hold = holdFn,
            .held = heldFn,
            .release = releaseFn,
        } };
    }

    fn cast(ptr: *anyopaque) *Drafter {
        return @ptrCast(@alignCast(ptr));
    }

    fn tapsFn(_: *anyopaque) []const u32 {
        return &dfw.taps;
    }

    fn factsFn(ptr: *anyopaque) dr.Facts {
        const out = cast(ptr);
        return .{
            .fixed_block = true,
            .depth = @intCast(dfo.maxDraftK(dfw.depth)),
            .step_ms = out.step_ms,
            .prior = &draft_prior,
            .plain_guard = engine.longctxOptOn(),
            .batched = true,
            .stream_bytes = streamBytes(),
            .window_costs = out.costs[0..out.costs_n],
        };
    }

    fn runLin(out: *const Drafter, lin: dfw.Linear, tbl: ?usize, x: u64, rows: usize, dst: u64) !void {
        switch (lin) {
            .bf16 => |wt| try out.lane.matmulOut(out.s, x, wt.k, rows, wt, dst, .bf16, out.scratch.qmmf_part),
            .fitq => try out.fitq_kit.?.run(out.s, out.fqKernels(), out.fitq_kit.?.at(tbl.?), x, @intCast(rows)),
        }
    }

    fn openFn(ptr: *anyopaque, stream: *Stream) anyerror!void {
        const out = cast(ptr);
        if (out.entries.contains(stream)) return error.DraftStreamOpen;
        if (out.entries.count() >= max_streams) return error.Inkling2TooManyStreams;
        const entry = try out.gpa.create(Entry);
        errdefer out.gpa.destroy(entry);
        entry.* = try Entry.init(out.d);
        errdefer entry.deinit();
        try out.entries.put(out.gpa, stream, entry);
    }

    fn releaseFn(ptr: *anyopaque, stream: *Stream) void {
        const out = cast(ptr);
        if (out.entries.fetchRemove(stream)) |owned| {
            out.s.synchronize() catch {};
            owned.value.deinit();
            out.gpa.destroy(owned.value);
        }
    }

    fn absorbRowsBody(out: *const Drafter, taps_ptr: u64, rows: usize) !void {
        const k = &out.kernels.dflash2.?;
        const c = &out.weights.config;
        const sc = &out.scratch;
        try out.runLin(out.weights.fc, out.tbls.fc, taps_ptr, rows, sc.fcx);
        try dfo.norm16(k, out.s, sc.fcx, out.weights.hidden_norm, sc.hctx, rows, dfw.hidden, c.eps);
        for (out.weights.layers, out.tbls.layers, 0..) |layer, lt, i| {
            try out.runLin(layer.ctx_kv, lt.ctx_kv, sc.hctx, rows, sc.ckv);
            try dfo.ctxKvIndirect(k, out.s, sc.ckv, layer.k_norm, sc.streams, i, rows, @intCast(dfw.ring_size), c.eps, c.theta);
        }
    }

    fn absorbRows(out: *Drafter, entry: *const Entry, taps_ptr: u64, start: u64, rows: usize) !void {
        if (engine.decodeGraphOn() and engine.longctxOptOn() and rows <= dfw.block_size) {
            var desc: dfo.StreamDesc = .{ .k_ring = undefined, .v_ring = undefined, .anchor = @intCast(start), .from = 0, .lo = 0, .retained = 0 };
            for (0..dfw.layers_n) |i| {
                desc.k_ring[i] = entry.k[i].ptr;
                desc.v_ring[i] = entry.v[i].ptr;
            }
            const Step = struct {
                out: *const Drafter, taps_ptr: u64, rows: usize, desc: dfo.StreamDesc,
                pub fn prepare(st: @This()) !void { try cuda.copy_source.enqueue(st.out.d, st.out.scratch.streams, std.mem.asBytes(&st.desc), st.out.s); }
                pub fn body(st: @This()) !void { try st.out.absorbRowsBody(st.taps_ptr, st.rows); }
            };
            const step: Step = .{ .out = out, .taps_ptr = taps_ptr, .rows = rows, .desc = desc };
            try out.graphs.begin(out.gpa, .absorb);
            for ([_]u64{ rows, taps_ptr }) |w| try out.graphs.word(w);
            if (try out.graphs.run(out.s, step)) return;
            try step.prepare();
            try step.body();
            return;
        }
        const k = &out.kernels.dflash2.?;
        const c = &out.weights.config;
        const sc = &out.scratch;
        try out.runLin(out.weights.fc, out.tbls.fc, taps_ptr, rows, sc.fcx);
        try dfo.norm16(k, out.s, sc.fcx, out.weights.hidden_norm, sc.hctx, rows, dfw.hidden, c.eps);
        for (out.weights.layers, out.tbls.layers, 0..) |layer, lt, i| {
            try out.runLin(layer.ctx_kv, lt.ctx_kv, sc.hctx, rows, sc.ckv);
            try dfo.ctxKv(k, out.s, sc.ckv, layer.k_norm, entry.k[i].ptr, entry.v[i].ptr, rows, @intCast(start), @intCast(dfw.ring_size), c.eps, c.theta);
        }
    }

    fn promptHorizon(stream: *const Stream, start: u64) u64 {
        var horizon: u64 = stream.prompt_len;
        for (stream.reuse.marks) |m| {
            if (m > start and m < horizon) horizon = m;
        }
        return horizon;
    }

    fn absorbFn(ptr: *anyopaque, items: []const dr.Absorb) anyerror!void {
        const out = cast(ptr);
        const row_bytes = dfw.taps_n * dfw.hidden * 2;
        const keep_window: u64 = dfw.window_size + dfw.block_size;
        for (items) |item| {
            const entry = out.entries.get(item.stream) orelse return error.DraftStreamUnknown;
            const f = item.features;
            if (item.rows != null or f.ready != .none or f.space != .device or f.dtype != .bf16 or
                f.row_bytes != row_bytes or f.rows == 0 or f.rows > max_context)
                return error.DraftFeaturesUnsupported;
            if (item.start < entry.end or item.start > max_context or f.rows > max_context - item.start)
                return error.DraftContextGap;
        }
        for (items) |item| {
            const entry = out.entries.get(item.stream).?;
            const f = item.features;
            if (item.start > entry.end) entry.from = item.start;
            const end = item.start + f.rows;
            const horizon = if (item.prompt) promptHorizon(item.stream, item.start) else end;
            const keep_from = if (item.prompt) @max(item.start, horizon -| keep_window) else item.start;
            const next_from = @min(keep_from, end);
            if (next_from > entry.from and next_from > entry.end) entry.from = next_from;
            var pos = keep_from;
            while (pos < end) {
                const rows: usize = @intCast(@min(absorb_rows, end - pos));
                const off = f.offset + @as(usize, @intCast(pos - item.start)) * row_bytes;
                try out.absorbRows(entry, f.buffer + off, pos, rows);
                pos += rows;
            }
            entry.end = end;
            entry.count = 0;
        }
    }

    fn holdFn(ptr: *anyopaque, items: []const dr.Hold) anyerror!void {
        const out = cast(ptr);
        const S = items.len;
        if (S == 0 or S > max_streams) return error.DFlash2HoldGeometry;
        const c = &out.weights.config;
        var max_depth: usize = 0;
        for (items) |item| {
            if (item.lanes != null or item.depth == 0 or item.depth > dfw.depth or item.position == 0 or item.pending >= dfw.padded_vocab)
                return error.DFlash2HoldGeometry;
            max_depth = @max(max_depth, item.depth);
        }
        const d_k = dfo.maxDraftK(dfw.depth);
        const slots: usize = if (S == 1) d_k else if (max_depth <= 3) @min(@as(usize, 3), d_k) else d_k;
        const block_eff = slots + 1;
        const n = S * block_eff;

        var ids: [max_streams * dfw.block_size]u32 = undefined;
        var pos0: [max_streams]u32 = undefined;
        var descs: [max_streams]dfo.StreamDesc = undefined;
        var max_chunks: usize = 1;
        for (items, 0..) |item, s| {
            const entry = out.entries.get(item.stream) orelse return error.DraftStreamUnknown;
            const anchor = item.position - 1;
            if (entry.end != anchor) return error.DraftContextGap;
            ids[s * block_eff] = item.pending;
            for (1..block_eff) |j| ids[s * block_eff + j] = c.mask;
            pos0[s] = @intCast(anchor);
            const lo = @max(entry.from, (anchor + 1) -| c.window);
            const retained: u32 = @intCast(anchor - lo);
            const chunks: usize = (@as(usize, retained) + block_eff + dfo.chunk_size - 1) / dfo.chunk_size;
            max_chunks = @max(max_chunks, chunks);
            var desc: dfo.StreamDesc = .{ .k_ring = undefined, .v_ring = undefined, .anchor = @intCast(anchor), .from = @intCast(entry.from), .lo = @intCast(lo), .retained = retained };
            for (0..dfw.layers_n) |i| {
                desc.k_ring[i] = entry.k[i].ptr;
                desc.v_ring[i] = entry.v[i].ptr;
            }
            descs[s] = desc;
        }
        var seq_host: [max_streams * dfw.block_size]u32 = undefined;
        try out.runBlock(S, block_eff, slots, max_chunks, ids[0..n], pos0[0..S], descs[0..S], seq_host[0..n]);
        for (items, 0..) |item, s| {
            const entry = out.entries.get(item.stream).?;
            for (seq_host[s * block_eff + 1 ..][0..item.depth], entry.held[0..item.depth]) |tok, *dst| {
                if (tok >= dfw.valid_vocab) return error.DraftNonfinite;
                dst.* = tok;
            }
            entry.count = item.depth;
        }
    }

    fn runBlockBody(out: *const Drafter, S: usize, block_eff: usize, slots: usize, part_chunks: usize) !void {
        const c = &out.weights.config;
        const k = &out.kernels.dflash2.?;
        const sc = &out.scratch;
        const n = S * block_eff;
        const n_draft = S * slots;
        if (out.target.w.fitq) |*fw| try loop_fitq.forwardEmbed(&out.kernels.fitq.?.fitq, &out.kernels.glue, out.s, fw.embed, sc.ids, out.target.w.embed_norm, sc.emb_tmp, sc.emb_bf16, n, dfw.hidden, c.eps)
        else try ops.embed(&out.kernels.glue, out.s, sc.ids, n, out.target.w.embed, out.target.w.embed_norm, sc.emb_bf16, dfw.hidden, c.eps);
        const p5 = engine.p5OptOn();
        if (p5) try dfo.widenNormP5(k, out.s, sc.emb_bf16, sc.resid, out.weights.layers[0].in_norm, sc.x, n, dfw.hidden, c.eps) else try dfo.widenBf16(k, out.s, sc.emb_bf16, sc.resid, n * dfw.hidden);
        const attn_scale: f32 = 1.0 / @sqrt(@as(f32, dfw.head_dim));
        for (out.weights.layers, out.tbls.layers, 0..) |layer, lt, i| {
            if (!p5) try dfo.norm(k, out.s, sc.resid, sc.yc, layer.in_norm, sc.x, n, dfw.hidden, c.eps, i > 0);
            try out.runLin(layer.attn_conv_proj, lt.attn_conv_proj, sc.x, n, sc.dyn);
            try dfo.conv(k, out.s, sc.x, sc.dyn, layer.attn_conv_base, sc.xc, n, dfw.hidden, block_eff, dfw.conv_groups, 0);
            try out.runLin(layer.qkv, lt.qkv, sc.xc, n, sc.qkv);
            try dfo.blockQkv(k, out.s, sc.qkv, layer.q_norm, layer.k_norm, sc.pos0, sc.q, sc.kb, sc.vb, n, block_eff, c.eps, c.theta);
            if (p5) try dfo.attendP5(k, out.s, sc.q, sc.kb, sc.vb, sc.streams, sc.part, sc.attn, i, n, block_eff, c.window, @intCast(dfw.ring_size), part_chunks, attn_scale) else try dfo.attendOpt(k, out.s, sc.q, sc.kb, sc.vb, sc.streams, sc.part, sc.attn, i, n, block_eff, c.window, @intCast(dfw.ring_size), part_chunks, attn_scale, engine.longctxOptOn());
            try out.runLin(layer.o, lt.o, sc.attn, n, sc.y);
            if (p5) try dfo.conv1NormP5(k, out.s, sc.y, sc.dyn, layer.attn_conv_base, sc.resid, layer.post_norm, sc.x, n, dfw.hidden, block_eff, dfw.conv_groups, c.eps) else {
                try dfo.conv(k, out.s, sc.y, sc.dyn, layer.attn_conv_base, sc.yc, n, dfw.hidden, block_eff, dfw.conv_groups, 1);
                try dfo.norm(k, out.s, sc.resid, sc.yc, layer.post_norm, sc.x, n, dfw.hidden, c.eps, true);
            }
            try out.runLin(layer.mlp_conv_proj, lt.mlp_conv_proj, sc.x, n, sc.dyn);
            try dfo.conv(k, out.s, sc.x, sc.dyn, layer.mlp_conv_base, sc.xc, n, dfw.hidden, block_eff, dfw.conv_groups, 0);
            try out.runLin(layer.gu, lt.gu, sc.xc, n, sc.gu);
            try dfo.siluMulGu(k, out.s, sc.gu, sc.act, n, dfw.intermediate);
            try out.runLin(layer.down, lt.down, sc.act, n, sc.y);
            const nxt_norm = if (i + 1 < out.weights.layers.len) out.weights.layers[i + 1].in_norm else out.weights.norm;
            if (p5) try dfo.conv1NormP5(k, out.s, sc.y, sc.dyn, layer.mlp_conv_base, sc.resid, nxt_norm, sc.x, n, dfw.hidden, block_eff, dfw.conv_groups, c.eps) else try dfo.conv(k, out.s, sc.y, sc.dyn, layer.mlp_conv_base, sc.yc, n, dfw.hidden, block_eff, dfw.conv_groups, 1);
        }
        if (!p5) try dfo.norm(k, out.s, sc.resid, sc.yc, out.weights.norm, sc.x, n, dfw.hidden, c.eps, true);
        const x_draft = if (S == 1) sc.x + dfw.hidden * 2 else blk: {
            try dfo.takeDraft(k, out.s, sc.x, sc.x_draft, S, block_eff, slots, dfw.hidden);
            break :blk sc.x_draft;
        };

        var logits_ptr: u64 = sc.logits_exact;
        var logits_stride: usize = dfw.valid_vocab;
        if (out.target.w.fitq) |*fw| {
            switch (fw.unembed) {
                .coded => {
                    const fsc = &out.target.fitq.?;
                    try fsc.dense.run(out.s, &out.kernels.fitq.?.fitq, fsc.dense.at(fsc.unembed_tbl.?), x_draft, @intCast(n_draft));
                    logits_ptr = fsc.logits_bf16;
                    logits_stride = dfw.padded_vocab;
                },
                .exact => |uptr| {
                    try ops.rowdot(&out.kernels.glue, out.s, x_draft, uptr, sc.logits_exact, n_draft, dfw.valid_vocab, dfw.hidden, true, false);
                },
            }
        } else {
            try ops.rowdot(&out.kernels.glue, out.s, x_draft, out.target.w.unembed, sc.logits_exact, n_draft, dfw.valid_vocab, dfw.hidden, true, false);
        }
        try out.runLin(out.weights.hidden_proj, out.tbls.hidden_proj, x_draft, n_draft, sc.hid);
        try dfo.topk16Opt(k, out.s, logits_ptr, sc.tval_part, sc.tid_part, sc.tval, sc.tid, 0, n_draft, dfw.valid_vocab, c.top_k, logits_stride, engine.longctxOptOn());
        if (engine.p5OptOn()) try dfo.walkP5(k, out.s, sc.tval, sc.tid, sc.hid, out.weights.pred_cb, out.weights.succ_cb, sc.seq, S, block_eff, slots, c.rank, c.top_k, dfw.valid_vocab, c.softcap) else try dfo.walk(k, out.s, sc.tval, sc.tid, sc.hid, out.weights.pred_cb, out.weights.succ_cb, sc.seq, S, block_eff, slots, c.rank, c.top_k, dfw.valid_vocab, c.softcap);
    }

    fn runBlock(out: *Drafter, S: usize, block_eff: usize, slots: usize, max_chunks: usize, ids: []const u32, pos0: []const u32, descs: []const dfo.StreamDesc, seq_host: []u32) !void {
        const part_chunks = chunkBucket(max_chunks);
        const Step = struct {
            out: *const Drafter, S: usize, block_eff: usize, slots: usize, part_chunks: usize,
            ids: []const u32, pos0: []const u32, descs: []const dfo.StreamDesc,
            pub fn prepare(st: @This()) !void {
                const sc = &st.out.scratch;
                try cuda.copy_source.enqueue(st.out.d, sc.ids, std.mem.sliceAsBytes(st.ids), st.out.s);
                try cuda.copy_source.enqueue(st.out.d, sc.seq, std.mem.sliceAsBytes(st.ids), st.out.s);
                try cuda.copy_source.enqueue(st.out.d, sc.pos0, std.mem.sliceAsBytes(st.pos0), st.out.s);
                try cuda.copy_source.enqueue(st.out.d, sc.streams, std.mem.sliceAsBytes(st.descs), st.out.s);
            }
            pub fn body(st: @This()) !void {
                try st.out.runBlockBody(st.S, st.block_eff, st.slots, st.part_chunks);
            }
        };
        const step: Step = .{ .out = out, .S = S, .block_eff = block_eff, .slots = slots, .part_chunks = part_chunks, .ids = ids, .pos0 = pos0, .descs = descs };
        var ran = false;
        const graph_s = S == 1 or S == 2 or S == 4 or S == 8 or S == 16;
        if (engine.decodeGraphOn() and graph_s) {
            try out.graphs.begin(out.gpa, .block);
            for ([_]u64{ S, block_eff, slots, part_chunks, @intFromBool(engine.longctxOptOn()), @intFromBool(engine.p5OptOn()) }) |w| try out.graphs.word(w);
            ran = try out.graphs.run(out.s, step);
        }
        if (!ran) {
            try step.prepare();
            try step.body();
        }
        try out.s.synchronize();
        try (DeviceBuffer{ .d = out.d, .ptr = out.scratch.seq, .len = ids.len * 4, .borrowed = true }).download(0, std.mem.sliceAsBytes(seq_host));
    }

    fn warm(out: *Drafter) !void {
        const saved_slot = out.target.slot;
        out.target.slot = 0;
        defer {
            out.target.slot = saved_slot;
            out.target.graphs.clear();
        }
        var ids: [engine.round_rows]u32 = undefined;
        for (&ids, 0..) |*id, i| id.* = @intCast(1000 + i);
        const warm_rows = @min(@as(usize, 16), out.target.context);
        try out.target.reset(out.s);
        try out.target.forward(out.kernels, out.s, ids[0..warm_rows], 0, 0, warm_rows, false);
        try out.s.synchronize();
        const widths = [_]usize{ 1, 2, 4, 8, 16, 32, 64, 128 };
        out.costs_n = 0;
        for (widths) |rows| {
            if (rows > out.target.context) break;
            const heads = @min(rows, engine.window_rows);
            const rec = rows > 1 and rows <= dfw.block_size;
            const tries: usize = if (rows <= engine.window_rows) 4 else 2;
            var ms: f64 = 0;
            for (0..tries) |attempt| {
                try out.target.reset(out.s);
                try out.s.synchronize();
                const t0 = nowMs();
                try out.target.forward(out.kernels, out.s, ids[0..rows], 0, 0, heads, rec);
                if (rows > heads) {
                    const extra = rows - heads;
                    const t = out.target.w.c.text;
                    if (out.target.w.fitq) |*fw| {
                        try loop_fitq.forwardUnembed(&out.kernels.fitq.?.fitq, &out.kernels.glue, &out.kernels.loop, out.s, &out.target.fitq.?, fw.unembed, out.target.s.hidden, out.target.s.logits, extra, t.vocab, t.unpadded_vocab, t.hidden);
                    } else {
                        try ops.rowdot(&out.kernels.glue, out.s, out.target.s.hidden, out.target.w.unembed, out.target.s.logits, extra, t.unpadded_vocab, t.hidden, false, false);
                    }
                }
                try out.s.synchronize();
                if (attempt + 1 == tries) ms = nowMs() - t0;
            }
            out.costs[out.costs_n] = .{ .width = @intCast(rows), .ms = ms };
            out.costs_n += 1;
        }
        try out.target.reset(out.s);
        var entry = try Entry.init(out.d);
        defer entry.deinit();
        var desc: dfo.StreamDesc = .{ .k_ring = undefined, .v_ring = undefined, .anchor = 0, .from = 0, .lo = 0, .retained = 0 };
        for (0..dfw.layers_n) |i| {
            desc.k_ring[i] = entry.k[i].ptr;
            desc.v_ring[i] = entry.v[i].ptr;
        }
        var blk_ids: [dfw.block_size]u32 = @splat(out.weights.config.mask);
        blk_ids[0] = 2;
        var seq_host: [dfw.block_size]u32 = undefined;
        var block_ms: f64 = 0;
        const d_k = dfo.maxDraftK(dfw.depth);
        for (0..4) |attempt| {
            const t0 = nowMs();
            try out.runBlock(1, d_k + 1, d_k, 1, blk_ids[0 .. d_k + 1], &.{0}, &.{desc}, seq_host[0 .. d_k + 1]);
            if (attempt == 3) block_ms = nowMs() - t0;
        }
        out.step_ms = block_ms / @as(f64, @floatFromInt(d_k));
    }

    fn heldFn(ptr: *anyopaque, streams: []const *Stream, destinations: []const []u32) anyerror!void {
        const out = cast(ptr);
        if (streams.len != destinations.len) return error.DraftHeldCount;
        for (streams, destinations) |stream, dest| {
            const entry = out.entries.get(stream) orelse return error.DraftStreamUnknown;
            if (dest.len > entry.count) return error.DraftHeldFewer;
            @memcpy(dest, entry.held[0..dest.len]);
        }
    }
};

test "CUDA DFlash2 stream byte accounting and chunk bucketing" {
    try std.testing.expectEqual(@as(usize, 5 * 2 * 2176 * 1024 * 2), streamBytes());
    try std.testing.expectEqual(@as(usize, 1), chunkBucket(1));
    try std.testing.expectEqual(@as(usize, 4), chunkBucket(3));
    try std.testing.expectEqual(dfw.max_chunks, chunkBucket(9));
    _ = dfw;
    _ = dfo;
    _ = dfq;
    _ = dfs;
}
