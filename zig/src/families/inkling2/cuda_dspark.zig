//! CUDA DSpark adapter: committed target taps into per-stream speculative heads.
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const dspark_fitq = @import("dspark_fitq_cuda.zig");
const lanes = @import("lanes");
const dspark = @import("dspark.zig");
const engine = @import("loop_engine.zig");

const dr = lanes.drafter;
const Stream = lanes.Stream;
const prior = [_]f64{ 0.78, 0.70, 0.63, 0.57, 0.52, 0.47, 0.42 };
const loop_fitq = @import("loop_fitq.zig");
const ops = @import("ops.zig");

fn nowMs() f64 {
    var ts: std.c.timespec = undefined;
    _ = std.c.clock_gettime(std.c.CLOCK.MONOTONIC, &ts);
    return @as(f64, @floatFromInt(ts.sec)) * 1000.0 + @as(f64, @floatFromInt(ts.nsec)) / 1e6;
}

const Entry = struct {
    context: dspark.Context,
    held: [dspark.depth]u32 = undefined,
    count: usize = 0,
};

pub const Drafter = struct {
    gpa: std.mem.Allocator,
    d: *const cuda.Driver,
    s: cuda.Stream,
    target: *engine.Model,
    kernels: *engine.Kernels,
    context: u32,
    kv_i8: bool = false,
    lane: cuda.qmmf.Lane,
    weights: dspark.Weights,
    head: dspark.Head,
    entries: std.AutoHashMapUnmanaged(*Stream, *Entry) = .empty,
    costs: [8]lanes.config.Cost = undefined,
    costs_n: usize = 0,
    step_ms: f64 = 0,

    pub fn init(gpa: std.mem.Allocator, io: std.Io, target: *engine.Model, kernels: *engine.Kernels, s: cuda.Stream, target_dir: []const u8, target_fitq: ?core.fitq.Target, dir: []const u8) !*Drafter {
        const out = try gpa.create(Drafter);
        errdefer gpa.destroy(out);
        const g = try dspark.Geometry.fromConfig(&target.w.c);
        const d = target.d;
        const use_fitq = target.w.fitq != null and target.fitq != null and kernels.fitq != null;
        const coded = try dspark_fitq.isFitqDir(io, dir);
        var weights = if (coded)
            try dspark_fitq.loadFitq(gpa, io, d, s, &kernels.fitq.?.fitq, g, dir, target_fitq)
        else
            try dspark.load(gpa, io, d, g, target_dir, dir, target.w.c.text.vocab, target.w.c.text.unpadded_vocab, use_fitq);
        std.log.info("inkling2 DSpark CUDA: loaded {s} (lin={s}, layers={d}, hidden={d}, taps={d})", .{ dir, weights.code_name, g.layers, g.hidden, g.taps_n });
        errdefer weights.deinit(gpa);
        var lane = try cuda.qmmf.Lane.load(d, (try d.currentCapability()) / 10);
        errdefer lane.unload();
        const kv_i8: bool = if (std.c.getenv("TF_INKLING2_DSPARK_KV_INT8")) |raw|
            !std.mem.eql(u8, std.mem.span(raw), "0")
        else
            target.kv_int8;
        if (weights.photon) |pw| {
            std.log.info("inkling2 DSpark CUDA: PHOTON C=8 enabled on layer {d} (context={d}, kv={d} MiB/stream, partials={d} MiB/stream)", .{
                pw.layer,
                target.context,
                g.streamBytesPhoton(@intCast(target.context), pw.layer) / (1024 * 1024),
                dspark.Head.partialsPerStreamBytesOpts(g, target.context, true) / (1024 * 1024),
            });
        } else if (kv_i8) {
            std.log.info("inkling2 DSpark CUDA: global KV INT8 enabled (context={d}, kv={d} MiB/stream, partials={d} MiB/stream)", .{
                target.context,
                g.streamBytesWithOpts(@intCast(target.context), true) / (1024 * 1024),
                dspark.Head.partialsPerStreamBytes(g, target.context) / (1024 * 1024),
            });
        }
        const head = try dspark.Head.initWithOpts(gpa, d, &weights, &kernels.draft.?, &kernels.glue, .{
            .w = target.w,
            .lane = &lane,
            .unembed = weights.unembed,
            .fitq_k = if (use_fitq) &kernels.fitq.?.fitq else null,
            .loop_k = &kernels.loop,
            .fitq_s = if (use_fitq) &target.fitq.? else null,
        }, target.context, kv_i8);
        out.* = .{
            .gpa = gpa,
            .target = target,
            .kernels = kernels,
            .d = d,
            .s = s,
            .context = @intCast(target.context),
            .kv_i8 = kv_i8,
            .lane = lane,
            .weights = weights,
            .head = head,
        };
        // A Head points at the owners, not the temporary values from load.
        out.head.w = &out.weights;
        out.head.t.lane = &out.lane;
        try out.warm();
        const w1 = if (out.costs_n > 0) out.costs[0].ms else 0;
        const w4 = if (out.costs_n > 2) out.costs[2].ms else 0;
        const w8 = if (out.costs_n > 3) out.costs[3].ms else 0;
        const w_last = if (out.costs_n > 0) out.costs[out.costs_n - 1] else lanes.config.Cost{ .width = 0, .ms = 0 };
        std.log.info("inkling2 DSpark CUDA: calibrated w1={d:.2}ms, w4={d:.2}ms, w8={d:.2}ms, w{d}={d:.2}ms, block={d:.2}ms (step={d:.2}ms)", .{
            w1, w4, w8, w_last.width, w_last.ms, out.step_ms * @as(f64, @floatFromInt(out.defaultDepth())), out.step_ms,
        });
        return out;
    }

    pub fn deinit(out: *Drafter) void {
        out.s.synchronize() catch {};
        var it = out.entries.valueIterator();
        while (it.next()) |entry| {
            entry.*.context.deinit();
            out.gpa.destroy(entry.*);
        }
        out.entries.deinit(out.gpa);
        out.head.deinit(out.gpa);
        out.lane.unload();
        out.weights.deinit(out.gpa);
        out.gpa.destroy(out);
    }

    pub fn reserve(out: *Drafter, streams: u32) !void {
        if (streams > engine.max_slots) return error.Inkling2TooManyStreams;
        try out.head.reservePartials(streams);
    }

    pub fn drafter(out: *Drafter) dr.Drafter {
        return .{ .kind = "DSpark", .ptr = out, .vtable = &.{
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

    fn tapsFn(ptr: *anyopaque) []const u32 {
        const out = cast(ptr);
        return out.weights.g.taps[0..out.weights.g.taps_n];
    }

    fn defaultDepth(out: *const Drafter) u32 {
        const def_depth: u32 = if (out.weights.g.hidden > 2304) 7 else 2;
        const env_depth: u32 = if (std.c.getenv("TF_INKLING2_DSPARK_DEPTH")) |raw|
            std.fmt.parseInt(u32, std.mem.span(raw), 10) catch def_depth
        else
            def_depth;
        return @max(1, @min(dspark.depth, env_depth));
    }

    fn warm(out: *Drafter) !void {
        const saved_slot = out.target.slot;
        out.target.slot = 0;
        defer out.target.slot = saved_slot;
        var ids: [engine.round_rows]u32 = undefined;
        for (&ids, 0..) |*id, i| id.* = @intCast(1000 + i);
        const warm_rows = @min(@as(usize, 16), out.target.context);
        try out.target.reset(out.s);
        try out.target.forward(out.kernels, out.s, ids[0..warm_rows], 0, 0, warm_rows, false);
        try out.s.synchronize();
        const widths = [_]usize{ 1, 2, 4, 8, 16, 32, 64 };
        out.costs_n = 0;
        for (widths) |rows| {
            if (rows > out.target.context) break;
            const heads = @min(rows, engine.window_rows);
            const rec = rows > 1 and rows <= dspark.rows;
            const warmup: usize = if (rows <= engine.window_rows) 3 else 1;
            const reps: usize = if (rows <= engine.window_rows) 5 else 3;
            var samples: [5]f64 = undefined;
            for (0..warmup + reps) |attempt| {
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
                if (attempt >= warmup) samples[attempt - warmup] = nowMs() - t0;
            }
            std.mem.sort(f64, samples[0..reps], {}, std.sort.asc(f64));
            const ms = samples[reps / 2];
            out.costs[out.costs_n] = .{ .width = @intCast(rows), .ms = ms };
            out.costs_n += 1;
        }
        try out.target.reset(out.s);
        // Time one graphed draft block at defaultDepth on a scratch context
        var ctx = if (out.weights.photon) |pw|
            try dspark.Context.initPhoton(out.d, out.weights.g, @min(out.context, 1024), pw.layer)
        else
            try dspark.Context.initWithOpts(out.d, out.weights.g, @min(out.context, 1024), out.kv_i8);
        defer ctx.deinit();
        for (0..out.weights.g.layers) |li| {
            try out.d.check(out.d.api.cuMemsetD8Async(ctx.k[li].ptr, 0, ctx.k[li].len, out.s.handle), "cuMemsetD8Async");
            try out.d.check(out.d.api.cuMemsetD8Async(ctx.v[li].ptr, 0, ctx.v[li].len, out.s.handle), "cuMemsetD8Async");
        }
        if (ctx.k_loc) |b| try out.d.check(out.d.api.cuMemsetD8Async(b.ptr, 0, b.len, out.s.handle), "cuMemsetD8Async");
        if (ctx.v_loc) |b| try out.d.check(out.d.api.cuMemsetD8Async(b.ptr, 0, b.len, out.s.handle), "cuMemsetD8Async");
        if (ctx.photon_pend) |b| try out.d.check(out.d.api.cuMemsetD8Async(b.ptr, 0, b.len, out.s.handle), "cuMemsetD8Async");
        if (ctx.photon_hist) |b| try out.d.check(out.d.api.cuMemsetD8Async(b.ptr, 0, b.len, out.s.handle), "cuMemsetD8Async");
        ctx.from = 0;
        ctx.end = 1;
        const d_k = out.defaultDepth();
        var picks: [dspark.rows]u32 = undefined;
        var block_ms: f64 = 0;
        for (0..4) |attempt| {
            const t0 = nowMs();
            try out.head.draftMany(out.s, &.{&ctx}, &.{1000}, d_k, &picks);
            if (attempt == 3) block_ms = nowMs() - t0;
        }
        out.head.graphs.clear();
        out.step_ms = block_ms / @as(f64, @floatFromInt(d_k));
    }

    fn factsFn(ptr: *anyopaque) dr.Facts {
        const out = cast(ptr);
        return .{
            .depth = out.defaultDepth(),
            .step_ms = out.step_ms,
            .prior = &prior,
            .plain_guard = true,
            .plain_streams = if (std.c.getenv("TF_INKLING2_DSPARK_PLAIN_STREAMS")) |raw|
                std.fmt.parseInt(u32, std.mem.span(raw), 10) catch 4
            else
                4,
            .fixed_block = false,
            .batched = true,
            .stream_bytes = if (out.weights.photon) |pw|
                out.weights.g.streamBytesPhoton(out.context, pw.layer) + dspark.Head.partialsPerStreamBytesOpts(out.weights.g, out.context, true)
            else
                out.weights.g.streamBytesWithOpts(out.context, out.kv_i8) + dspark.Head.partialsPerStreamBytes(out.weights.g, out.context),
            .window_costs = out.costs[0..out.costs_n],
        };
    }

    fn openFn(ptr: *anyopaque, stream: *Stream) anyerror!void {
        const out = cast(ptr);
        if (out.entries.contains(stream)) return error.DSparkStreamAlreadyOpen;
        if (out.entries.count() >= engine.max_slots) return error.Inkling2TooManyStreams;
        const entry = try out.gpa.create(Entry);
        errdefer out.gpa.destroy(entry);
        entry.* = .{ .context = if (out.weights.photon) |pw|
            try dspark.Context.initPhoton(out.d, out.weights.g, out.context, pw.layer)
        else
            try dspark.Context.initWithOpts(out.d, out.weights.g, out.context, out.kv_i8) };
        errdefer entry.context.deinit();
        try out.entries.put(out.gpa, stream, entry);
    }

    fn releaseFn(ptr: *anyopaque, stream: *Stream) void {
        const out = cast(ptr);
        if (out.entries.fetchRemove(stream)) |owned| {
            out.s.synchronize() catch {};
            owned.value.context.deinit();
            out.gpa.destroy(owned.value);
        }
    }

    fn absorbFn(ptr: *anyopaque, items: []const dr.Absorb) anyerror!void {
        const out = cast(ptr);
        for (items) |item| {
            const entry = out.entries.get(item.stream) orelse return error.DraftStreamUnknown;
            const f = item.features;
            if (item.rows != null or f.ready != .none or f.space != .device or f.dtype != .bf16 or
                f.row_bytes != out.weights.g.taps_n * out.weights.g.hidden * 2 or f.rows == 0 or f.rows != item.follow.len)
                return error.DraftFeaturesUnsupported;
            try out.head.absorb(out.s, &entry.context, f.buffer + f.offset, item.start, f.rows);
            entry.count = 0;
        }
    }

    fn holdFn(ptr: *anyopaque, items: []const dr.Hold) anyerror!void {
        const out = cast(ptr);
        if (items.len == 0 or items.len > engine.max_slots) return error.DSparkHoldGeometry;
        var contexts: [engine.max_slots]*dspark.Context = undefined;
        var pending: [engine.max_slots]u32 = undefined;
        var max_depth: usize = 0;
        for (items, 0..) |item, i| {
            const entry = out.entries.get(item.stream) orelse return error.DraftStreamUnknown;
            if (item.lanes != null or item.depth == 0 or item.depth > dspark.depth or
                item.position != entry.context.end + 1) return error.DSparkHoldGeometry;
            contexts[i] = &entry.context;
            pending[i] = item.pending;
            max_depth = @max(max_depth, item.depth);
        }
        var picks: [engine.max_slots * dspark.rows]u32 = undefined;
        try out.head.draftMany(out.s, contexts[0..items.len], pending[0..items.len], max_depth, picks[0 .. items.len * dspark.rows]);
        for (items, 0..) |item, i| {
            const entry = out.entries.get(item.stream).?;
            @memcpy(entry.held[0..item.depth], picks[i * dspark.rows + 1 ..][0..item.depth]);
            entry.count = item.depth;
        }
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
