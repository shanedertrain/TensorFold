//! A layer check's engine: requested decoder layers loaded as serving loads them, run as a prompt or a decode step.
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const wt = @import("cuda_prompt_wt.zig");
const load = @import("cuda_prompt_load.zig");
const batch = @import("cuda_batch.zig");
const parts = @import("cuda_batch_state.zig");
const prompt = @import("cuda_prompt.zig");
const embed = @import("cuda_embed.zig");
const ple = @import("cuda_ple.zig");
const fitq_proj = @import("cuda_fitq_proj.zig");
const fitq_pass = @import("cuda_fitq_pass.zig");
const plan = @import("cuda_layer_plan.zig");
const Tri = @import("cuda_launch.zig").Tri;

pub const dims = wt.dims;
const wide = wt.wide;
pub const slots = wt.slots;
pub const layers_n = wt.layers_n;
const Layer = load.Layer;
const Store = wt.Store;

/// A pass's rows read back: their streams [n][wide] bf16, and the router's picks and weights [n][slots].
pub const Out = struct { h: []u8, ids: []i32, wts: []f32 };

pub const Rig = struct {
    gpa: std.mem.Allocator,
    io: std.Io,
    driver: *cuda.Driver,
    stream: *cuda.Stream,
    store: Store,
    kit: ?*fitq_proj.Kit = null,
    table: ?embed.Table = null,
    /// Why the embedding did not load (the layer check goes on without it), null when it did or was not asked.
    table_error: ?anyerror = null,
    ngram: ?ple.Ngram = null,
    eos: i64 = 0,
    layers: [wt.layers_n]Layer = undefined,
    held: usize = 0,
    /// Each decoder layer's place in `layers` (null: not loaded).
    at: [wt.layers_n]?usize = @splat(null),
    batch_k: ?batch.Kernels = null,
    scratch: ?batch.Scratch = null,
    scores: ?cuda.DeviceBuffer = null,
    /// Tokens a sequence holds and rows a pass takes at most.
    cap: usize = 0,

    /// `dir` (a layer-set file too) with `a.layers` loaded through the serving loaders, for passes of up to `cap` rows.
    pub fn init(gpa: std.mem.Allocator, io: std.Io, driver: *cuda.Driver, stream: *cuda.Stream, a: plan.Args, cap: usize) !*Rig {
        if (!cuda.kernels.available) return error.BuiltWithoutKernels;
        const r = try gpa.create(Rig);
        errdefer gpa.destroy(r);
        r.* = .{ .gpa = gpa, .io = io, .driver = driver, .stream = stream, .store = try Store.openLayerCheck(gpa, io, a.model, null), .cap = cap };
        errdefer r.release();
        const table_env = @import("cuda_ple_fitq.zig").table_env;
        const table = try @import("sys").environment.path(table_env, @import("sys").environment.Process.get(.{}, table_env));
        const needs = try plan.admit(r.store.layerSet(), a, table != null, null);
        try r.store.detectNorms();
        const view = r.store.fitqView();
        if (needs.ngram) r.ngram = if (view) |v| try ple.Ngram.initFitq(gpa, io, a.model, v) else try ple.Ngram.init(gpa, io, a.model);
        if (view != null) r.kit = try fitq_proj.Kit.init(gpa, driver, stream.*);
        if (needs.embed) r.table = embed.Table.load(driver, &r.store, wt.vocab, dims) catch |err| blk: {
            r.table_error = err;
            break :blk null;
        };
        r.eos = try ple.eosOf(gpa, io, a.model);
        var pack_mod = try cuda.Module.load(driver, cuda.kernels.experts_pack);
        defer pack_mod.unload();
        const pack_fn = try pack_mod.function(wt.pack_symbol);
        for (a.layers) |l| {
            r.layers[r.held] = try load.loadLayerRank(gpa, driver, stream, &r.store, pack_fn, l, 1, 0, null, r.kit);
            r.at[l] = r.held;
            r.held += 1;
            std.log.info("tf-flashnext-layers: loaded layer {d}", .{l});
        }
        r.store.loaded();
        if (r.kit) |k| k.up.dropStage();
        if (r.ngram) |*g| try g.settle();
        r.batch_k = try batch.Kernels.load(driver);
        r.batch_k.?.fitq = r.kit;
        const z: parts.Sizes = .{ .head_rows = parts.head_rows_one, .lane_reduce = !r.batch_k.?.native_lane.clusters };
        r.scratch = try batch.Scratch.alloc(gpa, driver, stream.*, cap, z);
        if (r.kit) |k| try fitq_pass.plan(k, gpa, driver, r.model(), &r.scratch.?, null, null);
        r.scores = try cuda.DeviceBuffer.alloc(driver, batch.scoreBytes(cap, cap));
        return r;
    }

    fn release(r: *Rig) void {
        cuda.completion.drain(r.driver, r.stream.*, "a layer check's work did not drain before release");
        if (r.scores) |*b| b.free();
        if (r.scratch) |*s| s.free(r.gpa);
        if (r.batch_k) |*k| k.deinit();
        if (r.ngram) |*g| g.deinit();
        for (r.layers[0..r.held]) |*l| l.free(r.gpa);
        if (r.table) |*t| t.deinit();
        r.store.deinit();
        if (r.kit) |k| k.deinit(r.gpa);
    }

    pub fn deinit(r: *Rig) void {
        r.release();
        r.gpa.destroy(r);
    }

    /// The resident weights a pass reads: the loaded layers (no mixer, head or pocket: a layer check reads none).
    fn model(r: *Rig) parts.Model {
        const t = r.table;
        const none = wt.Q4.empty(r.driver);
        const zero: cuda.DeviceBuffer = .{ .d = r.driver, .ptr = 0, .len = 0 };
        // the n-gram table is read only by the n-gram layer, which is loaded with it (plan.admit)
        return .{
            .table = if (t) |x| x.view() else .{},
            .layers = r.layers[0..r.held],
            .mixer = .{ .scale = zero, .down = none, .up = none, .n_down = 0, .has_inj = 0 },
            .head = none,
            .ngram = if (r.ngram) |*g| g else undefined,
        };
    }

    /// A fresh sequence of `cap` tokens: zero states, an n-gram window of the config's eos.
    pub fn newSeq(r: *Rig) !prompt.Seq {
        return prompt.freshSeq(r.gpa, r.driver, r.stream.*, r.eos, r.cap, null);
    }

    fn pass(r: *Rig, tri: Tri, seq: *prompt.Seq, lane: *[1]parts.Lane, decode: bool, at: usize) batch.Pass(Tri) {
        lane[0] = .{ .seq = seq.view(r.scores.?.ptr), .pos = at };
        return .{ .gpa = r.gpa, .io = r.io, .stream = r.stream.*, .tri = tri, .k = &r.batch_k.?, .s = &r.scratch.?, .m = r.model(), .seq = lane[0].seq, .hooks = .{ .prompt = !decode }, .lanes = if (decode) lane[0..1] else &.{} };
    }

    /// The rows' token ids and positions staged, and their n-gram rows when `reader` reads them (gathered here).
    fn stage(r: *Rig, p: *batch.Pass(Tri), seq: *prompt.Seq, ids: []const u32, reader: ?usize) !void {
        const s = p.s;
        const n = ids.len;
        try s.ready();
        const ngram = reader != null and reader.? == wt.ple_layer;
        const emb = s.hostEmb(n);
        const xs = s.hostXs(n);
        if (ngram) {
            var g: parts.Gather = .{ .ngram = &r.ngram.?, .history = seq.history[0..], .ids = ids, .emb = emb, .xs = xs, .io = r.io, .lanes = p.lanes };
            g.main();
            if (g.failed) |err| return err;
        }
        try p.stage(ids);
        if (ngram) {
            try p.upload(s.ple_emb, std.mem.sliceAsBytes(emb));
            try p.upload(s.ple_xs, std.mem.sliceAsBytes(xs));
            try s.uploaded();
        }
    }

    /// The engine's embedding of `ids` (every stream a copy) into `out` [n][wide] bf16.
    pub fn embedding(r: *Rig, tri: Tri, seq: *prompt.Seq, ids: []const u32, out: []u8) !void {
        if (r.table == null) return error.MissingTensor;
        var lane: [1]parts.Lane = undefined;
        var p = r.pass(tri, seq, &lane, false, 0);
        try begin(&p, ids.len, 0, seq.cap);
        try r.stage(&p, seq, ids, null);
        try p.embedRows(ids.len);
        try p.complete();
        try download(r, p.s.h, out[0 .. ids.len * wide * 2]);
    }

    /// Decoder layer `layer_i` over `ids` at `at` of `seq` (one lane's row or a prompt pass), streams `h_in` to `out`.
    pub fn layer(r: *Rig, tri: Tri, seq: *prompt.Seq, layer_i: usize, ids: []const u32, at: usize, decode: bool, h_in: []const u8, out: Out) !void {
        const lw = &r.layers[r.at[layer_i] orelse return error.LayerNotLoaded];
        const n = ids.len;
        if (decode and n != 1) return error.UnexpectedTensor;
        if (at >= seq.cap) return error.UnexpectedTensor;
        if (h_in.len != n * wide * 2 or out.h.len < n * wide * 2 or out.ids.len < n * slots or out.wts.len < n * slots) return error.UnexpectedTensor;
        var lane: [1]parts.Lane = undefined;
        var p = r.pass(tri, seq, &lane, decode, at);
        try begin(&p, n, if (decode) 0 else at, seq.cap - at);
        try r.stage(&p, seq, ids, layer_i);
        // the streams in: the stream's work so far done, then one synchronous copy
        try p.stream.synchronize();
        try device(r, p.s.h, h_in.len).upload(0, h_in);
        if (layer_i == wt.ple_layer) try p.pleBlock(lw, ids);
        try p.decoderLayer(lw, layer_i, .{});
        try p.writeback(0, n);
        try p.complete();
        try download(r, p.s.h, out.h[0 .. n * wide * 2]);
        try download(r, p.s.picks, std.mem.sliceAsBytes(out.ids[0 .. n * slots]));
        try download(r, p.s.wts, std.mem.sliceAsBytes(out.wts[0 .. n * slots]));
    }
};

/// A pass over `n` rows from `pos0` with nothing pending (as Pass.chunk begins); `room`: positions left in the cache.
fn begin(p: *batch.Pass(Tri), n: usize, pos0: usize, room: usize) !void {
    if (n == 0 or n > p.s.cap or n > room) return error.UnexpectedTensor;
    if (p.lanes.len > 0) try @import("cuda_batch_lanes.zig").checkLanes(p.lanes, n);
    p.rows = n;
    p.pos0 = pos0;
    p.pending = null;
    p.pending_f32 = false;
}

fn device(r: *const Rig, ptr: u64, len: usize) cuda.DeviceBuffer {
    return .{ .d = r.driver, .ptr = ptr, .len = len, .borrowed = true };
}

fn download(r: *const Rig, ptr: u64, out: []u8) !void {
    try device(r, ptr, out.len).download(0, out);
}

test "FITQ layer check: the rig compiles against the serving pass and loaders" {
    std.testing.refAllDecls(Rig);
}
