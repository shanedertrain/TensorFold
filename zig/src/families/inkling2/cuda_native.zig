//! Inkling 2 Mini's complete one-rank, text-only CUDA engine and checkpoint/snapshot admission.
const std = @import("std");
const cuda = @import("cuda");
const tp_mod = @import("tp");
const tp_kernel = @import("tp_kernel");
const lanes = @import("lanes");
const core = @import("core");
const config = @import("config.zig");
const plan_ = @import("plan.zig");
const loop = @import("loop.zig");
const engine = @import("loop_engine.zig");
const backend = @import("loop_backend.zig");
const dspark = @import("dspark.zig");
const cuda_dspark = @import("cuda_dspark.zig");
const dflash2_ops = @import("dflash2_ops.zig");
const cuda_dflash2 = @import("cuda_dflash2.zig");
const tp_sync = @import("tp_sync.zig");

pub const model_type = "inkling2_loop";
pub const cuda_also_model_types: []const []const u8 = &.{"inkling2"};
pub const formats: []const []const u8 = &.{ "modelopt-mixed", "tfq3", "fitq" };
pub const default_context: i64 = 1_048_576;
pub const max_segments: u32 = 1;
pub const prompt_rows: u32 = engine.prompt_rows;
pub const window_rows: u32 = engine.window_rows;
pub const explains_open = true;
pub const takes_drafter = true;

pub const VisionOptions = struct { image_tokens: u32, max_images: u32 };
pub const Room = struct { ctx: *anyopaque, read: *const fn (*anyopaque) ?u64 };
pub const Options = struct {
    context: usize,
    drafts: bool,
    segments: usize = 1,
    slide: bool = false,
    vision: ?VisionOptions = null,
    precision: ?enum { full } = null,
    room: ?Room = null,
    drafter: ?[]const u8 = null,
    requested_lanes: u32 = 1,
    tp: usize = 1,
    rank: usize = 0,
    master: ?[]const u8 = null,
    master_port: u16 = 29551,
    kv_int8: bool = false,
};

pub const Owned = struct {
    gpa: std.mem.Allocator,
    dir: []u8,
    fitq_target: ?core.fitq.Target = null,
    admission: loop.Admission,
    tp_group: ?cuda.tp_group.Group = null,
    tp_sync: ?tp_sync.Sync = null,
    kernels: engine.Kernels,
    stream: cuda.Stream,
    weights: @import("loop_weights.zig").Weights,
    model: engine.Model,
    backend: backend.Backend,
};

pub const Loaded = struct {
    backend: lanes.backend.Backend,
    facts: lanes.Model,
    rows: u32,
    prompt_rows: u32 = prompt_rows,
    stream_bytes: usize,
    free_streams: u32 = 1,
    ctx: *anyopaque,
    deinit: *const fn (*anyopaque) void,
    reserve: *const fn (*anyopaque, u32) anyerror!void = reserve,
    follow: ?*const fn (*anyopaque) anyerror!void = null,
    target: *Owned,
};

pub fn placementWeightBytes(_: std.mem.Allocator, io: std.Io, dir: []const u8, world: usize, _: usize, _: bool) !u64 {
    if (world == 0) return error.UnsupportedTpWorld;
    var d = try std.Io.Dir.cwd().openDir(io, dir, .{ .iterate = true });
    defer d.close(io);
    var it = d.iterate();
    var total: u64 = 0;
    while (try it.next(io)) |entry| {
        if (entry.kind != .file) continue;
        if (!std.mem.endsWith(u8, entry.name, ".fitq") and !std.mem.endsWith(u8, entry.name, ".safetensors")) continue;
        const st = d.statFile(io, entry.name, .{}) catch continue;
        total += st.size;
    }
    if (total == 0) return 0;
    if (world == 1) return total;
    const replicated: u64 = @min(total, 2_700_000_000);
    return replicated + (total -| replicated) / @as(u64, @intCast(world));
}

fn own(ptr: *anyopaque) *Owned {
    return @ptrCast(@alignCast(ptr));
}

fn followRank(p: *anyopaque) anyerror!void {
    const o = own(p);
    const sy = if (o.tp_sync) |*s| s else return error.MissingTpSync;
    try sy.followLoop(&o.model, &o.kernels, o.stream);
}

fn release(p: *anyopaque) void {
    const o = own(p);
    if (o.model.tp_leader) if (o.tp_sync) |*sy| sy.sendStop(o.stream);
    o.stream.synchronize() catch {};
    if (o.tp_sync) |*sy| sy.deinit();
    if (o.tp_group) |*g| g.close();
    o.gpa.free(o.dir);
    o.backend.deinit();
    o.stream.deinit();
    o.model.deinit();
    o.kernels.deinit();
    o.weights.deinit();
    const gpa = o.gpa;
    gpa.destroy(o);
}

/// The server's stream count: a cache slot each, past the one allocated at load.
fn reserve(p: *anyopaque, streams: u32) anyerror!void {
    return own(p).backend.reserve(streams);
}

pub fn fits(p: *anyopaque, prompt: u32, max_tokens: u32) bool {
    const o: *const Owned = @ptrCast(@alignCast(p));
    return o.admission.fits(prompt, max_tokens) and o.backend.admits(prompt, max_tokens);
}

pub fn open(gpa: std.mem.Allocator, io: std.Io, ctx: *const cuda.Context, dir: []const u8, kernels: ?[]const u8, o: Options) !Loaded {
    if (kernels != null) return error.Inkling2CapturedKernels;
    if (o.segments != 1) return error.Inkling2LoopOneRankOnly;
    if (o.vision != null) return error.Inkling2LoopTextOnly;
    const tp: config.Tp = .{ .world = @intCast(o.tp), .rank = @intCast(o.rank) };
    try tp.validate();
    const path = try std.fs.path.join(gpa, &.{ dir, "config.json" });
    defer gpa.free(path);
    const bytes = try std.Io.Dir.cwd().readFileAlloc(io, path, gpa, .limited(1 << 20));
    defer gpa.free(bytes);
    var why: config.Why = .{};
    const c = config.parse(gpa, bytes, &why) catch |err| {
        std.log.err("Inkling 2 config refused: {s}", .{why.text()});
        return err;
    };
    try loop.validateLoadTp(&c, o.tp, false);
    if (o.context == 0 or o.context > c.text.max_context or o.context > std.math.maxInt(u32)) return error.BadLoopCache;
    var ck = try core.Checkpoint.openModel(gpa, io, dir);
    defer ck.close();
    try ck.skip("model.visual."); // The checkpoint carries Small's tower; text-only serving never loads or executes it.
    if (tp.world > 1 and ck.records == null) return error.Inkling2LoopOneRankOnly;
    var precisions: [config.max_layers]plan_.Precision = @splat(.nvfp4);
    if (ck.records == null) {
        var header_arena = std.heap.ArenaAllocator.init(gpa);
        defer header_arena.deinit();
        var merged: core.safetensors.Header = .empty;
        for (ck.files.items) |file| try @import("names.zig").merge(header_arena.allocator(), &merged, file.names);
        try @import("names.zig").precisionsWithDir(gpa, io, merged, c.text.layers, dir, &precisions);
    }
    const p = try plan_.build(&c.text, precisions[0..c.text.layers]);
    var w = try @import("loop_weights.zig").loadWithTp(gpa, io, ctx.d, &ck, &c, p, dir, tp);
    errdefer w.deinit();
    var k = try engine.Kernels.loadWith(ctx, w.hasTfq3(), ck.records != null, c.text.hidden, c.text.topk, c.text.expert_inter);
    errdefer k.deinit();
    var stream = try cuda.Stream.init(ctx.d, true);
    errdefer stream.deinit();
    const kv_i8 = o.kv_int8;
    if (ck.records != null) {
        const kv_layout = try loop.CacheLayout.initWithOpts(&w.c.text, &w.p, @intCast(o.context), loop.max_prompt_rows, kv_i8);
        const slot_alloc = engine.slotAllocs(&kv_layout, &w);
        const lane_alloc = backend.laneAllocs(c.text.unpadded_vocab);
        const per_stream = slot_alloc[0] + slot_alloc[1] + slot_alloc[2] + slot_alloc[3] + lane_alloc[0] + lane_alloc[1];
        const streams_need = @as(usize, @max(o.requested_lanes, 1)) * per_stream;
        const drafter_need: usize = if (o.drafter) |ddir| (if (c.text.hidden > 2304) (if (core.fitq.present(io, ddir) catch false) @as(usize, 1400 * 1024 * 1024) else @as(usize, 3500 * 1024 * 1024)) else @as(usize, 800 * 1024 * 1024)) else 0;
        const prefill_headroom = streams_need + drafter_need + (3500 * 1024 * 1024);
        w.fitq = try @import("loop_fitq.zig").loadWithHeadroomTp(gpa, ctx.d, stream, &k.fitq.?.fitq, &ck, &c, prefill_headroom, tp);
    }
    const fitq_target = ck.target;
    if (ck.unused() != 0) return error.UnusedCheckpointTensor;
    ck.release();
    const mem_info = ctx.memInfo() catch null;
    const total_vram: usize = if (mem_info) |mi| mi.total else 0;
    const free_budget: ?u64 = if (o.room) |r| r.read(r.ctx) else if (mem_info) |mi| (mi.free -| (1024 * 1024 * 1024)) else null;
    const env_rows = @import("sys").environment.read(u32, "TF_INKLING2_PROMPT_ROWS", 0) catch 0;
    var tp_group: ?cuda.tp_group.Group = if (tp.world > 1) try cuda.tp_group.Group.open(ctx.d, tp.rank, tp.world) else null;
    errdefer if (tp_group) |*g| g.close();
    const chosen_rows = loop.selectPromptRowsForBudgetOpts(&w.c.text, &w.p, @intCast(o.context), o.requested_lanes, o.drafter != null, total_vram, free_budget, if (env_rows > 0) env_rows else null, kv_i8);
    var m = try engine.Model.initWithOpts(gpa, ctx.d, stream, &w, &k, o.context, chosen_rows, kv_i8);
    errdefer m.deinit();
    if (kv_i8) std.log.info("inkling2: global KV INT8 enabled (context={d}, stream={d} MiB)", .{ o.context, backend.streamBytes(&m) / (1024 * 1024) });
    var be = try backend.Backend.init(gpa, ctx.d, &m, &k, stream);
    errdefer be.deinit();
    const out = try gpa.create(Owned);
    errdefer gpa.destroy(out);
    out.* = .{ .gpa = gpa, .dir = try gpa.dupe(u8, dir), .fitq_target = fitq_target, .admission = .{ .context = @intCast(o.context) }, .tp_group = tp_group, .kernels = k, .stream = stream, .weights = w, .model = m, .backend = be };
    // The value copies above own pointers to their old stack homes; retarget the live model/backend now.
    out.model.w = &out.weights;
    out.backend.m = &out.model;
    out.backend.k = &out.kernels;
    if (out.tp_group) |*g| {
        attachTpMailbox(gpa, ctx.d, out.stream, g);
        out.tp_sync = try tp_sync.Sync.init(gpa, ctx.d, g);
        out.model.tp = g;
        out.model.tp_sync = &out.tp_sync.?;
        out.model.tp_leader = (tp.rank == 0);
    }
    return .{
        .backend = out.backend.backend(),
        .facts = out.backend.facts(),
        .rows = window_rows,
        .prompt_rows = chosen_rows,
        .stream_bytes = backend.streamBytes(&out.model),
        .ctx = out,
        .deinit = release,
        .follow = if (tp.world > 1 and tp.rank > 0) followRank else null,
        .target = out,
    };
}

pub const OpenedDrafter = struct {
    drafter: lanes.drafter.Drafter,
    ctx: *anyopaque,
    close: *const fn (*anyopaque) void,
    reserve: *const fn (*anyopaque, u32) anyerror!void,
};

fn closeDrafter(ptr: *anyopaque) void {
    const d: *cuda_dspark.Drafter = @ptrCast(@alignCast(ptr));
    const target = d.target;
    const kernels = d.kernels;
    d.deinit();
    target.clearTaps();
    kernels.draft.?.unload();
    kernels.draft = null;
}

fn reserveDrafter(ptr: *anyopaque, streams: u32) anyerror!void {
    const d: *cuda_dspark.Drafter = @ptrCast(@alignCast(ptr));
    return d.reserve(streams);
}

fn closeDFlash2(ptr: *anyopaque) void {
    const d: *cuda_dflash2.Drafter = @ptrCast(@alignCast(ptr));
    const target = d.target;
    const kernels = d.kernels;
    d.deinit();
    target.clearTaps();
    kernels.dflash2.?.unload();
    kernels.dflash2 = null;
}

fn reserveDFlash2(ptr: *anyopaque, streams: u32) anyerror!void {
    const d: *cuda_dflash2.Drafter = @ptrCast(@alignCast(ptr));
    return d.reserve(streams);
}

pub fn openDrafter(gpa: std.mem.Allocator, io: std.Io, ptr: *anyopaque, dir: []const u8, _: u8) !OpenedDrafter {
    const o = own(ptr);
    if (o.kernels.hasDraftKernels()) return error.DSparkAlreadyAttached;
    if (cuda_dflash2.isDFlash2Dir(gpa, io, dir)) {
        o.kernels.dflash2 = try dflash2_ops.Kernels.load(o.model.d);
        errdefer {
            o.kernels.dflash2.?.unload();
            o.kernels.dflash2 = null;
        }
        const d = try cuda_dflash2.Drafter.init(gpa, io, &o.model, &o.kernels, o.stream, o.dir, o.fitq_target, dir);
        return .{ .drafter = d.drafter(), .ctx = d, .close = closeDFlash2, .reserve = reserveDFlash2 };
    }
    o.kernels.draft = try dspark.Kernels.load(o.model.d);
    errdefer {
        o.kernels.draft.?.unload();
        o.kernels.draft = null;
    }
    const d = try cuda_dspark.Drafter.init(gpa, io, &o.model, &o.kernels, o.stream, o.dir, o.fitq_target, dir);
    return .{ .drafter = d.drafter(), .ctx = d, .close = closeDrafter, .reserve = reserveDrafter };
}

pub fn snap_bytes(ptr: *anyopaque, at: u32) u64 {
    return own(ptr).model.snapshotBytes(at);
}

pub fn snap_save(ptr: *anyopaque, owner: ?*anyopaque, at: u32) anyerror!*anyopaque {
    return @ptrCast(try own(ptr).backend.saveState(owner, at));
}

pub fn snap_restore(ptr: *anyopaque, owner: ?*anyopaque, saved: *anyopaque) anyerror!void {
    return own(ptr).backend.restoreState(owner, @ptrCast(@alignCast(saved)));
}

pub fn snap_drop(ptr: *anyopaque, saved: *anyopaque) void {
    own(ptr).backend.dropState(@ptrCast(@alignCast(saved)));
}

pub fn explain(_: ?*anyopaque, err: anyerror) ?[]const u8 {
    return switch (err) {
        error.Inkling2LoopOneRankOnly => "Inkling 2 Mini runs at one CUDA rank with one segment; TP and multi-segment modes are refused",
        error.Inkling2LoopTextOnly => "Inkling 2 Mini is text-only on CUDA: images and --vision are refused",
        error.UnsupportedInkling2Taps => "the DSpark checkpoint needs Mini's four visit taps in checkpoint order",
        error.Inkling2CapturedKernels => "Inkling 2 Mini runs the engine's own kernels: unset TENSORFOLD_CUDA_KERNELS",
        error.Inkling2TooManyStreams => "Inkling 2 Mini on CUDA holds at most 16 streams: lower --parallel",
        error.StructuresUnsupported, error.ChainsOnly => "Inkling 2 Mini serves only unconstrained, non-branching text drafts",
        else => null,
    };
}

test "Mini native registration and refusal wording are explicit" {
    _ = @import("loop_fitq.zig");
    try std.testing.expectEqualStrings("inkling2_loop", model_type);
    try std.testing.expect(max_segments == 1 and prompt_rows == engine.prompt_rows and window_rows == 16);
    try std.testing.expectEqual(16, engine.max_slots); // the stream cap explain() names
    for ([_]anyerror{ error.Inkling2LoopOneRankOnly, error.Inkling2LoopTextOnly, error.Inkling2CapturedKernels, error.Inkling2TooManyStreams }) |err| {
        try std.testing.expect(explain(null, err) != null);
    }
}

test "the complete prompt snapshot hooks match the store vtable" {
    const pc: struct {
        bytes: *const fn (*anyopaque, u32) u64,
        save: *const fn (*anyopaque, ?*anyopaque, u32) anyerror!*anyopaque,
        restore: *const fn (*anyopaque, ?*anyopaque, *anyopaque) anyerror!void,
        drop: *const fn (*anyopaque, *anyopaque) void,
    } = .{ .bytes = snap_bytes, .save = snap_save, .restore = snap_restore, .drop = snap_drop };
    try std.testing.expect(@intFromPtr(pc.save) != 0);
}

test "stream_bytes is what an extra stream's slot and lane buffers allocate on Mini" {
    const Record = struct { // a DeviceBuffer hook that hands out addresses and sums what is asked
        bytes: usize = 0,
        next: u64 = 1 << 32,
        fn alloc(ctx: *anyopaque, len: usize) ?u64 {
            const r: *@This() = @ptrCast(@alignCast(ctx));
            r.bytes += len;
            r.next += std.mem.alignForward(u64, len, 512);
            return r.next;
        }
        fn free(_: *anyopaque, _: u64) bool {
            return true;
        }
    };
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    var why: config.Why = .{};
    var w: @import("loop_weights.zig").Weights = undefined;
    w.c = try config.parse(arena.allocator(), @import("config_test.zig").mini, &why);
    var precisions: [24]plan_.Precision = @splat(.nvfp4);
    w.p = try plan_.build(&w.c.text, &precisions);
    var m: engine.Model = undefined;
    m.d = @ptrFromInt(0x1000); // never called: the hook answers every allocation
    m.w = &w;
    m.layout = try loop.CacheLayout.init(&w.c.text, &w.p, 8192);
    var b: backend.Backend = undefined;
    b.d = m.d;
    b.m = &m;
    b.held = 1;
    var rec: Record = .{};
    const before = cuda.memory.currentHook();
    cuda.memory.setHook(.{ .ctx = &rec, .alloc = Record.alloc, .free = Record.free });
    defer cuda.memory.setHook(before);
    var slot = try m.newSlot();
    defer for ([4]*cuda.DeviceBuffer{ &slot.cache, &slot.sites, &slot.backup, &slot.hist }) |x| x.free();
    try b.slotBuffers(2); // the second stream's lane buffers; the first already holds its own
    defer for (&b.slot[1]) |*x| x.free();
    try std.testing.expectEqual(@as(u64, rec.bytes), backend.streamBytes(&m));
    // past the cache: rewind sites, the window's backup (past conv 0) and history, the last-logits row and the rule
    const kv: u64 = @as(u64, w.c.text.local.kv) * w.c.text.local.dim;
    const backup: u64 = m.layout.bytes - m.layout.at(0).conv_offset;
    const hist: u64 = 48 * (2 * kv + 2 * w.c.text.hidden) * engine.window_rows * 4;
    const past = backend.streamBytes(&m) - m.layout.bytes;
    try std.testing.expectEqual(48 * 4 * 32 + backup + hist + 200_058 * 4 + 32, past);
}

test "the forward refuses a token id at the vocabulary before any launch" {
    var why: config.Why = .{};
    var w: @import("loop_weights.zig").Weights = undefined;
    w.c = try config.parse(std.testing.allocator, @import("config_test.zig").mini, &why);
    // No driver, kernels or caches: reaching a launch from this call would fault.
    var m: engine.Model = .{ .gpa = std.testing.allocator, .d = undefined, .w = &w, .context = 64, .layout = undefined };
    const bad = [_]u32{ 1, w.c.text.vocab };
    try std.testing.expectError(error.InvalidToken, m.forward(undefined, undefined, &bad, 0, 0, 1, false));
}

test "Mini CUDA weights: shared traversal preserves the complete file-backed loader" {
    std.mem.doNotOptimizeAway(&@import("loop_weights.zig").loadWith);
}

test "Mini DSpark serving: native target and drafter entrypoints compile together" {
    std.mem.doNotOptimizeAway(&open);
    std.mem.doNotOptimizeAway(&openDrafter);
}

test {
    _ = dspark;
    _ = @import("dspark_head.zig");
    _ = cuda_dflash2;
}

test "clearing target taps frees the tap buffer and restores plain state" {
    const Track = struct {
        allocs: usize = 0,
        frees: usize = 0,
        next: u64 = 1 << 32,
        fn alloc(ctx: *anyopaque, len: usize) ?u64 {
            const t: *@This() = @ptrCast(@alignCast(ctx));
            t.allocs += 1;
            t.next += std.mem.alignForward(u64, len, 512);
            return t.next;
        }
        fn free(ctx: *anyopaque, _: u64) bool {
            const t: *@This() = @ptrCast(@alignCast(ctx));
            t.frees += 1;
            return true;
        }
    };
    var why: config.Why = .{};
    var w: @import("loop_weights.zig").Weights = undefined;
    w.c = try config.parse(std.testing.allocator, @import("config_test.zig").mini, &why);
    var m: engine.Model = .{
        .gpa = std.testing.allocator,
        .d = @ptrFromInt(0x1000),
        .w = &w,
        .context = 64,
        .layout = undefined,
        .s = std.mem.zeroes(@FieldType(engine.Model, "s")),
    };
    var track: Track = .{};
    const before = cuda.memory.currentHook();
    cuda.memory.setHook(.{ .ctx = &track, .alloc = Track.alloc, .free = Track.free });
    defer cuda.memory.setHook(before);
    try m.prepareTaps();
    try std.testing.expect(m.s.taps != 0 and m.taps_buf != null and track.allocs == 1 and track.frees == 0);
    m.clearTaps();
    try std.testing.expect(m.s.taps == 0 and m.taps_buf == null and track.frees == 1);
    // Repeated close and re-prepare leave no leaked buffers.
    m.clearTaps();
    try std.testing.expectEqual(@as(usize, 1), track.frees);
    try m.prepareTaps();
    try std.testing.expect(m.s.taps != 0 and track.allocs == 2);
    m.clearTaps();
    try std.testing.expect(m.s.taps == 0 and track.frees == 2);
}

const TpMailboxBox = struct {
    gpa: std.mem.Allocator,
    mail: tp_mod.mailbox.Mailbox,

    fn fits(ctx: *anyopaque, bytes: usize) bool {
        const self: *const TpMailboxBox = @ptrCast(@alignCast(ctx));
        return bytes > 0 and bytes % 16 == 0 and self.mail.fits(bytes);
    }

    fn sumBf16(ctx: *anyopaque, s: cuda.abi.Stream, ptr: cuda.abi.DevicePtr, count: usize) anyerror!void {
        const self: *TpMailboxBox = @ptrCast(@alignCast(ctx));
        return self.mail.sum(ptr, ptr, count, .bf16, s);
    }

    fn deinit(ctx: *anyopaque) void {
        const self: *TpMailboxBox = @ptrCast(@alignCast(ctx));
        self.mail.deinit();
        self.gpa.destroy(self);
    }
};

const NcclPeers = struct {
    d: *const cuda.Driver,
    g: *cuda.tp_group.Group,
    s: cuda.Stream,

    fn gather(ctx: *anyopaque, mine: []const u8, out: []u8) anyerror!void {
        const p: *const NcclPeers = @ptrCast(@alignCast(ctx));
        var d_in = try cuda.memory.DeviceBuffer.alloc(p.d, @max(mine.len, 16));
        defer d_in.free();
        var d_out = try cuda.memory.DeviceBuffer.alloc(p.d, @max(out.len, 16));
        defer d_out.free();
        try d_in.upload(0, mine);
        try p.g.allGather(p.s, d_in.ptr, d_out.ptr, mine.len);
        try p.s.synchronize();
        try d_out.download(0, out);
    }
};

fn attachTpMailbox(gpa: std.mem.Allocator, d: *const cuda.Driver, s: cuda.Stream, g: *cuda.tp_group.Group) void {
    const enabled = @import("sys").environment.read(bool, "TF_INKLING2_TP_MAILBOX", true) catch true;
    if (!enabled or g.world < 2 or g.world > tp_mod.mailbox.max_world) return;
    const image = tp_kernel.mailbox;
    if (image.len == 0) return;
    const box = gpa.create(TpMailboxBox) catch return;
    var np: NcclPeers = .{ .d = d, .g = g, .s = s };
    const peers: tp_mod.mailbox.Peers = .{ .ctx = &np, .rank = @intCast(g.rank), .world = @intCast(g.world), .gather = NcclPeers.gather };
    box.* = .{
        .gpa = gpa,
        .mail = tp_mod.mailbox.Mailbox.initWith(d, peers, image, .{
            .max_bytes = 256 * 1024,
            .timeout_ns = 30 * std.time.ns_per_s,
            .inbox = .auto,
        }) catch |err| {
            std.log.warn("inkling2: TP mailbox init failed ({t}); staying on NCCL", .{err});
            gpa.destroy(box);
            return;
        },
    };
    if (!box.mail.isDirect()) {
        std.log.warn("inkling2: TP mailbox is host-backed (not direct P2P); staying on NCCL", .{});
        box.mail.deinit();
        gpa.destroy(box);
        return;
    }
    g.sum_wire = .{ .ctx = box, .fits = TpMailboxBox.fits, .sum_bf16 = TpMailboxBox.sumBf16, .deinit = TpMailboxBox.deinit };
    if (g.rank == 0) std.log.info("inkling2: TP direct P2P mailbox enabled ({d} ranks, 256 KiB slot)", .{g.world});
}
