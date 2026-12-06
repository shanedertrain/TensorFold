//! The window graphs' cache on a driver that counts calls: replays, updates in place, new executables on new launches.
const std = @import("std");
const t = std.testing;
const cuda = @import("cuda");
const abi = cuda.abi;
const wg = @import("cuda_window_graph.zig");
const parts = @import("cuda_batch_state.zig");

const Fake = struct {
    var capturing = false;
    var records: usize = 0;
    var instantiates: usize = 0;
    var updates: usize = 0;
    var launches: usize = 0;
    var eager: usize = 0;
    var destroyed: usize = 0;
    var verdict: abi.ExecUpdateResult = .success;
    var current: [2]u64 = .{ 0, 0 };
    var graphs: [16][2]u64 = @splat(.{ 0, 0 });
    var execs: [16][2]u64 = @splat(.{ 0, 0 });
    var out: [16][2]u64 = undefined;
    var emitted: usize = 0;

    fn reset() void {
        capturing = false;
        records = 0;
        instantiates = 0;
        updates = 0;
        launches = 0;
        eager = 0;
        destroyed = 0;
        verdict = .success;
        current = .{ 0, 0 };
        graphs = @splat(.{ 0, 0 });
        execs = @splat(.{ 0, 0 });
        emitted = 0;
    }

    fn install(d: *cuda.Driver) void {
        d.api.cuStreamBeginCapture_v2 = begin;
        d.api.cuStreamEndCapture = end;
        d.api.cuStreamIsCapturing = status;
        d.api.cuGraphInstantiateWithFlags = instantiate;
        d.api.cuGraphExecUpdate_v2 = update;
        d.api.cuGraphDestroy = graphDestroy;
        d.api.cuGraphUpload = upload;
        d.api.cuGraphLaunch = launch;
        d.api.cuGraphExecDestroy = execDestroy;
    }

    fn emit(payload: [2]u64) void {
        std.debug.assert(emitted < out.len);
        out[emitted] = payload;
        emitted += 1;
    }

    fn begin(_: abi.Stream, _: abi.CaptureMode) callconv(.c) abi.Result {
        capturing = true;
        return 0;
    }
    fn end(_: abi.Stream, out_graph: *abi.Graph) callconv(.c) abi.Result {
        capturing = false;
        records += 1;
        out_graph.* = @ptrFromInt(1);
        graphs[@intFromPtr(out_graph.*)] = current;
        return 0;
    }
    fn status(_: abi.Stream, s: *abi.CaptureStatus) callconv(.c) abi.Result {
        s.* = if (capturing) .active else .none;
        return 0;
    }
    fn instantiate(e: *abi.GraphExec, graph: abi.Graph, _: u64) callconv(.c) abi.Result {
        instantiates += 1;
        e.* = @ptrFromInt(instantiates);
        execs[@intFromPtr(e.*)] = graphs[@intFromPtr(graph)];
        return 0;
    }
    fn update(exec: abi.GraphExec, graph: abi.Graph, info: *abi.ExecUpdateResultInfo) callconv(.c) abi.Result {
        updates += 1;
        execs[@intFromPtr(exec)] = graphs[@intFromPtr(graph)];
        info.result = verdict;
        return if (verdict == .success) 0 else 910; // CUDA_ERROR_GRAPH_EXEC_UPDATE_FAILURE
    }
    fn graphDestroy(_: abi.Graph) callconv(.c) abi.Result {
        return 0;
    }
    fn upload(_: abi.GraphExec, _: abi.Stream) callconv(.c) abi.Result {
        return 0;
    }
    fn launch(exec: abi.GraphExec, _: abi.Stream) callconv(.c) abi.Result {
        launches += 1;
        emit(execs[@intFromPtr(exec)]);
        return 0;
    }
    fn execDestroy(_: abi.GraphExec) callconv(.c) abi.Result {
        destroyed += 1;
        return 0;
    }
};

/// A pass whose argument pair is kept in its graph; eager runs emit it directly.
const Pass = struct {
    payload: [2]u64 = .{ 0, 0 },
    pub fn run(p: Pass) !void {
        Fake.current = p.payload;
        if (!Fake.capturing) {
            Fake.eager += 1;
            Fake.emit(p.payload);
        }
    }
};

/// A window of `rows` rows whose kernels launch as `shape` says, at the host values `moving` hashes.
fn key(moving: u64, rows: u32, shape: u64) wg.Key {
    return .{ .rows = rows, .shape = shape, .moving = moving };
}

/// After one more run: these counts of recordings, instantiations, updates, eager runs and graph launches.
fn expectAfter(c: *wg.Cache(wg.Key), stream: cuda.Stream, k: wg.Key, counts: [5]usize) !void {
    try c.run(t.allocator, stream, k, Pass{});
    try t.expectEqual(counts, [5]usize{ Fake.records, Fake.instantiates, Fake.updates, Fake.eager, Fake.launches });
}

test "window graphs: values met once update a held graph; values that come back get a graph of their own, up to four" {
    var d: cuda.Driver = undefined;
    Fake.install(&d);
    const previous = cuda.copy_source.current();
    cuda.copy_source.setCurrent(@ptrFromInt(0x3254));
    defer cuda.copy_source.setCurrent(previous);
    const stream: cuda.Stream = .{ .d = &d, .handle = @ptrFromInt(1) };
    var c: wg.Cache(wg.Key) = .{ .reuse = true };

    try expectAfter(&c, stream, key(1, 3, 7), .{ 0, 0, 0, 1, 0 }); // a new slot runs eagerly once
    try expectAfter(&c, stream, key(1, 3, 7), .{ 1, 1, 0, 1, 1 }); // then is captured
    try expectAfter(&c, stream, key(1, 3, 7), .{ 1, 1, 0, 1, 2 }); // and replayed
    try expectAfter(&c, stream, key(2, 3, 7), .{ 2, 1, 1, 1, 3 }); // new values (a new request, a length): updated in p
    try expectAfter(&c, stream, key(1, 3, 7), .{ 3, 2, 1, 1, 4 }); // the first values back (swapped states): a graph be
    try expectAfter(&c, stream, key(3, 3, 7), .{ 4, 2, 2, 1, 5 }); // met once: the least recently run (2) updated
    try expectAfter(&c, stream, key(4, 3, 7), .{ 5, 2, 3, 1, 6 }); // (1) updated
    try expectAfter(&c, stream, key(5, 3, 7), .{ 6, 2, 4, 1, 7 }); // (3) updated
    try expectAfter(&c, stream, key(2, 3, 7), .{ 7, 3, 4, 1, 8 }); // 2 came back: a third graph
    Fake.verdict = .topology_changed;
    try expectAfter(&c, stream, key(6, 3, 7), .{ 8, 4, 5, 1, 9 }); // other launches: a new executable, the old (4) free
    try t.expectEqual(@as(usize, 1), Fake.destroyed);
    Fake.verdict = .success;
    try expectAfter(&c, stream, key(6, 3, 7), .{ 8, 4, 5, 1, 10 });
    try expectAfter(&c, stream, key(5, 3, 7), .{ 8, 4, 5, 1, 11 });
    try expectAfter(&c, stream, key(4, 3, 7), .{ 9, 5, 5, 1, 12 }); // 4 came back: four held
    try expectAfter(&c, stream, key(7, 3, 7), .{ 10, 5, 6, 1, 13 }); // all ways full: the least recently run (2) update
    try expectAfter(&c, stream, key(6, 4, 7), .{ 10, 5, 6, 2, 13 }); // another row count is another slot
    try expectAfter(&c, stream, key(6, 3, 8), .{ 10, 5, 6, 3, 13 }); // and another shape
    try t.expectEqual([3]u64{ 4, 6, 3 }, [3]u64{ c.captures, c.updates, c.replays });
    c.clear(t.allocator);
    try t.expectEqual(@as(usize, 5), Fake.destroyed);
}

test "window graphs: one way (TF_FLASHNEXT_GRAPH_WAYS=1) keeps a graph a slot, updated in place on each new key" {
    Fake.reset();
    var d: cuda.Driver = undefined;
    d.api.cuStreamBeginCapture_v2 = Fake.begin;
    d.api.cuStreamEndCapture = Fake.end;
    d.api.cuStreamIsCapturing = Fake.status;
    d.api.cuGraphInstantiateWithFlags = Fake.instantiate;
    d.api.cuGraphExecUpdate_v2 = Fake.update;
    d.api.cuGraphDestroy = Fake.graphDestroy;
    d.api.cuGraphUpload = Fake.upload;
    d.api.cuGraphLaunch = Fake.launch;
    d.api.cuGraphExecDestroy = Fake.execDestroy;
    const previous = cuda.copy_source.current();
    cuda.copy_source.setCurrent(@ptrFromInt(0x3254));
    defer cuda.copy_source.setCurrent(previous);
    const stream: cuda.Stream = .{ .d = &d, .handle = @ptrFromInt(1) };
    var c: wg.Cache(wg.Key) = .{ .ways = 1 };
    defer c.clear(t.allocator);
    for ([_]u64{ 1, 1, 2, 1, 1 }) |m| try c.run(t.allocator, stream, key(m, 3, 7), Pass{});
    // eager, captured, updated to 2, updated back to 1, replayed
    try t.expectEqual([3]u64{ 1, 2, 1 }, [3]u64{ c.captures, c.updates, c.replays });
}

test "window graphs: TF_FLASHNEXT_GRAPH_REUSE=0 gives every new key a free way, then updates the least recently run" {
    var d: cuda.Driver = undefined;
    d.api.cuStreamBeginCapture_v2 = Fake.begin;
    d.api.cuStreamEndCapture = Fake.end;
    d.api.cuStreamIsCapturing = Fake.status;
    d.api.cuGraphInstantiateWithFlags = Fake.instantiate;
    d.api.cuGraphExecUpdate_v2 = Fake.update;
    d.api.cuGraphDestroy = Fake.graphDestroy;
    d.api.cuGraphUpload = Fake.upload;
    d.api.cuGraphLaunch = Fake.launch;
    d.api.cuGraphExecDestroy = Fake.execDestroy;
    const previous = cuda.copy_source.current();
    cuda.copy_source.setCurrent(@ptrFromInt(0x3254));
    defer cuda.copy_source.setCurrent(previous);
    const stream: cuda.Stream = .{ .d = &d, .handle = @ptrFromInt(1) };
    var c: wg.Cache(wg.Key) = .{ .reuse = false };
    defer c.clear(t.allocator);
    Fake.verdict = .success;
    const inst0 = Fake.instantiates;
    // eager, captured, replayed; 2 a way of its own, 1 replayed; 3 and 4 fill the ways; 5 and 2 update the oldest
    for ([_]u64{ 1, 1, 1, 2, 1, 3, 4, 5, 2 }) |m| try c.run(t.allocator, stream, key(m, 3, 7), Pass{});
    try t.expectEqual([4]u64{ 4, 2, 2, 4 }, [4]u64{ c.captures, c.updates, c.replays, Fake.instantiates - inst0 });
}

const Buf = struct { ptr: u64 };
const Pg = @import("cuda_glue.zig").Pg;
const Seq = struct {
    gen: u64,
    cap: usize = 262144,
    conv: [linear_n]Buf = @splat(.{ .ptr = 0 }),
    state: [linear_n]Buf = @splat(.{ .ptr = 0 }),
    kc: [attn_n]Buf = @splat(.{ .ptr = 0 }),
    vc: [attn_n]Buf = @splat(.{ .ptr = 0 }),
    ikc: [attn_n]Buf = @splat(.{ .ptr = 0 }),
    pooled: [attn_n]Buf = @splat(.{ .ptr = 0 }),
    tail: Buf = .{ .ptr = 0 },
    pg: Pg = .{},

    /// A sequence whose buffers start at `base`, each the next 64 KiB.
    fn at(gen: u64, base: u64) Seq {
        var q: Seq = .{ .gen = gen };
        var a = base;
        inline for (.{ "conv", "state", "kc", "vc", "ikc", "pooled" }) |f| {
            for (&@field(q, f)) |*b| {
                b.ptr = a;
                a += 0x10000;
            }
        }
        q.tail.ptr = a;
        return q;
    }
};
const linear_n = @import("cuda_prompt_wt.zig").linear_n;
const attn_n = @import("cuda_prompt_wt.zig").attn_n;

fn windowKey(seq: Seq, pos0: usize, rows: usize, hooks: parts.Hooks) wg.Key {
    var s: parts.Scratch = undefined;
    s.h = 0x3000;
    s.cap = 64;
    return .init(seq, pos0, rows, &s, 0x5000, 0x4000, hooks);
}

test "window graph keys: a length, a request or a lane moves in place; the score grid and outputs are slots" {
    const lane0: Seq = .at(1, 0x1000_0000);
    const lane1: Seq = .at(2, 0x2000_0000);
    const hooks: parts.Hooks = .{ .logits = .all, .logits_out = 0x6000, .host_logits = false };
    const base = windowKey(lane0, 9000, 3, hooks);
    const same = [_]wg.Key{
        windowKey(lane0, 9000 + 256, 3, hooks), // 256 tokens on: another score grid size
        windowKey(lane1, 9000, 3, hooks), // the next request, on another lane's buffers
        windowKey(lane0, 9000, 3, .{ .logits = .all, .logits_out = 0x7000, .host_logits = false }),
    };
    for (same) |k| {
        try t.expect(!std.meta.eql(k, base));
        try t.expectEqual(wg.slotOf(base), wg.slotOf(k));
    }
    try t.expectEqual(base, windowKey(lane0, 9000, 3, hooks));
    const other = [_]wg.Key{
        windowKey(lane0, 100, 3, hooks), // no score grid yet: other kernels
        windowKey(lane0, 9000, 4, hooks),
        windowKey(lane0, 9000, 3, .{ .logits = .all, .logits_out = 0x6000, .streams = 0x8000, .host_logits = false }),
    };
    for (other) |k| try t.expect(!std.meta.eql(wg.slotOf(base), wg.slotOf(k)));
    var kept: parts.Keep = .{};
    kept.layers[0].proj = 0x9000;
    const with_keep = windowKey(lane0, 9000, 3, .{ .logits = .all, .logits_out = 0x6000, .keep = &kept, .host_logits = false });
    try t.expect(!std.meta.eql(wg.slotOf(base), wg.slotOf(with_keep)));
    kept.layers[0].proj = 0xa000;
    try t.expectEqual(wg.slotOf(with_keep), wg.slotOf(windowKey(lane0, 9000, 3, .{ .logits = .all, .logits_out = 0x6000, .keep = &kept, .host_logits = false })));
}

const hooks0: parts.Hooks = .{ .logits = .all, .logits_out = 0x6000, .host_logits = false };

/// The key's value of `seq` after `f` moved one of its buffers: another key, the same slot.
fn expectMoves(seq: Seq, comptime f: []const u8, i: usize) !void {
    const base = windowKey(seq, 9000, 3, hooks0);
    var moved = seq;
    if (comptime std.mem.eql(u8, f, "tail")) moved.tail.ptr += 0x100 else @field(moved, f)[i].ptr += 0x100;
    const k = windowKey(moved, 9000, 3, hooks0);
    try t.expect(!std.meta.eql(k, base));
    try t.expectEqual(wg.slotOf(base), wg.slotOf(k));
}

test "window graph keys: any layer's state, conv window or cache at a new address is a new key on the same slot" {
    const q: Seq = .at(7, 0x1000_0000);
    for (0..linear_n) |i| {
        try expectMoves(q, "state", i);
        try expectMoves(q, "conv", i);
    }
    for (0..attn_n) |i| {
        inline for (.{ "kc", "vc", "ikc", "pooled" }) |f| try expectMoves(q, f, i);
    }
    try expectMoves(q, "tail", 0);
    var paged = q;
    paged.pg = .{ .pt = 0x7000_0000, .ps = 4, .ptok = 256 };
    try t.expect(!std.meta.eql(windowKey(q, 9000, 3, hooks0), windowKey(paged, 9000, 3, hooks0)));
}

test "window graph keys: equal tables give equal keys; a kept window's swapped states another, swapped back the first" {
    const a: Seq = .at(7, 0x1000_0000);
    var b: Seq = .at(7, 0x1000_0000);
    try t.expectEqual(windowKey(a, 9000, 3, hooks0), windowKey(b, 9000, 3, hooks0));
    // the states and a draft's spares trade places (Draft.settle), all layers at once
    var spare: [linear_n]Buf = undefined;
    for (&spare, 0..) |*x, i| x.ptr = 0x3000_0000 + i * 0x10000;
    for (&b.state, &spare) |*x, *y| std.mem.swap(Buf, x, y);
    const swapped = windowKey(b, 9000, 3, hooks0);
    try t.expect(!std.meta.eql(windowKey(a, 9000, 3, hooks0), swapped));
    for (&b.state, &spare) |*x, *y| std.mem.swap(Buf, x, y);
    try t.expectEqual(windowKey(a, 9000, 3, hooks0), windowKey(b, 9000, 3, hooks0));
}

test "window graph keys: a lane's next request on the same buffers is the same key (TF_FLASHNEXT_GRAPH_REUSE on)" {
    if (std.c.getenv("TF_FLASHNEXT_GRAPH_REUSE") != null) return error.SkipZigTest;
    try t.expectEqual(windowKey(.at(7, 0x1000_0000), 9000, 3, hooks0), windowKey(.at(8, 0x1000_0000), 9000, 3, hooks0));
    try t.expect(!std.meta.eql(windowKey(.at(7, 0x1000_0000), 9000, 3, hooks0), windowKey(.at(8, 0x2000_0000), 9000, 3, hooks0)));
}

var history: [2]i64 = .{ 0, 0 };

/// A shared pass's lane over device buffers at `seq`'s addresses (a fake driver: nothing is called).
fn laneOf(d: *const cuda.Driver, seq: *const Seq, bufs: *[2 * linear_n + 4 * attn_n]cuda.DeviceBuffer) parts.Lane {
    var n: usize = 0;
    inline for (.{ "conv", "state", "kc", "vc", "ikc", "pooled" }) |f| {
        for (@field(seq, f)) |b| {
            bufs[n] = .{ .d = d, .ptr = b.ptr, .len = 0, .borrowed = true };
            n += 1;
        }
    }
    const tail: cuda.DeviceBuffer = .{ .d = d, .ptr = seq.tail.ptr, .len = 0, .borrowed = true };
    const l, const s, const kv = .{ linear_n, 2 * linear_n, 2 * linear_n + attn_n };
    return .{ .seq = .{ .gen = seq.gen, .conv = bufs[0..l], .state = bufs[l..s], .kc = bufs[s..kv], .vc = bufs[kv..][0..attn_n], .ikc = bufs[kv + attn_n ..][0..attn_n], .pooled = bufs[kv + 2 * attn_n ..][0..attn_n], .tail = tail, .history = &history, .cap = seq.cap, .scores = 0, .pg = seq.pg }, .pos = 9000, .rows = 3 };
}

fn sharedKey(lanes: []const parts.Lane) wg.SharedKey {
    var s: parts.Scratch = undefined;
    s.h = 0x3000;
    s.cap = 64;
    s.lanes_tab = 0x7000;
    s.gdn_lanes_tab = 0x8000;
    return .init(lanes, &s, 0x5000, 0x4000, 0x6000, 0, 0, 0, 0, false, false);
}

fn sharedStagedKey(lanes: []const parts.Lane) wg.SharedKey {
    var s: parts.Scratch = undefined;
    s.h = 0x3000;
    s.cap = 64;
    s.lanes_tab = 0x7000;
    s.gdn_lanes_tab = 0x8000;
    return .init(lanes, &s, 0x5000, 0x4000, 0x6000, 0x9000, 0xa000, 0, 0, true, true);
}

test "staged shared window keys: invariant to per-lane row split and buffer swaps, sensitive to total rows, keep and score grid" {
    var d: cuda.Driver = undefined;
    const q0: Seq = .at(1, 0x1000_0000);
    const q1: Seq = .at(2, 0x2000_0000);
    var b0: [2 * linear_n + 4 * attn_n]cuda.DeviceBuffer = undefined;
    var b1: [2 * linear_n + 4 * attn_n]cuda.DeviceBuffer = undefined;
    var lanes = [_]parts.Lane{ laneOf(&d, &q0, &b0), laneOf(&d, &q1, &b1) };
    const k0 = sharedStagedKey(&lanes);
    // Different per-lane row split (4 + 2 == 3 + 3) and moved buffers produce the exact same key (direct replay!)
    lanes[0].rows = 4;
    lanes[1].rows = 2;
    b0[0].ptr += 0x1000;
    b1[linear_n].ptr += 0x2000;
    try t.expectEqual(k0, sharedStagedKey(&lanes));
    // Changing total rows -> different slot
    lanes[0].rows = 5;
    try t.expect(!std.meta.eql(wg.slotOf(k0), wg.slotOf(sharedStagedKey(&lanes))));
    lanes[0].rows = 4;
    // Adding keep -> different slot (lanes_keep_p topology)
    var keep: parts.Keep = .{};
    keep.layers[0].proj = 0x1000;
    lanes[0].keep = &keep;
    try t.expect(!std.meta.eql(wg.slotOf(k0), wg.slotOf(sharedStagedKey(&lanes))));
    lanes[0].keep = null;
    // Moving from sparse bucket 16 (pos=9000) to dense/sparse bucket 4 (pos=100): same slot (unified score_grid >= 4)
    lanes[0].pos = 100;
    lanes[1].pos = 100;
    const k_b4 = sharedStagedKey(&lanes);
    try t.expectEqual(wg.slotOf(k0), wg.slotOf(k_b4));
    try t.expect(!std.meta.eql(k0, k_b4));
    // Context too short for sparse QSA (cap=1024 -> score_grid=0) -> different slot (qsaScoresLanes omitted)
    lanes[0].seq.cap = 1024;
    lanes[1].seq.cap = 1024;
    try t.expect(!std.meta.eql(wg.slotOf(k0), wg.slotOf(sharedStagedKey(&lanes))));
    lanes[0].seq.cap = 262144;
    lanes[1].seq.cap = 262144;
    // Crossing row_cap bucket (<=8 vs 9..16) with same total rows -> different slot
    lanes[0].pos = 9000;
    lanes[1].pos = 9000;
    lanes[0].rows = 8;
    lanes[1].rows = 2;
    const k10_b8 = sharedStagedKey(&lanes);
    lanes[0].rows = 9;
    lanes[1].rows = 1;
    try t.expect(!std.meta.eql(wg.slotOf(k10_b8), wg.slotOf(sharedStagedKey(&lanes))));
}

test "staged shared flex keys: invariant to 512-token chunks, lane count, and dense->sparse 2052 boundary" {
    if (std.c.getenv("TF_FLASHNEXT_SHARED_GRAPH_FLEX") != null) return error.SkipZigTest;
    var d: cuda.Driver = undefined;
    const q0: Seq = .at(1, 0x1000_0000);
    const q1: Seq = .at(2, 0x2000_0000);
    const q2: Seq = .at(3, 0x3000_0000);
    var b0: [2 * linear_n + 4 * attn_n]cuda.DeviceBuffer = undefined;
    var b1: [2 * linear_n + 4 * attn_n]cuda.DeviceBuffer = undefined;
    var b2: [2 * linear_n + 4 * attn_n]cuda.DeviceBuffer = undefined;
    var lanes2 = [_]parts.Lane{ laneOf(&d, &q0, &b0), laneOf(&d, &q1, &b1) };
    // Crossing 512 / 1024 / 1536 / 2052 / 3500 boundaries -> exact same key (0 updates, 0 slot splits!)
    lanes2[0].pos = 100;
    lanes2[1].pos = 100;
    const k_c1 = sharedStagedKey(&lanes2);
    for ([_]usize{ 600, 1200, 1800, 2100, 3500 }) |pos| {
        lanes2[0].pos = pos;
        lanes2[1].pos = pos;
        try t.expectEqual(k_c1, sharedStagedKey(&lanes2));
    }
    // Changing lane count (2 lanes of 3+3 vs 3 lanes of 2+2+2) with same total rows -> exact same key!
    var lanes3 = [_]parts.Lane{ laneOf(&d, &q0, &b0), laneOf(&d, &q1, &b1), laneOf(&d, &q2, &b2) };
    for (&lanes3) |*l| {
        l.pos = 2100;
        l.rows = 2;
    }
    try t.expectEqual(k_c1, sharedStagedKey(&lanes3));
    // Sparse QSA score_grid power-of-2 bucketing: 5000 moves from bucket 4 to bucket 8 (same slot, updated in place)
    lanes2[0].pos = 5000;
    lanes2[1].pos = 5000;
    const k_s8 = sharedStagedKey(&lanes2);
    try t.expect(!std.meta.eql(k_c1, k_s8));
    try t.expectEqual(wg.slotOf(k_c1), wg.slotOf(k_s8));
    // bucketScoreGrid sanity
    try t.expectEqual(@as(usize, 0), wg.bucketScoreGrid(0, 256, 1024));
    try t.expectEqual(@as(usize, 4), wg.bucketScoreGrid(0, 16384, 65536));
    try t.expectEqual(@as(usize, 4), wg.bucketScoreGrid(513, 16384, 65536));
    try t.expectEqual(@as(usize, 4), wg.bucketScoreGrid(1024, 16384, 65536));
    try t.expectEqual(@as(usize, 8), wg.bucketScoreGrid(1025, 16384, 65536));
    try t.expectEqual(@as(usize, 3), wg.bucketScoreGrid(600, 700, 2800));
}

test "shared window keys: any lane's layer at a new address is a new key on the same slot; equal tables equal keys" {
    var d: cuda.Driver = undefined;
    const q0: Seq = .at(1, 0x1000_0000);
    const q1: Seq = .at(2, 0x2000_0000);
    var b0: [2 * linear_n + 4 * attn_n]cuda.DeviceBuffer = undefined;
    var b1: [2 * linear_n + 4 * attn_n]cuda.DeviceBuffer = undefined;
    var lanes = [_]parts.Lane{ laneOf(&d, &q0, &b0), laneOf(&d, &q1, &b1) };
    const base = sharedKey(&lanes);
    var c0: [2 * linear_n + 4 * attn_n]cuda.DeviceBuffer = undefined;
    var c1: [2 * linear_n + 4 * attn_n]cuda.DeviceBuffer = undefined;
    try t.expectEqual(base, sharedKey(&[_]parts.Lane{ laneOf(&d, &q0, &c0), laneOf(&d, &q1, &c1) }));
    for ([_]*[2 * linear_n + 4 * attn_n]cuda.DeviceBuffer{ &b0, &b1 }) |bufs| {
        for (bufs) |*b| {
            b.ptr += 0x100;
            const k = sharedKey(&lanes);
            b.ptr -= 0x100;
            try t.expect(!std.meta.eql(k, base));
            try t.expectEqual(wg.slotOf(base), wg.slotOf(k));
        }
    }
    try t.expectEqual(base, sharedKey(&lanes));
}

test "staged rollback-many keys: invariant to buffers, sensitive to row_cap, lane bucket, head shape and scratch" {
    var s: parts.Scratch = undefined;
    s.h = 0x3000;
    s.cap = 1536;
    s.gdn_lanes_tab = 0x8000;
    const k0: wg.RollbackManyKey = .init(8, 1, linear_n, 8, 24, 0x4000, &s);
    try t.expectEqual(k0, wg.RollbackManyKey.init(8, 1, linear_n, 8, 24, 0x4000, &s));
    // Different row_cap bucket -> different slot
    try t.expect(!std.meta.eql(wg.slotOf(k0), wg.slotOf(wg.RollbackManyKey.init(16, 1, linear_n, 8, 24, 0x4000, &s))));
    // Different lane bucket -> different slot
    try t.expect(!std.meta.eql(wg.slotOf(k0), wg.slotOf(wg.RollbackManyKey.init(8, 8, linear_n, 8, 24, 0x4000, &s))));
    // Different head geometry -> different slot
    try t.expect(!std.meta.eql(wg.slotOf(k0), wg.slotOf(wg.RollbackManyKey.init(8, 1, linear_n, 16, 48, 0x4000, &s))));
    // Moved scratch staging table -> same slot, different moving hash (in-place update)
    s.gdn_lanes_tab = 0x9000;
    const k_moved: wg.RollbackManyKey = .init(8, 1, linear_n, 8, 24, 0x4000, &s);
    try t.expectEqual(wg.slotOf(k0), wg.slotOf(k_moved));
    try t.expect(!std.meta.eql(k0, k_moved));
}
