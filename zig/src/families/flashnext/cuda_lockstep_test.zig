//! Two in-process ranks over a fake capturable exchange: rank 0 decides each command's graph actions and sends them in
const std = @import("std");
const t = std.testing;
const cuda = @import("cuda");
const abi = cuda.abi;
const wg = @import("cuda_window_graph.zig");
const lockstep = @import("cuda_lockstep.zig");
const frame = @import("cuda_rank_round.zig");
const Action = lockstep.Action;

/// An exchange as a node: what it exchanges (`tag`, the same on both ranks) and the rank's buffer it reads (`buf`).
const Node = struct { tag: u64, buf: u64 };

/// A driver whose graphs hold the exchange nodes recorded into them; launching one runs its nodes on the stream's rank.
const Fake = struct {
    var arena: std.heap.ArenaAllocator = .init(std.heap.page_allocator);
    var capturing: [3]bool = @splat(false);
    var recording: [3]std.ArrayList(Node) = @splat(.empty);
    var graphs: std.ArrayList([]const Node) = .empty;
    var execs: std.ArrayList([]const Node) = .empty;
    /// Each rank's exchanges in the order they ran (eagerly or from a launched graph).
    var ran: [3]std.ArrayList(Node) = @splat(.empty);

    fn reset() void {
        _ = arena.reset(.free_all);
        capturing = @splat(false);
        recording = @splat(.empty);
        graphs = .empty;
        execs = .empty;
        ran = @splat(.empty);
    }
    fn al() std.mem.Allocator {
        return arena.allocator();
    }
    fn at(s: abi.Stream) usize {
        return @intFromPtr(s);
    }
    fn begin(s: abi.Stream, _: abi.CaptureMode) callconv(.c) abi.Result {
        capturing[at(s)] = true;
        recording[at(s)] = .empty;
        return 0;
    }
    fn end(s: abi.Stream, out: *abi.Graph) callconv(.c) abi.Result {
        capturing[at(s)] = false;
        graphs.append(al(), recording[at(s)].items) catch return 2;
        out.* = @ptrFromInt(graphs.items.len);
        return 0;
    }
    fn status(s: abi.Stream, st: *abi.CaptureStatus) callconv(.c) abi.Result {
        st.* = if (capturing[at(s)]) .active else .none;
        return 0;
    }
    fn nodes(g: abi.Graph, _: ?[*]abi.GraphNode, n: *usize) callconv(.c) abi.Result {
        n.* = graphs.items[@intFromPtr(g) - 1].len;
        return 0;
    }
    fn instantiate(e: *abi.GraphExec, g: abi.Graph, _: u64) callconv(.c) abi.Result {
        execs.append(al(), graphs.items[@intFromPtr(g) - 1]) catch return 2;
        e.* = @ptrFromInt(execs.items.len);
        return 0;
    }
    fn update(e: abi.GraphExec, g: abi.Graph, info: *abi.ExecUpdateResultInfo) callconv(.c) abi.Result {
        execs.items[@intFromPtr(e) - 1] = graphs.items[@intFromPtr(g) - 1];
        info.result = .success;
        return 0;
    }
    fn none(_: abi.Graph) callconv(.c) abi.Result {
        return 0;
    }
    fn execDestroy(_: abi.GraphExec) callconv(.c) abi.Result {
        return 0;
    }
    fn upload(_: abi.GraphExec, _: abi.Stream) callconv(.c) abi.Result {
        return 0;
    }
    fn launch(e: abi.GraphExec, s: abi.Stream) callconv(.c) abi.Result {
        ran[at(s)].appendSlice(al(), execs.items[@intFromPtr(e) - 1]) catch return 2;
        return 0;
    }

    fn driver(drv: *cuda.Driver) void {
        drv.api.cuStreamBeginCapture_v2 = begin;
        drv.api.cuStreamEndCapture = end;
        drv.api.cuStreamIsCapturing = status;
        drv.api.cuGraphGetNodes = nodes;
        drv.api.cuGraphInstantiateWithFlags = instantiate;
        drv.api.cuGraphExecUpdate_v2 = update;
        drv.api.cuGraphDestroy = none;
        drv.api.cuGraphUpload = upload;
        drv.api.cuGraphLaunch = launch;
        drv.api.cuGraphExecDestroy = execDestroy;
    }

    /// The capturable exchange: a node on the rank's capture stream while it captures, else it runs now.
    fn exchange(stream: usize, n: Node) !void {
        if (capturing[stream]) try recording[stream].append(al(), n) else try ran[stream].append(al(), n);
    }
};

const Kind = enum(u64) { round = 1 };
const RoundCache = cuda.step_graph.Cache(Kind, "lockstep test");

/// One step's launches: `n` exchanges of `tag`.. on the rank's buffer `buf`.
const Pass = struct {
    stream: usize,
    tag: u64,
    buf: u64,
    n: usize = 3,

    pub fn run(p: Pass) !void {
        for (0..p.n) |j| try Fake.exchange(p.stream, .{ .tag = p.tag + j, .buf = p.buf });
    }
    pub fn body(p: Pass) !void {
        return p.run();
    }
    pub fn prepare(_: Pass) !void {}
};

/// A rank: its stream, lockstep, caches, its own buffer for each sequence, and every action it decided or applied.
const Rank = struct {
    d: cuda.Driver,
    stream: cuda.Stream,
    lock: lockstep.Lockstep,
    round: RoundCache = .{},
    graphs: wg.Graphs = .{},
    addr: [8]u64,
    actions: std.ArrayList(Action) = .empty,

    fn init(r: *Rank, index: usize) void {
        r.* = .{ .d = undefined, .stream = undefined, .lock = .{ .role = if (index == 0) .lead else .follow }, .addr = undefined };
        Fake.driver(&r.d);
        r.stream = .{ .d = &r.d, .handle = @ptrFromInt(index + 1) };
        // each rank's buffers at its own addresses
        for (&r.addr, 0..) |*a, q| a.* = 0x1000_0000 * (index + 1) + q * 0x10_0000;
        // a lone window's slot holds one graph: a new key updates it in place
        r.graphs.window.ways = 1;
    }

    fn deinit(r: *Rank) void {
        r.round.clear();
        r.graphs.clear(t.allocator);
        r.actions.deinit(t.allocator);
    }

    fn at(r: *const Rank) usize {
        return @intFromPtr(r.stream.handle);
    }
};

const Lane = struct { seq: u8, rows: u8 = 1 };

/// A scripted command: a decode round, a lone or shared drafted window, a rollback, a prompt chunk (no graph, no
const Step = struct {
    op: enum { decode, window, shared, rollback, prompt, move1 },
    lanes: []const Lane,
};

/// What both ranks exchange in a step: from its lanes and rows only, never from a rank's buffers.
fn tagOf(s: Step) u64 {
    var h = std.hash.Wyhash.init(@intFromEnum(s.op));
    for (s.lanes) |l| h.update(&[_]u8{ l.seq, l.rows });
    return h.final() & ~@as(u64, 0xff);
}

/// The rank's buffers for the step's lanes as one value (the key's moving part, what its exchanges read).
fn bufOf(r: *const Rank, s: Step) u64 {
    var h = std.hash.Wyhash.init(0);
    for (s.lanes) |l| h.update(std.mem.asBytes(&r.addr[l.seq]));
    return h.final();
}

fn shapeOf(s: Step) u64 {
    var h = std.hash.Wyhash.init(1);
    for (s.lanes) |l| h.update(&[_]u8{l.rows});
    return h.final();
}

fn rowsOf(s: Step) u32 {
    var n: u32 = 0;
    for (s.lanes) |l| n += l.rows;
    return n;
}

/// The step's pass on rank `r`: its key, the action (decided at rank 0, taken at rank 1), then the pass from a graph
fn runPass(r: *Rank, s: Step) !void {
    const pass: Pass = .{ .stream = r.at(), .tag = tagOf(s), .buf = bufOf(r, s) };
    const ls = &r.lock;
    switch (s.op) {
        .decode => {
            try r.round.begin(t.allocator, .round);
            for (s.lanes) |l| {
                try r.round.word(l.seq);
                try r.round.word(r.addr[l.seq]);
            }
            const a = try lockstep.pick(ls, .round, &r.round, .{});
            try r.actions.append(t.allocator, a);
            try ls.go();
            if (!try r.round.apply(a, r.stream, pass)) try pass.run();
        },
        .window => {
            const key: wg.Key = .{ .rows = rowsOf(s), .shape = shapeOf(s), .moving = pass.buf };
            const a = try lockstep.pick(ls, .window, &r.graphs.window, .{ t.allocator, key });
            try r.actions.append(t.allocator, a);
            try ls.go();
            try r.graphs.window.apply(t.allocator, r.stream, a, key, pass);
        },
        .shared => {
            const key: wg.SharedKey = .{ .lanes = @intCast(s.lanes.len), .rows = rowsOf(s), .attn = false, .shape = shapeOf(s), .moving = pass.buf };
            const a = try lockstep.pick(ls, .shared, &r.graphs.shared, .{ t.allocator, key });
            try r.actions.append(t.allocator, a);
            try ls.go();
            try r.graphs.shared.apply(t.allocator, r.stream, a, key, pass);
        },
        .rollback => {
            const key: wg.RollbackKey = .{ .keep = s.lanes[0].rows, .shape = 1, .moving = pass.buf };
            const a = try lockstep.pick(ls, .rollback, &r.graphs.rollback, .{ t.allocator, key });
            try r.actions.append(t.allocator, a);
            try ls.go();
            try r.graphs.rollback.apply(t.allocator, r.stream, a, key, pass);
        },
        .prompt => {
            try ls.go();
            try pass.run();
        },
        .move1 => unreachable,
    }
}

/// The control link: rank 0's frame, as it would go over the wire.
const Wire = struct {
    buf: [frame.max_bytes]u8 = undefined,
    body: usize = 0,
    sent: []const u8 = &.{},
    sends: usize = 0,

    fn send(ctx: *anyopaque, actions: []const Action) anyerror!void {
        const w: *Wire = @ptrCast(@alignCast(ctx));
        w.sent = try frame.withActions(&w.buf, w.body, actions);
        w.sends += 1;
    }
};

fn kindOf(s: Step) frame.Kind {
    return switch (s.op) {
        .decode => .decode,
        .window => .window,
        else => .windows,
    };
}

/// One command on both ranks: rank 0 leads it into the wire, rank 1 follows the frame it reads back.
fn command(r0: *Rank, r1: *Rank, s: Step) !void {
    if (s.op == .move1) {
        r1.addr[s.lanes[0].seq] += 0x8000;
        return;
    }
    if (s.op == .prompt) {
        // a prompt chunk's frame (.forward) carries no actions: both ranks run it eagerly
        try runPass(r0, s);
        try runPass(r1, s);
        return;
    }
    var w: Wire = .{};
    if (s.op != .rollback) {
        var seqs: [8]u64 = undefined;
        var ids: [8][frame.max_rows]u32 = undefined;
        var idss: [8][]const u32 = undefined;
        for (s.lanes, 0..) |l, i| {
            seqs[i] = 100 + @as(u64, l.seq);
            @memset(ids[i][0..l.rows], l.seq);
            idss[i] = ids[i][0..l.rows];
        }
        w.body = (try frame.encode(kindOf(s), seqs[0..s.lanes.len], idss[0..s.lanes.len], null, &.{}, 64, &w.buf)).len;
    }
    r0.lock.lead(.{ .ctx = &w, .call = Wire.send });
    try runPass(r0, s);
    try r0.lock.close();
    try t.expectEqual(@as(usize, 1), w.sends);
    // rank 1: the frame's lanes and the actions behind them
    var acts: [lockstep.max_actions]Action = undefined;
    if (s.op == .rollback) {
        try r1.lock.follow(try frame.actionsOf(w.sent, &acts));
    } else {
        const f = try frame.decode(w.sent, 64);
        try t.expectEqual(kindOf(s), f.kind);
        for (s.lanes, 0..) |l, i| {
            try t.expectEqual(100 + @as(u64, l.seq), f.seqs[i]);
            try t.expectEqual(@as(u32, l.rows), f.rows[i]);
        }
        try r1.lock.follow(f.actionList());
    }
    try runPass(r1, s);
    try r1.lock.close();
}

fn d(seq: u8, rows: u8) Lane {
    return .{ .seq = seq, .rows = rows };
}

const script = [_]Step{
    // two streams decode: plain, captured on rank 0's second sighting, replayed
    .{ .op = .decode, .lanes = &.{ d(1, 1), d(2, 1) } },
    .{ .op = .decode, .lanes = &.{ d(1, 1), d(2, 1) } },
    .{ .op = .decode, .lanes = &.{ d(1, 1), d(2, 1) } },
    // a third stream's prompt in chunks, then it joins
    .{ .op = .prompt, .lanes = &.{d(3, 64)} },
    .{ .op = .prompt, .lanes = &.{d(3, 17)} },
    .{ .op = .decode, .lanes = &.{ d(1, 1), d(2, 1), d(3, 1) } },
    .{ .op = .decode, .lanes = &.{ d(1, 1), d(2, 1), d(3, 1) } },
    .{ .op = .decode, .lanes = &.{ d(1, 1), d(2, 1), d(3, 1) } },
    // drafted windows of varying rows in shared passes, then rollbacks
    .{ .op = .shared, .lanes = &.{ d(1, 4), d(2, 2) } },
    .{ .op = .shared, .lanes = &.{ d(1, 4), d(2, 2) } },
    .{ .op = .shared, .lanes = &.{ d(1, 4), d(2, 2) } },
    .{ .op = .shared, .lanes = &.{ d(1, 3), d(3, 5) } },
    .{ .op = .shared, .lanes = &.{ d(1, 3), d(3, 5) } },
    .{ .op = .rollback, .lanes = &.{d(1, 2)} },
    .{ .op = .rollback, .lanes = &.{d(1, 2)} },
    .{ .op = .rollback, .lanes = &.{d(1, 2)} },
    .{ .op = .rollback, .lanes = &.{d(3, 4)} },
    // a lone window, then at another length (the slot's graph updated in place)
    .{ .op = .window, .lanes = &.{d(2, 5)} },
    .{ .op = .window, .lanes = &.{d(2, 5)} },
    .{ .op = .window, .lanes = &.{d(2, 5)} },
    .{ .op = .window, .lanes = &.{d(4, 5)} },
    .{ .op = .window, .lanes = &.{d(4, 5)} },
    .{ .op = .window, .lanes = &.{d(4, 5)} },
    .{ .op = .window, .lanes = &.{d(4, 5)} },
    .{ .op = .window, .lanes = &.{d(4, 5)} },
    // stream 1 leaves
    .{ .op = .decode, .lanes = &.{ d(2, 1), d(3, 1) } },
    .{ .op = .decode, .lanes = &.{ d(2, 1), d(3, 1) } },
    .{ .op = .decode, .lanes = &.{ d(2, 1), d(3, 1) } },
    // rank 1's buffers for stream 2 move where rank 0's stay: rank 0 replays, rank 1 records again first
    .{ .op = .move1, .lanes = &.{d(2, 1)} },
    .{ .op = .decode, .lanes = &.{ d(2, 1), d(3, 1) } },
    .{ .op = .decode, .lanes = &.{ d(2, 1), d(3, 1) } },
    .{ .op = .window, .lanes = &.{d(2, 5)} },
    .{ .op = .shared, .lanes = &.{ d(1, 4), d(2, 2) } },
    .{ .op = .shared, .lanes = &.{ d(1, 4), d(2, 2) } },
};

const Rig = struct {
    previous: abi.Context,
    fn init() Rig {
        Fake.reset();
        const r: Rig = .{ .previous = cuda.copy_source.current() };
        cuda.copy_source.setCurrent(@ptrFromInt(0x3254));
        return r;
    }
    fn restore(r: Rig) void {
        cuda.copy_source.setCurrent(r.previous);
        Fake.reset();
    }
};

test "rank lockstep: a scripted run gives both ranks the same actions and exchanges, each on its own buffers" {
    const rig = Rig.init();
    defer rig.restore();
    var r0: Rank = undefined;
    var r1: Rank = undefined;
    r0.init(0);
    r1.init(1);
    defer r0.deinit();
    defer r1.deinit();
    for (script) |s| {
        const from = [2]usize{ Fake.ran[1].items.len, Fake.ran[2].items.len };
        try command(&r0, &r1, s);
        if (s.op == .move1) continue;
        // each rank ran the step's exchanges once, in order, each on its own current buffers (never a stale graph)
        for ([2]*Rank{ &r0, &r1 }, 0..) |r, i| {
            const got = Fake.ran[r.at()].items[from[i]..];
            try t.expectEqual(@as(usize, 3), got.len);
            for (got, 0..) |n, j| try t.expectEqual(Node{ .tag = tagOf(s) + j, .buf = bufOf(r, s) }, n);
        }
    }
    // the same exchanges in the same order on both ranks
    try t.expectEqual(Fake.ran[1].items.len, Fake.ran[2].items.len);
    for (Fake.ran[1].items, Fake.ran[2].items) |a, b| try t.expectEqual(a.tag, b.tag);
    // and the same actions: rank 1 took exactly rank 0's
    try t.expectEqualSlices(Action, r0.actions.items, r1.actions.items);
    // graphs ran on both ranks: captured, replayed and updated in place
    for ([2]*Rank{ &r0, &r1 }) |r| {
        try t.expect(r.round.captures >= 2 and r.round.replays >= 2);
        try t.expect(r.graphs.shared.captures >= 2 and r.graphs.shared.replays >= 1);
        try t.expect(r.graphs.rollback.captures >= 1 and r.graphs.rollback.replays >= 1);
        try t.expect(r.graphs.window.captures >= 1 and r.graphs.window.replays >= 1 and r.graphs.window.updates >= 1);
    }
    // rank 1 recorded again where only its own buffers moved (rank 0 replayed there)
    try t.expect(r1.round.captures > r0.round.captures);
    try t.expect(r1.graphs.shared.mended >= 1);
    try t.expectEqual(@as(u64, 0), r0.graphs.window.mended + r0.graphs.shared.mended + r0.graphs.rollback.mended);
}

test "rank lockstep: rank 1 captures where rank 0 says so, though its own policy would have run the pass eagerly" {
    const rig = Rig.init();
    defer rig.restore();
    var r0: Rank = undefined;
    var r1: Rank = undefined;
    r0.init(0);
    r1.init(1);
    defer r0.deinit();
    defer r1.deinit();
    const s: Step = .{ .op = .decode, .lanes = &.{ d(1, 1), d(2, 1) } };
    // rank 0 alone saw this step before (its own sighting; rank 1 never runs the policy)
    try r0.round.begin(t.allocator, .round);
    for (s.lanes) |l| {
        try r0.round.word(l.seq);
        try r0.round.word(r0.addr[l.seq]);
    }
    try t.expectEqual(cuda.step_graph.Op.eager, r0.round.decide().op);
    // rank 1's own policy on its key would run it eagerly (a first sighting; checked on a copy, its cache untouched)
    try r1.round.begin(t.allocator, .round);
    for (s.lanes) |l| {
        try r1.round.word(l.seq);
        try r1.round.word(r1.addr[l.seq]);
    }
    var own = r1.round;
    try t.expectEqual(cuda.step_graph.Op.eager, own.decide().op);
    try command(&r0, &r1, s);
    try t.expectEqual(cuda.step_graph.Op.capture, r1.actions.items[0].op);
    try t.expectEqual(@as(u64, 1), r1.round.captures);
    // a shared pass whose slot rank 0 sighted before: rank 0 captures it at once, rank 1 (never sighted) too
    const sw: Step = .{ .op = .shared, .lanes = &.{d(5, 3)} };
    const w: wg.SharedKey = .{ .lanes = 1, .rows = 3, .attn = false, .shape = shapeOf(sw), .moving = 0 };
    try r0.graphs.shared.seen.put(t.allocator, wg.slotOf(w), {});
    try t.expectEqual(cuda.step_graph.Op.eager, (try r1.graphs.shared.decide(t.allocator, w)).op);
    try command(&r0, &r1, sw);
    try t.expectEqual(cuda.step_graph.Op.capture, r1.actions.items[1].op);
    try t.expectEqual(@as(u64, 1), r1.graphs.shared.captures);
    try t.expectEqual(@as(u64, 1), r0.graphs.shared.captures);
    try t.expectEqual(Fake.ran[1].items.len, Fake.ran[2].items.len);
}

test "rank lockstep: rank 1 refuses an action for another cache, a missing or leftover action, and one outside a command" {
    var r1: Rank = undefined;
    r1.init(1);
    defer r1.deinit();
    const key: wg.Key = .{ .rows = 1, .shape = 1, .moving = 1 };
    // outside a command: rank 1 never decides
    try t.expectError(error.BadRankFrame, lockstep.pick(&r1.lock, .window, &r1.graphs.window, .{ t.allocator, key }));
    try r1.lock.follow(&.{.{ .cache = @backingInt(lockstep.Which.round), .op = .replay, .slot = 1 }});
    try t.expectError(error.BadRankFrame, lockstep.pick(&r1.lock, .window, &r1.graphs.window, .{ t.allocator, key }));
    try t.expectError(error.BadRankFrame, r1.lock.close());
    try r1.lock.follow(&.{});
    try t.expectError(error.BadRankFrame, lockstep.pick(&r1.lock, .window, &r1.graphs.window, .{ t.allocator, key }));
    // rank 0: no action after its frame went out
    var r0: Rank = undefined;
    r0.init(0);
    defer r0.deinit();
    var w: Wire = .{};
    r0.lock.lead(.{ .ctx = &w, .call = Wire.send });
    try r0.lock.go();
    try t.expectError(error.BadRankFrame, lockstep.pick(&r0.lock, .window, &r0.graphs.window, .{ t.allocator, key }));
    try r0.lock.close();
    try t.expectEqual(@as(usize, 1), w.sends);
    // one GPU (no lockstep): the cache's own policy, as before
    try t.expectEqual(cuda.step_graph.Op.eager, (try lockstep.pick(null, .window, &r0.graphs.window, .{ t.allocator, key })).op);
}
