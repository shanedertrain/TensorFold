//! Decode step graphs: a step's launches captured once, replayed while every host value its key bakes in holds.
const std = @import("std");
const cuda = @import("cuda");
const wt = @import("cuda_prompt_wt.zig");
const parts = @import("cuda_batch_state.zig");
const step_graph = cuda.step_graph;

/// TF_FLASHNEXT_DECODE_GRAPH as set: 1 on, 0 off, null unset (both ranks hold the same: Identity.decode_graph).
pub fn asked() ?bool {
    // the startup check refused every malformed value already, so a plain default stands here
    return @import("sys").environment.read(?bool, "TF_FLASHNEXT_DECODE_GRAPH", null) catch null;
}

/// Whether undrafted rounds run from step graphs: TF_FLASHNEXT_DECODE_GRAPH=1 on, 0 off, unset on. At two ranks only
pub fn on(ranks: usize, capturable: bool) bool {
    if (ranks > 1 and !capturable) return false;
    return asked() orelse true;
}

/// The setting as both ranks must hold it (Identity.decode_graph): 0 unset, 1 off, 2 on.
pub fn setting() u64 {
    const a = asked() orelse return 0;
    return @as(u64, 1) + @intFromBool(a);
}

test "step graphs: unset on at one rank and at two over a capturable exchange, never over NCCL" {
    if (std.c.getenv("TF_FLASHNEXT_DECODE_GRAPH") != null) return error.SkipZigTest;
    try std.testing.expect(on(1, false) and on(1, true) and !on(2, false) and on(2, true));
    try std.testing.expectEqual(@as(u64, 0), setting());
}

/// The step a key describes: a shared round of undrafted streams.
pub const Kind = enum(u64) { round = 1 };

/// Graphs kept at once (least recently used replaced), and step keys remembered while not yet captured.
pub const slots = step_graph.slots;
/// Sightings a key needs before its capture: two at first, up to `most_need` for a kind whose graphs do not replay.
const least_need = step_graph.least_need;
const most_need = step_graph.most_need;

/// attnRows' chunk count and score tiles (0: no scores launch) over rows ending at key `end` of a `cap`-key cache.
pub fn geometry(end: usize, cap: usize) [2]u64 {
    const chunks = (@min(end, wt.dense_keys) + 511) / 512;
    const ratio = wt.index_ratio;
    if (end / ratio <= wt.index_top) return .{ chunks, 0 };
    const blocks = @min(parts.scoreStride(cap), (end + ratio - 1) / ratio);
    // qsaScores' grid: 256 blocks a CTA with four indexer heads, else 64
    const tile: usize = if (wt.index_heads == 4) 256 else 64;
    return .{ chunks, (blocks + tile - 1) / tile };
}

/// The shared step-graph cache (cuda.step_graph) over Flash Next's step kinds, its lines headed "flashnext".
pub const Cache = step_graph.Cache(Kind, "flashnext");

/// A sequence's caches as the pass reads them and its rows [pos, pos + rows)' attention geometry; id: its identity.
pub fn seq(c: *Cache, id: u64, q: parts.SeqState, pos: usize, rows: usize) !void {
    if (id == 0) return error.UnsupportedRankOperation;
    try c.word(id);
    try caches(c, q, pos, rows);
}

/// seq's words without its identity: the caches' addresses and the rows' attention geometry.
fn caches(c: *Cache, q: parts.SeqState, pos: usize, rows: usize) !void {
    if (q.media != null) return error.UnsupportedRankOperation;
    try c.word(q.cap);
    try c.word(q.scores);
    try c.word(q.pg.pt);
    try c.word(@bitCast(q.pg.ps));
    try c.word(@as(u64, @intCast(q.pg.ptok)));
    try c.word(q.tail.ptr);
    for ([_][]const cuda.DeviceBuffer{ q.conv, q.state, q.kc, q.vc, q.ikc, q.pooled }) |bufs| {
        try c.word(bufs.len);
        for (bufs) |b| try c.word(b.ptr);
    }
    try c.word(rows);
    // a block of att_rows rows at a time, as attnRows takes them
    var r0: usize = 0;
    while (r0 < rows) : (r0 += parts.att_rows) {
        const g = geometry(pos + @min(rows, r0 + parts.att_rows), q.cap);
        try c.word(g[0]);
        try c.word(g[1]);
    }
}

/// A window's kept rows (every layer's and the mixer's addresses), or none.
pub fn keep(c: *Cache, k: ?*const parts.Keep) !void {
    const kp = k orelse return c.word(0);
    try c.word(1);
    for (kp.layers) |lk| try c.fields(lk);
    try c.fields(kp.mixer);
}

/// A shared pass's lane: its sequence (identity `id`), rows, kept rows and the rows its streams and scores go to.
pub fn lane(c: *Cache, id: u64, l: parts.Lane) !void {
    try seq(c, id, l.seq, l.pos, l.rows);
    try keep(c, l.keep);
    try c.word(l.streams);
    try c.word(l.logits);
}

/// A batched pass's chunk as a step: ids, positions and n-gram rows staged outside the graph, its launches inside.
pub fn Chunk(comptime P: type) type {
    return struct {
        p: *P,
        ids: []const u32,
        pos0: usize,

        pub fn prepare(x: @This()) !void {
            try x.p.prestage(x.ids, x.pos0);
        }

        pub fn body(x: @This()) !void {
            x.p.staged = true;
            defer x.p.staged = false;
            // a capture runs before `prepare`: the launches take the attention form the key names (attnLanes)
            x.p.lanes_attn = x.p.attnLanes(x.ids.len);
            try x.p.chunk(x.ids, x.pos0, null);
        }
    };
}

fn testSeq(kc: []cuda.DeviceBuffer, cap: usize) parts.SeqState {
    const S = struct {
        var history: [2]i64 = .{ 0, 0 };
    };
    return .{ .conv = &.{}, .state = &.{}, .kc = kc, .vc = &.{}, .ikc = &.{}, .pooled = &.{}, .tail = undefined, .history = &S.history, .cap = cap, .scores = 7 };
}

fn testKey(c: *Cache, id: u64, q: parts.SeqState, pos: usize, rows: usize) ![]u64 {
    try c.begin(std.testing.allocator, .round);
    var s = q;
    s.tail = .{ .d = undefined, .ptr = 9, .len = 0 };
    try seq(c, id, s, pos, rows);
    return std.testing.allocator.dupe(u64, c.words.items);
}

test "decode graph keys: identity, buffers, attention chunk seams and score tile seams" {
    const t = std.testing;
    var c: Cache = .{};
    defer c.clear();
    var kc = [_]cuda.DeviceBuffer{.{ .d = undefined, .ptr = 100, .len = 0 }};
    const q = testSeq(&kc, 8192);
    const base = try testKey(&c, 1, q, 10, 1);
    defer t.allocator.free(base);
    // another identity, or the same identity on another cache buffer (a pool lane's states swapped): another key
    const other = try testKey(&c, 2, q, 10, 1);
    defer t.allocator.free(other);
    try t.expect(!std.mem.eql(u64, base, other));
    kc[0].ptr = 200;
    const moved = try testKey(&c, 1, q, 10, 1);
    defer t.allocator.free(moved);
    try t.expect(!std.mem.eql(u64, base, moved));
    kc[0].ptr = 100;
    // positions inside one chunk and below the scored keys: the same key
    const later = try testKey(&c, 1, q, 400, 1);
    defer t.allocator.free(later);
    try t.expect(std.mem.eql(u64, base, later));
    // rows ending at 512 keys, then 513: a chunk more
    try t.expectEqual([2]u64{ 1, 0 }, geometry(512, 8192));
    try t.expectEqual([2]u64{ 2, 0 }, geometry(513, 8192));
    // 2,051 keys and on: the dense chunks stop growing; past 2,048 + 4 keys the scores launch starts
    try t.expectEqual(geometry(2051, 8192)[0], geometry(9000, 8192)[0]);
    try t.expectEqual(@as(u64, 0), geometry(2051, 8192)[1]);
    try t.expect(geometry(2052, 8192)[1] > 0);
    // score tiles: 256 blocks (1,024 keys) a tile with four indexer heads
    if (wt.index_heads == 4) {
        try t.expectEqual(@as(u64, 3), geometry(2052, 8192)[1]);
        try t.expectEqual(@as(u64, 3), geometry(3072, 8192)[1]);
        try t.expectEqual(@as(u64, 4), geometry(3073, 8192)[1]);
        try t.expectEqual(@as(u64, 4), geometry(4096, 8192)[1]);
    }
    // a window's rows key their row count
    const window = try testKey(&c, 1, q, 10, 4);
    defer t.allocator.free(window);
    try t.expect(!std.mem.eql(u64, base, window));
    // no identity, no graph
    try c.begin(t.allocator, .round);
    try t.expectError(error.UnsupportedRankOperation, seq(&c, 0, q, 10, 1));
}

test "decode graph keys: a lane's kept rows and outputs" {
    const t = std.testing;
    var c: Cache = .{};
    defer c.clear();
    var kc = [_]cuda.DeviceBuffer{.{ .d = undefined, .ptr = 100, .len = 0 }};
    var q = testSeq(&kc, 4096);
    q.tail = .{ .d = undefined, .ptr = 9, .len = 0 };
    var kp: parts.Keep = .{};
    kp.layers[0].state_out = 5;
    try c.begin(t.allocator, .round);
    try lane(&c, 3, .{ .seq = q, .pos = 20, .rows = 3, .keep = &kp, .streams = 11, .logits = 12 });
    const a = try t.allocator.dupe(u64, c.words.items);
    defer t.allocator.free(a);
    // the spare state swapped in: the same lane writes its end states elsewhere
    kp.layers[0].state_out = 6;
    try c.begin(t.allocator, .round);
    try lane(&c, 3, .{ .seq = q, .pos = 20, .rows = 3, .keep = &kp, .streams = 11, .logits = 12 });
    try t.expect(!std.mem.eql(u64, a, c.words.items));
    try c.begin(t.allocator, .round);
    try lane(&c, 3, .{ .seq = q, .pos = 20, .rows = 3, .streams = 11, .logits = 12 });
    try t.expect(!std.mem.eql(u64, a, c.words.items));
}

test "decode graph step: the captured body takes the attention form its key names, before any prepare" {
    const t = std.testing;
    const P = struct {
        staged: bool = false,
        lanes_attn: bool = false,
        lanes: usize,
        seen: ?bool = null,
        pub fn attnLanes(p: *const @This(), n: usize) bool {
            return p.lanes >= 2 and n <= 16;
        }
        pub fn chunk(p: *@This(), _: []const u32, _: usize, _: ?[]u8) !void {
            try t.expect(p.staged);
            p.seen = p.lanes_attn;
        }
    };
    const ids = [_]u32{ 1, 2, 3 };
    var shared: P = .{ .lanes = 3 };
    try (Chunk(P){ .p = &shared, .ids = &ids, .pos0 = 0 }).body();
    try t.expectEqual(@as(?bool, true), shared.seen);
    try t.expect(!shared.staged);
    var lone: P = .{ .lanes = 1, .lanes_attn = true };
    try (Chunk(P){ .p = &lone, .ids = ids[0..1], .pos0 = 0 }).body();
    try t.expectEqual(@as(?bool, false), lone.seen);
}

test "decode graph cache: a key runs plain until its kind's sighting; a kind whose graphs do not replay waits longer" {
    const t = std.testing;
    var c: Cache = .{};
    defer c.clear();
    try c.begin(t.allocator, .round);
    try c.word(42);
    const hash = std.hash.Wyhash.hash(0, std.mem.sliceAsBytes(c.words.items));
    try t.expect(!c.sighted(hash, 2));
    try t.expect(c.sighted(hash, 2));
    // forgotten once captured: a third sighting would be a replay, or after its graph left, a first sighting again
    try t.expect(!c.sighted(hash, 3));
    try t.expect(!c.sighted(hash, 3));
    try t.expect(c.sighted(hash, 3));
    // a round's graph left after one replay: the kind now needs three sightings; one that replayed often: two again
    const k = @backingInt(Kind.round);
    c.judge(&.{ .kind = k, .replays = 1 });
    try t.expectEqual(@as(u8, 3), c.need[k]);
    c.judge(&.{ .kind = k, .replays = 40 });
    try t.expectEqual(least_need, c.need[k]);
    for (0..20) |_| c.judge(&.{ .kind = k, .replays = 0 });
    try t.expectEqual(most_need, c.need[k]);
    // broken graphs and a kind's sightings outlive a clear
    c.broken = true;
    c.clear();
    try t.expect(c.broken);
    try t.expectEqual(most_need, c.need[k]);
}
