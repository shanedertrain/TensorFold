//! CUDA graph cache for TP2 overlapped prefill halves (`cuda_tp2_halves.zig`): eliminates eager PCIe pushbuffer stalls.
const std = @import("std");
const cuda = @import("cuda");

/// Sentinel `pos0` when a half is past `wt.dense_keys` and 32-aligned so sparse chunks replay across positions.
pub const sparse_pos_tag: u32 = std.math.maxInt(u32) - 1;

/// Every host value baked into a captured TP2 halves pass (solo `chunk` or paired `forwardPair`).
pub const Key = struct {
    is_pair: bool,
    na: u32,
    nb: u32,
    pos0_a: u32,
    pos0_b: u32,
    cap_a: u32,
    cap_b: u32,
    pieces_a: u64,
    pieces_b: u64,
    sc_a_h: u64,
    sc_b_h: u64,
    sc_cap: u32,
    scores: u64,
    model_a: u64,
    model_b: u64,
    fitq_gen: u64,
    logits_a: u8,
    logits_b: u8,
    taps_a_out: u64,
    taps_a_skip: u32,
    taps_b_out: u64,
    taps_b_skip: u32,
    side_stream: u64,

    /// Topology-only key (buffer pointers zeroed) so same-shape passes update an existing exec in place.
    pub fn slotOf(k: Key) Key {
        var s = k;
        s.pieces_a = 0;
        s.pieces_b = 0;
        s.sc_a_h = 0;
        s.sc_b_h = 0;
        s.scores = 0;
        s.model_a = 0;
        s.model_b = 0;
        s.fitq_gen = 0;
        s.taps_a_out = @intFromBool(k.taps_a_out != 0);
        s.taps_b_out = @intFromBool(k.taps_b_out != 0);
        s.side_stream = 0;
        return s;
    }

    /// True when this graph will replay many times across chunks (keep its own cache slot instead of updating a peer).
    pub fn keepResident(k: Key) bool {
        if (k.pos0_a != sparse_pos_tag and k.pos0_b != sparse_pos_tag) return false;
        return !k.is_pair or (k.logits_a == 0 and k.logits_b == 0);
    }
};

/// Fixed-capacity LRU cache of uploaded CUDA-graph executables for TP2 prefill halves.
pub const Cache = struct {
    pub const base_cap: usize = 8;
    pub const sparse_cap: usize = 16;
    pub const cap: usize = base_cap + sparse_cap;
    const Entry = struct { key: Key, exec: cuda.graph.Exec, used: u64 };
    entries: [cap]?Entry = @splat(null),
    tick: u64 = 0,
    captures: u64 = 0,
    replays: u64 = 0,
    updates: u64 = 0,
    off: bool = false,

    /// Partitioned bank: `[0..base_cap)` for dense/one-shot chunks, `[base_cap..cap)` for sparse multi-chunk replay.
    fn bankRange(key: Key) struct { lo: usize, hi: usize } {
        if (key.keepResident()) return .{ .lo = base_cap, .hi = cap };
        return .{ .lo = 0, .hi = base_cap };
    }

    pub fn hasFreeSlot(c: *const Cache, key: Key) bool {
        const r = bankRange(key);
        for (c.entries[r.lo..r.hi]) |slot| if (slot == null) return true;
        return false;
    }

    pub fn lookup(c: *Cache, key: Key) ?*const cuda.graph.Exec {
        const r = bankRange(key);
        for (c.entries[r.lo..r.hi]) |*slot| if (slot.*) |*e| if (std.meta.eql(e.key, key)) {
            c.tick += 1;
            e.used = c.tick;
            return &e.exec;
        };
        return null;
    }

    fn lookupSlot(c: *Cache, key: Key) ?*Entry {
        const r = bankRange(key);
        const want = key.slotOf();
        var best: ?*Entry = null;
        for (c.entries[r.lo..r.hi]) |*slot| if (slot.*) |*e| if (std.meta.eql(e.key.slotOf(), want)) {
            if (best == null or e.used < best.?.used) best = e;
        };
        return best;
    }

    pub fn put(c: *Cache, key: Key, exec: cuda.graph.Exec) void {
        const r = bankRange(key);
        c.tick += 1;
        var victim: usize = r.lo;
        var oldest: u64 = std.math.maxInt(u64);
        for (c.entries[r.lo..r.hi], r.lo..) |*slot, i| {
            if (slot.* == null) {
                slot.* = .{ .key = key, .exec = exec, .used = c.tick };
                return;
            }
            if (slot.*.?.used < oldest) {
                oldest = slot.*.?.used;
                victim = i;
            }
        }
        c.entries[victim].?.exec.deinit();
        c.entries[victim] = .{ .key = key, .exec = exec, .used = c.tick };
    }

    pub fn clear(c: *Cache) void {
        for (&c.entries) |*slot| if (slot.*) |*e| {
            e.exec.deinit();
            slot.* = null;
        };
    }

    /// Replay a cached uploaded halves graph, or capture + upload + launch on first sighting (eager on error).
    pub fn run(c: *Cache, stream: cuda.Stream, key: Key, body: anytype) !void {
        if (c.off) return body.run();
        if (c.lookup(key)) |exec| {
            c.replays += 1;
            return exec.launchOn(stream);
        }
        var graph = record(stream, body) catch |err| {
            std.log.warn("flashnext TP2 halves graph off: capture failed ({s}), eager from here", .{@errorName(err)});
            c.off = true;
            return body.run();
        };
        defer graph.deinit();
        // Keep multi-chunk sparse graphs in distinct slots; update one-shot chunks in place.
        if (!key.keepResident() or !c.hasFreeSlot(key)) if (c.lookupSlot(key)) |ent| {
            const ok = if (ent.exec.update(graph)) |res| res == .success else |_| false;
            if (ok) {
                c.tick += 1;
                ent.key = key;
                ent.used = c.tick;
                c.updates += 1;
                return ent.exec.launchOn(stream);
            }
        };
        var exec = graph.instantiate() catch |err| {
            std.log.warn("flashnext TP2 halves graph off: instantiate failed ({s}), eager from here", .{@errorName(err)});
            c.off = true;
            return body.run();
        };
        exec.upload(stream) catch |err| {
            exec.deinit();
            std.log.warn("flashnext TP2 halves graph off: upload failed ({s}), eager from here", .{@errorName(err)});
            c.off = true;
            return body.run();
        };
        c.put(key, exec);
        c.captures += 1;
        if (c.captures == 1) std.log.info("flashnext TP2: halves CUDA graph active ({s} {d}+{d} rows)", .{ if (key.is_pair) "pair" else "solo", key.na, key.nb });
        return c.lookup(key).?.launchOn(stream);
    }
};

fn record(stream: cuda.Stream, body: anytype) !cuda.graph.Graph {
    try cuda.graph.beginCapture(stream, .thread_local);
    body.run() catch |err| {
        if (cuda.graph.endCapture(stream)) |g| {
            var discarded = g;
            discarded.deinit();
        } else |_| {}
        return err;
    };
    return cuda.graph.endCapture(stream);
}

test "TP2 halves graph key distinguishes mode, row counts, positions, and tap skips" {
    const t = std.testing;
    const base: Key = .{
        .is_pair = false,
        .na = 1376,
        .nb = 1388,
        .pos0_a = 0,
        .pos0_b = 1376,
        .cap_a = 4096,
        .cap_b = 4096,
        .pieces_a = 0x1111,
        .pieces_b = 0x1111,
        .sc_a_h = 0x2000,
        .sc_b_h = 0x3000,
        .sc_cap = 2764,
        .scores = 0x4000,
        .model_a = 0x5000,
        .model_b = 0x5000,
        .fitq_gen = 1,
        .logits_a = 0,
        .logits_b = 1,
        .taps_a_out = 0x6000,
        .taps_a_skip = 0,
        .taps_b_out = 0x7000,
        .taps_b_skip = 0,
        .side_stream = 0x8000,
    };
    var k2 = base;
    try t.expect(std.meta.eql(base, k2));
    k2.is_pair = true;
    try t.expect(!std.meta.eql(base, k2));
    k2 = base;
    k2.taps_a_skip = 716;
    try t.expect(!std.meta.eql(base, k2));
    k2 = base;
    k2.pos0_b = 1408;
    try t.expect(!std.meta.eql(base, k2));
    var sp = base;
    sp.pos0_a = sparse_pos_tag;
    sp.pos0_b = sparse_pos_tag;
    try t.expect(!std.meta.eql(base, sp));
    try t.expectEqual(sp.slotOf(), sp.slotOf());
    try t.expect(!base.keepResident());
    try t.expect(sp.keepResident());
    sp.is_pair = true;
    try t.expect(!sp.keepResident()); // logits_b == 1 (final chunk of a pair: update in place)
    sp.logits_b = 0;
    try t.expect(sp.keepResident()); // interior sparse pair chunk: keep resident
    const c: Cache = .{};
    try t.expect(c.hasFreeSlot(base));
    try t.expect(c.hasFreeSlot(sp));
    try t.expectEqual(@as(usize, 0), Cache.bankRange(base).lo);
    try t.expectEqual(Cache.base_cap, Cache.bankRange(base).hi);
    try t.expectEqual(Cache.base_cap, Cache.bankRange(sp).lo);
    try t.expectEqual(Cache.cap, Cache.bankRange(sp).hi);
}
