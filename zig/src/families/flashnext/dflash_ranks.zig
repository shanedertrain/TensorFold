//! --tp 2's DFlash2: each rank's 16 best a row over its vocabulary half, merged into one card's 16 best in the order
const std = @import("std");
const df = @import("dflash.zig");
const frame = @import("dflash_frame.zig");
const prompt = @import("cuda_prompt.zig");
const round_frame = @import("cuda_rank_round.zig");
const Session = @import("cuda_rank_engine.zig").Session;
const TOPK = df.TOPK;
const CW = df.CW;

/// Ranks merged at most.
pub const most_ranks = 8;

/// Rank 1's drafter: a ring a sequence (by Seq.rank_id, as rank 0 keeps one a lane), rank 0's calls replayed on them,
pub fn Follower(comptime Tri: type) type {
    return struct {
        const Self = @This();
        gpa: std.mem.Allocator,
        dr: *df.Drafter,
        e: *prompt.Engine,
        tri: Tri,
        parts: ?*@import("cuda_lane_parts.zig").Parts = null,
        slots: std.AutoHashMapUnmanaged(u64, df.Slot) = .empty,

        pub fn deinit(f: *Self) void {
            var it = f.slots.valueIterator();
            while (it.next()) |s| {
                if (f.parts) |p| if (p.on) {
                    p.giveRing(f.gpa, s.takeRing());
                    continue;
                };
                s.deinit();
            }
            f.slots.deinit(f.gpa);
        }

        /// The rank session's hooks over `f` (which must outlive the session's follow loop).
        pub fn hook(f: *Self) Session.DrafterHook {
            return .{ .ctx = f, .round = roundFn, .prompt = promptFn, .prompt_many = promptManyFn, .taps = tapsFn, .created = createdFn, .restored = restoredFn, .dropped = droppedFn };
        }

        fn of(ctx: *anyopaque) *Self {
            return @ptrCast(@alignCast(ctx));
        }

        /// A frame with drafter blocks is one of rank 0's drafter calls (one block pass): replayed lane for lane.
        fn roundFn(ctx: *anyopaque, fr: *const round_frame.Frame, _: []const *prompt.Seq) anyerror!void {
            const f = of(ctx);
            if (fr.drafter.len == 0) return;
            if (fr.count > df.MAX_S) return error.TooManyStreams;
            var lanes: [df.MAX_S]frame.Lane = undefined;
            var slots: [df.MAX_S]*df.Slot = undefined;
            for (0..fr.count) |w| {
                lanes[w] = try frame.unpack(fr.block(w).?);
                slots[w] = f.slots.getPtr(lanes[w].seq) orelse return error.UnknownRankSequence;
            }
            try f.dr.replay(Tri, f.e, f.tri, lanes[0..fr.count], slots[0..fr.count]);
        }

        /// Where a replayed pass's taps go: a window frame's at its first lane's taps row (its lanes' rows follow on,
        fn tapsFn(ctx: *anyopaque, fr: ?*const round_frame.Frame) ?Session.Taps {
            const f = of(ctx);
            const r = fr orelse return f.dr.promptTaps();
            const row = firstRow(r.taps[0..r.count]) orelse return null;
            return .{ .f = f.dr.k.tap, .out = f.dr.taps_step + @as(u64, row) * df.TAP_ROW };
        }

        fn createdFn(ctx: *anyopaque, id: u64, _: *prompt.Seq) anyerror!void {
            const f = of(ctx);
            const gop = try f.slots.getOrPut(f.gpa, id);
            if (gop.found_existing) return error.BadRankFrame;
            const made = if (f.parts) |p|
                if (p.on) blk: {
                    const ring = p.takeRing(f.dr.d, df.ring_bytes) catch |err| {
                        f.slots.removeByPtr(gop.key_ptr);
                        return err;
                    };
                    break :blk df.Slot.initIn(ring);
                } else df.Slot.init(f.dr.d) catch |err| {
                    f.slots.removeByPtr(gop.key_ptr);
                    return err;
                }
            else
                df.Slot.init(f.dr.d) catch |err| {
                    f.slots.removeByPtr(gop.key_ptr);
                    return err;
                };
            gop.value_ptr.* = made;
            f.dr.restart(gop.value_ptr, 0);
        }

        /// A restored sequence's ring starts at its kept state's position, as rank 0's lane's does.
        fn restoredFn(ctx: *anyopaque, id: u64, q: *prompt.Seq) anyerror!void {
            const f = of(ctx);
            const s = f.slots.getPtr(id) orelse return error.UnknownRankSequence;
            f.dr.restart(s, q.fed);
        }

        fn droppedFn(ctx: *anyopaque, id: u64) void {
            const f = of(ctx);
            if (f.slots.fetchRemove(id)) |kv| {
                var s = kv.value;
                if (f.parts) |p| if (p.on) {
                    p.giveRing(f.gpa, s.takeRing());
                    return;
                };
                s.deinit();
            }
        }

        /// A prompt chunk replayed with taps at `row0` of taps_prefill: its rows in the last window join the ring.
        fn promptFn(ctx: *anyopaque, id: u64, _: *prompt.Seq, row0: usize, at: usize, rows: usize, len: usize) anyerror!void {
            const f = of(ctx);
            const s = f.slots.getPtr(id) orelse return error.UnknownRankSequence;
            try f.dr.promptAt(f.e.stream.*, s, row0, at, rows, len);
        }

        /// Batched prompt tap ingest for several streams in one `dr.ingest` call (splits on MAX_S / MAX_CTX).
        fn promptManyFn(ctx: *anyopaque, items: []const Session.PromptItem) anyerror!void {
            const f = of(ctx);
            var runs: [df.MAX_S]df.Run = undefined;
            var nr: usize = 0;
            var nrows: usize = 0;
            for (items) |it| {
                const s = f.slots.getPtr(it.id) orelse return error.UnknownRankSequence;
                const run = (try df.promptRun(s.ring.ptr, f.dr.taps_prefill + it.row0 * df.TAP_ROW, it.at, it.rows, it.len, f.dr.tap_rows)) orelse continue;
                if (nr > 0 and (nr == df.MAX_S or nrows + run.n > df.MAX_CTX)) {
                    try f.dr.ingest(f.e.stream.*, runs[0..nr]);
                    nr = 0;
                    nrows = 0;
                }
                runs[nr] = run;
                nr += 1;
                nrows += run.n;
            }
            if (nr > 0) try f.dr.ingest(f.e.stream.*, runs[0..nr]);
        }
    };
}

/// Batched prompt tap ingest on rank 0 (splits cleanly on MAX_S / MAX_CTX).
pub fn ingestRunsBatched(dr: *df.Drafter, stream: @import("cuda").Stream, runs: []const df.Run) !void {
    var at: usize = 0;
    while (at < runs.len) {
        var cnt: usize = 0;
        var nrows: usize = 0;
        while (at + cnt < runs.len and cnt < df.MAX_S) : (cnt += 1) {
            if (cnt > 0 and nrows + runs[at + cnt].n > df.MAX_CTX) break;
            nrows += runs[at + cnt].n;
        }
        try dr.ingest(stream, runs[at..][0..cnt]);
        at += cnt;
    }
}

/// A window frame's first taps row (the pass's rows start there), or none.
pub fn firstRow(taps: []const u32) ?u32 {
    for (taps) |row| if (row != round_frame.no_taps) return row;
    return null;
}

fn better(a: f32, ia: i32, b: f32, ib: i32) bool {
    return a > b or (a == b and ia < ib);
}

/// One block's best of `v`/`id`, its slot cleared to -inf (df_top16's takeBest: the id stays).
fn take(v: []f32, id: []const i32) struct { v: f32, id: i32 } {
    var bv = -std.math.inf(f32);
    var bi: i32 = std.math.maxInt(i32);
    var bs: ?usize = null;
    for (v, id, 0..) |x, i, j| if (better(x, i, bv, bi)) {
        bv = x;
        bi = i;
        bs = j;
    };
    if (bs) |s| v[s] = -std.math.inf(f32);
    return .{ .v = bv, .id = bi };
}

/// `rows` rows of every rank's 16 best ([world][rows][CW]: 16 ids, then 16 values' bits) into one card's [rows][CW].
pub fn merge(world: usize, rows: usize, all: []const i32, out: []i32) void {
    std.debug.assert(world <= most_ranks and all.len >= world * rows * CW and out.len >= rows * CW);
    for (0..rows) |r| {
        var v: [most_ranks * TOPK]f32 = undefined;
        var id: [most_ranks * TOPK]i32 = undefined;
        const n = world * TOPK;
        for (0..world) |rk| {
            const blk = all[(rk * rows + r) * CW ..][0..CW];
            for (0..TOPK) |j| {
                id[rk * TOPK + j] = blk[j];
                v[rk * TOPK + j] = @bitCast(blk[TOPK + j]);
            }
        }
        for (0..TOPK) |t| {
            const b = take(v[0..n], id[0..n]);
            out[r * CW + t] = b.id;
            out[r * CW + TOPK + t] = @bitCast(b.v);
        }
    }
}

/// The host's df_top16 over one row's `vals` (ids from `offset`): 16 ids, then 16 values' bits, best first.
fn top16(vals: []const f32, offset: i32, out: *[CW]i32) !void {
    const v = try std.testing.allocator.dupe(f32, vals);
    defer std.testing.allocator.free(v);
    const ids = try std.testing.allocator.alloc(i32, vals.len);
    defer std.testing.allocator.free(ids);
    for (ids, 0..) |*x, j| x.* = offset + @as(i32, @intCast(j));
    for (0..TOPK) |t| {
        const b = take(v, ids);
        out[t] = b.id;
        out[TOPK + t] = @bitCast(b.v);
    }
}

test "two ranks' 16 best a half merge into one card's 16 best over the whole vocabulary, ties to the lowest id" {
    const V = 2 * 600;
    const rows = 40;
    var prng = std.Random.DefaultPrng.init(0x6b2);
    const rand = prng.random();
    var vals: [V]f32 = undefined;
    var all: [2 * rows * CW]i32 = undefined;
    var want: [rows * CW]i32 = undefined;
    var got: [rows * CW]i32 = undefined;
    for (0..rows) |r| {
        // few distinct values: ties inside each half and across the halves; some rows lean on one half
        for (&vals, 0..) |*x, j| {
            const lean: f32 = if (r % 3 == 0 and j >= V / 2) 3 else if (r % 3 == 1 and j < V / 2) 3 else 0;
            x.* = @as(f32, @floatFromInt(rand.intRangeAtMost(u8, 0, 12))) + lean;
        }
        if (r == 5) vals[V / 2 + 7] = std.math.nan(f32); // never a candidate
        try top16(&vals, 0, want[r * CW ..][0..CW]);
        for (0..2) |rk| try top16(vals[rk * V / 2 ..][0 .. V / 2], @intCast(rk * V / 2), all[(rk * rows + r) * CW ..][0..CW]);
    }
    merge(2, rows, &all, &got);
    try std.testing.expectEqualSlices(i32, &want, &got);
    // the tie rule: equal values across the halves come out lowest id first
    var tie: [V]f32 = @splat(0);
    tie[V / 2 + 3] = 9;
    tie[4] = 9;
    tie[V / 2] = 9;
    try top16(&tie, 0, want[0..CW]);
    for (0..2) |rk| try top16(tie[rk * V / 2 ..][0 .. V / 2], @intCast(rk * V / 2), all[rk * CW ..][0..CW]);
    merge(2, 1, all[0 .. 2 * CW], got[0..CW]);
    try std.testing.expectEqualSlices(i32, want[0..CW], got[0..CW]);
    try std.testing.expectEqualSlices(i32, &.{ 4, V / 2, V / 2 + 3, 0, 1 }, got[0..5]);
}

test "one rank's merge is its own 16 best unchanged" {
    var row: [CW]i32 = undefined;
    var vals: [300]f32 = undefined;
    for (&vals, 0..) |*x, j| x.* = @floatFromInt((j * 37) % 101);
    try top16(&vals, 0, &row);
    var got: [CW]i32 = undefined;
    merge(1, 1, &row, &got);
    try std.testing.expectEqualSlices(i32, &row, &got);
}

test "rank 1 replays rank 0's drafter call: the same context runs into the same ring positions, the same starts" {
    const taps_step: u64 = 0x40_0000;
    // rank 0's lanes: a fresh one with 2 kept rows, one whose rows were gone (restarts), one with none kept
    var r0: [3]df.Slot = undefined;
    for (&r0, 0..) |*s, i| s.* = .{ .ring = .{ .d = undefined, .ptr = 0x1000 * (i + 1), .len = df.ring_bytes }, .from = 7 };
    r0[0].v_step = 9;
    r0[0].v_row0 = 4;
    r0[0].v_rows = 3;
    r0[0].v_pos0 = 100;
    r0[1].v_step = 8;
    var outs: [3][df.BLOCK - 1]u32 = undefined;
    var probs: [3][df.BLOCK - 1]f64 = undefined;
    const reqs = [_]df.Req{
        .{ .slot = &r0[0], .pos = 102, .n = 2, .anchor = 5, .out = &outs[0], .probs = &probs[0] },
        .{ .slot = &r0[1], .pos = 50, .n = 1, .anchor = 6, .propose = false, .out = &outs[1], .probs = &probs[1] },
        .{ .slot = &r0[2], .pos = 33, .n = 0, .anchor = 7, .out = &outs[2], .probs = &probs[2] },
    };
    var blocks: [3][frame.block_bytes]u8 = undefined;
    for (reqs, &blocks, 0..) |q, *b, i| frame.pack(frame.describe(9, q, @intCast(11 + i)), b);
    // rank 1: its own rings (other addresses), the lanes read back from the frame's blocks
    var r1: [3]df.Slot = undefined;
    for (&r1, 0..) |*s, i| s.* = .{ .ring = .{ .d = undefined, .ptr = 0x9000 * (i + 1), .len = df.ring_bytes } };
    var lanes: [3]frame.Lane = undefined;
    var slots: [3]*df.Slot = undefined;
    for (&lanes, &blocks, &slots, &r1) |*l, *b, *s, *mine| {
        l.* = try frame.unpack(b);
        s.* = mine;
    }
    var runs: [df.MAX_S]df.Run = undefined;
    const got = df.replayRuns(taps_step, &lanes, &slots, &runs);
    try std.testing.expectEqual(@as(usize, 1), got.len);
    // rank 0's own run for lane 0 (Drafter.draft's rule): rows 4.. of taps_step, positions 100..
    try std.testing.expectEqual(df.Run{ .ring = 0x9000, .taps = taps_step + 4 * df.TAP_ROW, .n = 2, .pos0 = 100 }, got[0]);
    // starts as rank 0 leaves them: kept, restarted at its position, untouched
    try std.testing.expectEqual(@as(i64, 7), r1[0].from);
    try std.testing.expectEqual(@as(i64, 50), r1[1].from);
    try std.testing.expectEqual(@as(i64, 7), r1[2].from);
    try std.testing.expectEqual(@as(u64, 12), lanes[1].seq);
    // rank 0's own sort after the frame went out: the same runs (on its rings), and the same proposing lanes in the
    var runs0: [df.MAX_S]df.Run = undefined;
    var active0: [df.MAX_S]df.Req = undefined;
    var lost: u64 = 0;
    const sorted = df.sort(9, taps_step, &reqs, &runs0, &active0, &lost);
    try std.testing.expectEqual(got.len, sorted.runs.len);
    for (got, sorted.runs) |a, b| try std.testing.expect(a.taps == b.taps and a.n == b.n and a.pos0 == b.pos0);
    var staged: usize = 0;
    for (lanes, slots) |l, s| if (l.flags & frame.propose != 0) {
        if (staged == sorted.active.len) return error.TestUnexpectedResult; // rank 1 stages one rank 0 does not
        const q = sorted.active[staged];
        try std.testing.expect(q.anchor == l.anchor and q.pos == l.pos and q.slot.from == s.from);
        staged += 1;
    };
    try std.testing.expectEqual(@as(usize, 2), staged);
    try std.testing.expectEqual(sorted.active.len, staged);
}

test "a replayed window pass's taps start at its first lane with a taps row" {
    const none = round_frame.no_taps;
    try std.testing.expectEqual(@as(?u32, 5), firstRow(&.{ none, 5, 9 }));
    try std.testing.expectEqual(@as(?u32, null), firstRow(&.{ none, none }));
    try std.testing.expectEqual(@as(?u32, null), firstRow(&.{}));
}

test "DF-4 data-parallel stream split covers every stream contiguously with symmetric gather half for S=1..16" {
    for (1..df.MAX_S + 1) |S| {
        const s0 = df.splitStreams(2, 0, S, true);
        const s1 = df.splitStreams(2, 1, S, true);
        if (S == 1) {
            try std.testing.expect(!s0.dp and !s1.dp);
            try std.testing.expectEqual(@as(usize, 0), s0.off);
            try std.testing.expectEqual(@as(usize, 1), s0.count);
        } else {
            try std.testing.expect(s0.dp and s1.dp);
            try std.testing.expectEqual(@as(usize, 0), s0.off);
            try std.testing.expectEqual(s0.count, s1.off);
            try std.testing.expectEqual(S, s0.count + s1.count);
            try std.testing.expectEqual(s0.half, s1.half);
            try std.testing.expectEqual(s0.count, s0.half);
            try std.testing.expect(s0.count >= s1.count and s0.count - s1.count <= 1);
            try std.testing.expect(2 * s0.half <= df.MAX_S);
        }
        // world == 1 or dp_ok == false stays unsplit
        const solo = df.splitStreams(1, 0, S, true);
        try std.testing.expect(!solo.dp and solo.off == 0 and solo.count == S);
        const off = df.splitStreams(2, 1, S, false);
        try std.testing.expect(!off.dp and off.off == 0 and off.count == S);
    }
}

test "DF-5 dflash block graph attention mode and key distinguish every kernel variant" {
    const blk = @import("dflash_block.zig");
    try std.testing.expectEqual(@as(u8, 0), blk.attnMode(false, false, 1, 2000));
    try std.testing.expectEqual(@as(u8, 0), blk.attnMode(false, false, 2, 2000));
    try std.testing.expectEqual(@as(u8, 0), blk.attnMode(false, false, 8, 512));
    try std.testing.expectEqual(@as(u8, 1), blk.attnMode(false, false, 3, 513));
    try std.testing.expectEqual(@as(u8, 2), blk.attnMode(true, false, 1, 16));
    try std.testing.expectEqual(@as(u8, 0), blk.attnMode(false, true, 8, 512));
    try std.testing.expectEqual(@as(u8, 3), blk.attnMode(false, true, 1, 513));
    try std.testing.expectEqual(@as(u8, 3), blk.attnMode(true, true, 8, 513));

    const k0: df.BlockGraphKey = .{ .s = 8, .attn_mode = 0, .dp = true, .gather_mixed = true, .sc_h = 0x100, .sc_mixed = 0x200, .sc_xsm = 0x300 };
    var k1 = k0;
    try std.testing.expect(std.meta.eql(k0, k1));
    k1.attn_mode = 3;
    try std.testing.expect(!std.meta.eql(k0, k1));
    k1 = k0;
    k1.gather_mixed = false;
    try std.testing.expect(!std.meta.eql(k0, k1));
    k1 = k0;
    k1.sc_mixed = 0x400;
    try std.testing.expect(!std.meta.eql(k0, k1));
}
