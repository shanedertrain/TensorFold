//! The Flash-Next score tool's host side without a GPU: arguments and refusals, the lanes plan, reply bytes.
const std = @import("std");
const wire = @import("qwen35_score_wire.zig");
const topk = @import("qwen35_score_topk.zig");
const plan = @import("flashnext_score_plan.zig");
const t = std.testing;

test "score args: the defaults, every option, and each malformed line refused" {
    const o = plan.parseArgs(&.{"m"}, 262144).?;
    try t.expectEqualStrings("m", o.model);
    try t.expectEqual(@as(usize, plan.default_context), o.context);
    try t.expectEqual(@as(usize, plan.lanes_max), o.lanes);
    try t.expect(o.sha == null and !o.self_check and !o.kv8);
    try t.expectEqual(@as(usize, 4096), plan.parseArgs(&.{"m"}, 4096).?.context);
    const hex = "ABCDEF0123456789abcdef0123456789abcdef0123456789abcdef0123456789";
    const all = plan.parseArgs(&.{ "m", "--context", "1000", "--lanes", "3", "--file-sha256", hex, "--self-check" }, 262144).?;
    try t.expectEqual(@as(usize, 1000), all.context);
    try t.expectEqual(@as(usize, 3), all.lanes);
    try t.expect(all.self_check);
    try t.expectEqualStrings("abcdef0123456789abcdef0123456789abcdef0123456789abcdef0123456789", &all.sha.?);
    try t.expect(plan.parseArgs(&.{ "m", "--kv-cache", "fp8" }, 262144).?.kv8);
    try t.expect(!plan.parseArgs(&.{ "m", "--kv-cache", "bf16" }, 262144).?.kv8);
    const tp2 = plan.parseArgs(&.{ "m", "--tp", "2", "--rank", "1", "--device", "1", "--master-port", "19100" }, 262144).?;
    try t.expectEqual(@as(usize, 2), tp2.tp);
    try t.expectEqual(@as(usize, 1), tp2.rank);
    try t.expectEqual(@as(usize, 1), tp2.device);
    try t.expectEqual(@as(u16, 19100), tp2.master_port);
    const bad = [_][]const [:0]const u8{
        &.{},
        &.{"--self-check"},
        &.{ "m", "--lanes", "0" },
        &.{ "m", "--lanes", "17" },
        &.{ "m", "--lanes", "x" },
        &.{ "m", "--lanes" },
        &.{ "m", "--context", "0" },
        &.{ "m", "--context", "262145" },
        &.{ "m", "--context", "-1" },
        &.{ "m", "--file-sha256", "abc" },
        &.{ "m", "--file-sha256", "gggggggggggggggggggggggggggggggggggggggggggggggggggggggggggggggg" },
        &.{ "m", "--topk", "64" },
        &.{ "m", "--tp", "2" },
        &.{ "m", "--kv-cache", "fp4" },
        &.{ "m", "--kv-cache" },
        &.{ "m", "extra" },
    };
    for (bad) |args| try t.expect(plan.parseArgs(args, 262144) == null);
}

test "score refusals: a top-k past 256, a position past the context, ids outside the vocabulary" {
    const a = t.allocator;
    var arena: std.heap.ArenaAllocator = .init(a);
    defer arena.deinit();
    const ra = arena.allocator();
    const want = [_][]const u32{&.{1}};
    const one = [_][2]u32{.{ 1, 2 }};
    const ok: wire.Item = .{ .ids = &.{ 1, 2, 3 }, .spans = &one, .want = &want, .topk = topk.max_k };
    try t.expect(try wire.check(ra, &.{ok}, 248320, 8192) == null);
    var over = ok;
    over.topk = topk.max_k + 1;
    try t.expect(try wire.check(ra, &.{over}, 248320, 8192) != null);
    try t.expect(try wire.check(ra, &.{ok}, 248320, 1) != null);
    var far = ok;
    far.ids = &.{ 1, 248320, 3 };
    try t.expect(try wire.check(ra, &.{far}, 248320, 8192) != null);
}

const vocab = 300;

/// A position's fake logits: a function of the item and position alone, with ties and a NaN now and then.
fn fakeRow(item: usize, pos: usize, row: []u16) void {
    var prng = std.Random.DefaultPrng.init(item * 1_000_003 + pos);
    const rng = prng.random();
    for (row) |*b| b.* = @intCast(@as(u32, @bitCast(@as(f32, @floatFromInt(rng.uintLessThan(u32, 40))) / 4 - 5)) >> 16);
    if (pos % 7 == 3) row[pos % vocab] = 0x7fc0;
}

fn simulate(a: std.mem.Allocator, items: []const wire.Item, lanes_n: usize) ![]wire.Out {
    var tally: plan.Tally = .{};
    return simulateKept(a, items, lanes_n, null, &tally);
}

/// The tool's request loop with fake forwards on `lanes` lanes; checks the plan's limits as it goes.
fn simulateKept(a: std.mem.Allocator, items: []const wire.Item, lanes_n: usize, kept: ?[]plan.Kept, tally: *plan.Tally) ![]wire.Out {
    const outs = try a.alloc(wire.Out, items.len);
    for (items, outs, 0..) |it, *o, i| {
        var n: usize = 0;
        for (it.spans) |sp| n += sp[1] - sp[0];
        o.* = try wire.Out.init(a, n, if (it.want.len > 0) it.want[0].len else 0, it.topk);
        if (kept) |kp| kp[i] = .{ .rows = try a.alloc(plan.Digest, n) };
    }
    var top_ids: [topk.max_k]u32 = undefined;
    var top_vals: [topk.max_k]f32 = undefined;
    const lanes = try a.alloc(?plan.Lane, lanes_n);
    @memset(lanes, null);
    // each item's positions fed so far: every position once, in order, from 0
    const fed = try a.alloc(usize, items.len);
    @memset(fed, 0);
    var p: plan.Plan = .{ .items = items, .lanes = lanes };
    var left: [plan.lanes_max]usize = undefined;
    var take: [plan.lanes_max]usize = undefined;
    var rows = try wire.Rows.init(a);
    var started: usize = 0;
    while (try p.fill(a)) {
        for (lanes) |*slot| {
            const l = &(slot.* orelse continue);
            if (l.fresh) {
                // items come in request order
                try t.expect(l.item >= started);
                started = l.item;
                try t.expectEqual(@as(usize, 0), fed[l.item]);
            }
            l.fresh = false;
            while (l.chunk()) |sg| {
                try t.expectEqual(fed[l.item], sg.start);
                fed[l.item] = sg.end;
                l.passed(sg.end - sg.start);
            }
        }
        const total = p.shares(left[0..lanes_n], take[0..lanes_n]);
        try t.expect(total > 0 and total <= plan.budget);
        const k = p.topkAsked(take[0..lanes_n]);
        const f_rows = try a.alloc(u16, total * vocab);
        const ids = try a.alloc(u32, total * k);
        const vals = try a.alloc(f32, total * k);
        var r0: usize = 0;
        for (lanes, take[0..lanes_n]) |slot, n| if (n > 0) {
            const l = slot.?;
            try t.expect(n <= plan.window);
            try t.expectEqual(fed[l.item], l.at);
            for (0..n) |r| {
                const row = f_rows[(r0 + r) * vocab ..][0..vocab];
                fakeRow(l.item, l.at + r, row);
                topk.best(row, ids[(r0 + r) * k ..][0..k], vals[(r0 + r) * k ..][0..k]);
            }
            fed[l.item] += n;
            r0 += n;
        };
        const f: plan.Forward = .{ .rows = f_rows, .vocab = vocab, .ids = ids, .vals = vals, .k = k };
        r0 = 0;
        for (lanes, take[0..lanes_n]) |*slot, n| if (n > 0) {
            const l = &slot.*.?;
            plan.put(l, &outs[l.item], items[l.item].want, f, r0, n, &rows, if (kept) |kp| .{ .kept = &kp[l.item], .tally = tally, .ids = &top_ids, .vals = &top_vals } else null);
            r0 += n;
        };
    }
    for (items, fed) |it, n| {
        var last: usize = 0;
        for (it.spans) |sp| if (sp[1] > sp[0]) {
            last = @max(last, sp[1]);
        };
        try t.expectEqual(last, n);
    }
    return outs;
}

/// A test request: items of mixed lengths, gaps, overlapping spans, top-k sizes; one item scores nothing.
fn request(a: std.mem.Allocator, n: usize, seed: u64) ![]wire.Item {
    var prng = std.Random.DefaultPrng.init(seed);
    const rng = prng.random();
    const items = try a.alloc(wire.Item, n);
    for (items, 0..) |*it, i| {
        const len = 1 + rng.uintLessThan(usize, 200);
        const ids = try a.alloc(u32, len);
        for (ids) |*x| x.* = rng.uintLessThan(u32, vocab);
        const spans = try a.alloc([2]u32, if (i == 2) 0 else 1 + rng.uintLessThan(usize, 3));
        var count: usize = 0;
        for (spans) |*sp| {
            const s0 = rng.uintLessThan(u32, @intCast(len));
            sp.* = .{ s0, s0 + rng.uintLessThan(u32, @intCast(len - s0 + 1)) };
            count += sp[1] - sp[0];
        }
        const k = rng.uintLessThan(usize, 4);
        const want = try a.alloc([]const u32, count);
        for (want) |*w| {
            const row = try a.alloc(u32, k);
            for (row) |*x| x.* = rng.uintLessThan(u32, vocab);
            w.* = row;
        }
        const tops = [_]u32{ 0, 1, 64, 256 };
        it.* = .{ .ids = ids, .spans = spans, .want = want, .topk = tops[rng.uintLessThan(usize, tops.len)] };
    }
    return items;
}

fn reply(a: std.mem.Allocator, outs: []const wire.Out) ![]const u8 {
    var w: std.Io.Writer.Allocating = .init(a);
    try wire.writeReply(&w.writer, .{ .integer = 7 }, outs);
    return w.written();
}

fn decode(comptime T: type, a: std.mem.Allocator, v: std.json.Value) ![]T {
    const d = std.base64.standard.Decoder;
    const bytes = try a.alloc(u8, try d.calcSizeForSlice(v.string));
    try d.decode(bytes, v.string);
    const out = try a.alloc(T, bytes.len / 4);
    @memcpy(std.mem.sliceAsBytes(out), bytes);
    return out;
}

test "score lanes: every scored row once in order, within the window and budget, the reply the same on 1 to 16 lanes" {
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    for ([_]u64{ 1, 2, 3 }) |seed| {
        const items = try request(a, 21, seed);
        const one = try reply(a, try simulate(a, items, 1));
        for ([_]usize{ 2, 5, 16 }) |n| try t.expectEqualStrings(one, try reply(a, try simulate(a, items, n)));
    }
}

/// Two floats with the same bits (a NaN row's values are NaN, compared as bits).
fn bitEqual(want: f32, got: f32) !void {
    try t.expectEqual(@as(u32, @bitCast(want)), @as(u32, @bitCast(got)));
}

test "score reply: each row's argmax, lse, z, lp and top-k from its own logits, as base64 little-endian arrays" {
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const items = try request(a, 9, 11);
    const text = try reply(a, try simulate(a, items, plan.lanes_max));
    const root = try std.json.parseFromSliceLeaky(std.json.Value, a, text, .{});
    try t.expectEqual(@as(i64, 7), root.object.get("id").?.integer);
    const got = root.object.get("items").?.array.items;
    try t.expectEqual(items.len, got.len);
    var rows = try wire.Rows.init(a);
    const row = try a.alloc(u16, vocab);
    var ids: [topk.max_k]u32 = undefined;
    var vals: [topk.max_k]f32 = undefined;
    for (items, got, 0..) |it, g, i| {
        const o = g.object;
        const lse = try decode(f32, a, o.get("lse").?);
        const z = try decode(f32, a, o.get("z").?);
        const lp = try decode(f32, a, o.get("lp").?);
        const k = if (it.want.len > 0) it.want[0].len else 0;
        try t.expectEqual(@as(i64, @intCast(it.want.len)), o.get("n").?.integer);
        try t.expectEqual(it.topk > 0, o.get("topk") != null);
        var j: usize = 0;
        for (it.spans) |sp| for (sp[0]..sp[1]) |pos| {
            fakeRow(i, pos, row);
            const st = rows.stats(row);
            try t.expectEqual(@as(i64, st.argmax), o.get("argmax").?.array.items[j].integer);
            try bitEqual(@floatCast(st.lse), lse[j]);
            for (it.want[j], 0..) |id, c| {
                try bitEqual(wire.widen(row[id]), z[j * k + c]);
                try bitEqual(@floatCast(@as(f64, wire.widen(row[id])) - st.lse), lp[j * k + c]);
            }
            if (it.topk > 0) {
                const top_ids = try decode(u32, a, o.get("top_ids").?);
                const top_lp = try decode(f32, a, o.get("top_lp").?);
                topk.best(row, ids[0..it.topk], vals[0..it.topk]);
                try t.expectEqualSlices(u32, ids[0..it.topk], top_ids[j * it.topk ..][0..it.topk]);
                for (vals[0..it.topk], top_lp[j * it.topk ..][0..it.topk]) |v, x| try bitEqual(@floatCast(@as(f64, v) - st.lse), x);
            }
            j += 1;
        };
    }
}

test "score self-check: digests of each scored row, the card's top-k against the host's, a changed id or logit caught" {
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const items = try request(a, 9, 5);
    const kept = try a.alloc(plan.Kept, items.len);
    var tally: plan.Tally = .{};
    _ = try simulateKept(a, items, plan.lanes_max, kept, &tally);
    const row = try a.alloc(u16, vocab);
    var rows_topk: usize = 0;
    for (items, kept, 0..) |it, kp, i| {
        var j: usize = 0;
        for (it.spans) |sp| for (sp[0]..sp[1]) |pos| {
            fakeRow(i, pos, row);
            try t.expectEqualSlices(u8, &plan.digest(row), &kp.rows[j]);
            j += 1;
        };
        // the card's top-k is checked once a distinct scored position
        const sorted = try wire.slots(a, it.spans);
        if (it.topk > 0) rows_topk += sorted.len - repeats(sorted);
    }
    try t.expectEqual(rows_topk, tally.top_rows);
    try t.expectEqual(tally.top_rows, tally.top_equal);
    fakeRow(0, 1, row);
    var ids: [64]u32 = undefined;
    var vals: [64]f32 = undefined;
    topk.best(row, &ids, &vals);
    var scratch_ids: [topk.max_k]u32 = undefined;
    var scratch_vals: [topk.max_k]f32 = undefined;
    var planted: plan.Tally = .{};
    var kp: plan.Kept = .{ .rows = &.{} };
    const c: plan.Check = .{ .kept = &kp, .tally = &planted, .ids = &scratch_ids, .vals = &scratch_vals };
    plan.checkTop(row, .{ .ids = &ids, .vals = &vals }, 64, c);
    ids[5] +%= 1;
    plan.checkTop(row, .{ .ids = &ids, .vals = &vals }, 64, c);
    ids[5] -%= 1;
    vals[9] = @bitCast(@as(u32, @bitCast(vals[9])) ^ 1);
    plan.checkTop(row, .{ .ids = &ids, .vals = &vals }, 64, c);
    try t.expectEqual(@as(usize, 3), planted.top_rows);
    try t.expectEqual(@as(usize, 1), planted.top_equal);
}

/// Scored positions asked more than once (sorted slots sharing a position).
fn repeats(sorted: []const wire.Slot) usize {
    if (sorted.len < 2) return 0;
    var n: usize = 0;
    for (sorted[1..], sorted[0 .. sorted.len - 1]) |s, p| n += @intFromBool(s.pos == p.pos);
    return n;
}
