//! Host tests of the score command's wire: requests, plans, row statistics, replies and the served files' identity.
const std = @import("std");
const t = std.testing;
const wire = @import("qwen35_score_wire.zig");
const topk = @import("qwen35_score_topk.zig");

fn bf(x: f32) u16 {
    return @intCast(@as(u32, @bitCast(x)) >> 16);
}

test "score wire: a request parses with its id, hints ignored" {
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const p = wire.parse(arena.allocator(), "{\"id\":\"s17\",\"fitq_hints\":{\"x\":1},\"items\":[{\"ids\":[5,6,7],\"spans\":[[0,1],[2,3]],\"want\":[[1,2],[3,4]],\"fitq_hints\":{\"head\":\"mask\"}}]}");
    try t.expect(p.why == null);
    try t.expectEqualStrings("s17", p.id.string);
    try t.expectEqual(@as(usize, 1), p.items.len);
    try t.expectEqualSlices(u32, &.{ 5, 6, 7 }, p.items[0].ids);
    try t.expectEqual([2]u32{ 2, 3 }, p.items[0].spans[1]);
    try t.expectEqualSlices(u32, &.{ 3, 4 }, p.items[0].want[1]);
}

test "score wire: an item's topk parses, absent is none, a negative one is malformed" {
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const p = wire.parse(a, "{\"id\":1,\"items\":[{\"ids\":[5,6],\"spans\":[[0,1]],\"want\":[[1]],\"topk\":64},{\"ids\":[5],\"spans\":[],\"want\":[]}]}");
    try t.expect(p.why == null);
    try t.expectEqual(@as(u32, 64), p.items[0].topk);
    try t.expectEqual(@as(u32, 0), p.items[1].topk);
    try t.expect(wire.parse(a, "{\"id\":1,\"items\":[{\"ids\":[5],\"spans\":[],\"want\":[],\"topk\":-1}]}").why != null);
    try t.expect(wire.parse(a, "{\"id\":1,\"items\":[{\"ids\":[5],\"spans\":[],\"want\":[],\"topk\":6.5}]}").why != null);
}

test "score wire: checks refuse a topk past the most or past the vocabulary" {
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const ids = [_]u32{ 1, 2 };
    const w1 = [_][]const u32{&.{0}};
    const at = struct {
        fn item(i: []const u32, w: []const []const u32, k: u32) [1]wire.Item {
            return .{.{ .ids = i, .spans = &.{.{ 0, 1 }}, .want = w, .topk = k }};
        }
    }.item;
    try t.expect(try wire.check(a, &at(&ids, &w1, 256), 248320, 8) == null);
    const most = (try wire.check(a, &at(&ids, &w1, 257), 248320, 8)).?;
    try t.expectEqualStrings("item 0: topk 257 past the most, 256", most);
    try t.expect(try wire.check(a, &at(&ids, &w1, 10), 10, 8) == null);
    try t.expect(try wire.check(a, &at(&ids, &w1, 11), 10, 8) != null); // more best ids than the vocabulary holds
}

test "score wire: shares split a forward's rows evenly, then hand what is over to the lanes in order" {
    var out: [4]usize = undefined;
    wire.shares(&.{ 100, 100, 100, 100 }, 64, 128, &out);
    try t.expectEqualSlices(usize, &.{ 32, 32, 32, 32 }, &out);
    wire.shares(&.{ 3, 100, 0, 100 }, 64, 128, &out);
    try t.expectEqualSlices(usize, &.{ 3, 64, 0, 61 }, &out);
    wire.shares(&.{ 0, 500, 0, 0 }, 64, 128, &out);
    try t.expectEqualSlices(usize, &.{ 0, 64, 0, 0 }, &out);
    wire.shares(&.{ 0, 0, 0, 0 }, 64, 128, &out);
    try t.expectEqualSlices(usize, &.{ 0, 0, 0, 0 }, &out);
    var sixteen: [16]usize = undefined;
    var left: [16]usize = @splat(1000);
    wire.shares(&left, 64, 128, &sixteen);
    for (sixteen) |n| try t.expectEqual(@as(usize, 8), n);
    left[0] = 2;
    wire.shares(&left, 64, 128, &sixteen);
    try t.expectEqual(@as(usize, 2), sixteen[0]);
    try t.expectEqual(@as(usize, 14), sixteen[1]); // the 6 rows over go to the first lane that can take them
    var sum: usize = 0;
    for (sixteen) |n| sum += n;
    try t.expectEqual(@as(usize, 128), sum);
}

test "score wire: malformed requests keep their id, non-JSON has none" {
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const bad = wire.parse(a, "{\"id\":7,\"items\":[{\"ids\":[-1],\"spans\":[],\"want\":[]}]}");
    try t.expect(bad.why != null);
    try t.expectEqual(@as(i64, 7), bad.id.integer);
    const missing = wire.parse(a, "{\"id\":\"x\"}");
    try t.expect(missing.why != null);
    const junk = wire.parse(a, "not json");
    try t.expect(junk.why != null);
    try t.expect(junk.id == .null);
}

test "score wire: checks refuse spans, want rows, ids and positions past the context" {
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const ids = [_]u32{ 1, 2, 3, 4 };
    const w2 = [_][]const u32{ &.{ 0, 1 }, &.{ 2, 3 } };
    const ok = [_]wire.Item{.{ .ids = &ids, .spans = &.{ .{ 1, 2 }, .{ 3, 4 } }, .want = &w2 }};
    try t.expect(try wire.check(a, &ok, 10, 4) == null);
    try t.expect(try wire.check(a, &ok, 10, 3) != null); // scores position 3: four positions fed
    try t.expect(try wire.check(a, &ok, 4, 4) != null); // id 4 outside a vocabulary of 4
    const past = [_]wire.Item{.{ .ids = &ids, .spans = &.{.{ 3, 5 }}, .want = &w2 }};
    try t.expect(try wire.check(a, &past, 10, 8) != null);
    const backwards = [_]wire.Item{.{ .ids = &ids, .spans = &.{.{ 2, 1 }}, .want = &.{} }};
    try t.expect(try wire.check(a, &backwards, 10, 8) != null);
    const short = [_]wire.Item{.{ .ids = &ids, .spans = &.{.{ 0, 3 }}, .want = &w2 }};
    try t.expect(try wire.check(a, &short, 10, 8) != null);
    const ragged = [_]wire.Item{.{ .ids = &ids, .spans = &.{.{ 0, 2 }}, .want = &.{ &.{1}, &.{ 1, 2 } } }};
    try t.expect(try wire.check(a, &ragged, 10, 8) != null);
    const empty = [_]wire.Item{.{ .ids = &ids, .spans = &.{ .{ 2, 2 }, .{ 9, 9 } }, .want = &.{} }};
    try t.expect(try wire.check(a, &empty, 10, 8) != null); // [9, 9) lies past the ids
    const none = [_]wire.Item{.{ .ids = &ids, .spans = &.{.{ 2, 2 }}, .want = &.{} }};
    try t.expect(try wire.check(a, &none, 10, 1) == null);
}

test "score wire: slots sort by position, plans chunk the prefix and long gaps" {
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const s = try wire.slots(a, &.{ .{ 10, 12 }, .{ 3, 5 }, .{ 40, 41 }, .{ 11, 12 } });
    const want = [_]wire.Slot{ .{ .pos = 3, .at = 2 }, .{ .pos = 4, .at = 3 }, .{ .pos = 10, .at = 0 }, .{ .pos = 11, .at = 1 }, .{ .pos = 11, .at = 5 }, .{ .pos = 40, .at = 4 } };
    try t.expectEqualSlices(wire.Slot, &want, s);
    const p = try wire.plan(a, s, 8);
    const segs = [_]wire.Seg{
        .{ .start = 0, .end = 3, .record = false },
        .{ .start = 3, .end = 12, .record = true }, // a gap of 5 rides in the windows
        .{ .start = 12, .end = 40, .record = false }, // a gap of 28 goes through prompt chunks
        .{ .start = 40, .end = 41, .record = true },
    };
    try t.expectEqualSlices(wire.Seg, &segs, p);
    const from0 = try wire.plan(a, try wire.slots(a, &.{.{ 0, 2 }}), 8);
    try t.expectEqualSlices(wire.Seg, &.{.{ .start = 0, .end = 2, .record = true }}, from0);
    try t.expectEqual(@as(usize, 0), (try wire.plan(a, &.{}, 8)).len);
}

test "score wire: argmax takes the lowest id of a tie, logsumexp matches float64 and NaN stays NaN" {
    var rows = try wire.Rows.init(t.allocator);
    defer rows.deinit(t.allocator);
    const xs = [_]f32{ -1.5, 3.25, 0.0, 3.25, -7.0, 0.0, 2.0 };
    var row: [xs.len]u16 = undefined;
    for (&row, xs) |*b, x| b.* = bf(x);
    const st = rows.stats(&row);
    try t.expectEqual(@as(u32, 1), st.argmax);
    var sum: f64 = 0;
    for (xs) |x| sum += @exp(@as(f64, x) - 3.25);
    try t.expectApproxEqAbs(3.25 + @log(sum), st.lse, 1e-12);
    // the histogram resets: the same row again gives the same bits
    try t.expectEqual(st, rows.stats(&row));
    const zeros = [_]u16{ 0x8000, bf(-1), 0x0000 };
    try t.expectEqual(@as(u32, 0), rows.stats(&zeros).argmax); // -0 and +0 tie: the lowest id
    const nan = [_]u16{ bf(1), 0x7fc0, bf(2) };
    const sn = rows.stats(&nan);
    try t.expect(std.math.isNan(sn.lse));
    try t.expectEqual(@as(u32, 2), sn.argmax);
    const ninf = [_]u16{ bf(-std.math.inf(f32)), bf(-std.math.inf(f32)) };
    try t.expectEqual(-std.math.inf(f64), rows.stats(&ninf).lse);
}

test "score wire: replies carry little-endian float32 base64, lp = z - lse" {
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var o = try wire.Out.init(a, 1, 2, 0);
    const row = [_]u16{ bf(1.0), bf(-2.5), bf(0.5) };
    o.put(0, &row, &.{ 0, 1 }, .{ .argmax = 0, .lse = 1.0 }, null);
    try t.expectEqualSlices(f32, &.{ 1.0, -2.5 }, o.z);
    try t.expectEqualSlices(f32, &.{ 0.0, -3.5 }, o.lp);
    var out: std.Io.Writer.Allocating = .init(a);
    try wire.writeReply(&out.writer, .{ .string = "s1" }, &.{o});
    try t.expectEqualStrings("{\"id\":\"s1\",\"items\":[{\"n\":1,\"argmax\":[0],\"lse\":\"AACAPw==\",\"lp\":\"AAAAAAAAYMA=\",\"z\":\"AACAPwAAIMA=\"}]}\n", out.written());
    out.clearRetainingCapacity();
    const empty = try wire.Out.init(a, 0, 0, 0);
    try wire.writeReply(&out.writer, .{ .integer = 3 }, &.{empty});
    try t.expectEqualStrings("{\"id\":3,\"items\":[{\"n\":0,\"argmax\":[],\"lse\":\"\",\"lp\":\"\",\"z\":\"\"}]}\n", out.written());
    out.clearRetainingCapacity();
    try wire.writeError(&out.writer, .{ .string = "s\"1" }, "item 0: too long");
    try t.expectEqualStrings("{\"id\":\"s\\\"1\",\"error\":\"item 0: too long\"}\n", out.written());
}

test "score wire: a reply's best ids are uint32 base64, their lp = logit - lse, after z" {
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var o = try wire.Out.init(a, 1, 1, 2);
    const row = [_]u16{ bf(1.0), bf(-2.5), bf(0.5) };
    var ids: [3]u32 = undefined;
    var vals: [3]f32 = undefined;
    topk.best(&row, &ids, &vals);
    o.put(0, &row, &.{1}, .{ .argmax = 0, .lse = 1.0 }, .{ .ids = &ids, .vals = &vals });
    try t.expectEqualSlices(u32, &.{ 0, 2 }, o.top_ids);
    try t.expectEqualSlices(f32, &.{ 0.0, -0.5 }, o.top_lp);
    var out: std.Io.Writer.Allocating = .init(a);
    try wire.writeReply(&out.writer, .{ .string = "s2" }, &.{o});
    try t.expectEqualStrings("{\"id\":\"s2\",\"items\":[{\"n\":1,\"argmax\":[0],\"lse\":\"AACAPw==\",\"lp\":\"AABgwA==\",\"z\":\"AAAgwA==\",\"topk\":2,\"top_ids\":\"AAAAAAIAAAA=\",\"top_lp\":\"AAAAAAAAAL8=\"}]}\n", out.written());
}

test "score wire: the hello names the protocol, engine, file and capabilities" {
    var out: std.Io.Writer.Allocating = .init(t.allocator);
    defer out.deinit();
    const served: wire.Served = .{ .path = "m/model.fitq", .bytes = 3, .sha256 = @splat('a') };
    try wire.writeHello(&out.writer, .{ .version = "1.2.2", .commit = null, .build = "b", .served = served, .vocab = 248320, .lanes = 16 });
    const a64: [64]u8 = @splat('a');
    const want = "{\"protocol\":\"fitq-engine-score/1\",\"engine\":{\"name\":\"tensorfold\",\"version\":\"1.2.2\",\"commit\":null,\"build\":\"b\"},\"file\":{\"path\":\"m/model.fitq\",\"sha256\":\"" ++ a64 ++ "\",\"bytes\":3},\"logits_dtype\":\"bf16\",\"vocab\":248320,\"caps\":{\"score\":true,\"logits\":true,\"topk\":true},\"topk_max\":256,\"lanes\":16}\n";
    try t.expectEqualStrings(want, out.written());
}

test "score wire: a folder's identity follows the bench's rule, a FITQ folder's is model.fitq's" {
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const io = t.io;
    try tmp.dir.createDirPath(io, "a");
    try tmp.dir.createDirPath(io, "__pycache__");
    try tmp.dir.createDirPath(io, "sub/__pycache__");
    for ([_][2][]const u8{ .{ "b.txt", "bee" }, .{ "a.b", "x" }, .{ "a/b", "y" }, .{ "config.json", "{}" }, .{ "__pycache__/c.pyc", "z" }, .{ "sub/__pycache__/d.pyc", "w" } }) |f|
        try tmp.dir.writeFile(io, .{ .sub_path = f[0], .data = f[1] });
    const path = try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}", .{tmp.sub_path});
    // Path-component-sorted digest of the same files ("a/b" before "a.b")
    const folder = try wire.served(a, io, path, null);
    try t.expectEqualStrings("1cda0cd999902e99428d224238abb45df35377f225d6e68f7f0871ad77317ab1", &folder.sha256);
    try t.expectEqual(@as(u64, 7), folder.bytes);
    const given = try wire.served(a, io, path, @splat('0'));
    try t.expectEqualSlices(u8, &@as([64]u8, @splat('0')), &given.sha256);
    try t.expectEqual(@as(u64, 7), given.bytes);
    try t.expectEqual(wire.How.given, given.how);
    try tmp.dir.writeFile(io, .{ .sub_path = "model.fitq", .data = "bee" });
    const fitq = try wire.served(a, io, path, null);
    try t.expectEqualStrings("62cb81b5904a262ffaeed02abef36bfc540b09f964b8b0b636662f77ffce6714", &fitq.sha256);
    try t.expect(std.mem.endsWith(u8, fitq.path, "/model.fitq"));
    try t.expectEqual(@as(u64, 3), fitq.bytes);
    try t.expectEqual(wire.How.hashed, fitq.how);
    try t.expectEqualStrings("no model.fitq.sha256", fitq.why);
}

/// model.fitq "bee" and its sidecar `text`, the sidecar's mtime `ahead_ns` past model.fitq's; what served() reports.
fn withSidecar(a: std.mem.Allocator, tmp: *std.testing.TmpDir, text: []const u8, ahead_ns: i96) !wire.Served {
    const io = t.io;
    try tmp.dir.writeFile(io, .{ .sub_path = "model.fitq", .data = "bee" });
    try tmp.dir.writeFile(io, .{ .sub_path = wire.sidecar_name, .data = text });
    const at: i96 = 1_700_000_000 * std.time.ns_per_s;
    try tmp.dir.setTimestamps(io, "model.fitq", .{ .modify_timestamp = .{ .new = .fromNanoseconds(at) } });
    try tmp.dir.setTimestamps(io, wire.sidecar_name, .{ .modify_timestamp = .{ .new = .fromNanoseconds(at + ahead_ns) } });
    return wire.served(a, io, try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}", .{tmp.sub_path}), null);
}

test "score wire: model.fitq.sha256 is read when it is sha256sum's line and no older than model.fitq, else hashed" {
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const bee = "62cb81b5904a262ffaeed02abef36bfc540b09f964b8b0b636662f77ffce6714";
    const other = "abababababababababababababababababababababababababababababababab";
    const upper = "ABABABABABABABABABABABABABABABABABABABABABABABABABABABABABABABAB";
    const not_hex = "zzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzz";
    // sha256sum's own forms: two spaces or " *" (binary), any directory, an uppercase digest read lowercase
    for ([_][]const u8{ other ++ "  model.fitq\n", other ++ " *model.fitq\n", other ++ "  /lab/models/fn/model.fitq\n", upper ++ "  model.fitq" }) |text| {
        for ([_]i96{ 0, std.time.ns_per_s }) |ahead| {
            const s = try withSidecar(a, &tmp, text, ahead);
            try t.expectEqual(wire.How.sidecar, s.how);
            try t.expectEqualStrings(other, &s.sha256); // the sidecar's word, not model.fitq's bytes
            try t.expectEqual(@as(u64, 3), s.bytes);
            var buf: [128]u8 = undefined;
            try t.expectEqualStrings("read from model.fitq.sha256", try wire.origin(&buf, s, 0));
        }
    }
    // a sidecar older than model.fitq (the file rewritten after it): every byte hashed
    const stale = try withSidecar(a, &tmp, other ++ "  model.fitq\n", -1);
    try t.expectEqual(wire.How.hashed, stale.how);
    try t.expectEqualStrings(bee, &stale.sha256);
    try t.expectEqualStrings("model.fitq.sha256 is older than model.fitq", stale.why);
    var buf: [128]u8 = undefined;
    try t.expectEqualStrings("hashed in 2.5 s: model.fitq.sha256 is older than model.fitq", try wire.origin(&buf, stale, 2.5));
    // not sha256sum's line for model.fitq: hashed
    for ([_][]const u8{ "", other, other ++ " model.fitq", other ++ "  model.fitq.part", other ++ "  model.fitq\n" ++ other ++ "  model.fitq\n", not_hex ++ "  model.fitq", other[0..62] ++ "  model.fitq" }) |text| {
        const s = try withSidecar(a, &tmp, text, 0);
        try t.expectEqual(wire.How.hashed, s.how);
        try t.expectEqualStrings(bee, &s.sha256);
        try t.expectEqualStrings("model.fitq.sha256 is not a sha256sum line for model.fitq", s.why);
    }
    // --file-sha256 wins over the sidecar
    const s = try withSidecar(a, &tmp, other ++ "  model.fitq\n", 0);
    try t.expectEqual(wire.How.sidecar, s.how);
    const given = try wire.served(a, t.io, try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}", .{tmp.sub_path}), @splat('1'));
    try t.expectEqual(wire.How.given, given.how);
    try t.expectEqualSlices(u8, &@as([64]u8, @splat('1')), &given.sha256);
}

test "score wire: request lines of any length, the last without a newline" {
    const long: [70000]u8 = @splat('x');
    var r: std.Io.Reader = .fixed("{\"a\":1}\n\n" ++ long ++ "\nlast");
    var lines = wire.Lines.init(t.allocator, &r);
    defer lines.deinit();
    try t.expectEqualStrings("{\"a\":1}", (try lines.next()).?);
    try t.expectEqualStrings("", (try lines.next()).?);
    try t.expectEqualStrings(&long, (try lines.next()).?);
    try t.expectEqualStrings("last", (try lines.next()).?);
    try t.expect(try lines.next() == null);
}
