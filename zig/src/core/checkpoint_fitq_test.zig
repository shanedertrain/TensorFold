//! Checkpoint over a FITQ 1.0 folder: dispatch by `model.fitq`, exact records as tensors, records, refusals.

const std = @import("std");
const checkpoint = @import("checkpoint.zig");
const fitq = @import("fitq.zig");
const fixture = @import("fitq_fixture.zig");
const st_fixture = @import("checkpoint_fixture.zig");

const Checkpoint = checkpoint.Checkpoint;

fn dirOf(buf: []u8, tmp: anytype) ![]const u8 {
    return std.fmt.bufPrint(buf, ".zig-cache/tmp/{s}", .{tmp.sub_path});
}

test "FITQ checkpoint: a FITQ folder opens through openModel; exact records are tensors, the rest records" {
    const io = std.testing.io;
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var f = try fixture.standard(a);
    try fixture.folder(a, io, tmp.dir, &f, .{});
    var buf: [96]u8 = undefined;
    var ck = try Checkpoint.openModel(std.testing.allocator, io, try dirOf(&buf, tmp));
    defer ck.close();
    try std.testing.expect(ck.records != null);
    const t = try ck.expect("x.bf16", .bf16, &.{ 2, 3 });
    try std.testing.expectEqualSlices(u8, f.part("x.bf16", "data"), t.bytes);
    try std.testing.expect(ck.has("m.t3") and ck.has("x.bool") and !ck.has("m.none"));
    const r = try ck.record("m.t3");
    try std.testing.expectEqual(fitq.Kind.@"packed", r.kind);
    try std.testing.expectEqualSlices(u8, f.part("m.t3", "streams"), r.parts.streams);
    for ([_][]const u8{ "x.", "s.", "t.", "m.t2", "m.t4", "m.plain8" }) |p| try ck.skip(p);
    try std.testing.expectEqual(@as(usize, 0), ck.unused());
    ck.release();
    try std.testing.expectEqualSlices(u8, f.part("x.bf16", "data"), t.bytes);
    var ahead = ck.prefetch("m.", 2);
    _ = ahead.join();
    try std.testing.expectEqualSlices(u8, f.part("m.t3", "streams"), r.parts.streams);
}

test "FITQ checkpoint: a non-exact record through get is refused naming its kind" {
    const io = std.testing.io;
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var f = try fixture.standard(a);
    try fixture.folder(a, io, tmp.dir, &f, .{});
    var buf: [96]u8 = undefined;
    var why: fitq.Why = .{};
    var ck = try Checkpoint.openModelWhy(std.testing.allocator, io, try dirOf(&buf, tmp), &.{}, &why);
    defer ck.close();
    try std.testing.expectError(error.NotATensor, ck.get("m.plain8"));
    try std.testing.expect(std.mem.indexOf(u8, why.text(), "m.plain8 is a FITQ plain8 record") != null);
    try std.testing.expectError(error.NotATensor, ck.get("s.in32"));
}

test "FITQ checkpoint: model.fitq beside safetensors, and a changed source file, are refused" {
    const io = std.testing.io;
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var f = try fixture.standard(a);
    try fixture.folder(a, io, tmp.dir, &f, .{});
    var buf: [96]u8 = undefined;
    const dir = try dirOf(&buf, tmp);
    var why: fitq.Why = .{};
    try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = "{\"model_type\":\"tesT\"}" });
    try std.testing.expectError(error.SourceFileMismatch, Checkpoint.openModelWhy(std.testing.allocator, io, dir, &.{}, &why));
    try std.testing.expect(std.mem.indexOf(u8, why.text(), "meta.source_files['config.json']") != null);
    try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = "{\"model_type\":\"test\"}" });
    try st_fixture.write(a, io, tmp.dir, "model.safetensors", &.{.{ .name = "w", .shape = &.{4}, .bytes = "abcd" }});
    try std.testing.expectError(error.FitqBesideSafetensors, Checkpoint.openModelWhy(std.testing.allocator, io, dir, &.{}, &why));
    try tmp.dir.deleteFile(io, "model.safetensors");
    var ck = try Checkpoint.openModelWhy(std.testing.allocator, io, dir, &.{}, &why);
    ck.close();
    try tmp.dir.writeFile(io, .{ .sub_path = "model.fitq", .data = try st_fixture.image(a, &.{.{ .name = "w", .shape = &.{4}, .bytes = "abcd" }}) });
    try std.testing.expectError(error.BadMagic, Checkpoint.openModelWhy(std.testing.allocator, io, dir, &.{}, &why));
}

test "FITQ checkpoint: unknown and retired codes are skipped on open and refused when needed; t2..t6 open" {
    const io = std.testing.io;
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const cases = [_]struct { []const u8, ?anyerror, []const u8 }{
        .{ "t2", null, "" },
        .{ "cu_x32", error.UnknownCode, "tensors['m.t2'].code: unknown code type 'cu_x32' (needed)" },
        .{ "sd_es3m", error.UnknownCode, "tensors['m.t2'].code: unknown code type 'sd_es3m' (needed)" },
        .{ "v2_pd0102", error.UnknownCode, "tensors['m.t2'].code: unknown code type 'v2_pd0102' (needed)" },
        .{ "t7", error.UnknownCode, "tensors['m.t2'].code: unknown code type 't7' (needed)" },
        .{ "T2", error.UnknownCode, "tensors['m.t2'].code: unknown code type 'T2' (needed)" },
    };
    for (cases) |c| {
        var tmp = std.testing.tmpDir(.{});
        defer tmp.cleanup();
        var f = try fixture.standard(a);
        try f.set("m.t2", "code", try std.fmt.allocPrint(a, "\"{s}\"", .{c[0]}));
        try fixture.folder(a, io, tmp.dir, &f, .{});
        var buf: [96]u8 = undefined;
        var why: fitq.Why = .{};
        var ck = try Checkpoint.openModelWhy(std.testing.allocator, io, try dirOf(&buf, tmp), &.{}, &why);
        defer ck.close();
        _ = try ck.record("m.t3");
        if (c[1]) |err| {
            try std.testing.expectError(err, ck.record("m.t2"));
            try std.testing.expectEqualStrings(c[2], why.text());
            try std.testing.expectError(err, ck.get("m.t2"));
        } else {
            try std.testing.expectEqual(fitq.Code.t2, (try ck.record("m.t2")).code.?);
        }
    }
}

test "FITQ checkpoint: a safetensors folder opens as before, without records" {
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try st_fixture.write(std.testing.allocator, io, tmp.dir, "model.safetensors", &.{.{ .name = "w", .shape = &.{4}, .bytes = "abcd" }});
    var buf: [96]u8 = undefined;
    const dir = try dirOf(&buf, tmp);
    try std.testing.expect(!try fitq.present(io, dir));
    var ck = try Checkpoint.openModel(std.testing.allocator, io, dir);
    defer ck.close();
    try std.testing.expect(ck.records == null);
    try std.testing.expectEqualSlices(u8, "abcd", (try ck.get("w")).bytes);
    try std.testing.expectEqual(@as(usize, 0), ck.unused());
}

fn setPartial(f: *fixture.Fixture, text: []const u8) void {
    for (f.meta.items) |*x| if (std.mem.eql(u8, x.key, "partial")) {
        x.text = text;
    };
}

test "FITQ checkpoint: a layer-set file (meta.partial) is refused as a model and opens only for a layer check" {
    const io = std.testing.io;
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var f = try fixture.standard(a);
    setPartial(&f, "{\"ends\":true,\"layers\":[0,1,3]}");
    try fixture.folder(a, io, tmp.dir, &f, .{});
    var buf: [96]u8 = undefined;
    const dir = try dirOf(&buf, tmp);
    var why: fitq.Why = .{};
    try std.testing.expectError(error.PartialFitqFile, Checkpoint.openModelWhy(std.testing.allocator, io, dir, &.{}, &why));
    try std.testing.expect(std.mem.indexOf(u8, why.text(), "meta.partial: a layer-set file (3 decoder layers) is not a model") != null);
    try std.testing.expectError(error.PartialFitqFile, Checkpoint.openModelWhy(std.testing.allocator, io, dir, &.{"x."}, &why));
    var ck = try Checkpoint.openLayerCheck(std.testing.allocator, io, dir, &why);
    defer ck.close();
    const p = ck.partial.?;
    try std.testing.expectEqualSlices(usize, &.{ 0, 1, 3 }, p.layers);
    try std.testing.expect(p.ends and p.has(3) and !p.has(2));
    try std.testing.expectEqualSlices(u8, f.part("x.bf16", "data"), (try ck.expect("x.bf16", .bf16, &.{ 2, 3 })).bytes);
}

test "FITQ checkpoint: a complete file opens for a layer check without a layer set" {
    const io = std.testing.io;
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var f = try fixture.standard(a);
    try fixture.folder(a, io, tmp.dir, &f, .{});
    var buf: [96]u8 = undefined;
    var ck = try Checkpoint.openLayerCheck(std.testing.allocator, io, try dirOf(&buf, tmp), null);
    defer ck.close();
    try std.testing.expect(ck.records != null and ck.partial == null);
}

test "FITQ checkpoint: a malformed meta.partial is refused naming the field, for a layer check too" {
    const io = std.testing.io;
    const cases = [_]struct { text: []const u8, field: []const u8 }{
        .{ .text = "true", .field = "meta.partial: not null or an object" },
        .{ .text = "{\"ends\":true}", .field = "meta.partial.layers: missing" },
        .{ .text = "{\"layers\":[]}", .field = "meta.partial.layers: not a non-empty array" },
        .{ .text = "{\"layers\":[-1]}", .field = "meta.partial.layers: not integers" },
        .{ .text = "{\"ends\":1,\"layers\":[0]}", .field = "meta.partial.ends: not a boolean" },
        .{ .text = "{\"layers\":[0],\"more\":1}", .field = "meta.partial: keys other than layers and ends" },
    };
    for (cases) |c| {
        var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
        defer arena.deinit();
        const a = arena.allocator();
        var tmp = std.testing.tmpDir(.{});
        defer tmp.cleanup();
        var f = try fixture.standard(a);
        setPartial(&f, c.text);
        try fixture.folder(a, io, tmp.dir, &f, .{});
        var buf: [96]u8 = undefined;
        var why: fitq.Why = .{};
        try std.testing.expectError(error.BadFieldType, Checkpoint.openLayerCheck(std.testing.allocator, io, try dirOf(&buf, tmp), &why));
        try std.testing.expectEqualStrings(c.field, why.text());
    }
}
