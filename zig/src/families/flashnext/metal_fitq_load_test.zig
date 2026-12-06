const std = @import("std");
const core = struct {
    const fitq = @import("../../core/fitq.zig");
};
const load = @import("metal_fitq_load.zig");

const dir = "zig/tests/fixtures/fitq_golden/";

fn open(path: []const u8, log: *std.Io.Writer) !*load.HostLoad {
    return load.HostLoad.open(std.testing.allocator, std.testing.io, .{ .gpa = std.testing.allocator }, path, .{ .drafting = false }, .{}, log);
}

test "Mac FITQ load: golden FITQ 1.0 drafter copied part for part; packedrow refused" {
    var log: std.Io.Writer.Allocating = .init(std.testing.allocator);
    defer log.deinit();
    const l = try open(dir ++ "drafter.fitq", &log.writer);
    defer l.close(std.testing.allocator, std.testing.io);
    const checked = try load.verify(l, 0);
    var wired: usize = 0;
    for (l.file.records()) |*r| wired += @intFromBool(@import("metal_fitq_place.zig").homeOf(r).wired());
    try std.testing.expectEqual(wired, checked);
    try std.testing.expect(checked > 0);
    var bad_log: std.Io.Writer.Allocating = .init(std.testing.allocator);
    defer bad_log.deinit();
    try std.testing.expectError(error.FitqMacPlacementRefused, open(dir ++ "rows.fitq", &bad_log.writer));
    try std.testing.expect(std.mem.indexOf(u8, bad_log.written(), "REFUSED ") != null);
}

test "Mac FITQ load: a packed t4 or plain8 head's draft rows match its decoded values row for row" {
    var prng = std.Random.DefaultPrng.init(0x4EAD);
    const n = 48;
    const k = 64;
    var streams: [n / 16 * (k / 16) * 32 * 4]u8 = undefined;
    prng.random().bytes(&streams);
    var u8_vals: [n * k]u8 = undefined;
    prng.random().bytes(&u8_vals);
    const s_row: [2 * n]u8 = @splat(0x3C);
    var shape: @FieldType(core.fitq.Record, "shape") = @splat(0);
    shape[0] = n;
    shape[1] = k;
    const heads = [_]core.fitq.Record{
        .{ .name = "lm_head.weight", .kind = .@"packed", .layer = -1, .role = "head", .rank = 2, .shape = shape, .code = .t4, .unit = 1, .parts = .{ .streams = &streams, .s_row = &s_row } },
        .{ .name = "lm_head.weight", .kind = .plain8, .layer = -1, .role = "head", .rank = 2, .shape = shape, .parts = .{ .u8 = &u8_vals, .s_row = &s_row } },
    };
    const ids = [_]u32{ 0, 3, 15, 16, 17, 31, 47 };
    for (&heads) |*h| {
        var all: [n * k]u8 = undefined;
        var wf: [n * k]f32 = undefined;
        core.fitq.decode.rows(h, 0, n, &all, &wf);
        var got: [ids.len * k]u8 = undefined;
        try load.headRows(std.testing.allocator, h, &ids, &got);
        for (ids, 0..) |id, i| try std.testing.expectEqualSlices(u8, all[id * k ..][0..k], got[i * k ..][0..k]);
    }
}

test "Mac FITQ load: int8row rows match between mmap and whole-page SSD reads" {
    var f = try core.fitq.File.open(std.testing.allocator, std.testing.io, dir ++ "ends.fitq", .{});
    defer f.close(std.testing.io);
    const r = for (f.records()) |*rec| {
        if (rec.kind == .int8row) break rec;
    } else return error.TestUnexpectedResult;
    var mapped = try load.Rows.of(r, f.base.data);
    try std.testing.expectEqual(r.shape[1], mapped.code_row);
    const fd = std.c.open(f.base.path, .{ .ACCMODE = .RDONLY }, @as(std.c.mode_t, 0));
    try std.testing.expect(fd >= 0);
    defer _ = std.c.close(fd);
    var staging: [3 * 16384]u8 = undefined;
    var ssd = mapped;
    ssd.source = .{ .ssd = .{ .fd = fd, .staging = &staging } };
    const sa = try std.testing.allocator.alloc(u8, mapped.scale_row);
    defer std.testing.allocator.free(sa);
    const sb = try std.testing.allocator.alloc(u8, mapped.scale_row);
    defer std.testing.allocator.free(sb);
    const ca = try std.testing.allocator.alloc(u8, mapped.code_row);
    defer std.testing.allocator.free(ca);
    const cb = try std.testing.allocator.alloc(u8, mapped.code_row);
    defer std.testing.allocator.free(cb);
    for (0..r.shape[0]) |i| {
        try mapped.read(i, sa, ca);
        try ssd.read(i, sb, cb);
        try std.testing.expectEqualSlices(u8, sa, sb);
        try std.testing.expectEqualSlices(u8, ca, cb);
    }
    try std.testing.expectError(error.RowOutOfRange, mapped.read(r.shape[0], sa, ca));
}

test "Mac FITQ load: --mtp omit disables MTP drafting cleanly even when opt.drafting is true" {
    var log: std.Io.Writer.Allocating = .init(std.testing.allocator);
    defer log.deinit();
    const l = try load.HostLoad.open(std.testing.allocator, std.testing.io, .{ .gpa = std.testing.allocator }, dir ++ "drafter.fitq", .{ .drafting = true }, .{}, &log.writer);
    defer l.close(std.testing.allocator, std.testing.io);
    try std.testing.expect(l.draft_head == null);
    try std.testing.expectEqual(@as(usize, 0), l.draft_ids.len);
    try std.testing.expectEqual(@as(u64, 0), l.plan.draft_head);
}
