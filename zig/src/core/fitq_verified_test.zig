//! FITQ verified-once records: written after a full pass, a match skips the check, any change checks in full.
const std = @import("std");
const fitq = @import("fitq.zig");
const fixture = @import("fitq_fixture.zig");
const verified = @import("fitq_verified.zig");
const payload_checks = @import("fitq_payload.zig");

const t = std.testing;
const Io = std.Io;
const persistent = @import("digest_key.zig").persistent;

const Env = struct {
    tmp: t.TmpDir,
    arena: std.heap.ArenaAllocator,
    recs: []const u8,

    fn init() !Env {
        var e: Env = .{ .tmp = t.tmpDir(.{}), .arena = .init(t.allocator), .recs = undefined };
        e.recs = try e.path("recs");
        return e;
    }

    fn deinit(e: *Env) void {
        e.arena.deinit();
        e.tmp.cleanup();
    }

    fn path(e: *Env, name: []const u8) ![]const u8 {
        return std.fmt.allocPrint(e.arena.allocator(), ".zig-cache/tmp/{s}/{s}", .{ e.tmp.sub_path, name });
    }

    fn image(e: *Env, tamper: fixture.Tamper, more: bool) ![]u8 {
        const a = e.arena.allocator();
        var f = try fixture.standard(a);
        if (more) try f.add("x.more", "exact", &.{1024}, &.{.{ .key = "dtype", .text = "\"F32\"" }}, &.{.{ .name = "data", .bytes = try fixture.fill(a, 4096, 21) }});
        return f.image(tamper);
    }

    /// Opens `name` with records in `recs`; whether the contents were checked.
    fn open(e: *Env, name: []const u8, recheck: bool) !bool {
        var why: fitq.Why = .{};
        var file = fitq.File.open(t.allocator, t.io, try e.path(name), .{ .why = &why, .records = .{ .at = .{ .dir = e.recs, .recheck = recheck } } }) catch |err| {
            if (err != error.TensorHashMismatch) std.debug.print("refused: {s}\n", .{why.text()});
            return err;
        };
        defer file.close(t.io);
        return file.checked;
    }

    fn stamp(e: *Env, name: []const u8) !verified.Stamp {
        const file = try e.tmp.dir.openFile(t.io, name, .{});
        defer file.close(t.io);
        var head: [16]u8 = undefined;
        _ = try file.readPositionalAll(t.io, &head, 0);
        const h = std.mem.readInt(u64, head[8..16], .little);
        const bytes = try e.arena.allocator().alloc(u8, @intCast(16 + h));
        _ = try file.readPositionalAll(t.io, bytes, 0);
        return verified.Stamp.of(t.io, file, bytes);
    }

    fn found(e: *Env, name: []const u8) !verified.Found {
        return verified.find(t.io, e.recs, try e.stamp(name));
    }

    fn setMtime(e: *Env, name: []const u8, ns: i128) !void {
        const f = try e.tmp.dir.openFile(t.io, name, .{ .mode = .read_write });
        defer f.close(t.io);
        try f.setTimestamps(t.io, .{ .modify_timestamp = .{ .new = .fromNanoseconds(@intCast(ns)) } });
    }
};

test "FITQ verified-once: a pass writes the record, a match skips, mtime / size / inode / RECHECK check in full" {
    if (!persistent) return error.SkipZigTest;
    var e = try Env.init();
    defer e.deinit();
    try e.tmp.dir.writeFile(t.io, .{ .sub_path = "m.fitq", .data = try e.image(.{}, false) });
    try t.expect((try e.found("m.fitq")) == .none);
    try t.expect(try e.open("m.fitq", false));
    const first = try e.found("m.fitq");
    try t.expect(first == .match);
    try t.expect(!try e.open("m.fitq", false));
    try t.expect(!try e.open("m.fitq", false));

    // touched mtime (same bytes, size and inode): checked in full, then the fresh record skips
    const key = (try e.stamp("m.fitq")).key;
    try e.setMtime("m.fitq", key.mtime + std.time.ns_per_s);
    try t.expect((try e.found("m.fitq")) == .identity);
    try t.expect(try e.open("m.fitq", false));
    try t.expect(!try e.open("m.fitq", false));

    // TENSORFOLD_FITQ_RECHECK=1: in full though the record matches, and the record stays usable
    try t.expect(try e.open("m.fitq", true));
    try t.expect(!try e.open("m.fitq", false));

    // another size and header in place (same inode), its mtime set back to the recorded one
    const before = (try e.stamp("m.fitq")).key;
    try e.tmp.dir.writeFile(t.io, .{ .sub_path = "m.fitq", .data = try e.image(.{}, true) });
    try e.setMtime("m.fitq", before.mtime);
    const grown = (try e.stamp("m.fitq")).key;
    try t.expect(grown.inode == before.inode and grown.mtime == before.mtime and grown.size != before.size);
    try t.expect((try e.found("m.fitq")) == .identity);
    try t.expect(try e.open("m.fitq", false));
    try t.expect(!try e.open("m.fitq", false));

    // the same bytes under a new inode (written beside, renamed over): no record of that inode yet, in full
    try e.tmp.dir.writeFile(t.io, .{ .sub_path = "n.fitq", .data = try e.image(.{}, true) });
    try e.tmp.dir.rename("n.fitq", e.tmp.dir, "m.fitq", t.io);
    try t.expect((try e.stamp("m.fitq")).key.inode != grown.inode);
    try t.expect((try e.found("m.fitq")) == .none);
    try t.expect(try e.open("m.fitq", false));
    try t.expect(!try e.open("m.fitq", false));
}

test "FITQ verified-once: a failed check writes nothing; a corrupt file with another file's record is checked and refused" {
    if (!persistent) return error.SkipZigTest;
    var e = try Env.init();
    defer e.deinit();
    const good = try e.image(.{}, false);
    const bad = try e.image(.{ .flip = .{ "m.t3", "streams", 9 } }, false);
    try t.expectEqual(good.len, bad.len);
    try e.tmp.dir.writeFile(t.io, .{ .sub_path = "bad.fitq", .data = bad });
    try t.expectError(error.TensorHashMismatch, e.open("bad.fitq", false));
    try t.expect((try e.found("bad.fitq")) == .none);

    // a's record copied to b's name: the identity in it is a's, so b checks in full and is refused
    try e.tmp.dir.writeFile(t.io, .{ .sub_path = "a.fitq", .data = good });
    try t.expect(try e.open("a.fitq", false));
    var recs = try Io.Dir.cwd().openDir(t.io, e.recs, .{});
    defer recs.close(t.io);
    var na: [64]u8 = undefined;
    var nb: [64]u8 = undefined;
    var buf: [verified.record_size]u8 = undefined;
    const rec = try recs.readFile(t.io, verified.name(&na, (try e.stamp("a.fitq")).key), &buf);
    try recs.writeFile(t.io, .{ .sub_path = verified.name(&nb, (try e.stamp("bad.fitq")).key), .data = rec });
    try t.expect((try e.found("bad.fitq")) == .identity);
    try t.expectError(error.TensorHashMismatch, e.open("bad.fitq", false));

    // the same in place: a's record matches a, then a's payload is damaged with its mtime restored (ctime moves)
    const key = (try e.stamp("a.fitq")).key;
    try t.io.sleep(.fromMilliseconds(20), .awake);
    try e.tmp.dir.writeFile(t.io, .{ .sub_path = "a.fitq", .data = bad });
    try e.setMtime("a.fitq", key.mtime);
    try t.expect((try e.found("a.fitq")) == .identity);
    try t.expectError(error.TensorHashMismatch, e.open("a.fitq", false));
}

test "FITQ verified-once: a read-only folder keeps its record in the records directory" {
    if (!persistent) return error.SkipZigTest;
    var e = try Env.init();
    defer e.deinit();
    try e.tmp.dir.createDirPath(t.io, "ro");
    try e.tmp.dir.writeFile(t.io, .{ .sub_path = "ro/model.fitq", .data = try e.image(.{}, false) });
    const weights = try e.tmp.dir.openFile(t.io, "ro/model.fitq", .{});
    try weights.setPermissions(t.io, .fromMode(0o444));
    weights.close(t.io);
    var ro = try e.tmp.dir.openDir(t.io, "ro", .{ .iterate = true });
    defer ro.close(t.io);
    try ro.setPermissions(t.io, .fromMode(0o555));
    defer ro.setPermissions(t.io, .fromMode(0o755)) catch {};
    try t.expect(try e.open("ro", false));
    try t.expect((try e.found("ro/model.fitq")) == .match);
    try t.expect(!try e.open("ro", false));
}

test "FITQ verified-once: a record with any other identity field, header or rules version does not match" {
    if (!persistent) return error.SkipZigTest;
    var e = try Env.init();
    defer e.deinit();
    try e.tmp.dir.writeFile(t.io, .{ .sub_path = "m.fitq", .data = try e.image(.{}, false) });
    const s = try e.stamp("m.fitq");
    try verified.write(t.io, e.recs, s, 1_763_337_600 * std.time.ns_per_s);
    try t.expectEqual(@as(i128, 1_763_337_600 * std.time.ns_per_s), (try e.found("m.fitq")).match);
    try t.expect(!try e.open("m.fitq", false));
    inline for (.{ "size", "mtime", "ctime" }) |field| {
        var other = s;
        @field(other.key, field) += 1;
        try verified.write(t.io, e.recs, other, 0);
        try t.expect((try e.found("m.fitq")) == .identity);
        try t.expect(try e.open("m.fitq", false));
    }
    var header = s;
    header.header[0] ^= 1;
    try verified.write(t.io, e.recs, header, 0);
    try t.expect((try e.found("m.fitq")) == .header);
    try t.expect(try e.open("m.fitq", false));
    var rules = s;
    rules.rules += 1;
    try verified.write(t.io, e.recs, rules, 0);
    try t.expect((try e.found("m.fitq")) == .rules);
    try t.expect(try e.open("m.fitq", false));
    // a damaged record (checksum) is unreadable: in full
    var recs = try Io.Dir.cwd().openDir(t.io, e.recs, .{});
    defer recs.close(t.io);
    var nb: [64]u8 = undefined;
    var bytes = verified.encode(s, 0);
    bytes[100] ^= 1;
    try recs.writeFile(t.io, .{ .sub_path = verified.name(&nb, s.key), .data = &bytes });
    try t.expect((try e.found("m.fitq")) == .unreadable);
    try t.expect(try e.open("m.fitq", false));
    // device and inode name the record: a stamp of another device or inode finds none
    inline for (.{ "device", "inode" }) |field| {
        var other = s;
        @field(other.key, field) += 1;
        try t.expect(verified.find(t.io, e.recs, other) == .none);
    }
    var when: [20]u8 = undefined;
    try t.expectEqualStrings("2025-11-17T00:00:00Z", verified.utc(&when, 1_763_337_600 * std.time.ns_per_s));
}

test "FITQ check threads: TENSORFOLD_FITQ_CHECK_THREADS from 1 to the CPU count, else the default (envThreads logs it); RECHECK is 1" {
    try t.expectEqual(@as(?usize, payload_checks.default_threads), payload_checks.threadsOf(null, 112));
    try t.expectEqual(@as(?usize, 24), payload_checks.threadsOf("24", 112));
    try t.expectEqual(@as(?usize, 1), payload_checks.threadsOf("1", 112));
    try t.expectEqual(@as(?usize, 112), payload_checks.threadsOf("500", 112));
    try t.expectEqual(@as(?usize, null), payload_checks.threadsOf("0", 112));
    try t.expectEqual(@as(?usize, null), payload_checks.threadsOf("many", 112));
    try t.expect(verified.recheckOf("1"));
    try t.expect(!verified.recheckOf(null) and !verified.recheckOf("0") and !verified.recheckOf("yes"));
    // more threads than the old cap of six check the same file the same way
    var e = try Env.init();
    defer e.deinit();
    try e.tmp.dir.writeFile(t.io, .{ .sub_path = "m.fitq", .data = try e.image(.{}, false) });
    var file = try fitq.File.open(t.allocator, t.io, try e.path("m.fitq"), .{ .threads = 16 });
    try t.expect(file.checked);
    file.close(t.io);
    try e.tmp.dir.writeFile(t.io, .{ .sub_path = "bad.fitq", .data = try e.image(.{ .flip = .{ "m.t3", "streams", 9 } }, false) });
    var why: fitq.Why = .{};
    try t.expectError(error.TensorHashMismatch, fitq.File.open(t.allocator, t.io, try e.path("bad.fitq"), .{ .threads = 16, .why = &why }));
    try t.expect(std.mem.indexOf(u8, why.text(), "meta.tensor_sha256['m.t3']") != null);
}
