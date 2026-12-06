//! FITQ verified-once records: a file whose payload passed the contents check skips it on later unchanged opens.
const std = @import("std");
const Io = std.Io;
const Sha256 = std.crypto.hash.sha2.Sha256;
const digest_key = @import("digest_key.zig");
const digest_cache = @import("digest_cache.zig");
const payload_checks = @import("fitq_payload.zig");

pub const Key = digest_key.Key;
/// The records' directory under the digest cache's root.
pub const sub_dir = "fitq-verified";
pub const record_size = 160;
const magic = "TFFV0001";

/// Where an open keeps its record, and whether it ignores a matching one.
pub const Place = struct {
    dir: []const u8,
    /// Check in full whatever the record says (TENSORFOLD_FITQ_RECHECK=1); a pass writes a fresh record.
    recheck: bool = false,
};

/// `Options.records` of a FITQ open.
pub const Records = union(enum) {
    /// Check the payload in full on every open; keep no record.
    off,
    /// `<digest cache root>/fitq-verified`; TENSORFOLD_FITQ_RECHECK=1 forces the full check; off without persistence.
    home,
    at: Place,

    pub fn place(r: Records, a: std.mem.Allocator) !?Place {
        if (comptime !digest_key.persistent) return null;
        return switch (r) {
            .off => null,
            .at => |p| p,
            .home => {
                const root = (try digest_cache.environmentRoot(a)) orelse return null;
                defer a.free(root);
                const env = @import("sys").environment.Process.get(.{}, "TENSORFOLD_FITQ_RECHECK");
                return .{ .dir = try std.fs.path.join(a, &.{ root, sub_dir }), .recheck = recheckOf(env) };
            },
        };
    }
};

/// TENSORFOLD_FITQ_RECHECK's text: `1` checks in full; unset, blank, `0` or a refused value uses the record.
pub fn recheckOf(text: ?[]const u8) bool {
    return @import("sys").environment.value(bool, "TENSORFOLD_FITQ_RECHECK", text, false) catch false;
}

/// What a record binds: the open file's identity, its prefix and header bytes' sha256, the contents rules.
pub const Stamp = struct {
    key: Key,
    header: [32]u8,
    rules: u32 = payload_checks.rules_version,

    /// `head`: the file's first 16 + H bytes (prefix and header, padding included).
    pub fn of(io: Io, file: Io.File, head: []const u8) !Stamp {
        var h: [32]u8 = undefined;
        Sha256.hash(head, &h, .{});
        return .{ .key = try Key.of(file, io), .header = h };
    }
};

/// A record's state for a stamp; `match` holds when the payload was verified (Unix ns).
pub const Found = union(enum) {
    none,
    unreadable,
    identity,
    header,
    rules,
    match: i128,

    /// Why a record does not let the open skip (null: it does).
    pub fn why(f: Found) ?[]const u8 {
        return switch (f) {
            .none => "none yet",
            .unreadable => "unreadable or corrupt",
            .identity => "the file changed since (device, inode, size, mtime or ctime)",
            .header => "another header",
            .rules => "older payload rules",
            .match => null,
        };
    }
};

/// The record's file name for `key`: one a file (device, inode), so a rewrite in place replaces it.
pub fn name(buf: *[64]u8, key: Key) []const u8 {
    return std.fmt.bufPrint(buf, "{x:0>16}-{x:0>32}.rec", .{ key.device, key.inode }) catch unreachable;
}

pub fn encode(stamp: Stamp, verified_ns: i128) [record_size]u8 {
    var b: [record_size]u8 = @splat(0);
    @memcpy(b[0..8], magic);
    std.mem.writeInt(u32, b[8..12], stamp.rules, .little);
    std.mem.writeInt(u64, b[16..24], stamp.key.device, .little);
    std.mem.writeInt(u128, b[24..40], stamp.key.inode, .little);
    std.mem.writeInt(u64, b[40..48], stamp.key.size, .little);
    std.mem.writeInt(i128, b[48..64], stamp.key.mtime, .little);
    std.mem.writeInt(i128, b[64..80], stamp.key.ctime, .little);
    @memcpy(b[80..112], &stamp.header);
    std.mem.writeInt(i128, b[112..128], verified_ns, .little);
    Sha256.hash(b[0..128], b[128..160], .{});
    return b;
}

/// A record's stamp and verified time; null for a short, foreign or corrupt one.
pub fn decode(b: []const u8) ?struct { stamp: Stamp, verified_ns: i128 } {
    if (b.len != record_size or !std.mem.eql(u8, b[0..8], magic) or !std.mem.allEqual(u8, b[12..16], 0)) return null;
    var sum: [32]u8 = undefined;
    Sha256.hash(b[0..128], &sum, .{});
    if (!std.mem.eql(u8, &sum, b[128..160])) return null;
    return .{
        .stamp = .{
            .key = .{
                .device = std.mem.readInt(u64, b[16..24], .little),
                .inode = std.mem.readInt(u128, b[24..40], .little),
                .size = std.mem.readInt(u64, b[40..48], .little),
                .mtime = std.mem.readInt(i128, b[48..64], .little),
                .ctime = std.mem.readInt(i128, b[64..80], .little),
            },
            .header = b[80..112].*,
            .rules = std.mem.readInt(u32, b[8..12], .little),
        },
        .verified_ns = std.mem.readInt(i128, b[112..128], .little),
    };
}

/// The record in `dir` for `stamp`'s file, against `stamp`.
pub fn find(io: Io, dir: []const u8, stamp: Stamp) Found {
    var d = Io.Dir.cwd().openDir(io, dir, .{}) catch |err| return if (err == error.FileNotFound) .none else .unreadable;
    defer d.close(io);
    var nb: [64]u8 = undefined;
    var buf: [record_size + 1]u8 = undefined;
    const got = d.readFile(io, name(&nb, stamp.key), &buf) catch |err| return if (err == error.FileNotFound) .none else .unreadable;
    const rec = decode(got) orelse return .unreadable;
    if (!rec.stamp.key.equal(stamp.key)) return .identity;
    if (!std.mem.eql(u8, &rec.stamp.header, &stamp.header)) return .header;
    if (rec.stamp.rules != stamp.rules) return .rules;
    return .{ .match = rec.verified_ns };
}

/// Publishes `stamp`'s record in `dir` (created if missing), atomically: a reader sees the old record or the new one.
pub fn write(io: Io, dir: []const u8, stamp: Stamp, verified_ns: i128) !void {
    if (comptime !digest_key.persistent) return;
    try Io.Dir.cwd().createDirPath(io, dir);
    var d = try Io.Dir.cwd().openDir(io, dir, .{});
    defer d.close(io);
    var nb: [64]u8 = undefined;
    const final = name(&nb, stamp.key);
    var pb: [128]u8 = undefined;
    const pending = try std.fmt.bufPrint(&pb, "{s}.{d}.{d}.pending", .{ final, std.c.getpid(), std.Thread.getCurrentId() });
    defer d.deleteFile(io, pending) catch {};
    {
        const f = try d.createFile(io, pending, .{});
        defer f.close(io);
        const bytes = encode(stamp, verified_ns);
        try f.writePositionalAll(io, &bytes, 0);
    }
    try d.rename(pending, d, final, io);
}

/// After a full check passed: `stamp`'s record unless the file changed meanwhile; a failed write is only logged.
pub fn keep(io: Io, dir: []const u8, stamp: Stamp, file: Io.File, path: []const u8) void {
    const now = Key.of(file, io) catch |err| return std.log.warn("fitq: payload record {s} not written (no file identity: {t})", .{ path, err });
    if (!now.equal(stamp.key)) return std.log.warn("fitq: payload record {s} not written: the file changed while it was checked", .{path});
    write(io, dir, stamp, Io.Clock.real.now(io).nanoseconds) catch |err|
        return std.log.warn("fitq: payload record {s} not written ({t}); the next open checks in full", .{ path, err });
    std.log.info("fitq: payload record {s} written", .{path});
}

/// `ns` (Unix) as `YYYY-MM-DDTHH:MM:SSZ`.
pub fn utc(buf: *[20]u8, ns: i128) []const u8 {
    const es: std.time.epoch.EpochSeconds = .{ .secs = @intCast(@max(@divFloor(ns, std.time.ns_per_s), 0)) };
    const yd = es.getEpochDay().calculateYearDay();
    const md = yd.calculateMonthDay();
    const ds = es.getDaySeconds();
    return std.fmt.bufPrint(buf, "{d:0>4}-{d:0>2}-{d:0>2}T{d:0>2}:{d:0>2}:{d:0>2}Z", .{
        yd.year, md.month.numeric(), @as(u8, md.day_index) + 1, ds.getHoursIntoDay(), ds.getMinutesIntoHour(), ds.getSecondsIntoMinute(),
    }) catch unreachable;
}
