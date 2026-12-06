//! Tests' FITQ store: records by name with zero parts of the right lengths (untouched pages), no file, no card.
const std = @import("std");
const core = @import("core");
const cuda = @import("cuda");

const Record = core.fitq.Record;
const fq = cuda.fitq;

pub const Store = struct {
    gpa: std.mem.Allocator,
    records: std.StringHashMapUnmanaged(Record) = .empty,
    /// Every part's bytes: page-allocator memory, never read by admission, so a 600 MB head costs no RSS.
    parts: std.ArrayList([]u8) = .empty,
    names: std.ArrayList([]u8) = .empty,

    pub fn deinit(s: *Store) void {
        for (s.parts.items) |p| std.heap.page_allocator.free(p);
        for (s.names.items) |n| s.gpa.free(n);
        s.parts.deinit(s.gpa);
        s.names.deinit(s.gpa);
        s.records.deinit(s.gpa);
    }

    pub fn fitq(_: *const Store) bool {
        return true;
    }

    pub fn record(s: *const Store, name: []const u8) !Record {
        return s.records.get(name) orelse error.MissingTensor;
    }

    fn part(s: *Store, len: usize) ![]const u8 {
        if (len == 0) return &.{};
        const p = try std.heap.page_allocator.alloc(u8, len);
        errdefer std.heap.page_allocator.free(p);
        try s.parts.append(s.gpa, p);
        return p;
    }

    fn own(s: *Store, name: []const u8) ![]const u8 {
        const n = try s.gpa.dupe(u8, name);
        errdefer s.gpa.free(n);
        try s.names.append(s.gpa, n);
        return n;
    }

    pub fn put(s: *Store, r: Record) !void {
        try s.records.put(s.gpa, r.name, r);
    }

    /// A packed (code) or plain8 (null) [n, k] record with `sign` (a signs record of k, block rot_in) when rot_in > 1.
    pub fn matrix(s: *Store, name: []const u8, code: ?core.fitq.Code, n: usize, k: usize, rot_in: usize, rot_out: usize, sign: ?[]const u8) !void {
        const fc: fq.Code = if (code) |c| fq.Code.parse(@tagName(c)).? else .plain8;
        const main = try s.part(fq.fileBytes(fc, @intCast(n), @intCast(k)));
        var r: Record = .{ .name = try s.own(name), .kind = if (code == null) .plain8 else .@"packed", .layer = -1, .role = "", .rank = 2, .shape = .{ n, k, 1, 1, 1 }, .code = code, .unit = if (code == null) 0 else 0.0240801628, .rot_in = rot_in, .rot_out = rot_out, .sign_in = if (sign) |n_| try s.own(n_) else null };
        if (code == null) r.parts.u8 = main else r.parts.streams = main;
        r.parts.s_row = try s.part(2 * n);
        r.parts.out_signs = try s.part(if (rot_out > 1) (n + 31) / 32 * 4 else 0);
        try s.put(r);
        if (sign) |sn| if (s.records.get(sn) == null) try s.signs(sn, k, rot_in);
    }

    pub fn signs(s: *Store, name: []const u8, n: usize, block: usize) !void {
        try s.put(.{ .name = try s.own(name), .kind = .signs, .layer = -1, .role = "", .rank = 1, .shape = .{ n, 1, 1, 1, 1 }, .n = n, .block = block, .parts = .{ .bits = try s.part((n + 31) / 32 * 4) } });
    }

    /// An exact [n, k] bf16 record (norms, in_proj_a / b, block_inject_weight).
    pub fn exact(s: *Store, name: []const u8, n: usize, k: usize) !void {
        try s.put(.{ .name = try s.own(name), .kind = .exact, .layer = -1, .role = "", .rank = 2, .shape = .{ n, k, 1, 1, 1 }, .dtype = .bf16, .parts = .{ .data = try s.part(n * k * 2) } });
    }
};
