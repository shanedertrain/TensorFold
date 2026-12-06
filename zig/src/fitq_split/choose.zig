//! Which split a FITQ 1.0 record allows over `world` cards, checked before any cut (cut.zig makes it).
const std = @import("std");
const core = @import("core");
const cut = @import("cut.zig");

const Record = core.fitq.Record;

/// Record shape and rotation block geometry inspected by the split rules.
pub const Geometry = struct {
    n: usize,
    k: usize,
    rot_in: usize = 1,
    rot_out: usize = 1,

    pub fn of(r: Record) Geometry {
        return .{ .n = r.shape[0], .k = r.shape[1], .rot_in = r.rot_in, .rot_out = r.rot_out };
    }

    pub fn rowUnit(g: Geometry) usize {
        return @max(16, g.rot_out);
    }

    pub fn colUnit(g: Geometry) usize {
        return @max(16, g.rot_in);
    }
};

/// Requested split for one record on one rank.
pub const Want = union(enum) {
    copy,
    rows_even: usize,
    rows: []const [2]usize,
    inputs: struct { cols: [2]usize, scale_shared: bool },
};

/// Admitted split for one rank (`cut` null = full record copy).
pub const Choice = struct {
    cut: ?cut.Cut,
    rows: usize,
    cols: usize,
    scale_exchange: bool,
};

fn refuse(name: []const u8, comptime what: []const u8, args: anytype) error{FitqSplit} {
    if (!@import("builtin").is_test) std.log.err("FITQ record {s}: " ++ what, .{name} ++ args);
    return error.FitqSplit;
}

/// Rank `rank`'s share of `total` in whole `unit`s over `world` ranks.
pub fn even(total: usize, unit: usize, world: usize, rank: usize) ?[2]usize {
    if (unit == 0 or world == 0 or rank >= world or total % unit != 0) return null;
    const units = total / unit;
    if (units < world) return null;
    const base = units / world;
    const extra = units % world;
    const lo = rank * base + @min(rank, extra);
    const hi = lo + base + @intFromBool(rank < extra);
    return .{ lo * unit, hi * unit };
}

/// Validate and compute `want` for record `name` (geometry `g`) on `rank` of `world`.
pub fn choose(name: []const u8, g: Geometry, world: usize, rank: usize, want: Want, ranges: *[1][2]usize) !Choice {
    if (world == 0 or rank >= world) return refuse(name, "rank {d} of {d}", .{ rank, world });
    if (g.n == 0 or g.k == 0 or g.n % 16 != 0 or g.k % 16 != 0) return refuse(name, "[{d}, {d}] is not on 16-value tiles", .{ g.n, g.k });
    if (!std.math.isPowerOfTwo(g.rot_in) or !std.math.isPowerOfTwo(g.rot_out) or g.k % g.rot_in != 0 or g.n % g.rot_out != 0)
        return refuse(name, "blocks {d} in, {d} out do not divide [{d}, {d}]", .{ g.rot_in, g.rot_out, g.n, g.k });
    switch (want) {
        .copy => return .{ .cut = null, .rows = g.n, .cols = g.k, .scale_exchange = false },
        .rows_even => |asked| {
            const unit = @max(asked, g.rowUnit());
            if (unit % g.rowUnit() != 0) return refuse(name, "row unit {d} is not whole tiles and output blocks of {d}", .{ asked, g.rowUnit() });
            ranges[0] = even(g.n, unit, world, rank) orelse
                return refuse(name, "{d} rows do not split over {d} ranks in whole units of {d} (output blocks of {d})", .{ g.n, world, unit, g.rot_out });
            return .{ .cut = .{ .rows = ranges[0..1] }, .rows = ranges[0][1] - ranges[0][0], .cols = g.k, .scale_exchange = false };
        },
        .rows => |list| {
            if (list.len == 0) return refuse(name, "no row ranges", .{});
            var n: usize = 0;
            for (list) |rg| {
                if (rg[0] >= rg[1] or rg[1] > g.n) return refuse(name, "rows [{d}, {d}) of {d}", .{ rg[0], rg[1], g.n });
                if (rg[0] % g.rowUnit() != 0 or rg[1] % g.rowUnit() != 0)
                    return refuse(name, "rows [{d}, {d}) leave 16-row tiles or output rotation blocks of {d}", .{ rg[0], rg[1], g.rot_out });
                n += rg[1] - rg[0];
            }
            return .{ .cut = .{ .rows = list }, .rows = n, .cols = g.k, .scale_exchange = false };
        },
        .inputs => |in| {
            const lo = in.cols[0];
            const hi = in.cols[1];
            if (lo >= hi or hi > g.k or lo % 16 != 0 or hi % 16 != 0) return refuse(name, "inputs [{d}, {d}) of {d} leave 16-column tiles", .{ lo, hi, g.k });
            if (lo % g.rot_in != 0 or hi % g.rot_in != 0)
                return refuse(name, "inputs [{d}, {d}) cut input rotation blocks of {d}; convert with --rot-in-max {d}", .{ lo, hi, g.rot_in, cut.blockFor(lo, hi) });
            if (!in.scale_shared)
                return refuse(name, "inputs [{d}, {d}) of {d}: 8-bit activation scale spans full input (SPEC §9.4)", .{ lo, hi, g.k });
            ranges[0] = .{ 0, g.n };
            return .{ .cut = .{ .rows = ranges[0..1], .cols = in.cols }, .rows = g.n, .cols = hi - lo, .scale_exchange = true };
        },
    }
}

const t = std.testing;

test "FITQ split: even shares are whole units and refuse non-dividing shapes" {
    try t.expectEqual([2]usize{ 0, 124160 }, even(248320, 128, 2, 0).?);
    try t.expectEqual([2]usize{ 124160, 248320 }, even(248320, 128, 2, 1).?);
    try t.expect(even(100, 16, 2, 0) == null);
    try t.expect(even(16, 16, 2, 0) == null);
    try t.expect(even(32, 16, 2, 2) == null);
}

test "FITQ split: row and input cuts respect tiles, rotation blocks, and shared scales" {
    var one: [1][2]usize = undefined;
    const qkv: Geometry = .{ .n = 10240, .k = 2560, .rot_in = 512, .rot_out = 128 };
    const r1 = [_][2]usize{ .{ 1024, 2048 }, .{ 3072, 4096 }, .{ 7168, 10240 } };
    const c = try choose("qkv", qkv, 2, 1, .{ .rows = &r1 }, &one);
    try t.expectEqual(@as(usize, 5120), c.rows);
    try t.expect(!c.scale_exchange and c.cut.?.cols == null);
    try t.expectError(error.FitqSplit, choose("a", .{ .n = 48, .k = 2560 }, 2, 0, .{ .rows = &.{.{ 0, 24 }} }, &one));
    try t.expectError(error.FitqSplit, choose("q", qkv, 2, 0, .{ .rows = &.{.{ 0, 64 }} }, &one));
    const head = try choose("lm_head", .{ .n = 248320, .k = 2560, .rot_in = 512 }, 2, 1, .{ .rows_even = 128 }, &one);
    try t.expectEqual([2]usize{ 124160, 248320 }, head.cut.?.rows[0]);
    const o: Geometry = .{ .n = 2560, .k = 6144, .rot_in = 2048 };
    try t.expectError(error.FitqSplit, choose("o_proj", o, 2, 0, .{ .inputs = .{ .cols = .{ 0, 3072 }, .scale_shared = true } }, &one));
    try t.expectEqual(@as(usize, 1024), cut.blockFor(0, 3072));
    const g: Geometry = .{ .n = 2560, .k = 4096, .rot_in = 1024 };
    try t.expectError(error.FitqSplit, choose("down", g, 2, 1, .{ .inputs = .{ .cols = .{ 2048, 4096 }, .scale_shared = false } }, &one));
    const inp = try choose("down", g, 2, 1, .{ .inputs = .{ .cols = .{ 2048, 4096 }, .scale_shared = true } }, &one);
    try t.expect(inp.scale_exchange and inp.cols == 2048);
}
