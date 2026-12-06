//! FITQ table rows as bf16 bits, the CPU reader's values (core.fitq.decode) rounded once; exact BF16 rows copied.

const std = @import("std");
const core = @import("core");

const Record = core.fitq.Record;
const decode = core.fitq.decode;
const bits = core.bf16_round.bits;

/// The widest row a gather decodes on its own stack (the embedding's 2,560; an n-gram head's 160).
pub const max_width: usize = 4096;

/// A record whose rows read as bf16: int8row, packedrow, or exact BF16 [rows, width] (caller logs a
pub fn check(r: *const Record) !void {
    switch (r.kind) {
        .int8row, .packedrow => {},
        .exact => if (r.dtype != .bf16) return error.UnsupportedFitqRows,
        .@"packed", .plain8, .signs => return error.UnsupportedFitqRows,
    }
    if (r.rank != 2 or r.shape[1] == 0 or r.shape[1] > max_width) return error.UnexpectedTensor;
}

/// Rows lo..hi of a checked record into `out` [(hi - lo) * width], each value as bf16 bits.
pub fn rows(r: *const Record, lo: usize, hi: usize, out: []u16) void {
    const d = r.shape[1];
    std.debug.assert(hi <= r.shape[0] and out.len >= (hi - lo) * d);
    if (r.kind == .exact) {
        const src = r.parts.data[lo * d * 2 ..][0 .. (hi - lo) * d * 2];
        for (out[0 .. (hi - lo) * d], 0..) |*o, i| o.* = std.mem.readInt(u16, src[2 * i ..][0..2], .little);
        return;
    }
    var q: [max_width]u8 = undefined;
    var w: [max_width]f32 = undefined;
    for (lo..hi) |row| {
        decode.rows(r, row, row + 1, q[0..d], w[0..d]);
        for (out[(row - lo) * d ..][0..d], w[0..d]) |*o, v| o.* = bits(v);
    }
}

/// A table record's stored form for the startup log: `exact bf16`, `int8row`, `packedrow CODE`.
pub fn label(r: *const Record, buf: []u8) []const u8 {
    return (switch (r.kind) {
        .exact => if (r.dtype) |t| std.fmt.bufPrint(buf, "exact {t}", .{t}) else std.fmt.bufPrint(buf, "exact", .{}),
        .packedrow => if (r.code) |c| std.fmt.bufPrint(buf, "{t} {s}", .{ r.kind, c.name() }) else std.fmt.bufPrint(buf, "{t}", .{r.kind}),
        else => std.fmt.bufPrint(buf, "{t}", .{r.kind}),
    }) catch "?";
}

/// The startup log's token-table line: the form the file stores (a FITQ `label`, or the safetensors form) and the
pub fn tokenTableLine(buf: []u8, stored: []const u8, rows_n: usize, width: usize, held: []const u8) []const u8 {
    return std.fmt.bufPrint(buf, "flashnext: token table (embedding) [{d}, {d}]: stored {s}, held on the card as {s}", .{ rows_n, width, stored, held }) catch "flashnext: token table (embedding)";
}

/// The startup log's n-gram table line: shard 0's stored form, and how many shards store another form.
pub fn ngramTableLine(buf: []u8, stored: []const u8, shards: usize, rows_n: usize, width: usize, others: usize) []const u8 {
    return (if (others == 0)
        std.fmt.bufPrint(buf, "flashnext: n-gram table: {d} shards, stored {s} [{d}, {d}] in all", .{ shards, stored, rows_n, width })
    else
        std.fmt.bufPrint(buf, "flashnext: n-gram table: {d} shards, stored {s} [{d}, {d}]; {d} shard(s) of another form", .{ shards, stored, rows_n, width, others })) catch "flashnext: n-gram table";
}

fn record(kind: core.fitq.Kind, rows_n: usize, d: usize, parts: core.fitq.Parts) Record {
    var shape: [core.safetensors.max_rank]usize = @splat(1);
    shape[0] = rows_n;
    shape[1] = d;
    return .{ .name = "t", .kind = kind, .layer = -1, .role = "test", .rank = 2, .shape = shape, .parts = parts };
}

fn scales(buf: []u8) void {
    for (0..buf.len / 2) |i| std.mem.writeInt(u16, buf[2 * i ..][0..2], @intCast(0x2C00 + i * 37 % 1024), .little);
}

test "Flash Next FITQ rows: int8row = fp16 scale x (u - 128) rounded once to bf16, the kernels' expandRows" {
    var u: [5 * 48]u8 = undefined;
    for (&u, 0..) |*v, i| v.* = @intCast((i * 97 + 13) % 256);
    var s: [10]u8 = undefined;
    scales(&s);
    const r = record(.int8row, 5, 48, .{ .u8 = &u, .scale = &s });
    try check(&r);
    var out: [5 * 48]u16 = undefined;
    rows(&r, 0, 5, &out);
    for (0..5) |row| for (0..48) |c| {
        const scale: f32 = @floatCast(@as(f16, @bitCast(std.mem.readInt(u16, s[2 * row ..][0..2], .little))));
        const want = bits(scale * @as(f32, @floatFromInt(@as(i32, u[row * 48 + c]) - 128)));
        try std.testing.expectEqual(want, out[row * 48 + c]);
    };
    var one: [48]u16 = undefined;
    rows(&r, 3, 4, &one);
    try std.testing.expectEqualSlices(u16, out[3 * 48 ..][0..48], &one);
}

test "Flash Next FITQ rows: int8row and packedrow rows = the CPU reader's table decode, row for row" {
    const d = 160;
    var six: [3 * d * 3 / 4]u8 = undefined;
    for (&six, 0..) |*v, i| v.* = @intCast((i * 131 + 7) % 256);
    var s: [6]u8 = undefined;
    scales(&s);
    var streams: [3 * d / 2]u8 = undefined;
    for (&streams, 0..) |*v, i| v.* = @intCast((i * 61 + 29) % 256);
    var p4 = record(.packedrow, 3, d, .{ .streams = &streams, .scale = &s });
    p4.code = .t4;
    p4.unit = 0.12177113443613052;
    var eight: [3 * d]u8 = undefined;
    for (&eight, 0..) |*b, i| b.* = @intCast((i * 7 + 13) & 255);
    for ([_]Record{ record(.int8row, 3, d, .{ .u8 = &eight, .scale = &s }), p4 }) |r| {
        try check(&r);
        var q: [3 * d]u8 = undefined;
        var w: [3 * d]f32 = undefined;
        decode.rows(&r, 0, 3, &q, &w);
        for (0..3) |row| {
            var out: [d]u16 = undefined;
            rows(&r, row, row + 1, &out);
            for (out, w[row * d ..][0..d]) |o, v| try std.testing.expectEqual(bits(v), o);
        }
    }
}

test "Flash Next FITQ rows: exact BF16 rows are the record's bytes; a matrix kind or another dtype is refused" {
    var data: [4 * 8 * 2]u8 = undefined;
    for (&data, 0..) |*v, i| v.* = @intCast(i * 7 % 256);
    var r = record(.exact, 4, 8, .{ .data = &data });
    r.dtype = .bf16;
    try check(&r);
    var out: [8]u16 = undefined;
    rows(&r, 2, 3, &out);
    try std.testing.expectEqualSlices(u8, data[2 * 16 ..][0..16], std.mem.sliceAsBytes(&out));
    r.dtype = .f16;
    try std.testing.expectError(error.UnsupportedFitqRows, check(&r));
    for ([_]core.fitq.Kind{ .@"packed", .plain8, .signs }) |kind| {
        const m = record(kind, 4, 8, .{});
        try std.testing.expectError(error.UnsupportedFitqRows, check(&m));
    }
    const wide = record(.int8row, 1, max_width + 16, .{});
    try std.testing.expectError(error.UnexpectedTensor, check(&wide));
}

test "Flash Next FITQ rows: the startup lines name the token table's and n-gram table's stored kinds and the card's form" {
    var buf: [64]u8 = undefined;
    var line: [200]u8 = undefined;
    var exact = record(.exact, 248320, 2560, .{});
    exact.dtype = .bf16;
    try std.testing.expectEqualStrings("flashnext: token table (embedding) [248320, 2560]: stored exact bf16, held on the card as bf16", tokenTableLine(&line, label(&exact, &buf), 248320, 2560, "bf16"));
    const i8r = record(.int8row, 248320, 2560, .{});
    try std.testing.expectEqualStrings("flashnext: token table (embedding) [248320, 2560]: stored int8row, held on the card as int8row", tokenTableLine(&line, label(&i8r, &buf), 248320, 2560, "int8row"));
    var p4 = record(.packedrow, 4, 32, .{});
    p4.code = .t4;
    try std.testing.expectEqualStrings("packedrow t4", label(&p4, &buf));
    var pr = record(.packedrow, 4, 32, .{});
    pr.code = .t6;
    try std.testing.expectEqualStrings("packedrow t6", label(&pr, &buf));
    try std.testing.expectEqualStrings("flashnext: n-gram table: 128 shards, stored int8row [320001536, 160] in all", ngramTableLine(&line, label(&i8r, &buf), 128, 320001536, 160, 0));
    try std.testing.expectEqualStrings("flashnext: n-gram table: 4 shards, stored int8row [2208, 4]; 1 shard(s) of another form", ngramTableLine(&line, "int8row", 4, 2208, 4, 1));
}
