//! Host tests for Flash-Next MTP draft vocabulary, draws, masks and copy windows.
const std = @import("std");
const mtp = @import("cuda_mtp.zig");
const wt = @import("cuda_prompt_wt.zig");
const draft_ids = mtp.draft_ids;
const draftIds = mtp.draftIds;
const drawRow = mtp.drawRow;
const drawMasked = mtp.drawMasked;
const drawPick = mtp.drawPick;
const vocab = wt.vocab;
const default_depth = mtp.default_depth;
const max_chain = mtp.max_chain;
const max_rows = mtp.max_rows;
const base_rows = mtp.base_rows;
const sizeWindow = mtp.sizeWindow;
const serveWindow = mtp.serveWindow;
const window = mtp.window;
const bufferRows = mtp.bufferRows;
const windowSweep = mtp.windowSweep;
const round_rows = mtp.round_rows;
const Sampling = mtp.Sampling;
const promote = mtp.promote;
const lanes = @import("lanes");
const argmaxRow = mtp.argmaxRow;
const maskRow = mtp.maskRow;
const bufferWidth = mtp.bufferWidth;
const rowsOk = mtp.rowsOk;
const servedWidth = mtp.servedWidth;
const probeWidths = mtp.probeWidths;

test "the draft vocabulary is 79,591 sorted ids under the vocabulary" {
    const ids = try draftIds(std.testing.allocator);
    defer std.testing.allocator.free(ids);
    try std.testing.expectEqual(@as(usize, 79_591), ids.len);
    for (ids[1..], ids[0 .. ids.len - 1]) |b, a| try std.testing.expect(b > a);
}

test "a keyed draw over the top-k columns is the draw over every column" {
    const gpa = std.testing.allocator;
    var row: [300]u16 = undefined;
    var prng = std.Random.DefaultPrng.init(3);
    for (&row) |*v| v.* = @as(u16, 0x3f00) + prng.random().int(u8); // values near 0.5..1, many ties
    const all = struct {
        fn draw(a: std.mem.Allocator, r: []const u16, position: u64, s: Sampling) !u64 {
            const vals = try a.alloc(f64, r.len);
            defer a.free(vals);
            const ids = try a.alloc(u64, r.len);
            defer a.free(ids);
            for (vals, ids, r, 0..) |*v, *id, b, i| {
                v.* = promote(b);
                id.* = i;
            }
            return lanes.sampling.choose(a, vals, ids, position, s);
        }
    }.draw;
    for (0..64) |position| {
        const s: Sampling = .{ .seed = 11, .temperature = 1.0, .top_k = 20, .top_p = 0.95 };
        try std.testing.expectEqual(try all(gpa, &row, position, s), try drawRow(gpa, &row, null, position, s));
    }
    try std.testing.expectEqual(@as(u32, @intCast(argmaxRow(&row))), try drawRow(gpa, &row, null, 0, null));
}

test "a drawn pick is the row's keyed draw with its probability under the row's log-sum-exp" {
    const gpa = std.testing.allocator;
    var row: [300]u16 = undefined;
    var prng = std.Random.DefaultPrng.init(7);
    for (&row) |*v| v.* = @as(u16, 0x3f00) + prng.random().int(u8);
    var ids: [300]u32 = undefined;
    for (&ids, 0..) |*t, i| t.* = @intCast(3 * i + 1); // a sorted map of columns to tokens, as the draft head's
    var sum: f64 = 0;
    for (row) |b| sum += @exp(@as(f64, promote(b)));
    const lse: f32 = @floatCast(@log(sum));
    for (0..32) |position| {
        const s: Sampling = .{ .seed = 19, .temperature = 1.0, .top_k = 20, .top_p = 0.95 };
        const got = try drawPick(gpa, &row, &ids, lse, position, s);
        try std.testing.expectEqual(try drawRow(gpa, &row, &ids, position, s), got.token);
        const col = (got.token - 1) / 3;
        try std.testing.expectEqual(@exp(@as(f64, promote(row[col])) - @as(f64, lse)), got.prob);
    }
    const best = try drawPick(gpa, &row, &ids, lse, 0, null);
    try std.testing.expectEqual(@as(u32, @intCast(3 * argmaxRow(&row) + 1)), best.token);
    try std.testing.expect(best.prob > 0 and best.prob <= 1);
}

test "a masked row draws only allowed tokens, greedy the best of them" {
    const gpa = std.testing.allocator;
    var prng = std.Random.DefaultPrng.init(5);
    for (0..64) |position| {
        var row: [300]u16 = undefined;
        for (&row) |*v| v.* = @as(u16, 0x3f00) + prng.random().int(u8);
        var bits: [10]u32 = @splat(0); // tokens 0..319: three allowed, the vocabulary's best usually not among them
        const allowed = [_]u32{ 7, @intCast(64 + position), 299 };
        for (allowed) |t| bits[t / 32] |= @as(u32, 1) << @intCast(t % 32);
        var best: u32 = allowed[0];
        for (allowed) |t| if (promote(row[t]) > promote(row[best]) or (promote(row[t]) == promote(row[best]) and t < best)) {
            best = t;
        };
        maskRow(&row, &bits);
        try std.testing.expectEqual(best, try drawRow(gpa, &row, null, position, null));
        const s: Sampling = .{ .seed = 11, .temperature = 1.0, .top_k = 20, .top_p = 0.95 };
        const t = try drawRow(gpa, &row, null, position, s);
        try std.testing.expect(std.mem.indexOfScalar(u32, &allowed, t) != null);
    }
}

test "draft chains fit one verify window while the default stays six" {
    try std.testing.expectEqual(@as(usize, 16), max_chain + 1);
    try std.testing.expectEqual(@as(usize, 48), max_rows);
    try std.testing.expectEqual(@as(usize, 32), base_rows);
    try std.testing.expect(max_chain + 1 <= base_rows and base_rows < max_rows and max_rows <= round_rows);
    try std.testing.expectEqual(@as(usize, 6), default_depth);
    try std.testing.expect(default_depth <= max_chain);
}

test "the served copy window widens only to a width the boot check proved past the shipped rows" {
    // the widest window is the pending-row log's own rows: a wider one overwrites the kept rows its rollback needs
    try std.testing.expectEqual(@as(usize, 48), max_rows);
    defer {
        mtp.served_rows = base_rows;
        mtp.buffer_rows = base_rows;
    }
    // a load whose check runs holds every width the check can prove; with the switch off, the shipped rows
    try std.testing.expectEqual(max_rows, bufferWidth(true));
    try std.testing.expectEqual(base_rows, bufferWidth(false));
    sizeWindow(true);
    const Case = struct { check: bool, proved: ?usize, want: usize };
    for ([_]Case{
        .{ .check = false, .proved = null, .want = base_rows },
        .{ .check = false, .proved = 48, .want = base_rows },
        .{ .check = true, .proved = null, .want = base_rows },
        .{ .check = true, .proved = base_rows, .want = base_rows },
        .{ .check = true, .proved = 40, .want = 40 },
        .{ .check = true, .proved = max_rows, .want = max_rows },
        .{ .check = true, .proved = 8, .want = base_rows },
    }) |c| try std.testing.expectEqual(c.want, servedWidth(c.check, c.proved));
    serveWindow(true, 40);
    try std.testing.expectEqual(@as(usize, 40), window());
    serveWindow(false, 40);
    try std.testing.expectEqual(base_rows, window());
    serveWindow(true, null);
    try std.testing.expectEqual(base_rows, window());
    // no proved width is served past the rows the load's buffers hold
    sizeWindow(false);
    try std.testing.expectEqual(base_rows, servedWidth(true, max_rows));
}

test "the boot check's sweep is served every width a window holds, so its own verify accepts each" {
    defer {
        mtp.served_rows = base_rows;
        mtp.buffer_rows = base_rows;
    }
    // a load whose check runs sizes its buffers for the sweep and serves the shipped width until the sweep ends
    sizeWindow(true);
    serveWindow(false, null);
    try std.testing.expectEqual(base_rows, window());
    try std.testing.expect(rowsOk(1) and rowsOk(base_rows) and !rowsOk(0));
    // there the engine's verify refuses the 33rd row, the deadlock the sweep met
    try std.testing.expect(!rowsOk(base_rows + 1));
    var widths: [max_rows]usize = undefined;
    const n = probeWidths(&widths);
    try std.testing.expectEqual(max_rows, n);
    try std.testing.expectEqual(max_rows, window());
    for (widths[0..n], 0..) |w, i| try std.testing.expectEqual(i + 1, w);
    for (widths[0..n]) |w| try std.testing.expect(rowsOk(w));
    // a sweep that fails afterwards leaves the load at the shipped width, and the guard narrows with it
    serveWindow(true, null);
    try std.testing.expectEqual(base_rows, window());
    try std.testing.expect(!rowsOk(max_rows));
    // buffers of the shipped rows: the sweep holds to them, so it never asks a width its draft cannot hold
    sizeWindow(false);
    try std.testing.expectEqual(base_rows, probeWidths(&widths));
    try std.testing.expectEqual(base_rows, window());
    try std.testing.expect(rowsOk(base_rows) and !rowsOk(base_rows + 1));
}

test {
    _ = @import("cuda_mtp_bytes.zig");
    _ = @import("cuda_mtp_nonfinite_test.zig");
    _ = @import("cuda_mtp_load.zig");
    _ = @import("cuda_mtp_topp_test.zig");
}
