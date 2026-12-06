//! A full-vocabulary top_p draw without the host sort: the old sorted draw's tokens, its memory, a round on threads.
const std = @import("std");
const lanes = @import("lanes");
const mtp = @import("cuda_mtp.zig");
const prompt = @import("cuda_prompt.zig");
const draws = @import("cuda_lanes_draws.zig");
const t = std.testing;

const n = prompt.vocabulary;

/// drawRow's draw before the counted order: every column's f64 value and id through lanes.sampling.choose's sort.
fn sortedDraw(gpa: std.mem.Allocator, row: []const u16, ids: ?[]const u32, position: u64, s: mtp.Sampling) !u32 {
    const vals = try gpa.alloc(f64, row.len);
    defer gpa.free(vals);
    const keys = try gpa.alloc(u64, row.len);
    defer gpa.free(keys);
    for (vals, keys, row, 0..) |*v, *key, b, col| {
        v.* = mtp.promote(b);
        key.* = if (ids) |m| m[col] else col;
    }
    return @intCast(try lanes.sampling.choose(gpa, vals, keys, position, s));
}

/// Logit-like bf16 words: a wide bulk, a few leaders, ties, signed zeros and (`masked`) a grammar mask's -inf.
fn fill(r: std.Random, row: []u16, masked: bool) void {
    for (row, 0..) |*w, i| {
        const x: f32 = @floatCast(r.floatNorm(f64) * 2.5 - 4 + (if (r.uintLessThan(u32, 4096) == 0) @as(f64, 14) else 0));
        w.* = @intCast(@as(u32, @bitCast(x)) >> 16);
        if (i % 211 == 0) w.* = if (r.boolean()) 0x8000 else 0;
        if (masked and i % 3 != 0) w.* = 0xff80;
    }
}

/// Live and peak bytes of the allocations made through it.
const Peak = struct {
    child: std.mem.Allocator,
    live: usize = 0,
    peak: usize = 0,

    fn allocator(p: *Peak) std.mem.Allocator {
        return .{ .ptr = p, .vtable = &.{ .alloc = alloc, .resize = std.mem.Allocator.noResize, .remap = std.mem.Allocator.noRemap, .free = free } };
    }

    fn alloc(ctx: *anyopaque, len: usize, a: std.mem.Alignment, ra: usize) ?[*]u8 {
        const p: *Peak = @ptrCast(@alignCast(ctx));
        const m = p.child.rawAlloc(len, a, ra) orelse return null;
        p.live += len;
        p.peak = @max(p.peak, p.live);
        return m;
    }

    fn free(ctx: *anyopaque, memory: []u8, a: std.mem.Alignment, ra: usize) void {
        const p: *Peak = @ptrCast(@alignCast(ctx));
        p.live -= memory.len;
        p.child.rawFree(memory, a, ra);
    }
};

test "Flash Next top_p draws: a full-vocabulary top_p draw holds its order and two rows, no sorted copies" {
    const row = try t.allocator.alloc(u16, n);
    defer t.allocator.free(row);
    var prng: std.Random.DefaultPrng = .init(41);
    fill(prng.random(), row, false);
    var peak: Peak = .{ .child = t.allocator };
    const s: mtp.Sampling = .{ .seed = 5, .temperature = 0.7, .top_k = 0, .top_p = 0.95 };
    const token = try mtp.drawRow(peak.allocator(), row, null, 9, s);
    try t.expectEqual(try sortedDraw(t.allocator, row, null, 9, s), token);
    try t.expectEqual(@as(usize, 0), peak.live);
    // the order (16 bytes a column) and chooseOrdered's scaled values and probabilities (8 each); the sort held 48
    try t.expect(peak.peak <= 32 * n + (1 << 18));
}

test "Flash Next top_p draws: full-vocabulary top_p draws equal the sorted draw over seeds, positions and rules" {
    const gpa = t.allocator;
    const row = try gpa.alloc(u16, n);
    defer gpa.free(row);
    const map = try gpa.alloc(u32, n);
    defer gpa.free(map);
    for (map, 0..) |*m, i| m.* = @intCast(3 * i + 1); // a rising id map, as the draft head's
    var prng: std.Random.DefaultPrng = .init(248320);
    const r = prng.random();
    var drawn: usize = 0;
    for (0..3) |shape| {
        fill(r, row, shape == 2);
        const ids: ?[]const u32 = if (shape == 1) map else null;
        for ([_]f64{ 0.95, 0.9, 0.5 }) |top_p| for ([_]f64{ 0.7, 1.0 }) |temperature| for ([_]f64{ 0, 0.05 }) |min_p| {
            for (0..3) |_| {
                const s: mtp.Sampling = .{ .seed = r.int(u64), .temperature = temperature, .top_k = if (r.boolean()) 0 else n, .top_p = top_p, .min_p = min_p };
                const position = r.int(u32);
                try t.expectEqual(try sortedDraw(gpa, row, ids, position, s), try mtp.drawRow(gpa, row, ids, position, s));
                drawn += 1;
            }
        };
    }
    try t.expectEqual(@as(usize, 3 * 12 * 3), drawn);
}

test "Flash Next top_p draws: a round's rows drawn on threads are the serial walk's tokens" {
    const gpa = t.allocator;
    const streams = 16;
    const logits = try gpa.alloc(u8, streams * n * 2);
    defer gpa.free(logits);
    var prng: std.Random.DefaultPrng = .init(16);
    const r = prng.random();
    const words = try gpa.alloc(u16, n);
    defer gpa.free(words);
    var mask: [(n + 31) / 32]u32 = undefined;
    for (&mask) |*m| m.* = r.int(u32);
    var rows: [streams]draws.Row = undefined;
    for (&rows, 0..) |*row, i| {
        fill(r, words, false);
        const bytes = logits[i * n * 2 ..][0 .. n * 2];
        for (words, 0..) |w, j| std.mem.writeInt(u16, bytes[2 * j ..][0..2], w, .little);
        const p = [_]f64{ 0.95, 0.9, 0.5, 1.0 };
        const sampling: ?mtp.Sampling = if (i % 5 == 4) null else .{ .seed = r.int(u64), .temperature = if (i % 2 == 0) 0.7 else 1.0, .top_k = if (i % 7 == 6) 20 else 0, .top_p = p[i % 4], .min_p = if (i % 3 == 0) 0.05 else 0 };
        row.* = .{ .logits = bytes, .sampling = sampling, .position = r.int(u32), .mask = if (i % 6 == 1) mask[0..] else &.{} };
    }
    var serial: [streams]u32 = undefined;
    for (rows, &serial) |row, *o| o.* = try draws.one(gpa, row);
    for ([_]usize{ 0, 1, 2, 3, 16 }) |count| {
        var threaded: [streams]u32 = @splat(std.math.maxInt(u32));
        try draws.all(gpa, rows[0..count], threaded[0..count]);
        try t.expectEqualSlices(u32, serial[0..count], threaded[0..count]);
    }
}
