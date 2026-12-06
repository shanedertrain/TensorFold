//! The score command's host top-k: a bf16 row's k best in tf_topk_merge_rows' order (self-check and tests).
const std = @import("std");

/// The most best ids an item may ask a row.
pub const max_k = 256;
/// The id past a row's orderable entries (its logit -inf).
pub const filler: u32 = std.math.maxInt(u32);

fn widen(b: u16) f32 {
    return @bitCast(@as(u32, b) << 16);
}

/// `ids.len` best of `row` by insertion (logit desc, lower id; NaN never ranks; rest `filler`, -inf); `vals` widened.
pub fn best(row: []const u16, ids: []u32, vals: []f32) void {
    std.debug.assert(ids.len == vals.len);
    if (ids.len == 0) return;
    var filled: usize = 0;
    for (row, 0..) |b, i| {
        const v = widen(b);
        if (std.math.isNan(v)) continue;
        if (filled == ids.len and !(v > vals[filled - 1])) continue;
        var at = @min(filled, ids.len - 1);
        while (at > 0 and v > vals[at - 1]) : (at -= 1) {
            ids[at] = ids[at - 1];
            vals[at] = vals[at - 1];
        }
        ids[at] = @intCast(i);
        vals[at] = v;
        filled = @min(filled + 1, ids.len);
    }
    @memset(ids[filled..], filler);
    @memset(vals[filled..], -std.math.inf(f32));
}

fn bf(x: f32) u16 {
    return @intCast(@as(u32, @bitCast(x)) >> 16);
}

test "score top-k: ties to the lower id, +0 = -0, NaN skipped, -inf last, fillers past the orderable entries" {
    const t = std.testing;
    const row = [_]u16{ bf(1), bf(3), 0x7fc0, bf(3), bf(-std.math.inf(f32)), 0x8000, 0 };
    var ids: [8]u32 = undefined;
    var vals: [8]f32 = undefined;
    best(&row, &ids, &vals);
    try t.expectEqualSlices(u32, &.{ 1, 3, 0, 5, 6, 4, filler, filler }, &ids);
    try t.expectEqualSlices(f32, &.{ 3, 3, 1 }, vals[0..3]);
    try t.expectEqual(@as(u32, 0x80000000), @as(u32, @bitCast(vals[3])));
    try t.expectEqual(-std.math.inf(f32), vals[5]);
    try t.expectEqual(-std.math.inf(f32), vals[7]);
    var two: [2]u32 = undefined;
    var two_v: [2]f32 = undefined;
    best(&row, &two, &two_v);
    try t.expectEqualSlices(u32, ids[0..2], &two); // a shorter k is the longer one's prefix
}

test "score top-k: a row against a full sort of (logit desc, id asc)" {
    const t = std.testing;
    var prng = std.Random.DefaultPrng.init(7);
    const rng = prng.random();
    var row: [5000]u16 = undefined;
    for (&row) |*b| b.* = bf(@as(f32, @floatFromInt(rng.uintLessThan(u32, 64))) / 8 - 4);
    var order: [row.len]u32 = undefined;
    for (&order, 0..) |*o, i| o.* = @intCast(i);
    std.mem.sort(u32, &order, &row, struct {
        fn lt(r: *const [5000]u16, x: u32, y: u32) bool {
            const a = widen(r[x]);
            const b = widen(r[y]);
            return a > b or (a == b and x < y);
        }
    }.lt);
    var ids: [max_k]u32 = undefined;
    var vals: [max_k]f32 = undefined;
    best(&row, &ids, &vals);
    try t.expectEqualSlices(u32, order[0..max_k], &ids);
    for (ids, vals) |id, v| try t.expectEqual(widen(row[id]), v);
}
