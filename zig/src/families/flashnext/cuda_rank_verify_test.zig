//! Rank 1's shared verify without a device: two-phase window creation (the frame itself: cuda_rank_round_test.zig).
const std = @import("std");
const v = @import("cuda_rank_verify.zig");
const t = std.testing;

test "shared verify frame: ensure makes every missing window before any pointer is taken" {
    var map: std.AutoHashMapUnmanaged(u64, [64]u8) = .empty;
    defer map.deinit(t.allocator);
    var keys: [40]u64 = undefined;
    for (&keys, 0..) |*k, i| k.* = 1000 + i;
    const Make = struct {
        fn make(fail_at: usize, i: usize) ![64]u8 {
            if (i == fail_at) return error.OutOfDeviceMemory;
            return @splat(@intCast(i));
        }
    };
    try v.ensure(&map, t.allocator, &keys, @as(usize, std.math.maxInt(usize)), Make.make);
    var seen: [40]*[64]u8 = undefined;
    for (keys, 0..) |k, i| {
        seen[i] = map.getPtr(k).?;
        try t.expectEqual(@as(u8, @intCast(i)), seen[i][0]);
        for (seen[0..i]) |p| try t.expect(p != seen[i]);
    }
    // a failed make leaves its key absent and the four made before it in place
    var fresh: std.AutoHashMapUnmanaged(u64, [64]u8) = .empty;
    defer fresh.deinit(t.allocator);
    try t.expectError(error.OutOfDeviceMemory, v.ensure(&fresh, t.allocator, keys[0..8], @as(usize, 4), Make.make));
    try t.expectEqual(@as(u32, 4), fresh.count());
    try t.expect(fresh.get(keys[4]) == null);
    for (keys[0..4], 0..) |k, i| try t.expectEqual(@as(u8, @intCast(i)), fresh.get(k).?[0]);
}
