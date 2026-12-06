//! placeHost for a family pricing states at a window: unasked, a full-window state a stream on the card, else host.
const std = @import("std");
const api = @import("engine_api");
const placeHost = @import("cuda_kv_pool.zig").placeHost;

const Windowed = struct { // Flash Next's: a state priced at a window, no slots, a ranked family's room
    pub const snap_save = 1;
    pub const snap_place = 1;
    pub fn snap_window_bytes(_: *anyopaque, window: u64) u64 {
        return window * 30_000;
    }
    pub fn rankRoom(_: *anyopaque, local: u64) !u64 {
        return local;
    }
};
test "kv merge: unasked, a family pricing its states keeps one full-window state a stream on the card, else the host" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var problem: []const u8 = "";
    var ctx: u8 = 0;
    const g: u64 = 1 << 30;
    // a stream of 4.1 GiB at a 131,072-token window, whose state is 3.7 GiB: 10.5 GiB of room
    const card = .{ .ctx = @as(*anyopaque, &ctx), .target = @as(*anyopaque, &ctx), .host_snaps = true, .free_streams = @as(u32, 0) };
    const one: api.Open = .{ .dir = "", .model_type = "f", .lanes = 1, .lanes_fixed = true };
    const two: api.Open = .{ .dir = "", .model_type = "f", .lanes = 2, .lanes_fixed = true };
    try std.testing.expectEqual(@as(?bool, false), try placeHost(Windowed, a, card, one, 21 * g / 2, 131_072, 41 * g / 10, &problem));
    try std.testing.expectEqual(@as(?bool, true), try placeHost(Windowed, a, card, two, 21 * g / 2, 131_072, 41 * g / 10, &problem));
    // half the stream and state (8-bit caches): two of each fit on the card
    const Half = struct {
        pub const snap_save = 1;
        pub const snap_place = 1;
        pub fn snap_window_bytes(_: *anyopaque, window: u64) u64 {
            return window * 18_000;
        }
    };
    try std.testing.expectEqual(@as(?bool, false), try placeHost(Half, a, card, two, 21 * g / 2, 131_072, 26 * g / 10, &problem));
    // an asked budget is the asked one: 2 GiB fits beside two streams
    const asked: api.Open = .{ .dir = "", .model_type = "f", .lanes = 2, .lanes_fixed = true, .prompt_cache_gib = 2 };
    try std.testing.expectEqual(@as(?bool, false), try placeHost(Windowed, a, card, asked, 21 * g / 2, 131_072, 41 * g / 10, &problem));
    // a family that may not keep states on the host (ranks) never places them there
    const ranked = .{ .ctx = @as(*anyopaque, &ctx), .target = @as(*anyopaque, &ctx), .host_snaps = false, .free_streams = @as(u32, 0) };
    try std.testing.expectEqual(@as(?bool, false), try placeHost(Windowed, a, ranked, two, 21 * g / 2, 131_072, 41 * g / 10, &problem));
}
