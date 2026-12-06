//! DFlash2's taps on the target's pass: after each tapped layer, every row's mean of the 4 streams into one tap slot.
const std = @import("std");
const cuda = @import("cuda");
const wt = @import("cuda_prompt_wt.zig");

/// The target layers DFlash2 reads (incoai/Qwen3.8-Flash-Next-DFlash2's target_layer_ids), in tap-slot order.
pub const layers = [_]usize{ 5, 15, 25, 35, 45 };

/// Bytes of one row's taps: bf16 [layers][dims].
pub const row_bytes: usize = layers.len * wt.dims * 2;

/// Layer `j`'s tap slot, or null when DFlash2 does not read layer `j`.
pub fn slot(j: usize) ?i32 {
    for (layers, 0..) |l, i| if (l == j) return @intCast(i);
    return null;
}

/// Where a pass's taps go: rows [R][5 * dims] bf16 at `out`, through flashnext_dflash's df_tap.
pub const Taps = struct {
    f: cuda.Function,
    out: u64,
    skip: usize = 0,

    /// After layer `j` is written back (nothing off the tapped layers): rows [skip..n) of `h` ([rows][wide]).
    pub fn at(t: Taps, s: cuda.Stream, j: usize, h: u64, n: usize) !void {
        const k = slot(j) orelse return;
        if (n <= t.skip) return;
        const rows = n - t.skip;
        var a: cuda.Args = .{};
        a.add(h + t.skip * wt.wide * 2);
        a.add(t.out);
        a.add(k);
        a.add(@as(i32, 0)); // the mean of the 4 streams (df_tap's mode 0)
        try cuda.launch.launch(t.f, .{ .grid = .{ .x = @intCast(rows), .y = (wt.dims + 1023) / 1024 }, .block = .{ .x = 256 } }, s, &a);
    }
};

test "the taps are the drafter's five layers inside the trunk, and a row holds five hidden rows" {
    try std.testing.expectEqual(@as(?i32, 0), slot(5));
    try std.testing.expectEqual(@as(?i32, 4), slot(45));
    try std.testing.expectEqual(@as(?i32, null), slot(6));
    try std.testing.expect(layers[layers.len - 1] < wt.layers_n);
    try std.testing.expectEqual(@as(usize, 5 * 2560 * 2), row_bytes);
}
