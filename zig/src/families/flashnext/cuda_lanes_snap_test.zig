//! A chunk's cache marks: with the prompt cache in pinned host memory the pass stops at a mark, nothing kept on the way
const std = @import("std");
const t = std.testing;
const cuda = @import("cuda");
const lanes = @import("lanes");
const parts = @import("cuda_batch_state.zig");
const snap = @import("cuda_snap.zig");
const Forms = @import("cuda_batch_kernels.zig").Forms;
const Heads = @import("cuda_heads.zig").Heads;

/// The fields `cut` reads from the backend; the driver is never reached when nothing is kept on the way.
const Fake = struct {
    gpa: std.mem.Allocator = t.allocator,
    engine: struct { batch_k: struct { forms: Forms = .{} } = .{}, driver: *const cuda.Driver = undefined } = .{},
    ranks: ?*anyopaque = null,
    snap_host: bool,
};

const Lane = struct {
    seq: struct { media: ?*anyopaque = null, history: [2]i64 = .{ 0, 0 }, heads: Heads = .full } = .{},
    draft: ?u8 = null,
    prepared: [parts.max_marks]?*snap.Snap = .{ null, null },
};

test "cache placed on the host: a mark inside the chunk stops the pass there and keeps nothing on the device" {
    const S = @import("cuda_lanes_snap.zig").Snaps(Fake);
    var c: Fake = .{ .snap_host = true };
    var s: lanes.Stream = undefined;
    s.reuse = .{ .marks = &.{ 3, 9 } };
    var l: Lane = .{};
    var marks: [parts.max_marks]parts.Mark = undefined;
    const ids = [_]u32{ 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12 };
    const r = S.cut(&c, &s, &l, &ids, 0, ids.len, &marks);
    try t.expectEqual(@as(usize, 3), r.stop);
    try t.expectEqual(@as(usize, 0), r.kept);
    try t.expect(l.prepared[0] == null and l.prepared[1] == null);
    // the next chunk from the mark stops at the following one
    const r2 = S.cut(&c, &s, &l, &ids, 3, ids.len, &marks);
    try t.expectEqual(@as(usize, 9), r2.stop);
    try t.expectEqual(@as(usize, 0), r2.kept);
}
