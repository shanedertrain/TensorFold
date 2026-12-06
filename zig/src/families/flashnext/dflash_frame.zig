//! --tp 2: a drafter call as rank 0 decides it, one lane a request, for rank 1 to run the same call on its copied
const std = @import("std");
const df = @import("dflash.zig");

/// The frame's bytes a lane (cuda_rank_round.zig drafter_block); the lane takes the first `lane_bytes`, the rest 0.
pub const block_bytes = 64;
pub const lane_bytes = 40;
/// Lanes in one drafter call at most (one block pass).
pub const max_lanes = df.MAX_S;

/// Flags: bit 0 = block pass (proposes); bits 4..6 = variable-K depth (0 means BLOCK - 1 = 7, 1..6 = K).
pub const propose: u16 = 1;
pub const depth_shift: u4 = 4;
pub const depth_mask: u16 = 7 << depth_shift;

pub fn depthFlags(p: bool, depth: u8) u16 {
    if (!p) return 0;
    const d: u16 = if (depth == 0 or depth >= df.BLOCK - 1) 0 else depth;
    return propose | (d << depth_shift);
}

pub fn laneDepth(flags: u16) usize {
    const d: usize = (flags & depth_mask) >> depth_shift;
    return if (d == 0) df.BLOCK - 1 else d;
}

/// One request of a drafter call, as rank 0 resolved it. Little endian at these byte offsets: 36 reserved u32  0
pub const Lane = extern struct {
    seq: u64,
    pos: i64,
    from: i64,
    taps_row: u32 = 0,
    kept: u16 = 0,
    flags: u16 = propose,
    anchor: u32,
    reserved: u32 = 0,
};

comptime {
    std.debug.assert(@sizeOf(Lane) == lane_bytes and lane_bytes <= block_bytes and block_bytes == 64);
    std.debug.assert(@offsetOf(Lane, "from") == 16 and @offsetOf(Lane, "taps_row") == 24 and @offsetOf(Lane, "kept") == 28);
    std.debug.assert(@offsetOf(Lane, "flags") == 30 and @offsetOf(Lane, "anchor") == 32 and @offsetOf(Lane, "reserved") == 36);
}

/// `q`, sequence `seq`, as the drafter's call in round `rounds` takes it: its kept rows only while its verify's taps
pub fn describe(rounds: u64, q: df.Req, seq: u64) Lane {
    const s = q.slot;
    const fresh = q.n > 0 and s.v_step == rounds and q.n <= s.v_rows and s.v_pos0 + @as(i64, @intCast(q.n)) == q.pos;
    return .{
        .seq = seq,
        .pos = q.pos,
        .from = if (q.n > 0 and !fresh) q.pos else s.from,
        .taps_row = if (fresh) @intCast(s.v_row0) else 0,
        .kept = if (fresh) @intCast(q.n) else 0,
        .flags = depthFlags(q.propose, q.depth),
        .anchor = q.anchor,
    };
}

pub fn pack(l: Lane, out: *[block_bytes]u8) void {
    out.* = @splat(0);
    std.mem.writeInt(u64, out[0..8], l.seq, .little);
    std.mem.writeInt(i64, out[8..16], l.pos, .little);
    std.mem.writeInt(i64, out[16..24], l.from, .little);
    std.mem.writeInt(u32, out[24..28], l.taps_row, .little);
    std.mem.writeInt(u16, out[28..30], l.kept, .little);
    std.mem.writeInt(u16, out[30..32], l.flags, .little);
    std.mem.writeInt(u32, out[32..36], l.anchor, .little);
}

/// A lane from its block; a block rank 0 cannot have written is refused.
pub fn unpack(b: *const [block_bytes]u8) !Lane {
    for (b[36..]) |x| if (x != 0) return error.BadDrafterLane;
    const l: Lane = .{
        .seq = std.mem.readInt(u64, b[0..8], .little),
        .pos = std.mem.readInt(i64, b[8..16], .little),
        .from = std.mem.readInt(i64, b[16..24], .little),
        .taps_row = std.mem.readInt(u32, b[24..28], .little),
        .kept = std.mem.readInt(u16, b[28..30], .little),
        .flags = std.mem.readInt(u16, b[30..32], .little),
        .anchor = std.mem.readInt(u32, b[32..36], .little),
    };
    if (l.seq == 0 or l.pos < 0 or l.from < 0 or l.from > l.pos or l.flags & ~(propose | depth_mask) != 0) return error.BadDrafterLane;
    if ((l.flags & propose) == 0 and (l.flags & depth_mask) != 0) return error.BadDrafterLane;
    if (((l.flags & depth_mask) >> depth_shift) >= df.BLOCK) return error.BadDrafterLane;
    if (l.anchor >= df.VOCAB or l.kept > df.STEP_ROWS or (l.kept == 0 and l.taps_row != 0)) return error.BadDrafterLane;
    if (@as(usize, l.taps_row) + l.kept > df.STEP_ROWS) return error.BadDrafterLane;
    return l;
}

test "a drafter lane's block: its bytes at their offsets, read back whole, and a malformed block refused" {
    const l: Lane = .{ .seq = 0x0102030405060708, .pos = 3000, .from = 952, .taps_row = 17, .kept = 3, .anchor = 248076 };
    var b: [block_bytes]u8 = undefined;
    pack(l, &b);
    try std.testing.expectEqual(@as(u8, 0x08), b[0]);
    try std.testing.expectEqual(@as(u64, 3000), std.mem.readInt(u64, b[8..16], .little));
    try std.testing.expectEqual(@as(u32, 17), std.mem.readInt(u32, b[24..28], .little));
    try std.testing.expectEqual(@as(u16, 3), std.mem.readInt(u16, b[28..30], .little));
    try std.testing.expectEqual(@as(u16, propose), std.mem.readInt(u16, b[30..32], .little));
    try std.testing.expectEqual(@as(u32, 248076), std.mem.readInt(u32, b[32..36], .little));
    for (b[lane_bytes..]) |x| try std.testing.expectEqual(@as(u8, 0), x);
    try std.testing.expectEqual(l, try unpack(&b));
    var bad = b;
    bad[63] = 1;
    try std.testing.expectError(error.BadDrafterLane, unpack(&bad));
    bad = b;
    std.mem.writeInt(u32, bad[32..36], df.VOCAB, .little);
    try std.testing.expectError(error.BadDrafterLane, unpack(&bad));
    bad = b;
    std.mem.writeInt(i64, bad[16..24], 3001, .little); // a context past its anchor
    try std.testing.expectError(error.BadDrafterLane, unpack(&bad));
    bad = b;
    std.mem.writeInt(u16, bad[30..32], 2, .little);
    try std.testing.expectError(error.BadDrafterLane, unpack(&bad));
}

test "a lane's kept rows while its verify's taps stand, else a restart at its position" {
    var slot: df.Slot = .{ .ring = .{ .d = undefined, .ptr = 0x1000, .len = df.ring_bytes }, .from = 100 };
    slot.v_step = 7;
    slot.v_row0 = 5;
    slot.v_rows = 3;
    slot.v_pos0 = 400;
    var out: [df.BLOCK - 1]u32 = undefined;
    var probs: [df.BLOCK - 1]f64 = undefined;
    var q: df.Req = .{ .slot = &slot, .pos = 402, .n = 2, .anchor = 9, .out = &out, .probs = &probs };
    try std.testing.expectEqual(Lane{ .seq = 4, .pos = 402, .from = 100, .taps_row = 5, .kept = 2, .anchor = 9 }, describe(7, q, 4));
    // a round later its taps are gone: the context restarts at its position
    try std.testing.expectEqual(Lane{ .seq = 4, .pos = 402, .from = 402, .anchor = 9 }, describe(8, q, 4));
    // no kept rows (its first draft after the prompt): its context as it stands
    q.n = 0;
    try std.testing.expectEqual(Lane{ .seq = 4, .pos = 402, .from = 100, .anchor = 9 }, describe(8, q, 4));
    // one with no drafts (a plain call) still feeds its kept rows, out of rank 1's block pass
    q.n = 2;
    q.propose = false;
    try std.testing.expectEqual(Lane{ .seq = 4, .pos = 402, .from = 100, .taps_row = 5, .kept = 2, .flags = 0, .anchor = 9 }, describe(7, q, 4));
}
