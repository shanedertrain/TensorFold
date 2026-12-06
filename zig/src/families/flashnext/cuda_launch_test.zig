//! Tri's glue ownership and its refusals of captured entries it cannot serve.
const std = @import("std");
const launch_mod = @import("cuda_launch.zig");
const embedGrid = launch_mod.embedGrid;
const rmsBlock = launch_mod.rmsBlock;
const aot = @import("cuda").aot;
const launch = @import("cuda_launch.zig");
const glue_ = @import("cuda_glue.zig");
const Tri = launch.Tri;
const Glue = launch.Glue;
const Pg = launch.Pg;

test "prompt tiles retain per-operation ownership" {
    var set: aot.Set = undefined;
    var own: Glue = undefined;
    var t: Tri = .{ .own = &own, .s = undefined };
    try std.testing.expect(t.readoutTilesOwned());
    try std.testing.expect(t.fusedAttentionOwned());
    try std.testing.expect(t.pagesOwned());
    t.set = &set;
    t.own = null;
    try std.testing.expect(!t.readoutTilesOwned());
    try std.testing.expect(!t.fusedAttentionOwned());
    try std.testing.expect(!t.pagesOwned());
    t.own = &own;
    const entries_ = .{ "_qmm_hcdown", "_hc_reduce_act", "_qmm_upmix", "_chunks", "_merge" };
    for (0..32) |mask| {
        own.mixed = 0;
        inline for (entries_, 0..) |name, i| {
            if (mask & (@as(usize, 1) << i) != 0) own.mixed |= glue_.entryBit(name);
        }
        try std.testing.expectEqual(mask & 7 == 7, t.readoutTilesOwned());
        try std.testing.expectEqual(mask & 24 == 24, t.fusedAttentionOwned());
    }
    // pages need every cache launch ours: prep, pooling, scores and chunks (the merge reads no cache)
    const cache = .{ "_attn_prep", "_pool", "_scores", "_chunks" };
    for (0..16) |mask| {
        own.mixed = 0;
        inline for (cache, 0..) |name, i| {
            if (mask & (@as(usize, 1) << i) != 0) own.mixed |= glue_.entryBit(name);
        }
        try std.testing.expectEqual(mask == 15, t.pagesOwned());
    }
}

test "a paged launch never reaches a captured entry" {
    var set: aot.Set = undefined;
    const t: Tri = .{ .set = &set, .s = undefined };
    const pg: Pg = .{ .pt = 64, .ps = 1, .ptok = 32 };
    try std.testing.expectError(error.PagedCapturedGlue, t.attnPrep(0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1e-6, 1, 0, .full, pg));
    try std.testing.expectError(error.PagedCapturedGlue, t.qsaPool(0, 0, 0, 0, 0, 1e-6, 1, pg));
    try std.testing.expectError(error.PagedCapturedGlue, t.qsaScores(0, 0, 0, 0, 16, 1, 1, pg));
    try std.testing.expectError(error.PagedCapturedGlue, t.attnChunks(0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, .full, 1, true, pg));
    try std.testing.expectError(error.NoGlue, t.attnFused(0, 0, 0, 0, 0, 0, 0, 0, 1, .full, pg));
}

test "a captured entry takes the whole layer's heads only" {
    var set: aot.Set = undefined;
    const t: Tri = .{ .set = &set, .s = undefined };
    try std.testing.expectError(error.RowShape, t.attnPrep(0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1e-6, 1, 0, .half, .{}));
    try std.testing.expectError(error.RowShape, t.attnChunks(0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, .half, 1, true, .{}));
    try std.testing.expectError(error.RowShape, t.attnMerge(0, 0, 0, 0, 0, 0, 0, 1, .half, true));
}

test "embed grid is one program per row and per group of 32" {
    try std.testing.expectEqual([3]u32{ 4, 80, 1 }, embedGrid(4, 2560));
}
test "rmsnorm block is the next power of two at or above the group" {
    try std.testing.expectEqual(@as(usize, 4096), rmsBlock(2560));
    try std.testing.expectEqual(@as(usize, 16384), rmsBlock(10240));
}
