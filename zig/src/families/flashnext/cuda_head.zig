//! The lm_head's loading, and optional vocabulary-column partitioning: each rank keeps its own output rows' bits.
const std = @import("std");
const cuda = @import("cuda");
const wt = @import("cuda_prompt_wt.zig");
const fm = @import("cuda_fitq_matrix.zig");
const Tensor = @import("core").safetensors.Tensor;

/// The lm_head: BF16 (a rank's rows when sharded), MLX affine 4-bit, or (with `up`) a FITQ folder's plain8 rows (at two
pub fn load(gpa: std.mem.Allocator, driver: *cuda.Driver, store: *wt.Store, world: usize, rank: usize, up: ?*fm.Uploads) !wt.Q4 {
    if (up) |u| {
        if (try enabled()) return error.BadHeadSharding;
        const fl = @import("cuda_fitq_load.zig");
        return fl.head(gpa, u, store, try fl.Split.of(world, rank));
    }
    const t = try store.tensor("language_model.lm_head.weight");
    if (t.dtype == .bf16) {
        if (!t.is(.bf16, &.{ wt.vocab, wt.dims })) return error.UnexpectedTensor;
        return @import("cuda_projection.zig").dense(gpa, driver, if (try enabled()) try shard(t, world, rank) else t);
    }
    if (t.dtype == .u32 and t.rank == 2 and t.dim(1) == wt.dims / 4) {
        if (try enabled()) return error.BadHeadSharding;
        return @import("cuda_tfq3.zig").loadMlx8Dense(gpa, driver, store, "language_model.lm_head", wt.vocab, wt.dims);
    }
    if (try enabled()) return error.BadHeadSharding;
    var buf: [80]u8 = undefined;
    const w = try wt.join3(gpa, store, &buf, "language_model.lm_head", "");
    defer gpa.free(w.w);
    defer gpa.free(w.s);
    defer gpa.free(w.b);
    if (w.w.len != wt.vocab * (wt.dims / 8) * 4) return error.UnexpectedTensor;
    return wt.uploadQ4(gpa, driver, w.w, w.s, w.b, wt.vocab, wt.dims / 8);
}

/// TF_FLASHNEXT_SHARD_HEAD: unset, blank or 0 keeps the whole output head on each rank, 1 keeps only its half.
pub fn setting(value: ?[]const u8) !bool {
    return @import("sys").environment.value(bool, "TF_FLASHNEXT_SHARD_HEAD", value, false) catch return error.BadHeadSharding;
}

pub fn enabled() !bool {
    return setting(@import("sys").environment.rawText("TF_FLASHNEXT_SHARD_HEAD"));
}

pub fn shard(t: Tensor, world: usize, rank: usize) !Tensor {
    if (world != 2 or rank >= world or t.rank != 2 or t.dtype != .bf16 or t.dim(0) == 0 or t.dim(0) % 256 != 0)
        return error.BadHeadSharding;
    const bytes = try std.math.mul(usize, try std.math.mul(usize, t.dim(0), t.dim(1)), 2);
    if (t.bytes.len != bytes) return error.UnexpectedTensor;
    var out = t;
    out.shape[0] /= world;
    out.bytes = t.bytes[rank * (bytes / world) ..][0 .. bytes / world];
    return out;
}

test "head partitions preserve every BF16 byte in global vocabulary order" {
    var bytes: [256 * 64 * 2]u8 = undefined;
    for (&bytes, 0..) |*v, i| v.* = @truncate(i * 17 + i / 251);
    const t: Tensor = .{ .dtype = .bf16, .rank = 2, .shape = .{ 256, 64, 0, 0, 0 }, .bytes = &bytes };
    const a = try shard(t, 2, 0);
    const b = try shard(t, 2, 1);
    try std.testing.expectEqual(@as(usize, 128), a.dim(0));
    try std.testing.expectEqualSlices(u8, bytes[0 .. bytes.len / 2], a.bytes);
    try std.testing.expectEqualSlices(u8, bytes[bytes.len / 2 ..], b.bytes);
    try std.testing.expectError(error.BadHeadSharding, shard(t, 1, 0));
    try std.testing.expectError(error.BadHeadSharding, shard(t, 2, 2));
    var bad = t;
    bad.shape[0] = 255;
    try std.testing.expectError(error.BadHeadSharding, shard(bad, 2, 0));
    bad = t;
    bad.bytes = bytes[1..];
    try std.testing.expectError(error.UnexpectedTensor, shard(bad, 2, 0));
    try std.testing.expect(!try setting(null));
    try std.testing.expect(!try setting("0"));
    try std.testing.expect(try setting("1"));
    // an empty or whitespace-only value is unset, so it keeps the default off, as every other setting here does
    try std.testing.expect(!try setting(""));
    try std.testing.expect(!try setting(" \t"));
    try std.testing.expectError(error.BadHeadSharding, setting("2"));
    try std.testing.expectError(error.BadHeadSharding, setting("on"));
}

test "head split: the production reader takes its own environment, blank as unset and junk refused" {
    const env = @import("sys").env;
    defer _ = env.unsetenv("TF_FLASHNEXT_SHARD_HEAD");
    _ = env.unsetenv("TF_FLASHNEXT_SHARD_HEAD");
    try std.testing.expect(!try enabled());
    _ = env.setenv("TF_FLASHNEXT_SHARD_HEAD", "1", 1);
    try std.testing.expect(try enabled());
    _ = env.setenv("TF_FLASHNEXT_SHARD_HEAD", "0", 1);
    try std.testing.expect(!try enabled());
    _ = env.setenv("TF_FLASHNEXT_SHARD_HEAD", "", 1);
    try std.testing.expect(!try enabled());
    _ = env.setenv("TF_FLASHNEXT_SHARD_HEAD", " \t", 1);
    try std.testing.expect(!try enabled());
    _ = env.setenv("TF_FLASHNEXT_SHARD_HEAD", "on", 1);
    try std.testing.expectError(error.BadHeadSharding, enabled());
}
