//! Host tests for Flash-Next rank identity, wire shapes and operation refusals.
const std = @import("std");
const re = @import("cuda_rank_engine.zig");
const wire = @import("cuda_rank_wire.zig");
const wt = @import("cuda_prompt_wt.zig");
const prompt = @import("cuda_prompt.zig");
const mtp = @import("cuda_mtp.zig");
const keep_lane_bytes = re.keep_lane_bytes;
const Identity = re.Identity;
const identity = re.identity;
const sameIdentity = re.sameIdentity;
const shape = re.shape;
const tokenIds = re.tokenIds;
const Session = re.Session;
const linkWait = re.linkWait;
const round_frame = @import("cuda_rank_round.zig");
const lockstep = @import("cuda_lockstep.zig");

test "rank identity binds checkpoint, config, index, program and execution settings" {
    const base: Identity = .{ .config = @splat(1), .index = @splat(2), .program = @splat(3), .checkpoint = @splat(4), .context = 4096, .chunk = 64 };
    try std.testing.expect(sameIdentity(base, base));
    inline for (.{ "config", "index", "program", "checkpoint" }) |name| {
        var other = base;
        @field(other, name)[0] ^= 1;
        try std.testing.expect(!sameIdentity(base, other));
    }
    var other = base;
    other.context += 1;
    try std.testing.expect(!sameIdentity(base, other));
    other = base;
    other.chunk += 1;
    try std.testing.expect(!sameIdentity(base, other));
    other = base;
    other.decode_graph = 1;
    try std.testing.expect(!sameIdentity(base, other));
    other = base;
    other.mtp = 1;
    try std.testing.expect(!sameIdentity(base, other));
    other = base;
    other.head_sharded = 1;
    try std.testing.expect(!sameIdentity(base, other));
}

test "rank operations refuse invalid geometry and unsupported hooks before execution" {
    try shape(.{ .kind = .create, .object = 1, .arg = 4096 });
    try shape(.{ .kind = .forward, .object = 1, .bytes = 4 });
    try shape(.{ .kind = .round, .bytes = 28 });
    try shape(.{ .kind = .round, .bytes = 28, .flags = 1 }); // two cards: the split head picks the ids
    try shape(.{ .kind = .round, .bytes = 28, .flags = 20 << 8 }); // two cards: sampled verify top-20
    try shape(.{ .kind = .round, .bytes = 28, .flags = 256 << 8 }); // two cards: sampled verify top-256
    try std.testing.expectError(error.BadRankFrame, shape(.{ .kind = .round, .bytes = 28, .flags = 1 | (20 << 8) }));
    try std.testing.expectError(error.BadRankFrame, shape(.{ .kind = .round, .bytes = 28, .flags = 257 << 8 }));
    try shape(.{ .kind = .round, .bytes = round_frame.max_bytes });
    // two cards: bit 8 of a forward's flags runs its chunks as halves on both ranks; arg ≥ 1 (the prompt's length) writ
    try shape(.{ .kind = .forward, .object = 1, .bytes = 4, .flags = @as(u32, @backingInt(prompt.batch.Logits.last)) | 1 << 8 });
    try shape(.{ .kind = .forward, .object = 1, .arg = 300, .bytes = 4, .flags = @backingInt(prompt.batch.Logits.none) });
    try std.testing.expectError(error.BadRankFrame, shape(.{ .kind = .forward, .object = 1, .arg = prompt.max_tokens + 1, .bytes = 4, .flags = @backingInt(prompt.batch.Logits.none) }));
    try std.testing.expectError(error.BadRankFrame, shape(.{ .kind = .forward, .object = 1, .bytes = 4, .flags = @as(u32, @backingInt(prompt.batch.Logits.none)) | 2 << 8 }));
    try std.testing.expectError(error.BadRankFrame, shape(.{ .kind = .forward, .object = 1, .bytes = 4, .flags = @as(u32, @backingInt(prompt.batch.Logits.all)) | 1 << 8 }));
    try shape(.{ .kind = .keep, .object = 1, .arg = mtp.max_rows });
    try shape(.{ .kind = .keep, .object = 1, .arg = 2, .bytes = 8 });
    // a batched keep (flags 1, object 0): a 16-byte record a lane, then whole 8-byte actions
    try shape(.{ .kind = .keep, .arg = 1, .bytes = keep_lane_bytes, .flags = 1 });
    try shape(.{ .kind = .keep, .arg = round_frame.max_lanes, .bytes = round_frame.max_lanes * keep_lane_bytes + 8 * lockstep.max_actions, .flags = 1 });
    for ([_]wire.Header{
        .{ .kind = .keep, .object = 1, .arg = 1, .bytes = keep_lane_bytes, .flags = 1 },
        .{ .kind = .keep, .arg = 0, .bytes = 0, .flags = 1 },
        .{ .kind = .keep, .arg = round_frame.max_lanes + 1, .bytes = (round_frame.max_lanes + 1) * keep_lane_bytes, .flags = 1 },
        .{ .kind = .keep, .arg = 2, .bytes = keep_lane_bytes, .flags = 1 },
        .{ .kind = .keep, .arg = 1, .bytes = keep_lane_bytes + 4, .flags = 1 },
        .{ .kind = .keep, .arg = 1, .bytes = keep_lane_bytes + 8 * (lockstep.max_actions + 1), .flags = 1 },
        .{ .kind = .keep, .arg = 1, .bytes = keep_lane_bytes, .flags = 2 },
    }) |bad| try std.testing.expectError(error.BadRankFrame, shape(bad));
    for ([_]wire.Header{
        .{ .kind = .round, .bytes = 27 },
        .{ .kind = .round, .bytes = round_frame.max_bytes + 1 },
        .{ .kind = .round, .object = 1, .bytes = 28 },
        .{ .kind = .round, .arg = 1, .bytes = 28 },
        .{ .kind = .keep, .object = 1 },
        .{ .kind = .keep, .object = 1, .arg = mtp.max_rows + 1 },
        .{ .kind = .keep, .object = 1, .arg = 1, .bytes = 4 },
        .{ .kind = .round, .bytes = 28, .flags = 2 },
        .{ .kind = .keep, .object = 1, .arg = 1, .bytes = 8 * (lockstep.max_actions + 1) },
    }) |bad| try std.testing.expectError(error.BadRankFrame, shape(bad));
    for ([_]wire.Header{
        .{ .kind = .hello },                             .{ .kind = .create, .arg = 4096 },                          .{ .kind = .create, .object = 1, .arg = prompt.max_tokens + 1 },
        .{ .kind = .forward, .object = 1, .bytes = 3 },  .{ .kind = .forward, .object = 1, .bytes = 4, .flags = 1 }, .{ .kind = .round, .bytes = 13 },
        .{ .kind = .stop, .object = 1 },                 .{ .kind = .save, .object = 1 },
        .{ .kind = .drop_seq, .object = 1, .bytes = 4 },
    }) |h| try std.testing.expectError(error.BadRankFrame, shape(h));
}

test "prompt ids out of the vocabulary are refused before GPU execution" {
    try tokenIds(&.{ 0, wt.vocab - 1 });
    try std.testing.expectError(error.InvalidToken, tokenIds(&.{ 0, wt.vocab }));
}

test "tensor ranks agree on image admission limits" {
    const base: Identity = .{ .config = @splat(1), .index = @splat(2), .program = @splat(3), .checkpoint = @splat(4), .context = 4096, .chunk = 64 };
    inline for (.{ "image_tokens", "max_images" }) |name| {
        var changed = base;
        @field(changed, name) = 1;
        try std.testing.expect(!sameIdentity(base, changed));
    }
    try shape(.{ .kind = .media, .object = 1, .arg = 4096, .bytes = 12 });
    try std.testing.expectError(error.BadRankFrame, shape(.{ .kind = .media, .object = 1, .arg = 4096, .bytes = 65 * 12 }));
    _ = @import("cuda_rank_media.zig");
}

test "rank identity: the cached full digest by default, a given digest when set, and the wait each allows" {
    const t = std.testing;
    const env = @import("sys").env;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const header = "{\"w\":{\"dtype\":\"U8\",\"shape\":[4],\"data_offsets\":[0,4]}}";
    var shard: [8 + header.len + 4]u8 = undefined;
    std.mem.writeInt(u64, shard[0..8], header.len, .little);
    @memcpy(shard[8..][0..header.len], header);
    @memcpy(shard[8 + header.len ..], "abcd");
    try tmp.dir.writeFile(t.io, .{ .sub_path = "model.safetensors", .data = &shard });
    try tmp.dir.writeFile(t.io, .{ .sub_path = "config.json", .data = "{\"hidden_size\":8}" });
    try tmp.dir.writeFile(t.io, .{ .sub_path = "model.safetensors.index.json", .data = "{\"weight_map\":{\"w\":\"model.safetensors\"}}" });
    const dir = try tmp.dir.realPathFileAlloc(t.io, ".", t.allocator);
    defer t.allocator.free(dir);
    _ = env.unsetenv("TENSORFOLD_CHECKPOINT_SHA256");
    try t.expectEqual(@as(u64, 30 * 60_000), linkWait());
    const computed = try identity(t.allocator, t.io, dir, 4096, 64);
    try t.expectEqual(try @import("core").checkpoint_identity.fullIdentity(t.allocator, t.io, dir), computed.checkpoint);
    _ = env.setenv("TENSORFOLD_CHECKPOINT_SHA256", "abababababababababababababababababababababababababababababababab", 1);
    defer _ = env.unsetenv("TENSORFOLD_CHECKPOINT_SHA256");
    try t.expectEqual(@as(u64, 60_000), linkWait());
    try t.expectEqual(@as([32]u8, @splat(0xab)), (try identity(t.allocator, t.io, dir, 4096, 64)).checkpoint);
    _ = env.setenv("TENSORFOLD_CHECKPOINT_SHA256", "ab", 1);
    try t.expectError(error.NoCheckpointIdentity, identity(t.allocator, t.io, dir, 4096, 64));
}

test {
    if (@import("builtin").os.tag != .windows) _ = @import("cuda_rank_start_test.zig"); // over a Unix socket pair
}
