//! Layer 2's n-gram hash on a known window, and the n-gram table's sibling files under test.
const std = @import("std");
const ple = @import("cuda_ple.zig");
const Hash = ple.Hash;
const lastIds = ple.lastIds;

test "a fresh window hashes token 7 into sixteen rows" {
    const h = try Hash.init(.{
        .vocab = 248320,
        .ngram = 3,
        .per = 8,
        .base = 20_000_000,
        .divisor = 128,
        .shards = 128,
        .seed = 1234,
        .eos = 248044,
        .ple_dim = 2560,
        .ple_index = 0,
    });
    try std.testing.expectEqual(@as(i64, 23703573157769), h.mult[0]);
    const history = [_]i64{ 248044, 248044 };
    var ids: [16]i64 = undefined;
    try lastIds(h, &history, 7, &ids);
    const want = [_]i64{ 2927653, 34980843, 54748278, 66612378, 97814964, 109013870, 126560393, 151352333, 167888935, 182235580, 215170017, 237467519, 247510681, 278779700, 296141806, 304994522 };
    try std.testing.expectEqualSlices(i64, &want, &ids);
    const loc = try h.locate(ids[0]);
    try std.testing.expectEqual(@as(usize, 1), loc.shard);
    try std.testing.expectEqual(@as(usize, 427641), loc.local);
}

test {
    _ = @import("cuda_ple_nvfp4_test.zig");
    _ = @import("cuda_ple_pool.zig");
    _ = @import("cuda_ple_pool_gather_test.zig");
}

test {
    _ = @import("cuda_ple_gather.zig");
}

test {
    _ = @import("cuda_ple_reader.zig");
    _ = @import("cuda_ple_fp8.zig");
    _ = @import("cuda_ple_fitq.zig");
    _ = @import("cuda_fitq_rows.zig");
    _ = @import("cuda_ple_ahead.zig");
    _ = @import("cuda_ple_realcheck_test.zig");
}
