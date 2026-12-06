//! The Store, n-gram table and embedding over a real FITQ folder (TF_FLASHNEXT_FITQ_TEST_DIR; unset: skipped).

const std = @import("std");
const core = @import("core");
const Store = @import("cuda_store.zig").Store;
const ple = @import("cuda_ple.zig");
const ple_fitq = @import("cuda_ple_fitq.zig");
const fitq_rows = @import("cuda_fitq_rows.zig");
const embed = @import("cuda_embed.zig");

const a = std.testing.allocator;

fn folder() ![]const u8 {
    const v = std.c.getenv("TF_FLASHNEXT_FITQ_TEST_DIR") orelse return error.SkipZigTest;
    return std.mem.span(v);
}

test "Flash Next FITQ store: every exact record is the core reader's view, under either name spelling" {
    const dir = try folder();
    const io = std.testing.io;
    var store = try Store.open(a, io, dir);
    defer store.deinit();
    try std.testing.expect(store.fitq());
    var file = try core.fitq.File.open(a, io, dir, .{});
    defer file.close(io);
    var counts: [2]usize = .{ 0, 0 };
    var buf: [320]u8 = undefined;
    for (file.records()) |*r| {
        if (r.kind != .exact) continue;
        const want = r.tensor().?;
        const got = try store.tensor(r.name);
        try std.testing.expect(got.dtype == want.dtype and got.rank == want.rank);
        try std.testing.expectEqualSlices(usize, want.shape[0..want.rank], got.shape[0..got.rank]);
        try std.testing.expectEqualSlices(u8, want.bytes, got.bytes);
        if (std.mem.startsWith(u8, r.name, "model.language_model.")) {
            const legacy = try std.fmt.bufPrint(&buf, "language_model.model.{s}", .{r.name["model.language_model.".len..]});
            try std.testing.expectEqualSlices(u8, want.bytes, (try store.hold(legacy)).bytes);
        }
        switch (want.dtype) {
            .bf16 => counts[0] += 1,
            .i64 => counts[1] += 1,
            else => {},
        }
    }
    store.release();
    store.loaded();
    try std.testing.expect(counts[0] > 0);
}

test "Flash Next FITQ store: a missing record, a matrix or row kind asked as a tensor, a wrong kind or shape" {
    const dir = try folder();
    var store = try Store.open(a, std.testing.io, dir);
    defer store.deinit();
    var why: core.fitq.Why = .{};
    store.why = &why;
    var buf: [160]u8 = undefined;
    // the folder's own kinds, read from its file: the refusals name them
    const head = try store.record("language_model.lm_head.weight");
    try std.testing.expect(head.kind != .exact);
    try std.testing.expectError(error.NotATensor, store.tensor("language_model.lm_head.weight"));
    try std.testing.expect(std.mem.indexOf(u8, why.text(), try std.fmt.bufPrint(&buf, "lm_head.weight is a FITQ {t} record", .{head.kind})) != null);
    const r = try store.record(embed.weight_name);
    if (r.kind == .exact) {
        // an exact BF16 embedding is a tensor as stored
        const t = try store.hold(embed.weight_name);
        try std.testing.expect(t.dtype == .bf16 and t.rank == 2 and t.dim(0) == r.shape[0] and t.dim(1) == r.shape[1]);
        try std.testing.expectEqualSlices(u8, r.parts.data, t.bytes);
    } else {
        try std.testing.expectError(error.NotATensor, store.hold(embed.weight_name));
        try std.testing.expect(std.mem.indexOf(u8, why.text(), try std.fmt.bufPrint(&buf, "embed_tokens.weight is a FITQ {t} record", .{r.kind})) != null);
    }
    try std.testing.expectError(error.MissingTensor, store.record("language_model.model.layers.0.no_such.weight"));
    try std.testing.expect(std.mem.indexOf(u8, why.text(), "no record language_model.model.layers.0.no_such.weight") != null);
    try std.testing.expect(!store.has("language_model.model.layers.0.no_such.weight"));
    const other: core.fitq.Kind = if (r.kind == .exact) .int8row else .exact;
    try std.testing.expectError(error.WrongFitqKind, store.want(embed.weight_name, other, &.{ r.shape[0], r.shape[1] }));
    try std.testing.expect(std.mem.indexOf(u8, why.text(), try std.fmt.bufPrint(&buf, "a FITQ {t} record, expected {t}", .{ r.kind, other })) != null);
    try std.testing.expectError(error.UnexpectedTensor, store.want(embed.weight_name, r.kind, &.{ r.shape[0] + 1, r.shape[1] }));
    try std.testing.expect(std.mem.indexOf(u8, why.text(), "expected") != null);
    // the real shapes the CUDA path is built for refuse a small folder by name
    if (r.shape[0] != 248320 or r.shape[1] != 2560)
        try std.testing.expectError(error.UnexpectedTensor, store.want(embed.weight_name, r.kind, &.{ 248320, 2560 }));
}

test "Flash Next FITQ store: embedding rows widen to bf16 by the file's kind (int8row: fp16 scale x (u - 128) rounded once; exact BF16: the stored bytes)" {
    const dir = try folder();
    var store = try Store.open(a, std.testing.io, dir);
    defer store.deinit();
    const r = try store.record(embed.weight_name);
    try fitq_rows.check(&r);
    const d = r.shape[1];
    const out = try a.alloc(u16, r.shape[0] * d);
    defer a.free(out);
    fitq_rows.rows(&r, 0, r.shape[0], out);
    switch (r.kind) {
        .exact => try std.testing.expectEqualSlices(u8, r.parts.data, std.mem.sliceAsBytes(out)),
        .int8row => for (0..r.shape[0]) |row| {
            const scale: f32 = @floatCast(@as(f16, @bitCast(std.mem.readInt(u16, r.parts.scale[2 * row ..][0..2], .little))));
            for (0..d) |c| {
                const u: i32 = r.parts.u8[row * d + c];
                try std.testing.expectEqual(core.bf16_round.bits(scale * @as(f32, @floatFromInt(u - 128))), out[row * d + c]);
            }
        },
        // int8row and the coded row kinds: the CPU reader's decode, rounded once (cuda_fitq_rows' own tests pin it)
        else => {
            const q = try a.alloc(u8, d);
            defer a.free(q);
            const w = try a.alloc(f32, d);
            defer a.free(w);
            for (0..r.shape[0]) |row| {
                core.fitq.decode.rows(&r, row, row + 1, q, w);
                for (w, out[row * d ..][0..d]) |v, o| try std.testing.expectEqual(core.bf16_round.bits(v), o);
            }
        },
    }
}

/// Every row of every shard gathered through `g` against the shard record's own rows (exact: its bytes).
fn expectRows(g: *const ple.Ngram, view: @import("cuda_store.zig").FitqView) !void {
    const dh = g.hash.dh;
    var buf: [200]u8 = undefined;
    for (0..g.hash.shards) |s| {
        const name = try std.fmt.bufPrint(&buf, "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_{d}.weight", .{s});
        const r = view.index.find(name).?;
        const n: usize = @intCast(g.hash.starts[s + 1] - g.hash.starts[s]);
        const ids = try a.alloc(i64, n);
        defer a.free(ids);
        for (ids, 0..) |*id, i| id.* = g.hash.starts[s] + @as(i64, @intCast(i));
        const got = try a.alloc(u16, n * dh);
        defer a.free(got);
        try g.fill(ids, got, 0, n);
        const want = try a.alloc(u16, n * dh);
        defer a.free(want);
        fitq_rows.rows(r, 0, n, want);
        try std.testing.expectEqualSlices(u16, want, got);
        if (r.kind == .exact) try std.testing.expectEqualSlices(u8, r.parts.data, std.mem.sliceAsBytes(got));
    }
}

test "Flash Next FITQ n-gram table: rows gathered from the folder's file, or a table file, are the records' rows" {
    const dir = try folder();
    const io = std.testing.io;
    var store = try Store.open(a, io, dir);
    defer store.deinit();
    const view = store.fitqView().?;
    var g = try ple.Ngram.initFitq(a, io, dir, view);
    defer g.deinit();
    try g.settle();
    // read here, or (TF_FLASHNEXT_PLE_HOLD unset: shm) mapped from the host's complete object another process filled
    try std.testing.expect(g.fitq.?.warm_bytes > 0 or (g.fitq.?.shared != null and !g.fitq.?.shared.?.made));
    try expectRows(&g, view);
    // the table from a FITQ file of its own (here the folder's model.fitq named by path): the same rows
    var path: [std.fs.max_path_bytes]u8 = undefined;
    const h = &g.hash;
    var own = try ple_fitq.Table.open(a, io, view, try std.fmt.bufPrint(&path, "{s}/model.fitq", .{dir}), .{ .shards = h.shards, .starts = h.starts[0 .. h.shards + 1], .width = h.dh, .offsets = h.offsets[0..h.heads], .sizes = h.sizes[0..h.heads] }, .mapped, .{});
    try own.settle();
    std.mem.swap(*ple_fitq.Table, &own, &g.fitq.?);
    own.close();
    try std.testing.expect(g.fitq.?.own != null);
    try expectRows(&g, view);
}
