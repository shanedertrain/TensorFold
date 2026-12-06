//! The n-gram lookup on a real table, dumped for an outside reference check (zig build test-flashnext-ngram-real-host).
const std = @import("std");
const core = @import("core");
const ple = @import("cuda_ple.zig");
const gather = @import("cuda_ple_gather.zig");

const a = std.heap.page_allocator;

fn env(name: [:0]const u8) ?[]const u8 {
    return if (std.c.getenv(name)) |v| std.mem.span(v) else null;
}

fn writeOut(io: std.Io, prefix: []const u8, suffix: []const u8, data: []const u8) !void {
    const path = try std.fmt.allocPrint(a, "{s}{s}", .{ prefix, suffix });
    defer a.free(path);
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = path, .data = data });
}

test "Flash Next n-gram real-table check: engine rows of a real table dumped for the reference compare" {
    const model = env("TF_NGC_MODEL") orelse return error.SkipZigTest; // model folder (config.json + model.fitq)
    const io = std.testing.io;
    const mode = env("TF_NGC_MODE") orelse return error.MissingMode; // "fitq" (TF_FLASHNEXT_NGRAM_TABLE picks a table f
    const out = env("TF_NGC_OUT") orelse return error.MissingOut; // output prefix of .ids.rows, .tok.ids, .tok.rows, .m

    var fitq_file: ?core.fitq.File = null;
    defer if (fitq_file) |*f| f.close(io);
    var g = if (std.mem.eql(u8, mode, "fitq")) blk: {
        fitq_file = try core.fitq.File.open(a, io, model, .{});
        const f = &fitq_file.?;
        break :blk try ple.Ngram.initFitq(a, io, model, .{ .index = f.index, .file = f.base.file, .memory = f.base.map.memory });
    } else return error.BadMode;
    defer g.deinit();
    try g.settle();
    const h = g.hash;
    const dh = h.dh;
    var bad: usize = 0;

    var meta: std.Io.Writer.Allocating = .init(a);
    defer meta.deinit();
    try meta.writer.print("format {t} n {d} per {d} heads {d} dh {d} shards {d} eos {d}\n", .{ g.format, h.n, h.per, h.heads, dh, h.shards, h.eos });
    try meta.writer.print("mult {any}\nsizes {any}\noffsets {any}\nstarts {any}\n", .{ h.mult[0..h.n], h.sizes[0..h.heads], h.offsets[0..h.heads], h.starts[0 .. h.shards + 1] });
    if (g.fitq) |t| try meta.writer.print("fitq kind shard0 {t} shard127 {t} own_file {any}\n", .{ t.recs[0].kind, t.recs[h.shards - 1].kind, t.own != null });

    // 1. listed ids: Ngram.fill one at a time; the pooled distinct-row gather (<= 12 ids, <= 3 parts a call) must agree
    if (env("TF_NGC_IDS")) |ids_path| { // little-endian i64 global row ids
        const bytes = try std.Io.Dir.cwd().readFileAlloc(io, ids_path, a, .limited(1 << 30));
        defer a.free(bytes);
        const n = bytes.len / 8;
        const ids = try a.alloc(i64, n);
        defer a.free(ids);
        for (ids, 0..) |*v, i| v.* = std.mem.readInt(i64, bytes[8 * i ..][0..8], .little);
        const rows = try a.alloc(u16, n * dh);
        defer a.free(rows);
        try g.fill(ids, rows, 0, n);
        const pooled = try a.alloc(u16, n * dh);
        defer a.free(pooled);
        var at: usize = 0;
        while (at < n) : (at += 12) {
            const hi = @min(n, at + 12);
            try gather.run(&g, ids[at..hi], pooled[at * dh .. hi * dh]);
        }
        var diff: usize = 0;
        for (0..n) |i| {
            if (!std.mem.eql(u16, rows[i * dh ..][0..dh], pooled[i * dh ..][0..dh])) diff += 1;
        }
        try meta.writer.print("ids {d} fill_vs_pooled_gather_rows_differing {d}\n", .{ n, diff });
        try writeOut(io, out, ".ids.rows", std.mem.sliceAsBytes(rows));
        bad += diff;
    }

    // 2. a token sequence: lastIds over a sliding window, Ngram.rows (one-thread gather) in chunks of 37, then singly
    if (env("TF_NGC_TOKENS")) |tok_path| { // little-endian u32 tokens (one sequence, a fresh eos window first)
        const bytes = try std.Io.Dir.cwd().readFileAlloc(io, tok_path, a, .limited(1 << 30));
        defer a.free(bytes);
        const n = bytes.len / 4;
        const tokens = try a.alloc(u32, n);
        defer a.free(tokens);
        for (tokens, 0..) |*v, i| v.* = std.mem.readInt(u32, bytes[4 * i ..][0..4], .little);
        const heads = h.heads;
        const ids = try a.alloc(i64, n * heads);
        defer a.free(ids);
        var hist: [ple.max_n]i64 = @splat(h.eos);
        const hn = h.n - 1;
        for (tokens, 0..) |tok, t| {
            try ple.lastIds(h, hist[0..hn], @intCast(tok), ids[t * heads ..][0..heads]);
            for (0..hn - 1) |i| hist[i] = hist[i + 1];
            hist[hn - 1] = tok;
        }
        try writeOut(io, out, ".tok.ids", std.mem.sliceAsBytes(ids));
        const w = g.width();
        const pool = g.pool;
        g.pool = null; // one thread; the same gather code
        defer g.pool = pool;
        const rows = try a.alloc(u16, n * w);
        defer a.free(rows);
        const xs = try a.alloc(f32, n * w / 32);
        defer a.free(xs);
        var history: [ple.max_n]i64 = @splat(h.eos);
        var at: usize = 0;
        while (at < n) : (at += 37) {
            const hi = @min(n, at + 37);
            try g.rows(history[0..hn], tokens[at..hi], rows[at * w .. hi * w], xs[at * w / 32 .. hi * w / 32]);
        }
        try writeOut(io, out, ".tok.rows", std.mem.sliceAsBytes(rows));
        // one token a call: the same rows
        const one = try a.alloc(u16, w);
        defer a.free(one);
        var one_xs: [4096]f32 = undefined;
        var history1: [ple.max_n]i64 = @splat(h.eos);
        var diff: usize = 0;
        for (tokens, 0..) |tok, t| {
            try g.rows(history1[0..hn], &.{tok}, one, one_xs[0 .. w / 32]);
            if (!std.mem.eql(u16, one, rows[t * w ..][0..w])) diff += 1;
        }
        // Ngram.rows = fill at lastIds' ids
        const filled = try a.alloc(u16, n * w);
        defer a.free(filled);
        try g.fill(ids, filled, 0, n * heads);
        var diff_fill: usize = 0;
        for (0..n) |t| {
            if (!std.mem.eql(u16, filled[t * w ..][0..w], rows[t * w ..][0..w])) diff_fill += 1;
        }
        try meta.writer.print("tokens {d} chunk37_vs_single_rows_differing {d} rows_vs_fill_at_lastIds_differing {d}\n", .{ n, diff, diff_fill });
        bad += diff + diff_fill;
    }
    try writeOut(io, out, ".meta.txt", meta.written());
    try std.testing.expectEqual(@as(usize, 0), bad);
}
