//! A round's one-row windows drawn on host threads: each stream's keyed draw alone, committed in stream order.
const std = @import("std");
const lanes = @import("lanes");
const prompt = @import("cuda_prompt.zig");
const mtp = @import("cuda_mtp.zig");
const be = lanes.backend;

/// Threads one round's draws take at most, the caller's included.
pub const max_threads = 8;

/// One stream's row: its downloaded bf16 logits, its rule, the position its draw is keyed at, its grammar bits; `id`:
pub const Row = struct { logits: []const u8, sampling: ?lanes.Sampling, position: u64, mask: []const u32 = &.{}, id: ?u32 = null };

/// Whether the row's token is its logits' plain argmax: no mask and no temperature (drawRow's own greedy test).
pub fn greedy(sampling: ?lanes.Sampling, mask: []const u32) bool {
    return mask.len == 0 and (if (sampling) |s| s.temperature <= 0 else true);
}

/// The token after the row's logits, within its mask if any: the draw serial decoding makes.
pub fn one(gpa: std.mem.Allocator, r: Row) !u32 {
    if (greedy(r.sampling, r.mask)) return r.id orelse prompt.argmax(r.logits);
    const row = try gpa.alloc(u16, prompt.vocabulary);
    defer gpa.free(row);
    for (row, 0..) |*v, i| v.* = std.mem.readInt(u16, r.logits[2 * i ..][0..2], .little);
    if (r.mask.len > 0) mtp.maskRow(row, r.mask);
    return mtp.drawRow(gpa, row, null, r.position, r.sampling);
}

/// Each row's token into `out`, threads (gpa thread-safe) when two or more sample; the first failing row's error.
pub fn all(gpa: std.mem.Allocator, rows: []const Row, out: []u32) anyerror!void {
    std.debug.assert(rows.len == out.len);
    // a draw reads only its row, rule and position (keyed bits, no shared state): the serial walk's tokens
    var sampled: usize = 0;
    for (rows) |r| sampled += @intFromBool(mtp.isSampled(r.sampling));
    const workers = @min(sampled, max_threads, std.Thread.getCpuCount() catch 1);
    if (workers <= 1) {
        for (rows, out) |r, *o| o.* = try one(gpa, r);
        return;
    }
    const failed = try gpa.alloc(?anyerror, rows.len);
    defer gpa.free(failed);
    @memset(failed, null);
    var next = std.atomic.Value(usize).init(0);
    var helpers: [max_threads - 1]?std.Thread = @splat(null);
    // a helper that cannot start leaves its rows to the others
    for (helpers[0 .. workers - 1]) |*t| t.* = std.Thread.spawn(.{ .stack_size = 1 << 20 }, work, .{ gpa, rows, out, failed, &next }) catch null;
    work(gpa, rows, out, failed, &next);
    for (helpers[0 .. workers - 1]) |t| if (t) |h| h.join();
    for (failed) |e| if (e) |err| return err;
}

fn work(gpa: std.mem.Allocator, rows: []const Row, out: []u32, failed: []?anyerror, next: *std.atomic.Value(usize)) void {
    while (true) {
        const i = next.fetchAdd(1, .monotonic);
        if (i >= rows.len) return;
        out[i] = one(gpa, rows[i]) catch |err| {
            failed[i] = err;
            continue;
        };
    }
}

/// verifyFn's one-row windows: window at_window[i]'s token from seqs[i]'s logits, or picked[i] (the card's argmax) on
pub fn plain(gpa: std.mem.Allocator, seqs: []const *prompt.Seq, windows: []const be.Window, at_window: []const usize, picked: []const ?u32, out: []be.Verified) !void {
    const rows = try gpa.alloc(Row, seqs.len);
    defer gpa.free(rows);
    const tokens = try gpa.alloc(u32, seqs.len);
    defer gpa.free(tokens);
    for (rows, seqs, at_window, picked) |*r, q, wi, id| {
        const w = windows[wi];
        r.* = .{ .logits = q.logits, .sampling = w.stream.sampling, .position = w.positions[0], .mask = w.masks, .id = id };
    }
    try all(gpa, rows, tokens);
    for (tokens, at_window) |token, wi| out[wi].sampled[0] = token;
}
