//! A shared verify pass on both ranks: rank 0's round frame (cuda_rank_round.zig, kind windows) carries each window's
const std = @import("std");
const prompt = @import("cuda_prompt.zig");
const mtp = @import("cuda_mtp.zig");
const round_frame = @import("cuda_rank_round.zig");
const Session = @import("cuda_rank_engine.zig").Session;

/// Windows a shared pass takes at most (a round's streams).
pub const max_windows = round_frame.max_lanes;

/// Every key in `map`, missing ones by `make(ctx, i)`, before any getPtr; a failed make's key stays absent.
pub fn ensure(map: anytype, gpa: std.mem.Allocator, keys: []const u64, ctx: anytype, comptime make: anytype) !void {
    for (keys, 0..) |key, i| {
        const item = try map.getOrPut(gpa, key);
        if (item.found_existing) continue;
        errdefer _ = map.remove(key);
        item.value_ptr.* = try make(ctx, i);
    }
}

/// Rank 1's window state for a sequence: one draft row, pooled via Session.parts when enabled (no MTP head cache under
pub fn makeWindow(s: *Session, q: *const prompt.Seq) !mtp.Draft {
    if (s.parts.on) {
        const has_head = s.drafter_hook == null;
        const rows = if (has_head) s.engine.chunk else mtp.bufferRows();
        const block = try s.parts.takeDraft(s.engine.driver, mtp.Draft.partsBytes(1, rows, s.engine.heads));
        errdefer s.parts.giveDraft(s.gpa, block);
        const d = try mtp.Draft.initParts(s.gpa, s.engine.driver, s.engine.stream.*, q.cap, 1, rows, s.engine.heads, block, has_head);
        errdefer {
            var tmp = d;
            tmp.deinit();
        }
        try s.draft_blocks.put(s.gpa, q.rank_id, block);
        return d;
    }
    return mtp.Draft.init(s.gpa, s.engine.driver, s.engine.stream.*, q.cap, 1, s.engine.chunk, s.engine.heads);
}

fn limitOf(s: *const Session) usize {
    return @min(mtp.round_rows, s.engine.chunk);
}

/// Rank 0: the frame to rank 1 (sent before the pass's first launch), the same pass here, then rank 1's ack; a failure
pub fn send(s: *Session, comptime Tri: type, tri: Tri, seqs: []const *prompt.Seq, ds: []const *mtp.Draft, idss: []const []const u32, out: u64, extra: Session.Extra) !void {
    if (!s.drafting or seqs.len == 0 or seqs.len > max_windows or seqs.len != ds.len or seqs.len != idss.len) return error.UnsupportedRankOperation;
    var ids: [max_windows]u64 = undefined;
    for (seqs, idss, 0..) |q, w, i| {
        if (q.rank_id == 0 or q.fed + w.len > q.cap) return error.UnsupportedRankOperation;
        ids[i] = q.rank_id;
    }
    const body = try round_frame.encode(.windows, ids[0..seqs.len], idss, extra.rows, &.{}, limitOf(s), &s.out);
    const pick = extra.picks != null and s.engine.canVerifyPick();
    const topk: u16 = if (!pick and extra.topk > 0 and s.engine.canVerifyTopk()) extra.topk else 0;
    const flags: u32 = if (pick) 1 else (@as(u32, topk) << 8);
    try s.lead(.{ .kind = .round, .flags = flags }, body.len);
    errdefer s.poison();
    const ops: mtp.Ops(Tri) = .{ .e = s.engine, .tri = tri, .h = undefined, .taps = extra.taps };
    try ops.verifyManyHead(seqs, ds, idss, out, if (pick) extra.picks else null, pick, topk, topk > 0);
    if (@import("dflash.zig").overlapOptOn()) {
        // Overlap rank 1 TCP ack with rank 0 draw/draft prep; command() drains draft_sent before the next command.
        try s.lock.close();
        s.draft_sent = s.out_sent orelse return error.BadRankFrame;
    } else {
        try s.led();
    }
}

/// Rank 1: the frame's windows over `seqs` (its sequences, looked up and checked), every window draft made before any
pub fn receive(s: *Session, comptime Tri: type, tri: Tri, f: *const round_frame.Frame, seqs: []const *prompt.Seq, logits: u64, taps: ?Session.Taps, pick: bool, topk: u16) !void {
    var rows: usize = 0;
    for (f.rows[0..f.count]) |r| rows += r;
    if (rows > limitOf(s)) return error.BadRankFrame;
    const Make = struct {
        s: *Session,
        seqs: []const *prompt.Seq,
        fn make(ctx: @This(), i: usize) !mtp.Draft {
            return makeWindow(ctx.s, ctx.seqs[i]);
        }
    };
    try ensure(&s.windows, s.gpa, f.seqs[0..f.count], Make{ .s = s, .seqs = seqs }, Make.make);
    var ds: [max_windows]*mtp.Draft = undefined;
    var tokens: [max_windows][mtp.max_rows]u32 = undefined;
    var idss: [max_windows][]const u32 = undefined;
    for (0..f.count) |w| {
        ds[w] = s.windows.getPtr(f.seqs[w]).?;
        idss[w] = f.lane(w, &tokens[w]);
    }
    const ops: mtp.Ops(Tri) = .{ .e = s.engine, .tri = tri, .h = undefined, .taps = taps };
    try ops.verifyManyHead(seqs, ds[0..f.count], idss[0..f.count], logits, null, pick, topk, false);
}

test {
    _ = @import("cuda_rank_verify_test.zig");
}
