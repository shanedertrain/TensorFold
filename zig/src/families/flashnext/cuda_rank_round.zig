//! The two ranks' round frame (`.round`, one message a round): which pass, each lane's sequence, rows and taps row in
const std = @import("std");
const wt = @import("cuda_prompt_wt.zig");
const mtp = @import("cuda_mtp.zig");
const lockstep = @import("cuda_lockstep.zig");
const Action = lockstep.Action;

/// The pass a round runs: a decode round (a row a lane, Engine.round), a lone drafted window (Ops.verify), several
pub const Kind = enum(u8) { decode = 1, window = 2, windows = 3, draft = 4 };

/// Lanes a frame takes at most (a round's streams), and at most with drafter blocks (a DFlash2 block pass).
pub const max_lanes = 32;
pub const max_drafter_lanes = 16;
/// A lane's drafter block: DFlash2's (dflash_frame.Lane, 40 bytes used, the rest 0), opaque to the frame.
pub const block_bytes = 64;
pub const Block = [block_bytes]u8;
/// A lane without a taps row.
pub const no_taps: u32 = std.math.maxInt(u32);
/// Rows a frame takes at most: a round's lanes, or a shared verify's rows.
pub const max_rows: usize = @max(max_lanes, mtp.round_rows);
const header_bytes = 8;
const lane_bytes = 16;
const action_bytes = 8;
pub const max_bytes = header_bytes + lane_bytes * max_lanes + block_bytes * max_drafter_lanes + 4 * max_rows + action_bytes * lockstep.max_actions;

pub const Frame = struct {
    kind: Kind,
    count: usize,
    seqs: [max_lanes]u64 = undefined,
    rows: [max_lanes]u32 = undefined,
    taps: [max_lanes]u32 = undefined,
    /// count blocks, or empty.
    drafter: []const u8,
    tokens: []const u8,
    actions: [lockstep.max_actions]Action = undefined,
    n_actions: usize = 0,

    /// Lane w's token ids, read into `out`.
    pub fn lane(f: *const Frame, w: usize, out: []u32) []const u32 {
        var at: usize = 0;
        for (f.rows[0..w]) |r| at += r;
        for (out[0..f.rows[w]], 0..) |*v, i| v.* = std.mem.readInt(u32, f.tokens[(at + i) * 4 ..][0..4], .little);
        return out[0..f.rows[w]];
    }

    /// Lane w's drafter block, if the frame has them.
    pub fn block(f: *const Frame, w: usize) ?*const Block {
        if (f.drafter.len == 0) return null;
        return f.drafter[w * block_bytes ..][0..block_bytes];
    }

    pub fn actionList(f: *const Frame) []const Action {
        return f.actions[0..f.n_actions];
    }
};

/// The frame's body (no actions yet) into `out`: lane w is sequence seqs[w] with rows idss[w] and taps row taps[w]
pub fn encode(kind: Kind, seqs: []const u64, idss: []const []const u32, taps: ?[]const u32, drafter: []const Block, limit: usize, out: []u8) ![]const u8 {
    if (seqs.len != idss.len or seqs.len == 0 or seqs.len > max_lanes) return error.BadRankFrame;
    if (taps) |tp| if (tp.len != seqs.len) return error.BadRankFrame;
    if (drafter.len != 0 and drafter.len != seqs.len) return error.BadRankFrame;
    var rows: usize = 0;
    for (idss) |w| rows += w.len;
    const n = header_bytes + lane_bytes * seqs.len + block_bytes * drafter.len + 4 * rows;
    if (n > out.len or rows > max_rows) return error.BadRankFrame;
    @memset(out[0..header_bytes], 0);
    out[0] = @backingInt(kind);
    out[1] = @intCast(seqs.len);
    out[2] = @intFromBool(drafter.len != 0);
    std.mem.writeInt(u32, out[4..8], @intCast(rows), .little);
    var at: usize = header_bytes;
    for (seqs, idss, 0..) |id, w, i| {
        std.mem.writeInt(u64, out[at..][0..8], id, .little);
        std.mem.writeInt(u32, out[at + 8 ..][0..4], @intCast(w.len), .little);
        std.mem.writeInt(u32, out[at + 12 ..][0..4], if (taps) |tp| tp[i] else no_taps, .little);
        at += lane_bytes;
    }
    for (drafter) |b| {
        @memcpy(out[at..][0..block_bytes], &b);
        at += block_bytes;
    }
    for (idss) |w| for (w) |token| {
        std.mem.writeInt(u32, out[at..][0..4], token, .little);
        at += 4;
    };
    _ = try decode(out[0..n], limit);
    return out[0..n];
}

/// `actions` behind the body `out[0..body]`: the whole frame.
pub fn withActions(out: []u8, body: usize, actions: []const Action) ![]const u8 {
    if (actions.len > lockstep.max_actions or body + action_bytes * actions.len > out.len) return error.BadRankFrame;
    var at = body;
    for (actions) |a| {
        out[at] = a.cache;
        out[at + 1] = @backingInt(a.op);
        out[at + 2] = a.way;
        out[at + 3] = @intFromBool(a.clear);
        std.mem.writeInt(u32, out[at + 4 ..][0..4], a.slot, .little);
        at += action_bytes;
    }
    return out[0..at];
}

/// Actions from `raw` (whole 8-byte records): the keep frame's payload, and a round frame's tail.
pub fn actionsOf(raw: []const u8, out: *[lockstep.max_actions]Action) ![]const Action {
    if (raw.len % action_bytes != 0 or raw.len / action_bytes > lockstep.max_actions) return error.BadRankFrame;
    const n = raw.len / action_bytes;
    for (out[0..n], 0..) |*a, i| {
        const r = raw[i * action_bytes ..][0..action_bytes];
        const which = std.enums.fromInt(lockstep.Which, r[0]) orelse return error.BadRankFrame;
        const op = std.enums.fromInt(lockstep.Op, r[1]) orelse return error.BadRankFrame;
        if (r[3] > 1) return error.BadRankFrame;
        a.* = .{ .cache = @backingInt(which), .op = op, .way = r[2], .clear = r[3] == 1, .slot = std.mem.readInt(u32, r[4..8], .little) };
    }
    return out[0..n];
}

/// A frame from `payload`, every field checked before any state moves: its kind's lanes and rows, at most `limit`
pub fn decode(payload: []const u8, limit: usize) !Frame {
    if (payload.len < header_bytes or payload.len > max_bytes) return error.BadRankFrame;
    const kind = std.enums.fromInt(Kind, payload[0]) orelse return error.BadRankFrame;
    const count: usize = payload[1];
    const drafted = payload[2];
    const rows: usize = std.mem.readInt(u32, payload[4..8], .little);
    if (count == 0 or count > max_lanes or drafted > 1 or payload[3] != 0) return error.BadRankFrame;
    // drafter blocks in a draft frame only (and there, a block a lane, no rows, at most a block pass's lanes)
    const draft = kind == .draft;
    if ((drafted == 1) != draft or (draft and (count > max_drafter_lanes or rows != 0))) return error.BadRankFrame;
    if (kind == .window and count != 1) return error.BadRankFrame;
    if ((rows == 0 and !draft) or rows > limit or rows > max_rows) return error.BadRankFrame;
    const lanes_end = header_bytes + lane_bytes * count;
    const blocks_end = lanes_end + if (drafted == 1) block_bytes * count else 0;
    const tokens_end = blocks_end + 4 * rows;
    if (payload.len < tokens_end) return error.BadRankFrame;
    var f: Frame = .{ .kind = kind, .count = count, .drafter = payload[lanes_end..blocks_end], .tokens = payload[blocks_end..tokens_end] };
    var sum: usize = 0;
    for (0..count) |w| {
        const l = payload[header_bytes + w * lane_bytes ..][0..lane_bytes];
        f.seqs[w] = std.mem.readInt(u64, l[0..8], .little);
        f.rows[w] = std.mem.readInt(u32, l[8..12], .little);
        f.taps[w] = std.mem.readInt(u32, l[12..16], .little);
        if (f.seqs[w] == 0 or f.rows[w] > mtp.max_rows or (f.rows[w] == 0) != draft) return error.BadRankFrame;
        if (draft and f.taps[w] != no_taps) return error.BadRankFrame;
        if (kind == .decode and f.rows[w] != 1) return error.BadRankFrame;
        for (f.seqs[0..w]) |prior| if (prior == f.seqs[w]) return error.DuplicateRankSequence;
        sum += f.rows[w];
    }
    if (sum != rows) return error.BadRankFrame;
    for (0..rows) |i| if (std.mem.readInt(u32, f.tokens[i * 4 ..][0..4], .little) >= wt.vocab) return error.InvalidToken;
    f.n_actions = (try actionsOf(payload[tokens_end..], &f.actions)).len;
    if (draft and f.n_actions != 0) return error.BadRankFrame;
    return f;
}

test {
    _ = @import("cuda_rank_round_test.zig");
}
