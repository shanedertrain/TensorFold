//! TP2 paired-halves and shared short-prompt forward frames over the rank link (cuda_rank_engine / cuda_rank_follow).
const std = @import("std");
const prompt = @import("cuda_prompt.zig");
const halves = @import("cuda_tp2_halves.zig");
const share = @import("cuda_prompt_share.zig");
const wire = @import("cuda_rank_wire.zig");
const re = @import("cuda_rank_engine.zig");
const Taps = @import("dflash_taps.zig").Taps;
const taps_row = @import("dflash_taps.zig").row_bytes;
const dflash_win: usize = @intCast(@import("dflash.zig").WIN);

pub const TapRange = struct { skip: usize = 0, kept: usize = 0 };

pub fn keptTapRange(start: usize, rows: usize, plen: usize) TapRange {
    const keep_from = plen -| dflash_win;
    const skip = @min(rows, keep_from -| start);
    return .{ .skip = skip, .kept = rows - skip };
}

/// Per-stream header in `.pair_forward` and `.shared_forward`: seq u64, rows u32, prompt_len u32, flags u32, pad u32.
pub const rec_bytes: usize = 24;
pub const flag_last: u32 = 1;
pub const flag_taps: u32 = 2;

pub const Rec = struct {
    seq: u64,
    rows: u32,
    prompt_len: u32,
    flags: u32,
};

pub fn writeRec(dst: []u8, r: Rec) void {
    std.mem.writeInt(u64, dst[0..8], r.seq, .little);
    std.mem.writeInt(u32, dst[8..12], r.rows, .little);
    std.mem.writeInt(u32, dst[12..16], r.prompt_len, .little);
    std.mem.writeInt(u32, dst[16..20], r.flags, .little);
    std.mem.writeInt(u32, dst[20..24], 0, .little);
}

pub fn readRec(src: []const u8) !Rec {
    const pad = std.mem.readInt(u32, src[20..24], .little);
    const flags = std.mem.readInt(u32, src[16..20], .little);
    const seq = std.mem.readInt(u64, src[0..8], .little);
    const rows = std.mem.readInt(u32, src[8..12], .little);
    const plen = std.mem.readInt(u32, src[12..16], .little);
    if (pad != 0 or (flags & ~(flag_last | flag_taps)) != 0 or seq == 0 or rows == 0 or plen > prompt.max_tokens) return error.BadRankFrame;
    if ((flags & flag_taps) != 0 and plen == 0) return error.BadRankFrame;
    return .{ .seq = seq, .rows = rows, .prompt_len = plen, .flags = flags };
}

pub fn shapePair(h: wire.Header) !void {
    if (h.object != 0 or h.arg != 2 or h.flags != 0 or h.bytes < 2 * rec_bytes + 8 or (h.bytes - 2 * rec_bytes) % 4 != 0) return error.BadRankFrame;
}

pub fn shapeShared(h: wire.Header) !void {
    if (h.object != 0 or h.arg < 2 or h.arg > share.max_parts or h.flags != 0) return error.BadRankFrame;
    const hdr = @as(usize, @intCast(h.arg)) * rec_bytes;
    if (h.bytes < hdr + @as(usize, @intCast(h.arg)) * 4 or (h.bytes - hdr) % 4 != 0) return error.BadRankFrame;
}

/// Rank 0: two prompt chunks interleaved across TP2 halves on both ranks.
pub fn sendPair(
    s: anytype,
    comptime Tri: type,
    tri: Tri,
    q0: *prompt.Seq,
    ids0: []const u32,
    last0: bool,
    plen0: usize,
    q1: *prompt.Seq,
    ids1: []const u32,
    last1: bool,
    plen1: usize,
    taps: ?Taps,
) !void {
    const h = try sendPairBegin(s, Tri, tri, q0, ids0, last0, plen0, q1, ids1, last1, plen1, taps);
    errdefer s.poison();
    try s.ack(h);
}

/// Rank 0: send `.pair_forward` and run rank 0's pass, returning `h` to overlap DFlash2 ingest before `ack`.
pub fn sendPairBegin(
    s: anytype,
    comptime Tri: type,
    tri: Tri,
    q0: *prompt.Seq,
    ids0: []const u32,
    last0: bool,
    plen0: usize,
    q1: *prompt.Seq,
    ids1: []const u32,
    last1: bool,
    plen1: usize,
    taps: ?Taps,
) !wire.Header {
    if (ids0.len == 0 or ids1.len == 0 or q0.rank_id == 0 or q1.rank_id == 0 or q0.rank_id == q1.rank_id) return error.UnsupportedRankOperation;
    if (q0.fed + ids0.len > q0.cap or q1.fed + ids1.len > q1.cap) return error.UnsupportedRankOperation;
    const total_bytes = 2 * rec_bytes + (ids0.len + ids1.len) * 4;
    if (total_bytes > wire.max_payload) return error.UnsupportedRankOperation;
    try re.tokenIds(ids0);
    try re.tokenIds(ids1);
    const has_t0 = taps != null and plen0 > 0;
    const has_t1 = taps != null and plen1 > 0;
    const buf = try s.gpa.alloc(u8, total_bytes);
    defer s.gpa.free(buf);
    writeRec(buf[0..rec_bytes], .{ .seq = q0.rank_id, .rows = @intCast(ids0.len), .prompt_len = @intCast(if (has_t0) plen0 else 0), .flags = @as(u32, @intFromBool(last0)) | (if (has_t0) flag_taps else 0) });
    writeRec(buf[rec_bytes .. 2 * rec_bytes], .{ .seq = q1.rank_id, .rows = @intCast(ids1.len), .prompt_len = @intCast(if (has_t1) plen1 else 0), .flags = @as(u32, @intFromBool(last1)) | (if (has_t1) flag_taps else 0) });
    @memcpy(buf[2 * rec_bytes ..][0 .. ids0.len * 4], std.mem.sliceAsBytes(ids0));
    @memcpy(buf[2 * rec_bytes + ids0.len * 4 ..][0 .. ids1.len * 4], std.mem.sliceAsBytes(ids1));
    const h = try s.command(.{ .kind = .pair_forward, .arg = 2, .bytes = @intCast(total_bytes) }, buf);
    errdefer s.poison();
    const k0: TapRange = if (has_t0) keptTapRange(q0.fed, ids0.len, plen0) else .{};
    const k1: TapRange = if (has_t1) keptTapRange(q1.fed, ids1.len, plen1) else .{};
    const t0: ?Taps = if (has_t0 and k0.kept > 0) .{ .f = taps.?.f, .out = taps.?.out, .skip = k0.skip } else null;
    const t1: ?Taps = if (has_t1 and k1.kept > 0) .{ .f = taps.?.f, .out = taps.?.out + k0.kept * taps_row, .skip = k1.skip } else null;
    const h0: prompt.batch.Hooks = .{ .logits = if (last0) .last else .none, .prompt = true, .taps = t0 };
    const h1: prompt.batch.Hooks = .{ .logits = if (last1) .last else .none, .prompt = true, .taps = t1 };
    try halves.forwardPair(s.engine, Tri, tri, q0, ids0, h0, q1, ids1, h1);
    return h;
}

/// Rank 1: replay a `.pair_forward` frame and ingest any DFlash2 prompt taps.
pub fn recvPair(s: anytype, comptime Tri: type, tri: Tri, payload: []const u8) !void {
    const r0 = try readRec(payload[0..rec_bytes]);
    const r1 = try readRec(payload[rec_bytes .. 2 * rec_bytes]);
    const n0: usize = r0.rows;
    const n1: usize = r1.rows;
    if (2 * rec_bytes + (n0 + n1) * 4 != payload.len or r0.seq == r1.seq) return error.BadRankFrame;
    const q0 = s.seqs.get(r0.seq) orelse return error.UnknownRankSequence;
    const q1 = s.seqs.get(r1.seq) orelse return error.UnknownRankSequence;
    const ids = try s.gpa.alloc(u32, n0 + n1);
    defer s.gpa.free(ids);
    for (ids, 0..) |*v, i| v.* = std.mem.readInt(u32, payload[2 * rec_bytes + i * 4 ..][0..4], .little);
    try re.tokenIds(ids);
    const ids0 = ids[0..n0];
    const ids1 = ids[n0..];
    const has_t0 = (r0.flags & flag_taps) != 0;
    const has_t1 = (r1.flags & flag_taps) != 0;
    const taps = if (has_t0 or has_t1) try s.tapsFor(null) else null;
    const k0: TapRange = if (has_t0) keptTapRange(q0.fed, n0, r0.prompt_len) else .{};
    const k1: TapRange = if (has_t1) keptTapRange(q1.fed, n1, r1.prompt_len) else .{};
    const t0: ?Taps = if (has_t0 and k0.kept > 0) .{ .f = taps.?.f, .out = taps.?.out, .skip = k0.skip } else null;
    const t1: ?Taps = if (has_t1 and k1.kept > 0) .{ .f = taps.?.f, .out = taps.?.out + k0.kept * taps_row, .skip = k1.skip } else null;
    const h0: prompt.batch.Hooks = .{ .logits = if ((r0.flags & flag_last) != 0) .last else .none, .host_logits = false, .prompt = true, .taps = t0 };
    const h1: prompt.batch.Hooks = .{ .logits = if ((r1.flags & flag_last) != 0) .last else .none, .host_logits = false, .prompt = true, .taps = t1 };
    try halves.forwardPair(s.engine, Tri, tri, q0, ids0, h0, q1, ids1, h1);
    if (s.drafter_hook) |hk| {
        if (hk.prompt_many) |pm| {
            var items: [2]re.Session.PromptItem = undefined;
            var ni: usize = 0;
            if (has_t0 and k0.kept > 0) {
                items[ni] = .{ .id = r0.seq, .row0 = 0, .at = q0.fed - n0 + k0.skip, .rows = k0.kept, .len = r0.prompt_len };
                ni += 1;
            }
            if (has_t1 and k1.kept > 0) {
                items[ni] = .{ .id = r1.seq, .row0 = k0.kept, .at = q1.fed - n1 + k1.skip, .rows = k1.kept, .len = r1.prompt_len };
                ni += 1;
            }
            if (ni > 0) try pm(hk.ctx, items[0..ni]);
            return;
        }
        if (has_t0 and k0.kept > 0) try hk.prompt(hk.ctx, r0.seq, q0, 0, q0.fed - n0 + k0.skip, k0.kept, r0.prompt_len);
        if (has_t1 and k1.kept > 0) try hk.prompt(hk.ctx, r1.seq, q1, k0.kept, q1.fed - n1 + k1.skip, k1.kept, r1.prompt_len);
    }
}

/// Rank 0: several short prompt chunks in one shared pass on both ranks.
pub fn sendShared(
    s: anytype,
    comptime Tri: type,
    tri: Tri,
    parts: []const share.Part,
    plens: []const usize,
    taps: ?Taps,
    out: u64,
) !void {
    const h = try sendSharedBegin(s, Tri, tri, parts, plens, taps, out);
    errdefer s.poison();
    try s.ack(h);
}

/// Rank 0: send `.shared_forward` and run rank 0's pass, returning `h` to overlap DFlash2 ingest before `ack`.
pub fn sendSharedBegin(
    s: anytype,
    comptime Tri: type,
    tri: Tri,
    parts: []const share.Part,
    plens: []const usize,
    taps: ?Taps,
    out: u64,
) !wire.Header {
    if (parts.len < 2 or parts.len > share.max_parts or parts.len != plens.len) return error.UnsupportedRankOperation;
    var total: usize = 0;
    for (parts) |p| {
        if (p.ids.len == 0 or p.seq.rank_id == 0 or p.seq.fed + p.ids.len > p.seq.cap) return error.UnsupportedRankOperation;
        try re.tokenIds(p.ids);
        total += p.ids.len;
    }
    const hdr_bytes = parts.len * rec_bytes;
    const total_bytes = hdr_bytes + total * 4;
    if (total_bytes > wire.max_payload) return error.UnsupportedRankOperation;
    const buf = try s.gpa.alloc(u8, total_bytes);
    defer s.gpa.free(buf);
    var off: usize = hdr_bytes;
    for (parts, plens, 0..) |p, plen, i| {
        const has_t = taps != null and plen > 0;
        writeRec(buf[i * rec_bytes ..][0..rec_bytes], .{
            .seq = p.seq.rank_id,
            .rows = @intCast(p.ids.len),
            .prompt_len = @intCast(if (has_t) plen else 0),
            .flags = @as(u32, @intFromBool(p.last)) | (if (has_t) flag_taps else 0),
        });
        @memcpy(buf[off..][0 .. p.ids.len * 4], std.mem.sliceAsBytes(p.ids));
        off += p.ids.len * 4;
    }
    const h = try s.command(.{ .kind = .shared_forward, .arg = parts.len, .bytes = @intCast(total_bytes) }, buf);
    errdefer s.poison();
    try share.runRank(s.engine, Tri, tri, parts, taps, out, true);
    return h;
}

/// Rank 1: replay a `.shared_forward` frame and ingest any DFlash2 prompt taps.
pub fn recvShared(s: anytype, comptime Tri: type, tri: Tri, logits: u64, h: wire.Header, payload: []const u8) !void {
    const np: usize = @intCast(h.arg);
    const hdr_bytes = np * rec_bytes;
    var recs: [share.max_parts]Rec = undefined;
    var total: usize = 0;
    var need_taps = false;
    for (0..np) |i| {
        recs[i] = try readRec(payload[i * rec_bytes ..][0..rec_bytes]);
        total += recs[i].rows;
        if ((recs[i].flags & flag_taps) != 0) need_taps = true;
    }
    if (hdr_bytes + total * 4 != payload.len) return error.BadRankFrame;
    const ids = try s.gpa.alloc(u32, total);
    defer s.gpa.free(ids);
    for (ids, 0..) |*v, i| v.* = std.mem.readInt(u32, payload[hdr_bytes + i * 4 ..][0..4], .little);
    try re.tokenIds(ids);
    var parts: [share.max_parts]share.Part = undefined;
    var at: usize = 0;
    for (0..np) |i| {
        const q = s.seqs.get(recs[i].seq) orelse return error.UnknownRankSequence;
        const n: usize = recs[i].rows;
        parts[i] = .{ .seq = q, .ids = ids[at..][0..n], .last = (recs[i].flags & flag_last) != 0 };
        at += n;
    }
    const taps = if (need_taps) try s.tapsFor(null) else null;
    try share.runRank(s.engine, Tri, tri, parts[0..np], taps, logits, false);
    if (s.drafter_hook) |hk| {
        if (hk.prompt_many) |pm| {
            var items: [share.max_parts]re.Session.PromptItem = undefined;
            var ni: usize = 0;
            var row0: usize = 0;
            for (0..np) |i| {
                const n: usize = recs[i].rows;
                if ((recs[i].flags & flag_taps) != 0) {
                    items[ni] = .{ .id = recs[i].seq, .row0 = row0, .at = parts[i].seq.fed - n, .rows = n, .len = recs[i].prompt_len };
                    ni += 1;
                }
                row0 += n;
            }
            if (ni > 0) try pm(hk.ctx, items[0..ni]);
            return;
        }
        var row0: usize = 0;
        for (0..np) |i| {
            const n: usize = recs[i].rows;
            if ((recs[i].flags & flag_taps) != 0) try hk.prompt(hk.ctx, recs[i].seq, parts[i].seq, row0, parts[i].seq.fed - n, n, recs[i].prompt_len);
            row0 += n;
        }
    }
}

test "pair and shared forward frames validate shape and round-trip records" {
    const t = std.testing;
    try shapePair(.{ .kind = .pair_forward, .arg = 2, .bytes = 2 * rec_bytes + 8 });
    try t.expectError(error.BadRankFrame, shapePair(.{ .kind = .pair_forward, .arg = 1, .bytes = 2 * rec_bytes + 8 }));
    try t.expectError(error.BadRankFrame, shapePair(.{ .kind = .pair_forward, .arg = 2, .bytes = 2 * rec_bytes + 4 }));
    try shapeShared(.{ .kind = .shared_forward, .arg = 3, .bytes = 3 * rec_bytes + 12 });
    try t.expectError(error.BadRankFrame, shapeShared(.{ .kind = .shared_forward, .arg = 1, .bytes = rec_bytes + 4 }));
    try t.expectError(error.BadRankFrame, shapeShared(.{ .kind = .shared_forward, .arg = share.max_parts + 1, .bytes = (share.max_parts + 1) * (rec_bytes + 4) }));
    var buf: [rec_bytes]u8 = undefined;
    const r: Rec = .{ .seq = 42, .rows = 2048, .prompt_len = 2764, .flags = flag_last | flag_taps };
    writeRec(&buf, r);
    try t.expectEqualDeep(r, try readRec(&buf));
    buf[16] = 0xff;
    try t.expectError(error.BadRankFrame, readRec(&buf));
    const kr = keptTapRange(0, 2764, 2764);
    try t.expectEqual(@as(usize, 716), kr.skip);
    try t.expectEqual(@as(usize, 2048), kr.kept);
    const kr2 = keptTapRange(0, 500, 3000);
    try t.expectEqual(@as(usize, 500), kr2.skip);
    try t.expectEqual(@as(usize, 0), kr2.kept);
}
