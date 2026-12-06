//! Flash-Next follower rank command dispatch loop (follow and apply).
const std = @import("std");
const cuda = @import("cuda");
const wt = @import("cuda_prompt_wt.zig");
const prompt = @import("cuda_prompt.zig");
const mtp = @import("cuda_mtp.zig");
const wire = @import("cuda_rank_wire.zig");
const verify_mod = @import("cuda_rank_verify.zig");
const round_frame = @import("cuda_rank_round.zig");
const lockstep = @import("cuda_lockstep.zig");
const snaps = @import("cuda_snap.zig");
const re = @import("cuda_rank_engine.zig");
const Taps = re.Taps;
const shape = re.shape;
const tokenIds = re.tokenIds;
const round_streams = re.round_streams;
const verify_rows = mtp.max_rows;

pub fn follow(s: anytype, comptime Tri: type, tri: Tri, logits: u64) !void {
    if (s.rank != 1) return error.BadRank;
    errdefer s.poison();
    const payload = try s.gpa.alloc(u8, wire.max_payload);
    defer s.gpa.free(payload);
    while (true) {
        const h = try s.link.receiveHeader(null);
        if (h.sequence != s.next) return error.BadRankFrame;
        s.next = std.math.add(u64, s.next, 1) catch return error.BadRankFrame;
        try s.link.receive(payload[0..h.bytes], wire.deadline(30_000));
        const stop = apply(s, Tri, tri, logits, h, payload[0..h.bytes]) catch |err| {
            s.link.sendHeader(.{ .kind = .ack, .sequence = h.sequence, .object = h.object, .flags = 2 }, wire.deadline(30_000)) catch {};
            return err;
        };
        try s.link.sendHeader(.{ .kind = .ack, .sequence = h.sequence, .object = h.object }, wire.deadline(30_000));
        if (stop) {
            s.stopped = true;
            s.available.store(false, .release);
            return;
        }
    }
}

fn apply(s: anytype, comptime Tri: type, tri: Tri, logits: u64, h: wire.Header, payload: []const u8) !bool {
    try shape(h);
    switch (h.kind) {
        .create => {
            if (s.seqs.contains(h.object)) return error.BadRankFrame;
            const cap: usize = @intCast(h.arg);
            const q = try s.gpa.create(prompt.Seq);
            errdefer s.gpa.destroy(q);
            var pooled_blocks: ?[2]cuda.DeviceBuffer = null;
            errdefer if (pooled_blocks) |bs| {
                s.parts.giveSeq(s.gpa, bs[0]);
                s.parts.giveKv(s.gpa, bs[1]);
            };
            if (s.parts.on) {
                const seq_parts = @import("cuda_seq_parts.zig");
                if (s.parts.takeSeq(s.engine.driver, seq_parts.seqPartsBytes(s.engine.heads))) |bs| {
                    if (s.parts.takeKv(s.engine.driver, seq_parts.kvBlockBytes(cap, s.engine.heads))) |bk| {
                        pooled_blocks = .{ bs, bk };
                    } else |_| s.parts.giveSeq(s.gpa, bs);
                } else |_| {}
            }
            q.* = if (pooled_blocks) |bs|
                try @import("cuda_seq_parts.zig").newSeqBlocks(s.engine, cap, bs[0], bs[1])
            else
                try s.engine.newSeq(cap);
            errdefer q.deinit(s.gpa);
            if (pooled_blocks) |bs| {
                try s.seq_blocks.put(s.gpa, h.object, bs);
                pooled_blocks = null; // owned by seq_blocks from here
            }
            errdefer if (s.seq_blocks.fetchRemove(h.object)) |kv| {
                s.parts.giveSeq(s.gpa, kv.value[0]);
                s.parts.giveKv(s.gpa, kv.value[1]);
            };
            q.rank_id = h.object;
            try s.seqs.put(s.gpa, h.object, q);
            errdefer _ = s.seqs.remove(h.object);
            if (s.drafter_hook) |hk| try hk.created(hk.ctx, h.object, q);
        },
        .media => {
            const q = s.seqs.get(h.object) orelse return error.UnknownRankSequence;
            try @import("cuda_rank_media.zig").receive(s, q, h, payload);
        },
        .forward => {
            const q = s.seqs.get(h.object) orelse return error.UnknownRankSequence;
            const ids = try s.gpa.alloc(u32, payload.len / 4);
            defer s.gpa.free(ids);
            for (ids, 0..) |*v, i| v.* = std.mem.readInt(u32, payload[i * 4 ..][0..4], .little);
            try tokenIds(ids);
            // arg ≥ 1: the chunk writes DFlash2's prompt taps, as rank 0's did, and its rows join the drafter ring
            try s.engine.forward(Tri, tri, q, ids, .{ .logits = @fromBackingInt(@intCast(h.flags & 0xff)), .halves = h.flags >> 8 == 1, .taps = if (h.arg != 0) try s.tapsFor(null) else null });
            if (h.arg != 0) if (s.drafter_hook) |hk| try hk.prompt(hk.ctx, h.object, q, 0, q.fed - ids.len, ids.len, @intCast(h.arg));
        },
        .pair_forward => try @import("cuda_rank_pair.zig").recvPair(s, Tri, tri, payload),
        .shared_forward => try @import("cuda_rank_pair.zig").recvShared(s, Tri, tri, logits, h, payload),
        .round => {
            const f = try round_frame.decode(payload, round_frame.max_rows);
            if (f.kind != .decode and !s.drafting) return error.UnsupportedRankOperation;
            var seqs: [round_frame.max_lanes]*prompt.Seq = undefined;
            for (0..f.count) |i| {
                seqs[i] = s.seqs.get(f.seqs[i]) orelse return error.UnknownRankSequence;
                if (seqs[i].fed + f.rows[i] > seqs[i].cap) return error.UnexpectedTensor;
            }
            // a drafter call: rank 1's replay, its block pass pairing with rank 0's; no pass, no graph action
            if (f.kind == .draft) {
                const hk = s.drafter_hook orelse return error.UnsupportedRankOperation;
                try hk.round(hk.ctx, &f, seqs[0..f.count]);
                return false;
            }
            const taps = try s.tapsFor(&f);
            // rank 0's graph actions for this round's passes, applied in order: no policy of its own here
            try s.lock.follow(f.actionList());
            errdefer s.lock.abandon();
            switch (f.kind) {
                .decode => {
                    var ids: [round_frame.max_lanes]u32 = undefined;
                    for (ids[0..f.count], 0..) |*id, i| id.* = std.mem.readInt(u32, f.tokens[i * 4 ..][0..4], .little);
                    // flags bit 0: the split head picks the ids (the leader's Engine.picksOnly)
                    _ = try s.engine.round(Tri, tri, seqs[0..f.count], ids[0..f.count], logits, null, &.{}, h.flags == 1);
                },
                .window => {
                    var ids: [mtp.max_rows]u32 = undefined;
                    const ops: mtp.Ops(Tri) = .{ .e = s.engine, .tri = tri, .h = undefined, .taps = taps };
                    try ops.verifyHead(seqs[0], try s.window(seqs[0]), f.lane(0, &ids), null, (h.flags & 1) != 0, @intCast(h.flags >> 8), false);
                },
                .windows => try verify_mod.receive(s, Tri, tri, &f, seqs[0..f.count], logits, taps, (h.flags & 1) != 0, @intCast(h.flags >> 8)),
                .draft => unreachable, // replayed above, no pass
            }
            try s.lock.close();
        },
        .keep => {
            if (h.flags == 1) {
                try s.applyKeeps(Tri, tri, h, payload);
                return false;
            }
            if (!s.drafting) return error.UnsupportedRankOperation;
            const q = s.seqs.get(h.object) orelse return error.UnknownRankSequence;
            const d = s.windows.getPtr(h.object) orelse return error.CannotRewind;
            var acts: [lockstep.max_actions]lockstep.Action = undefined;
            try s.lock.follow(try round_frame.actionsOf(payload, &acts));
            errdefer s.lock.abandon();
            const ops: mtp.Ops(Tri) = .{ .e = s.engine, .tri = tri, .h = undefined };
            try ops.rollback(q, d, @intCast(h.arg));
            try s.lock.close();
            try s.finish();
        },
        .drop_seq => {
            cuda.completion.drain(s.engine.driver, s.engine.stream.*, "flashnext: rank 1 drop_seq did not drain");
            s.engine.round_graph.clear();
            if (s.drafter_hook) |hk| if (s.seqs.contains(h.object)) hk.dropped(hk.ctx, h.object);
            if (s.windows.fetchRemove(h.object)) |entry| {
                var d = entry.value;
                d.deinit();
            }
            const entry = s.seqs.fetchRemove(h.object) orelse return error.UnknownRankSequence;
            entry.value.deinit(s.gpa);
            s.gpa.destroy(entry.value);
            // return pooled blocks after both d.deinit() and q.deinit() (Draft.settle swaps views between them)
            if (s.draft_blocks.fetchRemove(h.object)) |dkv| s.parts.giveDraft(s.gpa, dkv.value);
            if (s.seq_blocks.fetchRemove(h.object)) |skv| {
                s.parts.giveSeq(s.gpa, skv.value[0]);
                s.parts.giveKv(s.gpa, skv.value[1]);
            }
        },
        .save => {
            if (s.saved.contains(h.arg)) return error.BadRankFrame;
            const q = s.seqs.get(h.object) orelse return error.UnknownRankSequence;
            if (s.windows.getPtr(h.object)) |w| {
                const ops: mtp.Ops(Tri) = .{ .e = s.engine, .tri = tri, .h = undefined };
                try ops.flushLate(q, w); // the state holds them as the leader's does
            }
            const kept = try s.saveHere(q, null);
            errdefer s.dropHere(kept);
            try s.saved.put(s.gpa, h.arg, kept);
        },
        .restore => {
            const q = s.seqs.get(h.object) orelse return error.UnknownRankSequence;
            const kept = s.saved.get(h.arg) orelse return error.UnknownRankSnapshot;
            try s.engine.joinRollback();
            try snaps.restore(s.engine.stream.*, q, null, kept);
            if (s.windows.getPtr(h.object)) |w| w.reset(); // its pending rows were the old state's
            if (s.drafter_hook) |hk| try hk.restored(hk.ctx, h.object, q);
        },
        .drop_snap => {
            const entry = s.saved.fetchRemove(h.object) orelse return error.UnknownRankSnapshot;
            s.dropHere(entry.value);
        },
        .stop => return true,
        else => return error.BadRankFrame,
    }
    return false;
}
