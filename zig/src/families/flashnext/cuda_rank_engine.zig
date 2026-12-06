//! Leader-owned operations replayed on the other CUDA rank; sequence and cache identities survive map relocation.
const std = @import("std");
const cuda = @import("cuda");
const prompt = @import("cuda_prompt.zig");
const snaps = @import("cuda_snap.zig");
const host_snaps = @import("cuda_host_snaps.zig");
const wire = @import("cuda_rank_wire.zig");
const Collective = @import("cuda_collective.zig").Collective;
const wt = @import("cuda_prompt_wt.zig");
const mtp = @import("cuda_mtp.zig");
const verify_rows = @import("cuda_rank_verify.zig");
const round_frame = @import("cuda_rank_round.zig");
const lockstep = @import("cuda_lockstep.zig");

/// A batched keep frame's lane record: the sequence u64, the rows kept u32, 0 u32.
pub const keep_lane_bytes = 16;

const id_mod = @import("cuda_rank_identity.zig");
pub const Identity = id_mod.Identity;
pub const identity = id_mod.identity;
pub const linkWait = id_mod.linkWait;
const follow_mod = @import("cuda_rank_follow.zig");

pub const Session = struct {
    gpa: std.mem.Allocator,
    rank: usize,
    benchmark_group: ?[]const u8 = null,
    link: wire.Link,
    /// NCCL (ModelOpt ranks: the step's collectives, media broadcasts); null with the two-card split, whose step
    collective: ?Collective,
    engine: *prompt.Engine = undefined,
    next: u64 = 1,
    next_object: u64 = 1,
    seqs: std.AutoHashMapUnmanaged(u64, *prompt.Seq) = .empty,
    saved: std.AutoHashMapUnmanaged(u64, *snaps.Snap) = .empty,
    /// Kept states in pinned host memory (the backend's pool, set by Cuda's place): saved, restored from and dropped he
    host_pool: ?*@import("cuda_host_snaps.zig").Pool = null,
    host_cap: u64 = 0,
    windows: std.AutoHashMapUnmanaged(u64, mtp.Draft) = .empty,
    /// Rank 1's pooled lane blocks (Parts) and per-sequence block ownership (freed/returned after d.deinit + q.deinit).
    parts: @import("cuda_lane_parts.zig").Parts = .{},
    seq_blocks: std.AutoHashMapUnmanaged(u64, [2]cuda.DeviceBuffer) = .empty,
    draft_blocks: std.AutoHashMapUnmanaged(u64, cuda.DeviceBuffer) = .empty,
    drafting: bool = false,
    stopped: bool = false,
    available: std.atomic.Value(bool) = .init(true),
    /// Graph actions in lockstep (cuda_lockstep): rank 0 decides them and sends them in each command's frame.
    lock: lockstep.Lockstep = .{ .role = .lead },
    /// Rank 0: the command under way, its body and, once its frame went out, the header sent (for its ack).
    out: [round_frame.max_bytes]u8 = undefined,
    out_len: usize = 0,
    out_header: wire.Header = .{ .kind = .stop },
    out_sent: ?wire.Header = null,
    /// Rank 0: a drafter call's (or batched keep's) frame sent without waiting (its block pass pairs with rank 1's): ac
    draft_sent: ?wire.Header = null,
    /// Rank 1: DFlash2's hooks (GuardImpl), its drafter slots kept by Seq.rank_id beside rank 0's.
    drafter_hook: ?DrafterHook = null,

    pub const PromptItem = struct { id: u64, row0: usize, at: usize, rows: usize, len: usize };

    /// Rank 1's DFlash2: what it does as rank 0's commands arrive.
    pub const DrafterHook = struct {
        ctx: *anyopaque,
        /// A drafter call's frame (kind draft): its lanes' blocks (Frame.block, ≤ 16, request order); rank 1 replays th
        round: *const fn (ctx: *anyopaque, f: *const round_frame.Frame, seqs: []const *prompt.Seq) anyerror!void,
        /// A prompt chunk with taps just ran at `row0` of taps_prefill: its `rows` rows at `at` join the drafter ring.
        prompt: *const fn (ctx: *anyopaque, id: u64, q: *prompt.Seq, row0: usize, at: usize, rows: usize, len: usize) anyerror!void,
        /// Batched prompt tap ingest for several streams in one `dr.ingest` call (optional).
        prompt_many: ?*const fn (ctx: *anyopaque, items: []const PromptItem) anyerror!void = null,
        /// The taps a replayed pass writes, at rank 0's rows: a drafted window's frame (its lanes' taps rows), or a
        taps: *const fn (ctx: *anyopaque, f: ?*const round_frame.Frame) ?Taps,
        /// A sequence made (its drafter slot), restored from a snapshot (its ring restarted), dropped (its slot freed).
        created: *const fn (ctx: *anyopaque, id: u64, q: *prompt.Seq) anyerror!void,
        restored: *const fn (ctx: *anyopaque, id: u64, q: *prompt.Seq) anyerror!void,
        dropped: *const fn (ctx: *anyopaque, id: u64) void,
    };
    pub const Taps = @import("dflash_taps.zig").Taps;

    /// Rank 0's DFlash2 extras for a round: each lane's taps row in the frame (none by default), the taps its own pass
    pub const Extra = struct { rows: ?[]const u32 = null, taps: ?Taps = null, picks: ?[]u32 = null, topk: u16 = 0 };

    /// Rank 1: the taps rank 0's pass wrote (`f` a round frame whose lanes name taps rows, or null: a prompt chunk's).
    pub fn tapsFor(s: *const Session, f: ?*const round_frame.Frame) !?Taps {
        if (f) |fr| {
            const any = for (fr.taps[0..fr.count]) |row| {
                if (row != round_frame.no_taps) break true;
            } else false;
            if (!any) return null;
        }
        const hk = s.drafter_hook orelse return error.UnsupportedRankOperation;
        return hk.taps(hk.ctx, f) orelse error.UnsupportedRankOperation;
    }

    /// `wait_ms` bounds the link and the hello: the peer may still be reading every byte for its digest (`linkWait`).
    pub fn init(a: std.mem.Allocator, io: std.Io, host: []const u8, port: u16, rank: usize, mine: Identity, wait_ms: u64, nccl: bool) !*Session {
        if (rank > 1) return error.BadRank;
        const s = try a.create(Session);
        errdefer a.destroy(s);
        if (wait_ms > 60_000) std.log.info("flashnext: rank {d} waits up to {d} min for rank {d} and its checkpoint digest", .{ rank, wait_ms / 60_000, 1 - rank });
        const secret = @import("sys").rank_auth.Secret.fromEnv() catch |e| {
            std.log.err("flashnext: {s}", .{@import("sys").rank_auth.explain(e) orelse @errorName(e)});
            return error.RankSecret;
        };
        const link = try wire.Link.open(io, host, port, rank, wait_ms, &secret);
        errdefer link.close();
        const until = wire.deadline(wait_ms);
        var peer: Identity = undefined;
        const hello: wire.Header = .{ .kind = .hello, .arg = rank, .bytes = @sizeOf(Identity) };
        if (rank == 0) {
            try link.sendHeader(hello, until);
            try link.send(std.mem.asBytes(&mine), until);
            const h = try link.receiveHeader(until);
            if (h.kind != .hello or h.sequence != 0 or h.arg != 1 or h.bytes != @sizeOf(Identity) or h.flags != 0 or h.object != 0) return error.RankIdentity;
            try link.receive(std.mem.asBytes(&peer), until);
        } else {
            const h = try link.receiveHeader(until);
            if (h.kind != .hello or h.sequence != 0 or h.arg != 0 or h.bytes != @sizeOf(Identity) or h.flags != 0 or h.object != 0) return error.RankIdentity;
            try link.receive(std.mem.asBytes(&peer), until);
            try link.sendHeader(hello, until);
            try link.send(std.mem.asBytes(&mine), until);
        }
        if (!sameIdentity(mine, peer)) return error.RankIdentity;
        s.* = .{ .gpa = a, .rank = rank, .link = link, .collective = if (nccl) try Collective.init(link, rank, 30_000) else null, .drafting = mine.mtp == 1, .lock = .{ .role = if (rank == 0) .lead else .follow } };
        return s;
    }

    pub fn healthy(s: *const Session) bool {
        if (!s.available.load(.acquire)) return false;
        s.link.checkPeer() catch return false;
        return true;
    }

    pub fn poison(s: *Session) void {
        s.stopped = true;
        s.available.store(false, .release);
        if (s.collective) |*c| c.abort();
        _ = std.c.shutdown(s.link.fd, std.posix.SHUT.RDWR);
    }

    pub fn deinit(s: *Session) void {
        if (s.rank == 0 and !s.stopped) {
            const h = s.command(.{ .kind = .stop }, &.{}) catch null;
            if (h) |sent| s.ack(sent) catch s.poison();
        }
        var wi = s.windows.valueIterator();
        while (wi.next()) |d| d.deinit();
        s.windows.deinit(s.gpa);
        if (s.benchmark_group) |b| s.gpa.free(b);
        if (s.collective) |*c| c.deinit();
        var qi = s.seqs.valueIterator();
        while (qi.next()) |q| {
            q.*.deinit(s.gpa);
            s.gpa.destroy(q.*);
        }
        s.seqs.deinit(s.gpa);
        var di = s.draft_blocks.valueIterator();
        while (di.next()) |b| b.free();
        s.draft_blocks.deinit(s.gpa);
        var sbi = s.seq_blocks.valueIterator();
        while (sbi.next()) |bs| {
            bs[0].free();
            bs[1].free();
        }
        s.seq_blocks.deinit(s.gpa);
        s.parts.deinit(s.gpa);
        var si = s.saved.valueIterator();
        while (si.next()) |saved| snaps.drop(s.gpa, s.engine.stream.*, saved.*);
        s.saved.deinit(s.gpa);
        s.link.close();
        s.gpa.destroy(s);
    }

    /// Every rank's host budgets the same number of streams and cache bytes, using the least local room.
    pub fn room(s: *Session, local: u64) !u64 {
        const until = wire.deadline(600_000);
        errdefer s.poison();
        const mine: wire.Header = .{ .kind = .ready, .arg = local };
        const peer = if (s.rank == 0) peer: {
            try s.link.sendHeader(mine, until);
            break :peer try s.link.receiveHeader(until);
        } else peer: {
            const h = try s.link.receiveHeader(until);
            try s.link.sendHeader(mine, until);
            break :peer h;
        };
        if (peer.kind != .ready or peer.sequence != 0 or peer.object != 0 or peer.bytes != 0 or peer.flags != 0) return error.BadRankFrame;
        return @min(local, peer.arg);
    }

    /// The first collective once the peer has loaded: the load-ready exchange bounds the wait; a closed link ends it.
    pub fn afterLoad(s: *Session, io: std.Io, ctx: *const cuda.Context, stream: cuda.Stream) !void {
        _ = try s.room(std.math.maxInt(u64));
        if (s.collective) |*c| s.benchmark_group = try @import("core").benchmark_group.cuda(s.gpa, io, ctx, c, stream);
    }

    /// NCCL failed (no NCCL: never; the mailbox's failures surface at Engine.complete).
    pub fn failed(s: *const Session) bool {
        return if (s.collective) |c| c.failed else false;
    }

    /// The stream drained at a host-visible boundary: NCCL's wait with its peer checks, else the engine's.
    pub fn finish(s: *Session) !void {
        if (s.collective) |*c| return c.finish(s.engine.stream.*);
        return s.engine.complete();
    }

    pub fn command(s: *Session, input: wire.Header, payload: []const u8) !wire.Header {
        if (s.rank != 0 or s.stopped or s.failed()) return error.RankDisconnected;
        if (payload.len > wire.max_payload or input.bytes != payload.len) return error.BadRankFrame;
        errdefer s.poison();
        // a drafter call's frame went out unacked (drafterCall): its ack first, in order
        if (s.draft_sent) |d| {
            s.draft_sent = null;
            try s.ack(d);
        }
        var h = input;
        h.sequence = s.next;
        s.next = std.math.add(u64, s.next, 1) catch return error.BadRankFrame;
        const until = wire.deadline(30_000);
        try s.link.sendHeader(h, until);
        try s.link.send(payload, until);
        return h;
    }

    pub fn ack(s: *Session, sent: wire.Header) !void {
        errdefer s.poison();
        const h = try s.link.receiveHeader(wire.deadline(30_000));
        if (h.kind != .ack or h.sequence != sent.sequence or h.object != sent.object or h.bytes != 0 or h.arg != 0) return error.BadRankFrame;
        if (h.flags == 1) return error.OutOfDeviceMemory;
        if (h.flags != 0) return error.RemoteRank;
    }

    /// Rank 0: a DFlash2 drafter call's lanes (`blocks`, dflash_frame.Lane packed, its seq at bytes 0..8; ≤ 16), sent
    pub fn drafterCall(s: *Session, blocks: []const round_frame.Block) !void {
        if (blocks.len == 0 or blocks.len > round_frame.max_drafter_lanes) return error.UnsupportedRankOperation;
        var seqs: [round_frame.max_drafter_lanes]u64 = undefined;
        const none: [round_frame.max_drafter_lanes][]const u32 = @splat(&.{});
        for (blocks, seqs[0..blocks.len]) |*b, *id| id.* = std.mem.readInt(u64, b[0..8], .little);
        const body = try round_frame.encode(.draft, seqs[0..blocks.len], none[0..blocks.len], null, blocks, 0, &s.out);
        s.draft_sent = try s.command(.{ .kind = .round, .bytes = @intCast(body.len) }, body);
    }

    pub fn create(s: *Session, cap: usize) !prompt.Seq {
        var q = try s.engine.newSeq(cap);
        errdefer q.deinit(s.gpa);
        const id = s.next_object;
        s.next_object = std.math.add(u64, id, 1) catch return error.BadRankFrame;
        const h = try s.command(.{ .kind = .create, .object = id, .arg = cap }, &.{});
        try s.ack(h);
        q.rank_id = id;
        return q;
    }

    /// `create` backed by caller-owned pooled sequence and KV blocks on rank 0 (zero cuMemAlloc when pooled).
    pub fn createIn(s: *Session, cap: usize, part_seq: cuda.DeviceBuffer, part_kv: cuda.DeviceBuffer) !prompt.Seq {
        const seq_parts = @import("cuda_seq_parts.zig");
        var q = try seq_parts.newSeqBlocks(s.engine, cap, part_seq, part_kv);
        errdefer q.deinit(s.gpa);
        const id = s.next_object;
        s.next_object = std.math.add(u64, id, 1) catch return error.BadRankFrame;
        const h = try s.command(.{ .kind = .create, .object = id, .arg = cap }, &.{});
        try s.ack(h);
        q.rank_id = id;
        return q;
    }

    pub fn drop(s: *Session, q: *prompt.Seq) void {
        s.engine.round_graph.clear();
        if (!s.stopped) {
            const h = s.command(.{ .kind = .drop_seq, .object = q.rank_id }, &.{}) catch {
                s.poison();
                q.deinit(s.gpa);
                return;
            };
            s.ack(h) catch s.poison();
        }
        q.deinit(s.gpa);
    }

    pub const setMedia = @import("cuda_rank_media.zig").send;

    pub const forwardPair = @import("cuda_rank_pair.zig").sendPair;
    pub const forwardPairBegin = @import("cuda_rank_pair.zig").sendPairBegin;
    pub const sharedPrompt = @import("cuda_rank_pair.zig").sendShared;
    pub const sharedPromptBegin = @import("cuda_rank_pair.zig").sendSharedBegin;

    /// A prompt forward on both ranks (eager: no graph action). The frame's flags: the logits kind, and bit 8 whether t
    pub fn forward(s: *Session, comptime Tri: type, tri: Tri, q: *prompt.Seq, ids: []const u32, hooks: prompt.batch.Hooks, prompt_len: usize) !void {
        if (ids.len == 0 or ids.len > wire.max_payload / 4 or q.fed + ids.len > q.cap or hooks.keep != null or hooks.logits == .all) return error.UnsupportedRankOperation;
        if (hooks.taps != null and (prompt_len == 0 or prompt_len > prompt.max_tokens)) return error.UnsupportedRankOperation;
        try tokenIds(ids);
        var mine = hooks;
        mine.halves = @import("cuda_tp2_halves.zig").fits(s.engine, q, ids.len, hooks);
        const flags = @as(u32, @backingInt(hooks.logits)) | @as(u32, @intFromBool(mine.halves.?)) << 8;
        const h = try s.command(.{ .kind = .forward, .object = q.rank_id, .arg = if (hooks.taps != null) prompt_len else 0, .bytes = @intCast(ids.len * 4), .flags = flags }, std.mem.sliceAsBytes(ids));
        errdefer s.poison();
        try s.engine.forward(Tri, tri, q, ids, mine);
        try s.ack(h);
    }

    /// Rank 0: `h` with the body `out[0..len]` opens a command; the passes' graph actions follow it in one message,
    pub fn lead(s: *Session, h: wire.Header, len: usize) !void {
        if (s.rank != 0 or s.stopped or s.failed()) return error.RankDisconnected;
        s.out_header = h;
        s.out_len = len;
        s.out_sent = null;
        s.lock.lead(.{ .ctx = s, .call = sendOpened });
    }

    pub fn sendOpened(ctx: *anyopaque, actions: []const lockstep.Action) anyerror!void {
        const s: *Session = @ptrCast(@alignCast(ctx));
        const payload = try round_frame.withActions(&s.out, s.out_len, actions);
        var h = s.out_header;
        h.bytes = @intCast(payload.len);
        s.out_sent = try s.command(h, payload);
    }

    /// Rank 0: the opened command sent (if no pass sent it), then its ack.
    pub fn led(s: *Session) !void {
        try s.lock.close();
        try s.ack(s.out_sent orelse return error.BadRankFrame);
    }

    /// One decode round on both ranks; `picks` / `need` as Engine.round's. The frame carries the lanes, their tokens an
    pub fn round(s: *Session, comptime Tri: type, tri: Tri, seqs: []const *prompt.Seq, ids: []const u32, out: u64, picks: ?[]u32, need: []const bool, extra: Extra) !bool {
        if (seqs.len == 0 or seqs.len != ids.len or seqs.len > round_frame.max_lanes) return error.UnsupportedRankOperation;
        var lanes: [round_frame.max_lanes]u64 = undefined;
        var rows: [round_frame.max_lanes][]const u32 = undefined;
        for (seqs, 0..) |q, i| {
            if (q.rank_id == 0 or q.fed >= q.cap) return error.UnexpectedTensor;
            lanes[i] = q.rank_id;
            rows[i] = ids[i..][0..1];
        }
        const body = try round_frame.encode(.decode, lanes[0..seqs.len], rows[0..seqs.len], extra.rows, &.{}, round_frame.max_lanes, &s.out);
        const pick = s.engine.picksOnly(picks, need);
        try s.lead(.{ .kind = .round, .flags = @intFromBool(pick) }, body.len);
        errdefer s.poison();
        const got = try s.engine.round(Tri, tri, seqs, ids, out, picks, need, pick);
        try s.led();
        return got;
    }

    /// One drafted window on both ranks; both keep their own recurrent window, only the leader reads scores and rows.
    pub fn verify(s: *Session, comptime Tri: type, tri: Tri, q: *prompt.Seq, d: *mtp.Draft, ids: []const u32, extra: Extra) !void {
        if (!s.drafting or ids.len == 0 or ids.len > mtp.max_rows or q.fed + ids.len > q.cap or q.rank_id == 0) return error.UnsupportedRankOperation;
        const body = try round_frame.encode(.window, &.{q.rank_id}, &.{ids}, extra.rows, &.{}, mtp.max_rows, &s.out);
        const pick = extra.picks != null and s.engine.canVerifyPick();
        const topk: u16 = if (!pick and extra.topk > 0 and s.engine.canVerifyTopk()) extra.topk else 0;
        const flags: u32 = if (pick) 1 else (@as(u32, topk) << 8);
        try s.lead(.{ .kind = .round, .flags = flags }, body.len);
        errdefer s.poison();
        const ops: mtp.Ops(Tri) = .{ .e = s.engine, .tri = tri, .h = undefined, .taps = extra.taps };
        try ops.verifyHead(q, d, ids, if (pick) extra.picks else null, pick, topk, topk > 0);
        try s.led();
    }

    pub const verifyMany = verify_rows.send;

    pub fn keep(s: *Session, comptime Tri: type, tri: Tri, q: *prompt.Seq, d: *mtp.Draft, count: usize) !void {
        if (!s.drafting or count == 0 or count > d.rows) return error.CannotRewind;
        try s.lead(.{ .kind = .keep, .object = q.rank_id, .arg = count }, 0);
        errdefer s.poison();
        const ops: mtp.Ops(Tri) = .{ .e = s.engine, .tri = tri, .h = undefined };
        try ops.rollback(q, d, count);
        try s.lock.close();
        try s.finish();
        try s.ack(s.out_sent orelse return error.BadRankFrame);
    }

    /// Rollbacks for several lanes in one command (TF_FLASHNEXT_WINDOW_FAST): `counts[i]` rows kept of `ds[i]`'s window
    pub fn keepMany(s: *Session, comptime Tri: type, tri: Tri, seqs: []const *prompt.Seq, ds: []const *mtp.Draft, counts: []const usize) !void {
        if (!s.drafting or seqs.len != ds.len or seqs.len != counts.len) return error.UnsupportedRankOperation;
        var at: usize = 0;
        while (at < seqs.len) {
            var qs: [round_frame.max_lanes]*prompt.Seq = undefined;
            var wd: [round_frame.max_lanes]*mtp.Draft = undefined;
            var cs: [round_frame.max_lanes]usize = undefined;
            var n: usize = 0;
            while (at < seqs.len and n < round_frame.max_lanes) : (at += 1) {
                const d = ds[at];
                if (counts[at] == 0 or counts[at] > d.rows) return error.CannotRewind;
                if (!d.open and counts[at] == d.rows) continue;
                if (seqs[at].rank_id == 0) return error.UnsupportedRankOperation;
                qs[n] = seqs[at];
                wd[n] = d;
                cs[n] = counts[at];
                n += 1;
            }
            if (n > 0) try s.keepFrame(Tri, tri, qs[0..n], wd[0..n], cs[0..n]);
        }
    }

    fn keepFrame(s: *Session, comptime Tri: type, tri: Tri, seqs: []const *prompt.Seq, ds: []const *mtp.Draft, counts: []const usize) !void {
        for (seqs, counts, 0..) |q, c, i| {
            std.mem.writeInt(u64, s.out[i * keep_lane_bytes ..][0..8], q.rank_id, .little);
            std.mem.writeInt(u32, s.out[i * keep_lane_bytes + 8 ..][0..4], @intCast(c), .little);
            std.mem.writeInt(u32, s.out[i * keep_lane_bytes + 12 ..][0..4], 0, .little);
        }
        try s.lead(.{ .kind = .keep, .object = 0, .arg = seqs.len, .flags = 1 }, seqs.len * keep_lane_bytes);
        errdefer s.poison();
        const ops: mtp.Ops(Tri) = .{ .e = s.engine, .tri = tri, .h = undefined };
        try ops.rollbackMany(seqs, ds, counts);
        try s.lock.close();
        // no stream wait and no ack wait: the rollbacks are stream-ordered before the next command's work on both ranks
        s.draft_sent = s.out_sent orelse return error.BadRankFrame;
    }

    /// Rank 1: a batched keep's lanes (`payload`: a record a lane, then rank 0's graph actions), rolled back in order.
    pub fn applyKeeps(s: *Session, comptime Tri: type, tri: Tri, h: wire.Header, payload: []const u8) !void {
        if (!s.drafting) return error.UnsupportedRankOperation;
        const n: usize = @intCast(h.arg);
        var acts: [lockstep.max_actions]lockstep.Action = undefined;
        try s.lock.follow(try round_frame.actionsOf(payload[n * keep_lane_bytes ..], &acts));
        errdefer s.lock.abandon();
        const ops: mtp.Ops(Tri) = .{ .e = s.engine, .tri = tri, .h = undefined };
        var qs: [round_frame.max_lanes]*prompt.Seq = undefined;
        var ds: [round_frame.max_lanes]*mtp.Draft = undefined;
        var cs: [round_frame.max_lanes]usize = undefined;
        for (0..n) |i| {
            const id = std.mem.readInt(u64, payload[i * keep_lane_bytes ..][0..8], .little);
            cs[i] = std.mem.readInt(u32, payload[i * keep_lane_bytes + 8 ..][0..4], .little);
            qs[i] = s.seqs.get(id) orelse return error.UnknownRankSequence;
            ds[i] = s.windows.getPtr(id) orelse return error.CannotRewind;
        }
        try ops.rollbackMany(qs[0..n], ds[0..n], cs[0..n]);
        try s.lock.close();
    }

    pub fn window(s: *Session, q: *prompt.Seq) !*mtp.Draft {
        const item = try s.windows.getOrPut(s.gpa, q.rank_id);
        if (!item.found_existing) {
            errdefer _ = s.windows.remove(q.rank_id);
            item.value_ptr.* = try verify_rows.makeWindow(s, q);
        }
        return item.value_ptr;
    }

    /// This rank's copy of `q` (and the head's rows with `d`): in a pinned host buffer taken from the pool (or pinned,
    pub fn saveHere(s: *Session, q: *prompt.Seq, d: ?*mtp.Draft) !*snaps.Snap {
        try s.engine.joinRollback();
        const pool = s.host_pool orelse return snaps.save(s.gpa, s.engine.driver, s.engine.stream.*, q, d);
        const n: usize = snaps.bytes(q.fed, d != null, q.heads);
        const buf = pool.take(n) orelse try cuda.HostBuffer.alloc(s.engine.driver, host_snaps.rounded(n));
        const kept = snaps.saveIn(s.gpa, s.engine.driver, s.engine.stream.*, q, d, buf, true) catch |err| {
            pool.give(buf);
            return err;
        };
        const more = snaps.bytes(1024, d != null, q.heads) - snaps.bytes(0, d != null, q.heads);
        pool.saved(n, more);
        if (s.rank == 1) { // the store trims rank 0's spare; rank 1 holds the same states, so it keeps a state's worth
            s.host_cap = 2 * host_snaps.rounded(n + more);
            pool.trim(s.host_cap);
        }
        return kept;
    }

    /// A state dropped on this rank: its pinned buffer back to the pool, else freed.
    pub fn dropHere(s: *Session, kept: *snaps.Snap) void {
        const pool = s.host_pool orelse return snaps.drop(s.gpa, s.engine.stream.*, kept);
        if (snaps.release(s.gpa, s.engine.stream.*, kept)) |host| pool.give(host);
        if (s.rank == 1) pool.trim(s.host_cap);
    }

    /// The leader's copy, the head's rows in it with `d`; the peer has no head, and first flushes its pending rows. The
    pub fn save(s: *Session, q: *prompt.Seq, d: ?*mtp.Draft) !*snaps.Snap {
        const id = s.next_object;
        s.next_object = std.math.add(u64, id, 1) catch return error.BadRankFrame;
        const h = try s.command(.{ .kind = .save, .object = q.rank_id, .arg = id }, &.{});
        const kept = s.saveHere(q, d) catch |err| {
            // this rank's copy failed (no memory to pin): the peer's, made beside it, is dropped again
            s.ack(h) catch |e| return s.poisoned(e);
            const g = s.command(.{ .kind = .drop_snap, .object = id }, &.{}) catch |e| return s.poisoned(e);
            s.ack(g) catch |e| return s.poisoned(e);
            return err;
        };
        kept.rank_id = id;
        s.ack(h) catch |e| {
            s.dropHere(kept);
            return s.poisoned(e);
        };
        return kept;
    }

    pub fn poisoned(s: *Session, err: anyerror) anyerror {
        s.poison();
        return err;
    }

    /// Refused before the peer moves when this state can't serve `q`; the peer's own window starts over with it.
    pub fn restore(s: *Session, q: *prompt.Seq, d: ?*mtp.Draft, kept: *const snaps.Snap) !void {
        if (kept.at > q.cap) return error.SequenceTooShort;
        if (d) |w| if (!kept.head or kept.at > w.cap) return error.NoHeadState;
        const h = try s.command(.{ .kind = .restore, .object = q.rank_id, .arg = kept.rank_id }, &.{});
        errdefer s.poison();
        try s.engine.joinRollback();
        try snaps.restore(s.engine.stream.*, q, d, kept);
        try s.ack(h);
    }

    pub fn dropSaved(s: *Session, kept: *snaps.Snap) void {
        if (!s.stopped) {
            const h = s.command(.{ .kind = .drop_snap, .object = kept.rank_id }, &.{}) catch {
                s.poison();
                s.dropHere(kept);
                return;
            };
            s.ack(h) catch s.poison();
        }
        s.dropHere(kept);
    }

    pub fn follow(s: *Session, comptime Tri: type, tri: Tri, logits: u64) !void {
        return follow_mod.follow(s, Tri, tri, logits);
    }
};

pub fn tokenIds(ids: []const u32) !void {
    for (ids) |id| if (id >= wt.vocab) return error.InvalidToken;
}

pub fn sameIdentity(a: Identity, b: Identity) bool {
    return std.mem.eql(u8, std.mem.asBytes(&a), std.mem.asBytes(&b));
}

/// Refuse malformed operations before looking up an owner or touching the GPU.
pub fn shape(h: wire.Header) !void {
    switch (h.kind) {
        .create => if (h.object == 0 or h.arg == 0 or h.arg > prompt.max_tokens or h.bytes != 0 or h.flags != 0) return error.BadRankFrame,
        .media => if (h.object == 0 or h.arg == 0 or h.arg > prompt.max_tokens or h.flags != 0 or h.bytes == 0 or h.bytes % 12 != 0 or h.bytes / 12 > 64) return error.BadRankFrame,
        // arg: 0, or the prompt's length when the chunk writes DFlash2's prompt taps; flags: the logits kind, bit 8 the
        .forward => if (h.object == 0 or h.arg > prompt.max_tokens or h.bytes == 0 or h.bytes % 4 != 0 or h.flags >> 8 > 1 or (h.flags & 0xff != @backingInt(prompt.batch.Logits.last) and h.flags & 0xff != @backingInt(prompt.batch.Logits.none))) return error.BadRankFrame,
        // a keep's payload: rank 0's rollback graph action, if any (8 bytes an action); flags 1 (object 0): a batched k
        .keep => if (h.flags == 1) {
            if (h.object != 0 or h.arg == 0 or h.arg > round_frame.max_lanes or h.bytes < h.arg * keep_lane_bytes) return error.BadRankFrame;
            const tail = h.bytes - h.arg * keep_lane_bytes;
            if (tail % 8 != 0 or tail > 8 * lockstep.max_actions) return error.BadRankFrame;
        } else if (h.object == 0 or h.arg == 0 or h.arg > mtp.max_rows or h.bytes % 8 != 0 or h.bytes > 8 * lockstep.max_actions or h.flags != 0) return error.BadRankFrame,
        // the round frame (cuda_rank_round.zig): its header, a lane and a row at least; flags bit 0: greedy head pick;
        .round => {
            const pick_flag = h.flags & 0xff;
            const topk_flag = h.flags >> 8;
            const flags_ok = (pick_flag <= 1 and topk_flag == 0) or (pick_flag == 0 and topk_flag <= @import("cuda_tp2.zig").topk_max);
            if (h.object != 0 or h.arg != 0 or !flags_ok or h.bytes < 28 or h.bytes > round_frame.max_bytes) return error.BadRankFrame;
        },
        .save, .restore => if (h.object == 0 or h.arg == 0 or h.bytes != 0 or h.flags != 0) return error.BadRankFrame,
        .drop_seq, .drop_snap => if (h.object == 0 or h.arg != 0 or h.bytes != 0 or h.flags != 0) return error.BadRankFrame,
        .pair_forward => try @import("cuda_rank_pair.zig").shapePair(h),
        .shared_forward => try @import("cuda_rank_pair.zig").shapeShared(h),
        .stop => if (h.object != 0 or h.arg != 0 or h.bytes != 0 or h.flags != 0) return error.BadRankFrame,
        else => return error.BadRankFrame,
    }
}


test {
    _ = @import("cuda_rank_engine_test.zig");
    _ = @import("cuda_rank_pair.zig");
}
