//! The prompt cache's copies of a Flash Next lane's state (cuda_snap.zig), called with the lane namespace's target.
const std = @import("std");
const lanes = @import("lanes");
const snap = @import("cuda_snap.zig");
const host_snaps = @import("cuda_host_snaps.zig");
const cuda = @import("cuda");
const parts = @import("cuda_batch_state.zig");

/// Marks inside a chunk kept without cutting the pass (TF_FLASHNEXT_KEEP_INPASS=0: cut there), read once at load.
pub fn keepInPass() bool {
    // the startup check refused every malformed value already, so a plain default stands here
    return @import("sys").environment.read(bool, "TF_FLASHNEXT_KEEP_INPASS", true) catch true;
}

pub fn Snaps(comptime Cuda: type) type {
    return struct {
        /// The n-gram history (the last two tokens) at position `to` of a pass from `from` that began at `old`.
        pub fn historyAt(old: [2]i64, ids: []const u32, from: usize, to: usize) [2]i64 {
            if (to - from >= 2) return .{ ids[to - 2], ids[to - 1] };
            if (to - from == 1) return .{ old[1], ids[to - 1] };
            return old;
        }

        /// The chunk's stop: the first cache mark in [at, stop0) it cannot keep on the way; kept ones into `marks`.
        pub fn cut(self: *Cuda, s: *lanes.Stream, l: anytype, ids: []const u32, at: usize, stop0: usize, marks: *[parts.max_marks]parts.Mark) struct { stop: usize, kept: usize } {
            var n: usize = 0;
            const forms = self.engine.batch_k.forms; // TF_FLASHNEXT_KEEP_INPASS and _GDN_FUSED as the load read them
            // a state kept on the way is a device buffer the cache takes as it is: with the cache placed in pinned host
            const inpass = forms.in_pass and !self.snap_host and self.ranks == null and l.seq.media == null and forms.gdn_fused;
            for (s.reuse.marks) |m| if (m > at and m < stop0) {
                if (inpass and n < parts.max_marks) {
                    if (snap.prepare(self.gpa, self.engine.driver, m, historyAt(l.seq.history, ids, at, m), keepsHeadRows(l), l.seq.heads)) |p| {
                        l.prepared[n] = p;
                        marks[n] = .{ .at = m, .base = p.buf.ptr };
                        n += 1;
                        continue;
                    } else |_| {} // no room for it now: the pass stops at the mark as before
                }
                return .{ .stop = m, .kept = n };
            };
            return .{ .stop = stop0, .kept = n };
        }

        /// After the pass: each kept state finished (its attention rows), then offered to the cache (save takes it).
        pub fn handOver(self: *Cuda, s: *lanes.Stream, l: anytype, marks: []const parts.Mark) !void {
            for (l.prepared[0..marks.len]) |p| try snap.finish(self.stream, &l.seq, if (l.draft) |*d| d.headState() else null, p.?);
            try self.stream.synchronize();
            if (s.reuse.hook) |k| for (marks) |m| k.at(k.ptr, s, @intCast(m.at));
        }

        /// The kept states a chunk prepared that the cache did not take.
        pub fn dropPrepared(self: *Cuda, l: anytype) void {
            for (&l.prepared) |*p| if (p.*) |x| {
                snap.drop(self.gpa, self.stream, x);
                p.* = null;
            };
        }

        fn of(ptr: *anyopaque) *Cuda {
            return @ptrCast(@alignCast(ptr));
        }

        pub fn bytes(ptr: *anyopaque, at: u32) u64 {
            return snap.bytes(at, keepsHead(of(ptr)), of(ptr).engine.heads);
        }

        /// A state's bytes at a full `window` (the native host's placement: one a stream on the card, or the host).
        pub fn windowBytes(ptr: *anyopaque, window: u64) u64 {
            return snap.bytes(@intCast(window), keepsHead(of(ptr)), of(ptr).engine.heads);
        }

        /// Kept states carry the MTP head's cache rows when it drafts (not with DFlash2: its streams have none).
        fn keepsHead(self: *Cuda) bool {
            const dflash = if (comptime @hasField(Cuda, "dflash")) self.dflash != null else false;
            return self.head != null and !dflash;
        }

        /// A lane's kept states carry its draft's head-cache rows: a drafting lane's with the MTP head's cache.
        fn keepsHeadRows(l: anytype) bool {
            const d = if (l.draft) |*x| x else return false;
            const T = @TypeOf(d.*);
            return if (comptime @typeInfo(T) == .@"struct" and @hasField(T, "has_head")) d.has_head else true;
        }

        /// Kept states from now on in pinned host memory (`host`), else on the device; set once, before any save.
        pub fn place(ptr: *anyopaque, host: bool) void {
            const self = of(ptr);
            self.snap_host = host;
            if (host and self.host_pool == null) self.host_pool = .{ .gpa = self.gpa, .pinner = .{ .ptr = self, .pin = pin, .unpin = unpin } };
            // the two-card split: the session saves, restores and drops this rank's states with the same pool
            if (host) if (self.ranks) |r| {
                r.host_pool = &self.host_pool.?;
            };
        }

        /// The pool's pin, on its helper thread: the backend's context bound there first.
        fn pin(ptr: *anyopaque, len: usize) anyerror!cuda.HostBuffer {
            const self = of(ptr);
            if (self.cuda_ctx) |c| try c.makeCurrent();
            return cuda.HostBuffer.alloc(self.engine.driver, len);
        }

        fn unpin(_: *anyopaque, b: *cuda.HostBuffer) void {
            b.free();
        }

        /// The storage a kept state holds: its whole host buffer (a reused or pinned-ahead one may be longer).
        pub fn charged(_: *anyopaque, saved: *anyopaque) u64 {
            const k: *snap.Snap = @ptrCast(@alignCast(saved));
            return k.len();
        }

        /// Pinned host buffers holding no state: dropped states' and the one pinned ahead.
        pub fn spare(ptr: *anyopaque) u64 {
            return if (of(ptr).host_pool) |*p| p.spare() else 0;
        }

        /// The cache's room for spare storage (host_snaps.Pool.trim).
        pub fn trim(ptr: *anyopaque, room: u64) void {
            if (of(ptr).host_pool) |*p| p.trim(room);
        }

        /// Whether a save at `at` takes a free pinned buffer.
        pub fn reuses(ptr: *anyopaque, at: u32) bool {
            const self = of(ptr);
            return if (self.host_pool) |*p| p.holds(@intCast(bytes(ptr, at))) else false;
        }

        /// The owner stream's state, its prompt pass standing at `at` (a drafting stream's with the head's rows).
        pub fn save(ptr: *anyopaque, owner: ?*anyopaque, at: u32) anyerror!*anyopaque {
            const self = of(ptr);
            const s: *lanes.Stream = @ptrCast(@alignCast(owner orelse return error.NoStream));
            const l = try self.lane(s);
            // a state its chunk kept on the way (TF_FLASHNEXT_KEEP_INPASS): the cache takes it as it is
            for (&l.prepared) |*p| if (p.*) |x| if (x.at == at) {
                p.* = null;
                return x;
            };
            if (l.seq.fed != at) return error.NotAtMark;
            // pending DeltaNet rows into the states first: a snapshot holds them as they stand
            if (l.draft) |*d| try self.ops().flushLate(&l.seq, d);
            if (self.ranks) |r| return try r.save(&l.seq, if (l.draft) |*d| d.headState() else null);
            try self.engine.joinRollback();
            // a finished reply's end (cuda_lanes_end.zig): the copy is queued and the reply finishes at once; its lane
            const wait = !s.finished;
            const head = if (l.draft) |*d| d.headState() else null;
            const kept = if (!self.snap_host) try snap.saveIn(self.gpa, self.engine.driver, self.stream, &l.seq, head, null, wait) else blk: {
                const n: usize = @intCast(bytes(ptr, at));
                const pool = &self.host_pool.?;
                const buf = pool.take(n) orelse try cuda.HostBuffer.alloc(self.engine.driver, host_snaps.rounded(n));
                const k = snap.saveIn(self.gpa, self.engine.driver, self.stream, &l.seq, head, buf, wait) catch |err| {
                    pool.give(buf);
                    return err;
                };
                // the next state (the turn's reply end, the next turn's history) is pinned ahead for 1,024 tokens more:
                pool.saved(n, @intCast(bytes(ptr, 1024) - bytes(ptr, 0)));
                break :blk k;
            };
            if (!wait) self.reply_copy = true;
            return kept;
        }

        /// The kept state the stream's reuse names, restored when it fits: the prompt pass starts there.
        pub fn resumeKept(self: *Cuda, s: *lanes.Stream, l: anytype, len: usize) !void {
            const saved = s.reuse.saved orelse return;
            const kept: *snap.Snap = @ptrCast(@alignCast(saved));
            if (kept.at != s.reuse.at or kept.at == 0 or kept.at >= len) {
                s.reuse_failed = true;
            } else if (if (self.ranks) |r| r.restore(&l.seq, if (l.draft) |*d| d.headState() else null, kept) else snap.restore(self.stream, &l.seq, if (l.draft) |*d| d.headState() else null, kept)) |_| {
                l.filled = kept.at;
                s.cached = @intCast(kept.at);
            } else |err| switch (err) {
                error.SequenceTooShort, error.NoHeadState => s.reuse_failed = true,
                else => return err,
            }
        }

        pub fn restore(ptr: *anyopaque, owner: ?*anyopaque, saved: *anyopaque) anyerror!void {
            const self = of(ptr);
            const s: *lanes.Stream = @ptrCast(@alignCast(owner orelse return error.NoStream));
            const l = try self.lane(s);
            if (self.ranks) |r| return r.restore(&l.seq, if (l.draft) |*d| d.headState() else null, @ptrCast(@alignCast(saved)));
            try self.engine.joinRollback();
            try snap.restore(self.stream, &l.seq, if (l.draft) |*d| d.headState() else null, @ptrCast(@alignCast(saved)));
        }

        pub fn drop(ptr: *anyopaque, saved: *anyopaque) void {
            const self = of(ptr);
            if (self.ranks) |r| return r.dropSaved(@ptrCast(@alignCast(saved)));
            const host = snap.release(self.gpa, self.stream, @ptrCast(@alignCast(saved))) orelse return;
            if (self.host_pool) |*p| p.give(host) else {
                var b = host;
                b.free();
            }
        }
    };
}

test {
    _ = @import("cuda_lanes_snap_test.zig");
    _ = host_snaps;
}
