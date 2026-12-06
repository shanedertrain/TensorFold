//! A rank pair whose image broadcast fails after it was enqueued: the features stay owned until the stream drains.
const std = @import("std");
const cuda = @import("cuda");
const shared = @import("qwen_vision");
const prompt = @import("cuda_prompt.zig");
const ranks = @import("cuda_rank_engine.zig");
const wire = @import("cuda_rank_wire.zig");
const images = @import("cuda_images.zig");
const media = @import("cuda_rank_media.zig");
const nccl = cuda.nccl;

// Virtual device memory, a broadcast the peer abandons as soon as it is enqueued, and waits that can fail.
const Fake = struct {
    var pending: bool = false;
    var bad_free: usize = 0;
    var fail_waits: usize = 0;
    var live: usize = 0;
    var next: u64 = 0x100000;
    var peer: c_int = -1;

    fn alloc(out: *u64, n: usize) callconv(.c) c_int {
        out.* = next;
        next += n + 256;
        live += 1;
        return 0;
    }
    fn free(_: u64) callconv(.c) c_int {
        if (pending) bad_free += 1;
        live -= 1;
        return 0;
    }
    fn upload(_: u64, _: ?*const anyopaque, _: usize) callconv(.c) c_int {
        return 0;
    }
    fn sync(_: cuda.abi.Stream) callconv(.c) c_int {
        if (pending and fail_waits > 0) {
            fail_waits -= 1;
            return cuda.abi.error_not_ready;
        }
        pending = false;
        return 0;
    }
    fn context() callconv(.c) c_int {
        pending = false;
        return 0;
    }
    fn broadcast(_: cuda.abi.DevicePtr, _: cuda.abi.DevicePtr, _: usize, _: nccl.DataType, _: c_int, _: nccl.Comm, _: cuda.abi.Stream) callconv(.c) c_int {
        pending = true;
        if (peer >= 0) {
            _ = std.c.close(peer);
            peer = -1;
        }
        return 0;
    }
    fn asyncError(_: nccl.Comm, state: *c_int) callconv(.c) c_int {
        state.* = 0;
        return 0;
    }
    fn abort(_: nccl.Comm) callconv(.c) c_int {
        return 0;
    }
    fn driver() cuda.Driver {
        pending = false;
        bad_free = 0;
        live = 0;
        fail_waits = 1; // the drain's stream wait fails once; the context's completes
        var d: cuda.Driver = undefined;
        d.api.cuMemAlloc_v2 = alloc;
        d.api.cuMemFree_v2 = free;
        d.api.cuMemcpyHtoD_v2 = upload;
        d.api.cuStreamSynchronize = sync;
        d.api.cuCtxSynchronize = context;
        return d;
    }
};

const config: shared.Config = .{ .hidden = 1024, .heads = 16, .depth = 24, .intermediate = 4096, .out_hidden = 2560, .image_token = 50, .vision_start = 52, .vision_end = 53 };

fn encoder(d: *const cuda.Driver, s: cuda.Stream) shared.media.Encoder {
    return .{ .ctx = undefined, .config = config, .driver = d, .stream = s, .splice = .{ .d = d, .handle = null }, .encode = undefined };
}

/// A rank of the pair over one end of a socket pair, its collective faked; the other end is the peer that leaves.
fn session(engine: *prompt.Engine, rank: usize, pair: *[2]c_int) !ranks.Session {
    if (std.c.socketpair(std.posix.AF.UNIX, std.posix.SOCK.STREAM, 0, pair) != 0) return error.SocketPair;
    const nonblock: c_int = @bitCast(@as(u32, @bitCast(std.c.O{ .NONBLOCK = true })));
    for (pair) |fd| {
        const flags = std.c.fcntl(fd, std.c.F.GETFL);
        if (flags < 0 or std.c.fcntl(fd, std.c.F.SETFL, flags | nonblock) < 0) return error.Nonblocking;
    }
    Fake.peer = pair[1];
    var s: ranks.Session = .{ .gpa = std.testing.allocator, .rank = rank, .link = .{ .fd = pair[0] }, .collective = @as(@import("cuda_collective.zig").Collective, undefined), .engine = engine };
    const c = &s.collective.?;
    c.failed = false;
    c.round_graph = null;
    c.comm = @ptrFromInt(0x1000);
    c.link = .{ .fd = pair[0] };
    c.timeout_ms = 1000;
    c.lib.api.ncclBroadcast = Fake.broadcast;
    c.api.ncclCommGetAsyncError = Fake.asyncError;
    c.api.ncclCommAbort = Fake.abort;
    return s;
}

fn close(pair: [2]c_int) void {
    _ = std.c.close(pair[0]);
    if (Fake.peer >= 0) _ = std.c.close(Fake.peer);
    Fake.peer = -1;
}

test "a leader whose peer leaves after the image broadcast is enqueued drains before its features can be freed" {
    const a = std.testing.allocator;
    var d = Fake.driver();
    var stream: cuda.Stream = .{ .d = &d, .handle = null };
    var engine: prompt.Engine = undefined;
    engine.driver = &d;
    engine.stream = &stream;
    var pair: [2]c_int = undefined;
    var s = try session(&engine, 0, &pair);
    defer close(pair);
    const plan = try shared.media.Plan.init(a, 12, &.{.{ .at = 2, .gh = 4, .gw = 6 }}, .{});
    var q: prompt.Seq = undefined;
    q.rank_id = 1;
    q.media = .{ .image = try shared.media.Media.allocate(plan, encoder(&d, stream)), .prep = .{ .d = &d, .handle = null }, .pool = .{ .d = &d, .handle = null }, .prep_paged = .{ .d = &d, .handle = null }, .pool_paged = .{ .d = &d, .handle = null } };
    try std.testing.expectError(error.RankDisconnected, media.send(&s, &q));
    try std.testing.expect(!Fake.pending);
    q.media.?.deinit();
    try std.testing.expectEqual(@as(usize, 0), Fake.bad_free);
    try std.testing.expectEqual(@as(usize, 0), Fake.live);
}

test "a follower whose image broadcast fails after it is enqueued keeps the features until the stream drains" {
    const a = std.testing.allocator;
    var d = Fake.driver();
    var stream: cuda.Stream = .{ .d = &d, .handle = null };
    var engine: prompt.Engine = undefined;
    engine.driver = &d;
    engine.stream = &stream;
    var v: images.Vision = undefined;
    v.a = a;
    v.limits = .{};
    v.encoder = encoder(&d, stream);
    v.prep = .{ .d = &d, .handle = null };
    v.pool = .{ .d = &d, .handle = null };
    v.prep_paged = .{ .d = &d, .handle = null };
    v.pool_paged = .{ .d = &d, .handle = null };
    engine.image_factory = &v;
    var pair: [2]c_int = undefined;
    var s = try session(&engine, 1, &pair);
    defer close(pair);
    var q: prompt.Seq = undefined;
    q.media = null;
    q.fed = 0;
    q.cap = 64;
    var raw: [12]u8 = undefined;
    for ([_]u32{ 2, 4, 6 }, 0..) |x, i| std.mem.writeInt(u32, raw[i * 4 ..][0..4], x, .little);
    const h: wire.Header = .{ .kind = .media, .object = 1, .arg = 12, .bytes = raw.len };
    try std.testing.expectError(error.RankDisconnected, media.receive(&s, &q, h, &raw));
    try std.testing.expect(!Fake.pending);
    try std.testing.expect(q.media != null);
    q.media.?.deinit();
    try std.testing.expectEqual(@as(usize, 0), Fake.bad_free);
    try std.testing.expectEqual(@as(usize, 0), Fake.live);
}

// Host-backed fake device memory for no-NCCL rank-link image broadcast tests (arbitrary multi-chunk sizes).
const LinkMem = struct {
    const Slot = struct { base: u64, buf: []u8 };
    var mu: std.atomic.Mutex = .unlocked;
    var slots: [16]?Slot = @splat(null);

    fn lock() void {
        while (!mu.tryLock()) std.Thread.yield() catch {};
    }
    fn alloc(out: *u64, n: usize) callconv(.c) c_int {
        lock();
        defer mu.unlock();
        const buf = std.heap.page_allocator.alloc(u8, n) catch return 2;
        @memset(buf, 0);
        const addr: u64 = @intFromPtr(buf.ptr);
        for (&slots) |*s| if (s.* == null) {
            s.* = .{ .base = addr, .buf = buf };
            out.* = addr;
            return 0;
        };
        std.heap.page_allocator.free(buf);
        return 2;
    }
    fn free(p: u64) callconv(.c) c_int {
        lock();
        defer mu.unlock();
        for (&slots) |*s| if (s.*) |sl| if (sl.base == p) {
            std.heap.page_allocator.free(sl.buf);
            s.* = null;
            return 0;
        };
        return 1;
    }
    fn sliceOf(p: u64, n: usize) ?[]u8 {
        lock();
        defer mu.unlock();
        for (slots) |s| if (s) |sl| if (p >= sl.base and p + n <= sl.base + sl.buf.len) {
            return sl.buf[@intCast(p - sl.base) ..][0..n];
        };
        return null;
    }
    fn htod(dst: u64, src: ?*const anyopaque, n: usize) callconv(.c) c_int {
        const dst_s = sliceOf(dst, n) orelse return 1;
        const src_p: [*]const u8 = @ptrCast(src.?);
        @memcpy(dst_s, src_p[0..n]);
        return 0;
    }
    fn dtoh(dst: ?*anyopaque, src: u64, n: usize) callconv(.c) c_int {
        const src_s = sliceOf(src, n) orelse return 1;
        const dst_p: [*]u8 = @ptrCast(dst.?);
        @memcpy(dst_p[0..n], src_s);
        return 0;
    }
    fn sync(_: cuda.abi.Stream) callconv(.c) c_int {
        return 0;
    }
    fn ctxSync() callconv(.c) c_int {
        return 0;
    }
    fn ctxDev(out: *cuda.abi.Device) callconv(.c) c_int {
        out.* = 0;
        return 0;
    }
    fn devAttr(out: *c_int, _: cuda.abi.DeviceAttribute, _: cuda.abi.Device) callconv(.c) c_int {
        out.* = 0;
        return 0;
    }
    fn driver() cuda.Driver {
        var d: cuda.Driver = undefined;
        d.api.cuMemAlloc_v2 = alloc;
        d.api.cuMemFree_v2 = free;
        d.api.cuMemcpyHtoD_v2 = htod;
        d.api.cuMemcpyDtoH_v2 = dtoh;
        d.api.cuStreamSynchronize = sync;
        d.api.cuCtxSynchronize = ctxSync;
        d.api.cuCtxGetDevice = ctxDev;
        d.api.cuDeviceGetAttribute = devAttr;
        return d;
    }
    fn liveCount() usize {
        lock();
        defer mu.unlock();
        var n: usize = 0;
        for (slots) |s| if (s != null) {
            n += 1;
        };
        return n;
    }
};

fn nonblockPair() ![2]c_int {
    var pair: [2]c_int = undefined;
    if (std.c.socketpair(std.posix.AF.UNIX, std.posix.SOCK.STREAM, 0, &pair) != 0) return error.SocketPair;
    const nb: c_int = @bitCast(@as(u32, @bitCast(std.c.O{ .NONBLOCK = true })));
    for (pair) |fd| {
        const flags = std.c.fcntl(fd, std.c.F.GETFL);
        if (flags < 0 or std.c.fcntl(fd, std.c.F.SETFL, flags | nb) < 0) return error.Nonblocking;
    }
    return pair;
}

test "after the image broadcast over the rank link without NCCL, multi-chunk features match bit-identically" {
    const a = std.testing.allocator;
    var d = LinkMem.driver();
    var stream0: cuda.Stream = .{ .d = &d, .handle = null };
    var stream1: cuda.Stream = .{ .d = &d, .handle = null };
    var e0: prompt.Engine = undefined;
    e0.driver = &d;
    e0.stream = &stream0;
    var e1: prompt.Engine = undefined;
    e1.driver = &d;
    e1.stream = &stream1;
    var v1: images.Vision = undefined;
    v1.a = a;
    v1.limits = .{};
    v1.encoder = encoder(&d, stream1);
    v1.prep = .{ .d = &d, .handle = null };
    v1.pool = .{ .d = &d, .handle = null };
    v1.prep_paged = .{ .d = &d, .handle = null };
    v1.pool_paged = .{ .d = &d, .handle = null };
    e1.image_factory = &v1;
    const pair = try nonblockPair();
    defer {
        _ = std.c.close(pair[0]);
        _ = std.c.close(pair[1]);
    }
    var s0: ranks.Session = .{ .gpa = a, .rank = 0, .link = .{ .fd = pair[0] }, .collective = null, .engine = &e0 };
    var s1: ranks.Session = .{ .gpa = a, .rank = 1, .link = .{ .fd = pair[1] }, .collective = null, .engine = &e1 };
    // 300 rows * 2560 * 2 = 1,536,000 bytes > link_chunk_bytes (1 MiB) -> exercises multi-chunk send/receive
    const plan = try shared.media.Plan.init(a, 320, &.{.{ .at = 4, .gh = 40, .gw = 30 }}, .{});
    var q0: prompt.Seq = undefined;
    q0.rank_id = 7;
    q0.media = .{ .image = try shared.media.Media.allocate(plan, encoder(&d, stream0)), .prep = .{ .d = &d, .handle = null }, .pool = .{ .d = &d, .handle = null }, .prep_paged = .{ .d = &d, .handle = null }, .pool_paged = .{ .d = &d, .handle = null } };
    defer if (q0.media) |*m| m.deinit();
    const feat_len = q0.media.?.image.features.len;
    try std.testing.expect(feat_len > media.link_chunk_bytes);
    const src_bytes = LinkMem.sliceOf(q0.media.?.image.features.ptr, feat_len).?;
    for (src_bytes, 0..) |*b, i| b.* = @truncate((i *% 131 +% 17) ^ (i >> 9));
    var q1: prompt.Seq = undefined;
    q1.media = null;
    q1.fed = 0;
    q1.cap = 512;
    defer if (q1.media) |*m| m.deinit();
    const Recv = struct {
        err: ?anyerror = null,
        fn run(self: *@This(), s: *ranks.Session, q: *prompt.Seq) void {
            self.err = runErr(s, q);
        }
        fn runErr(s: *ranks.Session, q: *prompt.Seq) ?anyerror {
            const h = s.link.receiveHeader(wire.deadline(5000)) catch |e| return e;
            var payload: [64 * 12]u8 = undefined;
            s.link.receive(payload[0..h.bytes], wire.deadline(5000)) catch |e| return e;
            media.receive(s, q, h, payload[0..h.bytes]) catch |e| return e;
            s.link.sendHeader(.{ .kind = .ack, .sequence = h.sequence, .object = h.object }, wire.deadline(5000)) catch |e| return e;
            return null;
        }
    };
    var r: Recv = .{};
    const th = try std.Thread.spawn(.{}, Recv.run, .{ &r, &s1, &q1 });
    try media.send(&s0, &q0);
    th.join();
    try std.testing.expectEqual(@as(?anyerror, null), r.err);
    try std.testing.expect(q1.media != null);
    try std.testing.expectEqual(feat_len, q1.media.?.image.features.len);
    const dst_bytes = LinkMem.sliceOf(q1.media.?.image.features.ptr, feat_len).?;
    try std.testing.expectEqualSlices(u8, src_bytes, dst_bytes);
    q0.media.?.deinit();
    q0.media = null;
    q1.media.?.deinit();
    q1.media = null;
    try std.testing.expectEqual(@as(usize, 0), LinkMem.liveCount());
}

test "image broadcast fails cleanly over the rank link without NCCL on peer disconnect" {
    const a = std.testing.allocator;
    var d = LinkMem.driver();
    var stream0: cuda.Stream = .{ .d = &d, .handle = null };
    var e0: prompt.Engine = undefined;
    e0.driver = &d;
    e0.stream = &stream0;
    const pair = try nonblockPair();
    defer _ = std.c.close(pair[0]);
    _ = std.c.close(pair[1]); // peer closed immediately
    var s0: ranks.Session = .{ .gpa = a, .rank = 0, .link = .{ .fd = pair[0] }, .collective = null, .engine = &e0 };
    const plan = try shared.media.Plan.init(a, 16, &.{.{ .at = 2, .gh = 4, .gw = 6 }}, .{});
    var q0: prompt.Seq = undefined;
    q0.rank_id = 1;
    q0.media = .{ .image = try shared.media.Media.allocate(plan, encoder(&d, stream0)), .prep = .{ .d = &d, .handle = null }, .pool = .{ .d = &d, .handle = null }, .prep_paged = .{ .d = &d, .handle = null }, .pool_paged = .{ .d = &d, .handle = null } };
    try std.testing.expectError(error.RankDisconnected, media.send(&s0, &q0));
    try std.testing.expect(s0.stopped);
    q0.media.?.deinit();
    try std.testing.expectEqual(@as(usize, 0), LinkMem.liveCount());
}
