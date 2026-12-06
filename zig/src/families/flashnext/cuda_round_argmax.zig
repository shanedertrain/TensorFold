//! A decode round's greedy ids on the card (fn_round_argmax, flashnext_mtp.cu): the host downloads 4 bytes a row
const std = @import("std");
const cuda = @import("cuda");
const Pair = @import("cuda_tp2.zig").Pair;

/// TF_FLASHNEXT_DEVICE_ARGMAX (default on): a round's greedy rows take their ids from the card; 0 downloads every row.
pub fn on() bool {
    // the startup check refused every malformed value already, so a plain default stands here
    return @import("sys").environment.read(bool, "TF_FLASHNEXT_DEVICE_ARGMAX", true) catch true;
}

/// The kernel and its ids: device u32 [rows] and their pinned host copy, grown to the widest round (8 bytes a row: on
pub const Ids = struct {
    module: cuda.Module,
    f: cuda.Function,
    dev: ?cuda.DeviceBuffer = null,
    host: ?cuda.HostBuffer = null,
    rows: usize = 0,
    span: ?cuda.HostBuffer = null,
    /// Two-card sampled verify top-k staging: [2][slab] device + pinned host copy, grown to widest (rows, k).
    topk_dev: ?cuda.DeviceBuffer = null,
    topk_host: ?cuda.HostBuffer = null,
    topk_cap: usize = 0,

    pub fn load(d: *const cuda.Driver) !Ids {
        var module = try cuda.Module.load(d, cuda.kernels.flashnext_mtp);
        errdefer module.unload();
        return .{ .module = module, .f = try module.function("fn_round_argmax") };
    }

    pub fn deinit(x: *Ids) void {
        if (x.topk_host) |*h| h.free();
        if (x.topk_dev) |*b| b.free();
        if (x.span) |*h| h.free();
        if (x.host) |*h| h.free();
        if (x.dev) |*b| b.free();
        x.module.unload();
    }

    fn reserve(x: *Ids, d: *const cuda.Driver, n: usize) !void {
        if (n <= x.rows) return;
        if (x.host) |*h| h.free();
        x.host = null;
        if (x.dev) |*b| b.free();
        x.dev = null;
        x.rows = 0;
        x.dev = try cuda.DeviceBuffer.alloc(d, n * @sizeOf(Pair));
        x.host = try cuda.HostBuffer.alloc(d, n * @sizeOf(Pair));
        x.rows = n;
    }

    /// The device pairs a two-card round's head picks into (Hooks.head_pick), `n` rows; stable until a wider round.
    pub fn pairsAt(x: *Ids, d: *const cuda.Driver, n: usize) !u64 {
        try x.reserve(d, n);
        return x.dev.?.ptr;
    }

    /// The picked pairs' copy to the host, queued on `stream` after the pass: `gotPairs` reads them after its sync.
    pub fn queuePairs(x: *Ids, stream: cuda.Stream, n: usize) !void {
        try x.dev.?.downloadAsync(0, x.host.?.bytes[0 .. n * @sizeOf(Pair)], stream.handle);
    }

    pub fn gotPairs(x: *const Ids, n: usize) []const Pair {
        return x.host.?.slice(Pair)[0..n];
    }

    /// Device `[2][slab]` buffer for cross-card top-k verify (`Hooks.head_topk_buf`), grown to `bytes`.
    pub fn topkAt(x: *Ids, d: *const cuda.Driver, bytes: usize) !u64 {
        if (bytes > x.topk_cap) {
            if (x.topk_host) |*h| h.free();
            x.topk_host = null;
            if (x.topk_dev) |*b| b.free();
            x.topk_dev = null;
            x.topk_cap = 0;
            x.topk_dev = try cuda.DeviceBuffer.alloc(d, bytes);
            x.topk_host = try cuda.HostBuffer.alloc(d, bytes);
            x.topk_cap = bytes;
        }
        return x.topk_dev.?.ptr;
    }

    pub fn queueTopk(x: *Ids, stream: cuda.Stream, bytes: usize) !void {
        try x.topk_dev.?.downloadAsync(0, x.topk_host.?.bytes[0..bytes], stream.handle);
    }

    pub fn gotTopk(x: *const Ids, bytes: usize) []const u8 {
        return x.topk_host.?.bytes[0..bytes];
    }

    /// fn_round_argmax over `n` rows of `v` bf16 scores `ld` apart at `scores`, then the ids' copy to the host,
    pub fn queue(x: *Ids, stream: cuda.Stream, scores: u64, v: usize, ld: usize, n: usize) !void {
        try x.reserve(stream.d, n);
        var a: cuda.Args = .{};
        a.add(scores);
        a.add(@as(c_int, @intCast(v)));
        a.add(@as(c_longlong, @intCast(ld)));
        a.add(x.dev.?.ptr);
        try cuda.launch.launch(x.f, .{ .grid = .{ .x = @intCast(n) }, .block = .{ .x = 1024 } }, stream, &a);
        try x.dev.?.downloadAsync(0, x.host.?.bytes[0 .. n * 4], stream.handle);
    }

    /// The `n` ids the last `queue` copied (valid after its stream's synchronize).
    pub fn got(x: *const Ids, n: usize) []const u32 {
        return x.host.?.slice(u32)[0..n];
    }

    /// One copy of `len` device bytes at `src` into the pinned span, queued on `stream`: `spanned` reads them once
    pub fn queueSpan(x: *Ids, stream: cuda.Stream, src: u64, len: usize) !void {
        if (x.span == null or x.span.?.bytes.len < len) {
            if (x.span) |*h| h.free();
            x.span = null;
            x.span = try cuda.HostBuffer.alloc(stream.d, len);
        }
        const view: cuda.DeviceBuffer = .{ .d = stream.d, .ptr = src, .len = len, .borrowed = true };
        try view.downloadAsync(0, x.span.?.bytes[0..len], stream.handle);
    }

    /// The `len` bytes the last `queueSpan` copied (valid after its stream's synchronize).
    pub fn spanned(x: *const Ids, len: usize) []const u8 {
        return x.span.?.bytes[0..len];
    }
};
