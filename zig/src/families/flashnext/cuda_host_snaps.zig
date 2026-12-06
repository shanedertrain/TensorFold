//! Pinned host buffers for host-placed prompt states (snap_place): a dropped state's buffer is reused, and one buffer
const std = @import("std");
const cuda = @import("cuda");

/// Buffers are pinned in whole 16 MiB steps, so a slightly longer state reuses a dropped one.
pub const step: usize = 16 << 20;

pub fn rounded(n: usize) usize {
    return std.mem.alignForward(usize, n, step);
}

/// What pins memory: the driver's pinned allocation, made with `ctx` current (the helper thread binds it first).
pub const Pinner = struct {
    ptr: *anyopaque,
    pin: *const fn (ptr: *anyopaque, len: usize) anyerror!cuda.HostBuffer,
    unpin: *const fn (ptr: *anyopaque, b: *cuda.HostBuffer) void,
};

pub const Pool = struct {
    gpa: std.mem.Allocator,
    pinner: Pinner,
    free: std.ArrayList(cuda.HostBuffer) = .empty,
    /// The next buffer to pin ahead (0: none yet): sized for the last save's position and some tokens more.
    want: usize = 0,
    /// The helper pinning `ahead` bytes now (its spare counts from the start), its result once `done`.
    helper: ?std.Thread = null,
    ahead: usize = 0,
    done: std.atomic.Value(bool) = .init(false),
    got: ?cuda.HostBuffer = null,

    pub fn deinit(p: *Pool) void {
        p.settle(true);
        for (p.free.items) |*b| p.pinner.unpin(p.pinner.ptr, b);
        p.free.deinit(p.gpa);
    }

    /// A finished helper's buffer joins the free ones (`wait`: wait for one still pinning).
    fn settle(p: *Pool, wait: bool) void {
        const th = p.helper orelse return;
        if (!wait and !p.done.load(.acquire)) return;
        th.join();
        p.helper = null;
        p.ahead = 0;
        if (p.got) |b| p.free.append(p.gpa, b) catch {
            var x = b;
            p.pinner.unpin(p.pinner.ptr, &x);
        };
        p.got = null;
    }

    /// Bytes pinned and not holding a state, the one being pinned included.
    pub fn spare(p: *const Pool) u64 {
        var n: u64 = p.ahead;
        for (p.free.items) |b| n += b.bytes.len;
        return n;
    }

    /// The smallest free buffer holding `n` bytes, taken out of the pool (a buffer still being pinned ahead that holds
    pub fn take(p: *Pool, n: usize) ?cuda.HostBuffer {
        p.settle(p.ahead >= n);
        const i = p.fit(n) orelse return null;
        return p.free.swapRemove(i);
    }

    /// Whether a buffer for `n` bytes is free now (a save would take no new storage).
    pub fn holds(p: *Pool, n: usize) bool {
        p.settle(false);
        return p.fit(n) != null;
    }

    fn fit(p: *const Pool, n: usize) ?usize {
        var best: ?usize = null;
        for (p.free.items, 0..) |b, i| if (b.bytes.len >= n and (best == null or b.bytes.len < p.free.items[best.?].bytes.len)) {
            best = i;
        };
        return best;
    }

    /// A dropped state's buffer, kept for a later save.
    pub fn give(p: *Pool, b: cuda.HostBuffer) void {
        p.free.append(p.gpa, b) catch {
            var x = b;
            p.pinner.unpin(p.pinner.ptr, &x);
        };
    }

    /// After a save of `n` bytes: the buffer pinned ahead is sized for `more` bytes past it.
    pub fn saved(p: *Pool, n: usize, more: usize) void {
        p.want = rounded(n + more);
    }

    /// The cache's room for spare storage: buffers past it are unpinned, largest first; within it, the next buffer is
    pub fn trim(p: *Pool, room: u64) void {
        p.settle(p.spare() > room);
        while (p.spare() > room and p.free.items.len > 0) {
            var largest: usize = 0;
            for (p.free.items, 0..) |b, i| if (b.bytes.len > p.free.items[largest].bytes.len) {
                largest = i;
            };
            var b = p.free.swapRemove(largest);
            p.pinner.unpin(p.pinner.ptr, &b);
        }
        if (p.want == 0 or p.helper != null or p.fit(p.want) != null) return;
        // no spare holds the next save, so the spares (all smaller: a state only grows) hold room the buffer to pin
        while (p.spare() + p.want > room and p.free.items.len > 0) {
            var smallest: usize = 0;
            for (p.free.items, 0..) |b, i| if (b.bytes.len < p.free.items[smallest].bytes.len) {
                smallest = i;
            };
            var b = p.free.swapRemove(smallest);
            p.pinner.unpin(p.pinner.ptr, &b);
        }
        if (p.spare() + p.want > room) return;
        p.ahead = p.want;
        p.done.store(false, .release);
        p.helper = std.Thread.spawn(.{}, pinAhead, .{p}) catch {
            p.ahead = 0;
            return;
        };
    }

    fn pinAhead(p: *Pool) void {
        p.got = p.pinner.pin(p.pinner.ptr, p.ahead) catch null;
        p.done.store(true, .release);
    }
};

const t = std.testing;

const Fake = struct {
    pinned: usize = 0,
    calls: usize = 0,
    fn pin(ptr: *anyopaque, len: usize) anyerror!cuda.HostBuffer {
        const f: *Fake = @ptrCast(@alignCast(ptr));
        f.pinned += len;
        f.calls += 1;
        const mem = try t.allocator.alignedAlloc(u8, .@"16", len);
        return .{ .d = undefined, .bytes = mem };
    }
    fn unpin(ptr: *anyopaque, b: *cuda.HostBuffer) void {
        const f: *Fake = @ptrCast(@alignCast(ptr));
        f.pinned -= b.bytes.len;
        t.allocator.free(b.bytes);
    }
    fn pinner(f: *Fake) Pinner {
        return .{ .ptr = f, .pin = pin, .unpin = unpin };
    }
};

test "host snaps: a save takes a buffer pinned ahead, a dropped one is reused, spare stays inside the room" {
    var f: Fake = .{};
    var p: Pool = .{ .gpa = t.allocator, .pinner = f.pinner() };
    defer p.deinit();
    try t.expect(p.take(1000) == null); // nothing pinned yet: the caller pins
    p.saved(1000, 1000);
    p.trim(1 << 30); // pins `want` ahead on the helper
    try t.expectEqual(rounded(2000), p.spare());
    const a = p.take(1500).?; // the helper's buffer, waited for by its join
    try t.expectEqual(rounded(2000), a.bytes.len);
    try t.expectEqual(@as(u64, 0), p.spare());
    p.give(a); // a dropped state's buffer
    try t.expect(p.holds(rounded(2000)));
    try t.expect(!p.holds(rounded(2000) + 1));
    p.saved(5000, 0);
    p.trim(rounded(2000)); // no room for a second buffer: nothing pinned ahead, the free one stays
    try t.expectEqual(rounded(2000), p.spare());
    p.trim(0); // no room at all: every spare buffer unpinned
    try t.expectEqual(@as(u64, 0), p.spare());
    try t.expectEqual(@as(usize, 0), f.pinned);
    try t.expectEqual(@as(usize, 1), f.calls);
}

test "host snaps: a spare too small for the next save gives way to the buffer pinned ahead" {
    var f: Fake = .{};
    var p: Pool = .{ .gpa = t.allocator, .pinner = f.pinner() };
    defer p.deinit();
    p.give(try f.pinner().pin(f.pinner().ptr, step)); // a state's buffer from a shorter conversation, spare now
    p.saved(3 * step - 1000, 1000); // the next save is three steps long
    p.trim(3 * step); // room for the pin ahead only if the small spare goes
    try t.expectEqual(@as(u64, 3 * step), p.spare());
    const b = p.take(3 * step - 5).?;
    try t.expectEqual(3 * step, b.bytes.len);
    p.give(b);
    try t.expectEqual(@as(usize, 2), f.calls);
}
