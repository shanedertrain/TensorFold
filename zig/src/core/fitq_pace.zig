//! One thread reading a FITQ payload once in file order, ahead of the payload checks.

const std = @import("std");
const Io = std.Io;

/// Bytes a read: large enough that a rotating disk streams.
pub const chunk: usize = 8 << 20;
/// `done` once the reader stops (end, failure or cancel): every wait returns.
const stopped = std.math.maxInt(u32);

pub const Pace = struct {
    io: Io,
    file: Io.File,
    /// File offset of payload byte 0, and the payload's length.
    base: u64,
    len: usize,
    /// Chunks read from the payload's start.
    done: std.atomic.Value(u32) = .init(0),
    cancel: std.atomic.Value(bool) = .init(false),
    thread: ?std.Thread = null,

    /// Starts the reader; without a thread or a buffer the checks read on their own (waits return at once).
    pub fn start(p: *Pace, gpa: std.mem.Allocator) void {
        p.thread = std.Thread.spawn(.{}, read, .{ p, gpa }) catch {
            p.stop();
            return;
        };
    }

    fn read(p: *Pace, gpa: std.mem.Allocator) void {
        defer p.stop();
        const buf = gpa.alloc(u8, chunk) catch return;
        defer gpa.free(buf);
        var at: usize = 0;
        var c: u32 = 0;
        while (at < p.len and !p.cancel.load(.monotonic)) {
            const n = @min(chunk, p.len - at);
            // a short or failed read only ends the pacing; the checks read the mapping themselves
            if ((p.file.readPositionalAll(p.io, buf[0..n], p.base + at) catch return) != n) return;
            at += n;
            c += 1;
            p.done.store(c, .release);
            p.io.futexWake(u32, &p.done.raw, std.math.maxInt(u32));
        }
    }

    fn stop(p: *Pace) void {
        p.done.store(stopped, .release);
        p.io.futexWake(u32, &p.done.raw, std.math.maxInt(u32));
    }

    /// Returns once payload bytes [0, end) are read (or the reader stopped).
    pub fn wait(p: *Pace, end: u64) void {
        const need = std.math.divCeil(u64, end, chunk) catch unreachable;
        while (true) {
            const c = p.done.load(.acquire);
            if (c >= need) return;
            p.io.futexWaitUncancelable(u32, &p.done.raw, c);
        }
    }

    /// Stops the reader if it still runs and joins it.
    pub fn finish(p: *Pace) void {
        p.cancel.store(true, .monotonic);
        if (p.thread) |t| t.join();
        p.thread = null;
    }
};

test "FITQ pace: waits return as the reader goes and at once after it stops; a short read ends the pacing" {
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const len = 2 * chunk + 100;
    const data = try std.testing.allocator.alloc(u8, len + 64);
    defer std.testing.allocator.free(data);
    @memset(data, 7);
    try tmp.dir.writeFile(io, .{ .sub_path = "p.bin", .data = data });
    var file = try tmp.dir.openFile(io, "p.bin", .{});
    defer file.close(io);
    var p: Pace = .{ .io = io, .file = file, .base = 64, .len = len };
    p.start(std.testing.allocator);
    p.wait(1);
    try std.testing.expect(p.done.load(.acquire) >= 1);
    p.wait(len);
    p.finish();
    try std.testing.expectEqual(stopped, p.done.load(.acquire));
    p.wait(1 << 40);
    // a payload running past the file's end: the short read stops the pacing, the waits still return
    var q: Pace = .{ .io = io, .file = file, .base = 64, .len = len + chunk };
    q.start(std.testing.allocator);
    q.wait(len + chunk);
    q.finish();
    try std.testing.expectEqual(stopped, q.done.load(.acquire));
}
