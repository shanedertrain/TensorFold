//! The FITQ upload path's host staging: a record's bytes are copied once, into a ring of pinned buffers, and sent to
const std = @import("std");
const cuda = @import("cuda");

/// Bytes a ring slot holds (a longer record goes through a slot in pieces) and slots in the ring.
pub const slot_bytes: usize = 32 << 20;
pub const slots = 4;

/// Monotonic nanoseconds (the load's stage counters).
pub fn nowNs() u64 {
    var ts: std.os.linux.timespec = undefined;
    _ = std.os.linux.clock_gettime(.MONOTONIC, &ts);
    return @as(u64, @intCast(ts.sec)) * 1_000_000_000 + @as(u64, @intCast(ts.nsec));
}

/// A file mapped whole (file offset 0 at `base`): bytes inside it are read from the file with pread, not copied out of
pub const Source = struct { base: [*]const u8, len: usize, fd: std.Io.File.Handle };

pub const Pipe = struct {
    source: ?Source = null,
    /// Nanoseconds spent copying into the ring, and waiting for a slot's earlier transfer; bytes and pieces sent.
    copy_ns: u64 = 0,
    wait_ns: u64 = 0,
    sent: u64 = 0,
    pieces: u64 = 0,
    bufs: [slots]?cuda.HostBuffer = @splat(null),
    events: [slots]?cuda.Event = @splat(null),
    /// An event recorded after the slot's last transfer, not yet waited for.
    busy: [slots]bool = @splat(false),
    next: usize = 0,

    /// The stream drained, then the ring freed.
    pub fn deinit(p: *Pipe, stream: cuda.Stream) void {
        stream.synchronize() catch {};
        for (&p.bufs, &p.events) |*b, *e| {
            if (e.*) |*ev| ev.deinit();
            if (b.*) |*buf| buf.free();
        }
        p.* = .{};
    }

    /// `bytes` to the device address `dst`, in order on `stream`. Returns once the host's copy is made (the transfer
    pub fn send(p: *Pipe, d: *const cuda.Driver, stream: cuda.Stream, dst: u64, bytes: []const u8) !void {
        var at: usize = 0;
        while (at < bytes.len) {
            const n = @min(bytes.len - at, slot_bytes);
            const i = p.next;
            p.next = (p.next + 1) % slots;
            if (p.bufs[i] == null) {
                p.bufs[i] = try cuda.HostBuffer.alloc(d, slot_bytes);
                p.events[i] = try cuda.Event.init(d, false);
            }
            const t0 = nowNs();
            if (p.busy[i]) {
                try p.events[i].?.synchronize();
                p.busy[i] = false;
            }
            const t1 = nowNs();
            const buf = p.bufs[i].?.bytes;
            p.fill(buf[0..n], bytes[at..][0..n]);
            p.wait_ns += t1 - t0;
            p.copy_ns += nowNs() - t1;
            p.sent += n;
            p.pieces += 1;
            try d.check(d.api.cuMemcpyHtoDAsync_v2(dst + at, buf.ptr, n, stream.handle), "cuMemcpyHtoDAsync");
            try p.events[i].?.record(stream);
            p.busy[i] = true;
            at += n;
        }
    }

    /// `bytes` into `out` (the same length): from the file by pread when they lie in the mapped source, else a copy.
    fn fill(p: *const Pipe, out: []u8, bytes: []const u8) void {
        if (p.source) |src| {
            const lo = @intFromPtr(bytes.ptr);
            const base = @intFromPtr(src.base);
            if (lo >= base and lo - base + bytes.len <= src.len) {
                var done: usize = 0;
                while (done < bytes.len) {
                    const got = std.os.linux.pread(src.fd, out[done..].ptr, bytes.len - done, @intCast(lo - base + done));
                    if (std.os.linux.errno(got) != .SUCCESS or got == 0) break;
                    done += got;
                }
                @memcpy(out[done..bytes.len], bytes[done..]); // what pread did not bring (an error) comes from the mapp
                return;
            }
        }
        @memcpy(out[0..bytes.len], bytes);
    }
};
