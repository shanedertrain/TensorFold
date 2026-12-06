//! tf-fitq-check: open a FITQ 1.0 file or folder (every SPEC §3.4 check), emit hashes, or check golden files.
const std = @import("std");
const fitq = @import("fitq");
const summary = @import("fitq_summary.zig");
const golden = @import("fitq_golden.zig");
const Io = std.Io;

const usage =
    \\usage: tf-fitq-check PATH [--emit OUT.json] [--threads N] [--target TARGET]
    \\       tf-fitq-check [PATH] --check EXPECTED.json
    \\PATH: a .fitq file or a model folder. --emit writes tf-fitq-check/1 JSON.
    \\--check compares with fitq-golden/1 expectations. --target checks drafter pairing.
    \\
;

fn seconds(from: Io.Timestamp, io: Io) f64 {
    const ns = from.durationTo(Io.Clock.awake.now(io)).toNanoseconds();
    return @as(f64, @floatFromInt(ns)) / 1e9;
}

pub fn main(init: std.process.Init) !u8 {
    const io = init.io;
    const gpa = init.gpa;
    const args = try init.minimal.args.toSlice(init.arena.allocator());
    var out_buf: [4096]u8 = undefined;
    var out = Io.File.stdout().writerStreaming(io, &out_buf);
    defer out.interface.flush() catch {};
    const w = &out.interface;

    var path: ?[]const u8 = null;
    var emit: ?[]const u8 = null;
    var expected: ?[]const u8 = null;
    var threads: usize = fitq.default_threads;
    var target: ?[]const u8 = null;
    var i: usize = 1;
    while (i < args.len) : (i += 1) {
        const a = args[i];
        const value = i + 1 < args.len;
        if (std.mem.eql(u8, a, "--emit") and value) {
            i += 1;
            emit = args[i];
        } else if (std.mem.eql(u8, a, "--check") and value) {
            i += 1;
            expected = args[i];
        } else if (std.mem.eql(u8, a, "--target") and value) {
            i += 1;
            target = args[i];
        } else if (std.mem.eql(u8, a, "--threads") and value) {
            i += 1;
            threads = std.fmt.parseInt(usize, args[i], 10) catch 0;
            if (threads == 0 or threads > fitq.default_threads) {
                try w.print("--threads: 1 to {d}\n", .{fitq.default_threads});
                return 2;
            }
        } else if (path == null and !std.mem.startsWith(u8, a, "--")) {
            path = a;
        } else {
            try w.writeAll(usage);
            return 2;
        }
    }
    if (expected) |e| {
        if (emit != null) {
            try w.writeAll(usage);
            return 2;
        }
        return if (try golden.check(gpa, io, w, e, path) == 0) 0 else 1;
    }
    const p = path orelse {
        try w.writeAll(usage);
        return 2;
    };
    const t0 = Io.Clock.awake.now(io);
    var why: fitq.Why = .{};
    var file = fitq.File.open(gpa, io, p, .{ .threads = threads, .why = &why, .every = true }) catch |err| {
        try w.print("REFUSED {s}: {t}: {s}\n", .{ p, err, why.text() });
        return 2;
    };
    defer file.close(io);
    const open_s = seconds(t0, io);
    var bytes: u64 = 0;
    for (file.records()) |r| for (r.refs) |ref| {
        bytes += ref.nbytes;
    };
    try w.print("opened {s}: {d} records, {d} payload bytes, every check passed, open {d:.2} s ({d} threads); weights_sha256 {x}\n", .{ p, file.records().len, bytes, open_s, threads, &file.weights_sha256 });
    if (target) |tp| {
        var tfile = fitq.File.open(gpa, io, tp, .{ .threads = threads, .why = &why, .every = true }) catch |err| {
            try w.print("REFUSED target {s}: {t}: {s}\n", .{ tp, err, why.text() });
            return 2;
        };
        defer tfile.close(io);
        fitq.pairDrafter(&file, tfile.target, &why) catch |err| {
            try w.print("REFUSED pair {s} with target {s}: {t}: {s}\n", .{ p, tp, err, why.text() });
            return 2;
        };
        try w.print("pairs: drafter {s} with target {s} (weights_sha256 {x})\n", .{ p, tp, &tfile.weights_sha256 });
    }
    const o = emit orelse return 0;
    const t1 = Io.Clock.awake.now(io);
    const sums = try summary.all(gpa, &file, threads);
    defer gpa.free(sums);
    var f = try Io.Dir.cwd().createFile(io, o, .{});
    defer f.close(io);
    var buf: [1 << 16]u8 = undefined;
    var fw = f.writerStreaming(io, &buf);
    try summary.emit(&fw.interface, &file, sums);
    try fw.interface.flush();
    try w.print("emitted {s}: {d} tensors, decode {d:.2} s\n", .{ o, sums.len, seconds(t1, io) });
    return 0;
}
