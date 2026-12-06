//! The score command's wire (fitq-engine-score/1): requests, a row's argmax and logsumexp, replies, the served files.
const std = @import("std");
const builtin = @import("builtin");
const Io = std.Io;
const Allocator = std.mem.Allocator;
const Sha256 = std.crypto.hash.sha2.Sha256;
const topk = @import("qwen35_score_topk.zig");

pub const protocol = "fitq-engine-score/1";

comptime {
    if (builtin.cpu.arch.endian() != .little) @compileError("the wire's float32 values are little-endian bytes");
}

/// A sequence: ids, scored rows as [a0, a1) spans, wanted ids a scored row, and how many best ids a row returns.
pub const Item = struct { ids: []const u32, spans: []const [2]u32, want: []const []const u32, topk: u32 = 0 };
const Request = struct { items: []const Item };

/// A request line: its id (echoed as sent) and items, or why it is refused.
pub const Parsed = struct { id: std.json.Value = .null, items: []const Item = &.{}, why: ?[]const u8 = null };

/// The request in `line`; the id survives a malformed rest so the refusal can name it. `a` outlives the reply.
pub fn parse(a: Allocator, line: []const u8) Parsed {
    const root = std.json.parseFromSliceLeaky(std.json.Value, a, line, .{}) catch return .{ .why = "not a JSON line" };
    if (root != .object) return .{ .why = "not a JSON object" };
    const id = root.object.get("id") orelse .null;
    const req = std.json.parseFromValueLeaky(Request, a, root, .{ .ignore_unknown_fields = true }) catch |err|
        return .{ .id = id, .why = std.fmt.allocPrint(a, "malformed request: {t}", .{err}) catch "malformed request" };
    return .{ .id = id, .items = req.items };
}

/// Why the items cannot be scored (null: they can): ids, spans, want rows, top-k and the context checked.
pub fn check(a: Allocator, items: []const Item, vocab: usize, context: usize) !?[]const u8 {
    for (items, 0..) |it, i| {
        for (it.ids) |id| if (id >= vocab) return try std.fmt.allocPrint(a, "item {d}: id {d} outside the vocabulary [0, {d})", .{ i, id, vocab });
        var n: usize = 0;
        var last: usize = 0;
        for (it.spans) |s| {
            if (s[0] > s[1] or s[1] > it.ids.len) return try std.fmt.allocPrint(a, "item {d}: span [{d}, {d}) outside its {d} ids", .{ i, s[0], s[1], it.ids.len });
            n += s[1] - s[0];
            if (s[1] > s[0]) last = @max(last, s[1]);
        }
        if (it.want.len != n) return try std.fmt.allocPrint(a, "item {d}: {d} want rows for {d} scored positions", .{ i, it.want.len, n });
        const k = if (n > 0) it.want[0].len else 0;
        for (it.want) |row| {
            if (row.len != k) return try std.fmt.allocPrint(a, "item {d}: want rows of different lengths", .{i});
            for (row) |id| if (id >= vocab) return try std.fmt.allocPrint(a, "item {d}: wanted id {d} outside the vocabulary", .{ i, id });
        }
        if (it.topk > topk.max_k or it.topk > vocab) return try std.fmt.allocPrint(a, "item {d}: topk {d} past the most, {d}", .{ i, it.topk, @min(topk.max_k, vocab) });
        if (last > context) return try std.fmt.allocPrint(a, "item {d}: scores position {d}, the context holds {d}", .{ i, last - 1, context });
    }
    return null;
}

/// A scored row: its position and its index in the request's order.
pub const Slot = struct { pos: u32, at: u32 };

/// The item's scored rows in position order (ties: request order).
pub fn slots(a: Allocator, spans: []const [2]u32) ![]Slot {
    var out: std.ArrayList(Slot) = .empty;
    for (spans) |s| for (s[0]..s[1]) |t| try out.append(a, .{ .pos = @intCast(t), .at = @intCast(out.items.len) });
    std.mem.sort(Slot, out.items, {}, struct {
        fn lt(_: void, x: Slot, y: Slot) bool {
            return x.pos < y.pos or (x.pos == y.pos and x.at < y.at);
        }
    }.lt);
    return out.items;
}

/// Positions [start, end) through one kind of forward: record windows (every row's logits) or prompt chunks.
pub const Seg = struct { start: usize, end: usize, record: bool };

/// An item's forwards: prompt chunks before the first scored row and over `gap`+ unscored rows, else record windows.
pub fn plan(a: Allocator, sorted: []const Slot, gap: usize) ![]Seg {
    var out: std.ArrayList(Seg) = .empty;
    if (sorted.len == 0) return out.items;
    const first: usize = sorted[0].pos;
    if (first > 0) try out.append(a, .{ .start = 0, .end = first, .record = false });
    var start = first;
    var prev = first;
    for (sorted[1..]) |s| {
        if (s.pos - prev > gap) {
            try out.append(a, .{ .start = start, .end = prev + 1, .record = true });
            try out.append(a, .{ .start = prev + 1, .end = s.pos, .record = false });
            start = s.pos;
        }
        prev = s.pos;
    }
    try out.append(a, .{ .start = start, .end = prev + 1, .record = true });
    return out.items;
}

/// Rows of one record forward for lanes with `left` rows left: even shares of `budget`, the rest in order.
pub fn shares(left: []const usize, window: usize, budget: usize, out: []usize) void {
    var busy: usize = 0;
    for (left) |n| busy += @intFromBool(n > 0);
    const even = if (busy == 0) 0 else @min(window, budget / busy);
    var over = budget;
    for (left, out) |n, *o| {
        o.* = @min(n, even);
        over -= o.*;
    }
    for (left, out) |n, *o| {
        const more = @min(over, @min(n, window) - o.*);
        o.* += more;
        over -= more;
    }
}

/// A bf16 logit widened to float32 exactly.
pub fn widen(b: u16) f32 {
    return @bitCast(@as(u32, b) << 16);
}

/// A row's argmax (the lowest id among the largest values, +0 = -0) and logsumexp (float64).
pub const Stats = struct { argmax: u32, lse: f64 };

/// A row's statistics through a histogram of its bf16 patterns: the exponentials run once a distinct value.
pub const Rows = struct {
    count: []u32,
    seen: []u16,

    pub fn init(gpa: Allocator) !Rows {
        const count = try gpa.alloc(u32, 1 << 16);
        errdefer gpa.free(count);
        @memset(count, 0);
        return .{ .count = count, .seen = try gpa.alloc(u16, 1 << 16) };
    }

    pub fn deinit(r: *Rows, gpa: Allocator) void {
        gpa.free(r.count);
        gpa.free(r.seen);
    }

    /// logsumexp = max + log(sum of count * exp(value - max)) in float64, first-seen order; NaN in: NaN; inf max: it.
    pub fn stats(r: *Rows, row: []const u16) Stats {
        var n: usize = 0;
        for (row) |b| {
            if (r.count[b] == 0) {
                r.seen[n] = b;
                n += 1;
            }
            r.count[b] += 1;
        }
        var top = -std.math.inf(f32);
        var nan = false;
        for (r.seen[0..n]) |b| {
            const v = widen(b);
            if (std.math.isNan(v)) nan = true else if (v > top) top = v;
        }
        var sum: f64 = 0;
        for (r.seen[0..n]) |b| {
            const v = widen(b);
            if (!std.math.isNan(v) and !std.math.isInf(top)) sum += @as(f64, @floatFromInt(r.count[b])) * @exp(@as(f64, v) - top);
            r.count[b] = 0;
        }
        const lse: f64 = if (nan) std.math.nan(f64) else if (std.math.isInf(top)) top else top + @log(sum);
        var arg: u32 = 0;
        for (row, 0..) |b, i| if (widen(b) == top) {
            arg = @intCast(i);
            break;
        };
        return .{ .argmax = arg, .lse = lse };
    }
};

/// A scored row's best ids and their logits, at least the item's top-k of each (the GPU's, or topk.best's).
pub const Best = struct { ids: []const u32, vals: []const f32 };

/// One item's reply arrays in request order: argmax ids, lse, lp and z values, best ids and their lp.
pub const Out = struct {
    k: usize,
    top: usize,
    argmax: []u32,
    lse: []f32,
    lp: []f32,
    z: []f32,
    top_ids: []u32,
    top_lp: []f32,

    pub fn init(a: Allocator, n: usize, k: usize, top: usize) !Out {
        return .{ .k = k, .top = top, .argmax = try a.alloc(u32, n), .lse = try a.alloc(f32, n), .lp = try a.alloc(f32, n * k), .z = try a.alloc(f32, n * k), .top_ids = try a.alloc(u32, n * top), .top_lp = try a.alloc(f32, n * top) };
    }

    /// Row `j` of the reply from a scored row's logits: z exact, lp = z - lse in float64 rounded once.
    pub fn put(o: *Out, j: usize, row: []const u16, want: []const u32, st: Stats, best: ?Best) void {
        o.argmax[j] = st.argmax;
        o.lse[j] = @floatCast(st.lse);
        for (want, o.z[j * o.k ..][0..o.k], o.lp[j * o.k ..][0..o.k]) |id, *z, *lp| {
            z.* = widen(row[id]);
            lp.* = @floatCast(@as(f64, z.*) - st.lse);
        }
        if (o.top == 0) return;
        const b = best.?;
        @memcpy(o.top_ids[j * o.top ..][0..o.top], b.ids[0..o.top]);
        for (b.vals[0..o.top], o.top_lp[j * o.top ..][0..o.top]) |v, *lp| lp.* = @floatCast(@as(f64, v) - st.lse);
    }
};

/// Little-endian bytes as a JSON string of base64.
fn b64(w: *Io.Writer, bytes: []const u8) !void {
    try w.writeByte('"');
    try std.base64.standard.Encoder.encodeWriter(w, bytes);
    try w.writeByte('"');
}

fn floats(w: *Io.Writer, xs: []const f32) !void {
    try b64(w, std.mem.sliceAsBytes(xs));
}

/// `{"id", "items": [{n, argmax, lse, lp, z[, topk, top_ids, top_lp]}]}` and a newline; top_ids: uint32 base64.
pub fn writeReply(w: *Io.Writer, id: std.json.Value, outs: []const Out) !void {
    try w.writeAll("{\"id\":");
    try std.json.Stringify.value(id, .{}, w);
    try w.writeAll(",\"items\":[");
    for (outs, 0..) |o, i| {
        if (i > 0) try w.writeByte(',');
        try w.print("{{\"n\":{d},\"argmax\":[", .{o.argmax.len});
        for (o.argmax, 0..) |x, j| try w.print("{s}{d}", .{ if (j > 0) "," else "", x });
        try w.writeAll("],\"lse\":");
        try floats(w, o.lse);
        try w.writeAll(",\"lp\":");
        try floats(w, o.lp);
        try w.writeAll(",\"z\":");
        try floats(w, o.z);
        if (o.top > 0) {
            try w.print(",\"topk\":{d},\"top_ids\":", .{o.top});
            try b64(w, std.mem.sliceAsBytes(o.top_ids));
            try w.writeAll(",\"top_lp\":");
            try floats(w, o.top_lp);
        }
        try w.writeByte('}');
    }
    try w.writeAll("]}\n");
}

/// `{"id", "error"}` and a newline.
pub fn writeError(w: *Io.Writer, id: std.json.Value, why: []const u8) !void {
    try std.json.Stringify.value(.{ .id = id, .@"error" = why }, .{}, w);
    try w.writeByte('\n');
}

/// The engine's identity, the served weights, and the lanes a request's items share.
pub const Hello = struct { version: []const u8, commit: ?[]const u8, build: []const u8, served: Served, vocab: usize, lanes: usize };

pub fn writeHello(w: *Io.Writer, h: Hello) !void {
    try std.json.Stringify.value(.{
        .protocol = protocol,
        .engine = .{ .name = "tensorfold", .version = h.version, .commit = h.commit, .build = h.build },
        .file = .{ .path = h.served.path, .sha256 = @as([]const u8, &h.served.sha256), .bytes = h.served.bytes },
        .logits_dtype = "bf16",
        .vocab = h.vocab,
        .caps = .{ .score = true, .logits = true, .topk = true },
        .topk_max = topk.max_k,
        .lanes = h.lanes,
    }, .{}, w);
    try w.writeByte('\n');
}

/// The served weights: a FITQ folder's model.fitq, else the folder itself; where its sha256 came from, and why.
pub const Served = struct { path: []const u8, bytes: u64, sha256: [64]u8, how: How = .hashed, why: []const u8 = "" };

/// The sha256 as given (--file-sha256), read from model.fitq's sidecar, or computed over every byte.
pub const How = enum { given, sidecar, hashed };

/// model.fitq's sidecar: `sha256sum model.fitq` output, written once outside the card's lock.
pub const sidecar_name = "model.fitq.sha256";

/// A FITQ folder's model.fitq sha256 (`known`, a fresh sidecar, else hashed), else the folder by the bench's rule.
pub fn served(a: Allocator, io: Io, dir: []const u8, known: ?[64]u8) !Served {
    const fitq = try std.fs.path.join(a, &.{ dir, "model.fitq" });
    if (Io.Dir.cwd().statFile(io, fitq, .{})) |st| {
        if (st.kind == .file) {
            if (known) |k| return .{ .path = fitq, .bytes = st.size, .sha256 = k, .how = .given };
            const side = try sidecar(a, io, dir, st);
            if (side.sha) |s| return .{ .path = fitq, .bytes = st.size, .sha256 = s, .how = .sidecar };
            return .{ .path = fitq, .bytes = st.size, .sha256 = std.fmt.bytesToHex(try fileSha(a, io, Io.Dir.cwd(), fitq), .lower), .why = side.why };
        }
    } else |err| if (err != error.FileNotFound) return err;
    var d = try Io.Dir.cwd().openDir(io, dir, .{ .iterate = true });
    defer d.close(io);
    var walker = try d.walk(a);
    defer walker.deinit();
    var names: std.ArrayList([]const u8) = .empty;
    while (try walker.next(io)) |e| {
        if (inPycache(e.path)) continue;
        const file = switch (e.kind) {
            .file => true,
            .sym_link => (d.statFile(io, e.path, .{}) catch continue).kind == .file,
            else => false,
        };
        if (file) try names.append(a, try a.dupe(u8, e.path));
    }
    std.mem.sort([]const u8, names.items, {}, pathLess);
    if (known) |k| {
        var bytes: u64 = 0;
        for (names.items) |name| bytes += (try d.statFile(io, name, .{})).size;
        return .{ .path = dir, .bytes = bytes, .sha256 = k, .how = .given };
    }
    const shas = try a.alloc([32]u8, names.items.len);
    try fileShas(io, d, names.items, shas);
    var h = Sha256.init(.{});
    var bytes: u64 = 0;
    for (names.items, shas) |name, sha| {
        const size = (try d.statFile(io, name, .{})).size;
        bytes += size;
        const line = try std.fmt.allocPrint(a, "{s}|{d}|{s}\n", .{ name, size, std.fmt.bytesToHex(sha, .lower) });
        h.update(line);
    }
    return .{ .path = dir, .bytes = bytes, .sha256 = std.fmt.bytesToHex(h.finalResult(), .lower), .why = "not a FITQ folder" };
}

/// Files a folder's hash reads at once: its shards hash in parallel (one file's bytes stay one sha256 stream).
const hash_threads = 16;

/// `names`' sha256s into `out`, on up to hash_threads threads taking files in turn (each its own read buffer).
fn fileShas(io: Io, d: Io.Dir, names: []const []const u8, out: [][32]u8) !void {
    const Pool = struct {
        io: Io,
        d: Io.Dir,
        names: []const []const u8,
        out: [][32]u8,
        next: std.atomic.Value(usize) = .init(0),
        failed: std.atomic.Value(u16) = .init(0),

        fn work(p: *@This()) void {
            while (p.failed.load(.monotonic) == 0) {
                const i = p.next.fetchAdd(1, .monotonic);
                if (i >= p.names.len) return;
                p.out[i] = fileSha(std.heap.page_allocator, p.io, p.d, p.names[i]) catch |err| {
                    p.failed.store(@intFromError(err), .monotonic);
                    return;
                };
            }
        }
    };
    var pool: Pool = .{ .io = io, .d = d, .names = names, .out = out };
    var threads: [hash_threads]std.Thread = undefined;
    var started: usize = 0;
    const want = @min(names.len, hash_threads);
    while (started + 1 < want) : (started += 1) threads[started] = std.Thread.spawn(.{}, Pool.work, .{&pool}) catch break;
    pool.work(); // this thread takes files too
    for (threads[0..started]) |t| t.join();
    const e = pool.failed.load(.monotonic);
    if (e != 0) return @errorFromInt(e);
}

test "a folder's files hash in parallel to the same digest as one at a time" {
    const t = std.testing;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    var names: [40][]const u8 = undefined;
    var bufs: [40][16]u8 = undefined;
    for (&names, &bufs, 0..) |*n, *b, i| {
        n.* = try std.fmt.bufPrint(b, "f{d:0>3}", .{i});
        var data: [3000]u8 = undefined;
        for (&data, 0..) |*x, j| x.* = @truncate(i * 31 + j);
        try tmp.dir.writeFile(t.io, .{ .sub_path = n.*, .data = data[0 .. 100 + i * 50] });
    }
    var got: [40][32]u8 = undefined;
    try fileShas(t.io, tmp.dir, &names, &got);
    for (names, got) |n, g| try t.expectEqual(try fileSha(t.allocator, t.io, tmp.dir, n), g);
}

/// served() on its own task while the caller loads the engine, so hashing a file or folder (no --file-sha256, no
pub const Hashing = struct {
    io: Io,
    model: []const u8,
    known: ?[64]u8,
    arena: std.heap.ArenaAllocator = .init(std.heap.page_allocator),
    future: ?Io.Future(anyerror!Timed) = null,

    pub const Timed = struct { served: Served, seconds: f64 };

    fn run(arena: *std.heap.ArenaAllocator, io: Io, model: []const u8, known: ?[64]u8) anyerror!Timed {
        const t0 = Io.Clock.awake.now(io);
        const s = try served(arena.allocator(), io, model, known);
        return .{ .served = s, .seconds = @as(f64, @floatFromInt(t0.durationTo(Io.Clock.awake.now(io)).toNanoseconds())) / 1e9 };
    }

    pub fn start(h: *Hashing) void {
        h.future = h.io.concurrent(run, .{ &h.arena, h.io, h.model, h.known }) catch null;
    }

    pub fn wait(h: *Hashing) !Timed {
        if (h.future) |*f| {
            const r = f.await(h.io);
            h.future = null;
            return r;
        }
        return run(&h.arena, h.io, h.model, h.known);
    }

    pub fn deinit(h: *Hashing) void {
        if (h.future) |*f| _ = f.cancel(h.io) catch {};
        h.arena.deinit();
    }
};

/// Where `s`'s sha256 came from, for the served log line (`seconds`: served()'s time).
pub fn origin(buf: []u8, s: Served, seconds: f64) ![]const u8 {
    return switch (s.how) {
        .given => "given by --file-sha256",
        .sidecar => "read from " ++ sidecar_name,
        .hashed => std.fmt.bufPrint(buf, "hashed in {d:.1} s: {s}", .{ seconds, s.why }),
    };
}

/// model.fitq's sha256 from `dir`'s sidecar when no older than model.fitq (`fitq`: its stat); else null and why.
fn sidecar(a: Allocator, io: Io, dir: []const u8, fitq: Io.File.Stat) !struct { sha: ?[64]u8, why: []const u8 } {
    const path = try std.fs.path.join(a, &.{ dir, sidecar_name });
    const st = Io.Dir.cwd().statFile(io, path, .{}) catch |err| switch (err) {
        error.FileNotFound => return .{ .sha = null, .why = "no " ++ sidecar_name },
        else => |e| return e,
    };
    if (st.kind != .file or st.size > 4096) return .{ .sha = null, .why = sidecar_name ++ " is not a sha256sum line" };
    if (st.mtime.nanoseconds < fitq.mtime.nanoseconds) return .{ .sha = null, .why = sidecar_name ++ " is older than model.fitq" };
    const text = try Io.Dir.cwd().readFileAlloc(io, path, a, .limited(4096));
    return .{ .sha = parseSum(text) orelse return .{ .sha = null, .why = sidecar_name ++ " is not a sha256sum line for model.fitq" }, .why = "" };
}

/// sha256sum's one line for a file named model.fitq (any directory): 64 hex digits, a space, ' ' or '*', the name.
fn parseSum(text: []const u8) ?[64]u8 {
    const line = std.mem.trimEnd(u8, text, "\r\n");
    if (line.len < 66 + "model.fitq".len or std.mem.indexOfScalar(u8, line, '\n') != null) return null;
    if (line[64] != ' ' or (line[65] != ' ' and line[65] != '*')) return null;
    if (!std.mem.eql(u8, std.fs.path.basename(line[66..]), "model.fitq")) return null;
    var h: [64]u8 = undefined;
    for (&h, line[0..64]) |*d, c| d.* = switch (c) {
        '0'...'9', 'a'...'f' => c,
        'A'...'F' => c + 32,
        else => return null,
    };
    return h;
}

fn inPycache(path: []const u8) bool {
    var it = std.mem.splitScalar(u8, path, std.fs.path.sep);
    while (it.next()) |part| if (std.mem.eql(u8, part, "__pycache__")) return true;
    return false;
}

/// Python's order of the bench's paths: component by component, each compared by its bytes.
fn pathLess(_: void, x: []const u8, y: []const u8) bool {
    var i = std.mem.splitScalar(u8, x, std.fs.path.sep);
    var j = std.mem.splitScalar(u8, y, std.fs.path.sep);
    while (true) {
        const p = i.next() orelse return j.peek() != null;
        const r = j.next() orelse return false;
        switch (std.mem.order(u8, p, r)) {
            .lt => return true,
            .gt => return false,
            .eq => {},
        }
    }
}

fn fileSha(a: Allocator, io: Io, dir: Io.Dir, path: []const u8) ![32]u8 {
    const file = try dir.openFile(io, path, .{});
    defer file.close(io);
    const buf = try a.alloc(u8, 1 << 22);
    defer a.free(buf);
    var h = Sha256.init(.{});
    var at: u64 = 0;
    while (true) {
        const n = try file.readPositionalAll(io, buf, at);
        h.update(buf[0..n]);
        at += n;
        if (n < buf.len) break;
    }
    return h.finalResult();
}

/// Request lines of any length from `r`, without their newline; null at the end of the stream.
pub const Lines = struct {
    r: *Io.Reader,
    line: Io.Writer.Allocating,

    pub fn init(gpa: Allocator, r: *Io.Reader) Lines {
        return .{ .r = r, .line = .init(gpa) };
    }

    pub fn deinit(l: *Lines) void {
        l.line.deinit();
    }

    pub fn next(l: *Lines) !?[]const u8 {
        l.line.clearRetainingCapacity();
        const n = try l.r.streamDelimiterEnding(&l.line.writer, '\n');
        const more = if (l.r.peekByte()) |_| true else |err| switch (err) {
            error.EndOfStream => false,
            else => |e| return e,
        };
        if (more) l.r.toss(1) else if (n == 0) return null;
        return l.line.written();
    }
};

test {
    _ = @import("qwen35_score_wire_test.zig");
    _ = topk;
}
