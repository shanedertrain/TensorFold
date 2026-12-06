//! FITQ 1.0 file-wide checks: part layout, integrity keys, payload hashes and values, and source files.

const std = @import("std");
const Io = std.Io;
const json = @import("fitq_json.zig");
const check = @import("fitq_check.zig");
const codes = @import("fitq_codes.zig");
const Pace = @import("fitq_pace.zig").Pace;

const Record = check.Record;
const Entry = check.Entry;
const Why = check.Why;
const Refusal = check.Refusal;
const Sha256 = std.crypto.hash.sha2.Sha256;
const refuse = check.refuse;

/// Payload check threads unless TENSORFOLD_FITQ_CHECK_THREADS asks otherwise.
pub const default_threads = 6;

/// Version of the rules `contents` applies; bumped with any change so verified records recheck.
pub const rules_version: u32 = 3;

/// Payload check threads from TENSORFOLD_FITQ_CHECK_THREADS's `text` (1 to `cpus`); unset: `default_threads`.
pub fn threadsOf(text: ?[]const u8, cpus: usize) ?usize {
    const n = @import("sys").environment.value(?usize, "TENSORFOLD_FITQ_CHECK_THREADS", text, null) catch return null;
    return if (n) |k| @min(k, @max(cpus, 1)) else default_threads;
}

/// `threadsOf` this process's TENSORFOLD_FITQ_CHECK_THREADS and CPU count; a refused value gives the default.
pub fn envThreads() usize {
    const text = @import("sys").environment.Process.get(.{}, "TENSORFOLD_FITQ_CHECK_THREADS");
    return threadsOf(text, std.Thread.getCpuCount() catch default_threads) orelse default_threads;
}

/// SPEC §3.3: parts in name order, each 64-aligned after the previous one, zero gaps, no tail.
pub fn layout(records: []const Entry, payload: []const u8, pace: ?*Pace, why: ?*Why) Refusal!void {
    try extents(records, payload.len, why);
    var end: u64 = 0;
    for (records) |r| for (r.refs) |p| {
        if (p.offset > end) if (pace) |pc| pc.wait(p.offset);
        if (std.mem.indexOfNone(u8, payload[@intCast(end)..@intCast(p.offset)], &.{0}) != null)
            return refuse(why, error.NonZeroGap, "tensors['{s}'].parts['{s}']: non-zero gap bytes before the part", .{ r.name, p.name });
        end = p.offset + p.nbytes;
    };
}

/// SPEC §3.3 without payload bytes: parts in name order, 64-aligned, inside and filling `payload_len`.
pub fn extents(records: []const Entry, payload_len: u64, why: ?*Why) Refusal!void {
    var end: u64 = 0;
    var first = true;
    for (records) |r| for (r.refs) |p| {
        const want = if (first) 0 else std.mem.alignForward(u64, end, 64);
        first = false;
        if (p.offset != want)
            return refuse(why, error.BadLayout, "tensors['{s}'].parts['{s}']: offset {d} != {d} (misaligned, overlapping or out of order)", .{ r.name, p.name, p.offset, want });
        if (p.offset > payload_len or p.nbytes > payload_len - p.offset)
            return refuse(why, error.BadLayout, "tensors['{s}'].parts['{s}']: [{d}, {d}] runs out of the file", .{ r.name, p.name, p.offset, p.nbytes });
        end = p.offset + p.nbytes;
    };
    if (payload_len != end) return refuse(why, error.TrailingBytes, "file size: {d} trailing bytes after the last part", .{payload_len - end});
}

fn lowerHex(s: []const u8) bool {
    if (s.len != 64) return false;
    for (s) |c| if (!((c >= '0' and c <= '9') or (c >= 'a' and c <= 'f'))) return false;
    return true;
}

pub fn digestOf(hex: []const u8) [32]u8 {
    var d: [32]u8 = undefined;
    _ = std.fmt.hexToBytes(&d, hex) catch unreachable;
    return d;
}

/// Every name of `tensors`, once, as the keys of `map` (both canonical, so sorted the same way).
fn sameNames(map: []const json.Member, records: []const Entry) bool {
    if (map.len != records.len) return false;
    for (map, records) |m, r| if (!std.mem.eql(u8, m.key, r.name)) return false;
    return true;
}

/// SPEC §4.2.1 FITQ 1.0 header integrity: tensor_sha256, weights_sha256, stored-text signature, no sizes.
pub fn integrity(header: []const u8, meta: json.Node, tensors: json.Node, records: []const Entry, digests: [][32]u8, why: ?*Why) Refusal![32]u8 {
    const ts = meta.get("tensor_sha256") orelse return refuse(why, error.MissingIntegrity, "meta.tensor_sha256: missing integrity key", .{});
    const sig = meta.get("signature") orelse return refuse(why, error.MissingIntegrity, "meta.signature: missing integrity key", .{});
    const tsm = ts.object() orelse return refuse(why, error.BadTensorHashes, "meta.tensor_sha256: not an object", .{});
    if (!sameNames(tsm, records)) return refuse(why, error.BadTensorHashes, "meta.tensor_sha256: not exactly the names of tensors", .{});
    for (tsm, digests) |m, *d| {
        const h = m.node.string() orelse "";
        if (!lowerHex(h)) return refuse(why, error.BadTensorHashes, "meta.tensor_sha256['{s}']: not 64 lowercase hex digits", .{m.key});
        d.* = digestOf(h);
    }
    const weights = weightsSha256(header, ts, tensors);
    const w = meta.get("weights_sha256") orelse return refuse(why, error.MissingIntegrity, "meta.weights_sha256: missing integrity key", .{});
    const hex = w.string() orelse "";
    if (!lowerHex(hex)) return refuse(why, error.WeightsMismatch, "meta.weights_sha256: not 64 lowercase hex digits", .{});
    if (!std.mem.eql(u8, &weights, &digestOf(hex))) return refuse(why, error.WeightsMismatch, "meta.weights_sha256: does not match the records", .{});
    if (meta.get("sizes") != null) return refuse(why, error.BadSizes, "meta.sizes: not in a 1.0 header", .{});
    const sig_hex = sig.string() orelse "";
    if (!lowerHex(sig_hex)) return refuse(why, error.SignatureMismatch, "meta.signature: not 64 lowercase hex digits", .{});
    if (!std.mem.eql(u8, &signatureStored(header, sig), &digestOf(sig_hex)))
        return refuse(why, error.SignatureMismatch, "meta.signature: does not match the header", .{});
    return weights;
}

/// A 1.0 header's signature: sha256 of the header text with the 64 digits of `meta.signature` as '0'.
pub fn signatureStored(header: []const u8, sig: json.Node) [32]u8 {
    var h = Sha256.init(.{});
    h.update(header[0 .. sig.begin + 1]);
    h.update(&@as([64]u8, @splat('0')));
    h.update(header[sig.end - 1 ..]);
    return h.finalResult();
}

/// SPEC §4.2.1 weights_sha256: sha256 of {"tensor_sha256": T, "tensors": R} spliced from the stored text.
pub fn weightsSha256(header: []const u8, tensor_sha256: json.Node, tensors: json.Node) [32]u8 {
    var h = Sha256.init(.{});
    h.update("{\"tensor_sha256\":");
    h.update(header[tensor_sha256.begin..tensor_sha256.end]);
    h.update(",\"tensors\":");
    h.update(header[tensors.begin..tensors.end]);
    h.update("}");
    return h.finalResult();
}

/// A name `meta.source_files` may list (SPEC §3.4): letters, digits, `_`, `.`, `-`; not `.`, `..` or `*.fitq`.
pub fn plainName(name: []const u8) bool {
    if (name.len == 0 or std.mem.eql(u8, name, ".") or std.mem.eql(u8, name, "..") or std.mem.endsWith(u8, name, ".fitq")) return false;
    for (name) |c| if (!std.ascii.isAlphanumeric(c) and c != '_' and c != '.' and c != '-') return false;
    return true;
}

pub const SourceFile = struct {
    name: []const u8,
    bytes: u64,
    sha256: [32]u8,
};

/// `meta.source_files` checked against the files in `folder`, every listed file (none when absent).
pub fn sourceFiles(arena: std.mem.Allocator, io: Io, folder: []const u8, meta: json.Node, why: ?*Why) ![]const SourceFile {
    const sf = meta.get("source_files") orelse return &.{};
    const list = sf.object() orelse return refuse(why, error.BadSourceFiles, "meta.source_files: not an object", .{});
    const out = try arena.alloc(SourceFile, list.len);
    var dir = Io.Dir.cwd().openDir(io, folder, .{}) catch return refuse(why, error.SourceFileMissing, "meta.source_files: folder {s} not readable", .{folder});
    defer dir.close(io);
    const buf = try arena.alloc(u8, 1 << 20);
    defer arena.free(buf);
    for (list, out) |m, *o| {
        if (!plainName(m.key))
            return refuse(why, error.BadSourceFiles, "meta.source_files['{s}']: not a plain file name (letters, digits, _ . -; not ., .. or *.fitq)", .{m.key});
        const e = m.node.object();
        const bytes = m.node.get("bytes");
        const sha = m.node.get("sha256");
        if (e == null or e.?.len != 2 or bytes == null or sha == null or bytes.?.uint() == null or !lowerHex(sha.?.string() orelse ""))
            return refuse(why, error.BadSourceFiles, "meta.source_files['{s}']: not {{\"bytes\": integer >= 0, \"sha256\": 64 lowercase hex}}", .{m.key});
        o.* = .{ .name = m.key, .bytes = bytes.?.uint().?, .sha256 = digestOf(sha.?.string().?) };
        var file = dir.openFile(io, m.key, .{}) catch |err| switch (err) {
            error.FileNotFound => return refuse(why, error.SourceFileMissing, "meta.source_files['{s}']: missing beside the weights file", .{m.key}),
            else => return err,
        };
        defer file.close(io);
        const len = try file.length(io);
        if (len != o.bytes) return refuse(why, error.SourceFileMismatch, "meta.source_files['{s}']: {d} bytes != {d}", .{ m.key, len, o.bytes });
        var h = Sha256.init(.{});
        var at: u64 = 0;
        while (at < len) {
            const n = try file.readPositionalAll(io, buf[0..@intCast(@min(buf.len, len - at))], at);
            if (n == 0) return refuse(why, error.SourceFileMismatch, "meta.source_files['{s}']: shorter than its size", .{m.key});
            h.update(buf[0..n]);
            at += n;
        }
        if (!std.mem.eql(u8, &h.finalResult(), &o.sha256)) return refuse(why, error.SourceFileMismatch, "meta.source_files['{s}']: sha256 does not match", .{m.key});
    }
    return out;
}

/// Checks one record's tensor sha256 and value rules (scales, sign bits, pad bits, bool).
fn values(e: *const Entry, payload: []const u8, digest: [32]u8, why: *Why) ?Refusal {
    var h = Sha256.init(.{});
    for (e.refs) |p| {
        const s = payload[@intCast(p.offset)..][0..@intCast(p.nbytes)];
        var i: usize = 0;
        while (i < s.len) : (i += 1 << 24) h.update(s[i..@min(s.len, i + (1 << 24))]);
    }
    if (!std.mem.eql(u8, &h.finalResult(), &digest)) return refuse(why, error.TensorHashMismatch, "meta.tensor_sha256['{s}']: does not match the parts", .{e.name});
    const r = e.record orelse return null;
    for ([_][]const u8{ "s_row", "scale" }) |pn| {
        const s = partBytes(r, pn);
        var i: usize = 0;
        while (i < s.len) : (i += 2) {
            const b = std.mem.readInt(u16, s[i..][0..2], .little);
            if (b & 0x7C00 == 0x7C00) return refuse(why, error.BadRowScale, "tensors['{s}'].parts['{s}']: row {d} scale not finite", .{ r.name, pn, i / 2 });
            if (b & 0x7FFF == 0) return refuse(why, error.BadRowScale, "tensors['{s}'].parts['{s}']: row {d} scale zero", .{ r.name, pn, i / 2 });
        }
    }
    for ([_][]const u8{ "out_signs", "bits" }) |pn| {
        const s = partBytes(r, pn);
        const n = r.shape[0];
        if (s.len == 0 or n % 32 == 0) continue;
        if (std.mem.readInt(u32, s[s.len - 4 ..][0..4], .little) >> @intCast(n % 32) != 0)
            return refuse(why, error.BadSignBits, "tensors['{s}'].parts['{s}']: non-zero unused sign bits", .{ r.name, pn });
    }
    if (r.kind == .packedrow) {
        const rb = 4 * codes.rowWords(r.code.?, r.shape[1]);
        if (codes.hasTailPadBits(r.code.?, r.shape[1])) for (0..r.shape[0]) |row| {
            if (!codes.checkRowPadBits(r.code.?, r.parts.streams[row * rb ..][0..rb], r.shape[1]))
                return refuse(why, error.BadPadBits, "tensors['{s}'].parts['streams']: row {d} has a non-zero pad bit", .{ r.name, row });
        };
    }
    if (r.kind == .exact and r.dtype.? == .bool) for (r.parts.data, 0..) |b, i| if (b > 1)
        return refuse(why, error.BadBool, "tensors['{s}'].parts['data']: BOOL byte {d} is {d}", .{ r.name, i, b });
    return null;
}

pub fn partBytes(r: *const Record, name: []const u8) []const u8 {
    const fields = .{ "streams", "s_row", "out_signs", "u8", "scale", "data", "bits" };
    inline for (fields) |f| if (std.mem.eql(u8, name, f)) return @field(r.parts, f);
    return &.{};
}

/// The payload offset just past a record's last part (parts are in payload order).
fn endOf(e: *const Entry) u64 {
    if (e.refs.len == 0) return 0;
    const last = e.refs[e.refs.len - 1];
    return last.offset + last.nbytes;
}

const Job = struct {
    records: []const Entry,
    payload: []const u8,
    digests: []const [32]u8,
    next: std.atomic.Value(usize) = .init(0),
    results: []?Refusal,
    whys: []Why,
    pace: ?*Pace,

    fn run(job: *Job) void {
        while (true) {
            const i = job.next.fetchAdd(1, .monotonic);
            if (i >= job.records.len) return;
            if (job.pace) |p| p.wait(endOf(&job.records[i]));
            job.results[i] = values(&job.records[i], job.payload, job.digests[i], &job.whys[i]);
        }
    }
};

/// Every record's payload rules on up to `threads` threads in payload order, after `pace`.
pub fn contents(gpa: std.mem.Allocator, records: []const Entry, payload: []const u8, digests: []const [32]u8, threads: usize, pace: ?*Pace, why: ?*Why) !void {
    const results = try gpa.alloc(?Refusal, records.len);
    defer gpa.free(results);
    const whys = try gpa.alloc(Why, records.len);
    defer gpa.free(whys);
    var job: Job = .{ .records = records, .payload = payload, .digests = digests, .results = results, .whys = whys, .pace = pace };
    const pool = try gpa.alloc(?std.Thread, @max(threads, 1) - 1);
    defer gpa.free(pool);
    for (pool) |*t| t.* = std.Thread.spawn(.{}, Job.run, .{&job}) catch null;
    job.run();
    for (pool) |t| if (t) |thread| thread.join();
    for (results, whys) |res, *w| if (res) |err| return refuse(why, err, "{s}", .{w.text()});
}
