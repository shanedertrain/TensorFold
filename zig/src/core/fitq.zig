//! FITQ 1.0 weight files (SPEC version 1): open a `.fitq` file or model folder, refuse what SPEC §3.4 refuses.

const std = @import("std");
const Io = std.Io;
const st = @import("safetensors.zig");
const json = @import("fitq_json.zig");
const check = @import("fitq_check.zig");
const payload_checks = @import("fitq_payload.zig");
const Pace = @import("fitq_pace.zig").Pace;
pub const verified = @import("fitq_verified.zig");

pub const codes = @import("fitq_codes.zig");
pub const decode = @import("fitq_decode.zig");
pub const Code = codes.Code;
pub const Kind = check.Kind;
pub const Record = check.Record;
pub const Parts = check.Parts;
pub const PartRef = check.PartRef;
pub const Refusal = check.Refusal;
pub const expectedParts = check.expectedParts;
pub const bindParts = check.bindParts;
pub const Why = check.Why;
pub const Skipped = check.Skipped;
pub const SourceFile = payload_checks.SourceFile;
pub const default_threads = payload_checks.default_threads;

/// SPEC §3.1: the only places the format's name appears.
pub const format_magic = "FITQ";
pub const format_name = "FITQ";
pub const file_extension = ".fitq";
/// The weights file inside a model folder (SPEC §2).
pub const folder_file = "model" ++ file_extension;

pub const Options = struct {
    /// Payload check threads; null: TENSORFOLD_FITQ_CHECK_THREADS (1 to CPU count) when set, else `default_threads`.
    threads: ?usize = null,
    /// Filled with the refused field and why; without it the reader logs the refusal.
    why: ?*Why = null,
    /// Names indexed in `File.base` (empty: every name); all records are still checked.
    prefixes: []const []const u8 = &.{},
    /// Verified-once records (fitq_verified.zig): a matching record skips the payload contents check.
    records: verified.Records = .off,
    /// When true, a record this reader does not know refuses the file instead of being skipped.
    every: bool = false,
};

fn isFitqName(name: []const u8) bool {
    return name.len > file_extension.len and std.mem.endsWith(u8, name, file_extension);
}

/// Resolve the unique `*.fitq` file in `dir`, returning null if none exists and refusing >= 2 files.
pub fn resolveInDir(gpa: std.mem.Allocator, io: Io, dir: []const u8, why: ?*Why) !?[:0]u8 {
    var d = Io.Dir.cwd().openDir(io, dir, .{ .iterate = true }) catch |err| switch (err) {
        error.FileNotFound => return null,
        else => return err,
    };
    defer d.close(io);
    var found: ?[]u8 = null;
    defer if (found) |f| gpa.free(f);
    var it = d.iterate();
    while (try it.next(io)) |e| {
        if (e.kind != .file and e.kind != .sym_link) continue;
        if (!isFitqName(e.name)) continue;
        if (found) |first| {
            return check.refuse(why, error.AmbiguousFitqFolder, "folder: ambiguous FITQ folder: multiple .fitq files in {s} ({s}, {s})", .{ dir, first, e.name });
        }
        found = try gpa.dupe(u8, e.name);
    }
    const name = found orelse return null;
    return try std.fs.path.joinZ(gpa, &.{ dir, name });
}

/// Whether `dir` is a FITQ model folder (holds a unique `*.fitq` file; refuses >= 2 as ambiguous).
pub fn present(io: Io, dir: []const u8) !bool {
    var d = Io.Dir.cwd().openDir(io, dir, .{ .iterate = true }) catch |err| switch (err) {
        error.FileNotFound => return false,
        else => return err,
    };
    defer d.close(io);
    var count: usize = 0;
    var it = d.iterate();
    while (try it.next(io)) |e| {
        if (e.kind != .file and e.kind != .sym_link) continue;
        if (!isFitqName(e.name)) continue;
        count += 1;
        if (count >= 2) return error.AmbiguousFitqFolder;
    }
    return count == 1;
}

/// First 16 + H bytes of `dir`'s unique `*.fitq` file (magic, version, H, JSON header), caller frees.
pub fn readHead(gpa: std.mem.Allocator, io: Io, dir: []const u8) ![]u8 {
    const path = (try resolveInDir(gpa, io, dir, null)) orelse return error.FileNotFound;
    defer gpa.free(path);
    var file = try Io.Dir.cwd().openFile(io, path, .{});
    defer file.close(io);
    var prefix: [16]u8 = undefined;
    if (try file.readPositionalAll(io, &prefix, 0) != prefix.len or !std.mem.eql(u8, prefix[0..4], format_magic)) return error.BadMagic;
    const h = std.math.cast(usize, std.mem.readInt(u64, prefix[8..16], .little)) orelse return error.BadHeaderLength;
    if (h > 1 << 30) return error.BadHeaderLength;
    const head = try gpa.alloc(u8, 16 + h);
    errdefer gpa.free(head);
    @memcpy(head[0..16], &prefix);
    if (try file.readPositionalAll(io, head[16..], 16) != h) return error.BadHeaderLength;
    return head;
}

/// Identity digest of a FITQ folder for multi-rank checks: sha256 of its 16 + H header bytes.
pub fn headerDigest(gpa: std.mem.Allocator, io: Io, dir: []const u8) ![32]u8 {
    const head = try readHead(gpa, io, dir);
    defer gpa.free(head);
    var out: [32]u8 = undefined;
    var h = std.crypto.hash.sha2.Sha256.init(.{});
    h.update("TensorFold FITQ header v1");
    h.update(head);
    h.final(&out);
    return out;
}

/// SPEC §4.2.2 `meta.partial` of a layer-set file: its decoder layers and whether it holds the ends.
pub const Partial = struct {
    layers: []const usize,
    ends: bool,

    pub fn has(p: Partial, layer: usize) bool {
        return std.mem.indexOfScalar(usize, p.layers, layer) != null;
    }
};

fn snapshotOf(meta: json.Node, why: ?*Why) !?[]const u8 {
    const s = meta.get("snapshot") orelse return null;
    return s.string() orelse return check.refuse(why, error.BadFieldType, "meta.snapshot: not a string", .{});
}

/// SPEC §4.2.3: `meta.names` MUST be an object of exactly `embedding`, `experts`, `head`, `layers` (non-empty strings).
fn checkNames(meta: json.Node, why: ?*Why) Refusal!void {
    const mn = meta.get("names") orelse
        return check.refuse(why, error.BadNames, "meta.names: missing (FITQ 1.0 requires embedding, experts, head, layers)", .{});
    const members = mn.object() orelse
        return check.refuse(why, error.BadNames, "meta.names: not an object", .{});
    const keys = [_][]const u8{ "embedding", "experts", "head", "layers" };
    if (members.len != keys.len)
        return check.refuse(why, error.BadNames, "meta.names: not exactly embedding, experts, head, layers", .{});
    for (members, keys) |m, k| {
        if (!std.mem.eql(u8, m.key, k))
            return check.refuse(why, error.BadNames, "meta.names: not exactly embedding, experts, head, layers", .{});
        const v = m.node.string() orelse
            return check.refuse(why, error.BadNames, "meta.names.{s}: not a non-empty string", .{k});
        if (v.len == 0)
            return check.refuse(why, error.BadNames, "meta.names.{s}: empty string", .{k});
    }
}

fn layerSet(a: std.mem.Allocator, meta: json.Node, why: ?*Why) !?Partial {
    const p = meta.get("partial") orelse return null;
    if (p.v == .null) return null;
    const fields = p.object() orelse return check.refuse(why, error.BadFieldType, "meta.partial: not null or an object", .{});
    const list = p.get("layers") orelse return check.refuse(why, error.BadFieldType, "meta.partial.layers: missing", .{});
    const ends = p.get("ends");
    if (fields.len != @as(usize, 1) + @intFromBool(ends != null)) return check.refuse(why, error.BadFieldType, "meta.partial: keys other than layers and ends", .{});
    if (ends != null and ends.?.v != .boolean) return check.refuse(why, error.BadFieldType, "meta.partial.ends: not a boolean", .{});
    if (list.v != .array or list.v.array.len == 0) return check.refuse(why, error.BadFieldType, "meta.partial.layers: not a non-empty array", .{});
    const layers = try a.alloc(usize, list.v.array.len);
    for (list.v.array, layers) |n, *l| {
        l.* = std.math.cast(usize, n.uint() orelse return check.refuse(why, error.BadFieldType, "meta.partial.layers: not integers", .{})) orelse
            return check.refuse(why, error.BadFieldType, "meta.partial.layers: not integers", .{});
    }
    return .{ .layers = layers, .ends = if (ends) |e| e.v.boolean else false };
}

/// SPEC §3.1 prefix checks: magic, container version, and H (`len`: whole file bytes); returns H.
fn headerSize(prefix: *const [16]u8, len: u64, why: ?*Why) !u64 {
    if (!std.mem.eql(u8, prefix[0..4], format_magic))
        return check.refuse(why, error.BadMagic, "magic: bytes {x} are not '{s}'", .{ prefix[0..4], format_magic });
    const version = std.mem.readInt(u32, prefix[4..8], .little);
    if (version != 1) return check.refuse(why, error.BadContainerVersion, "container version: {d} != 1", .{version});
    const h = std.mem.readInt(u64, prefix[8..16], .little);
    if (h > len - 16) return check.refuse(why, error.BadHeaderLength, "header length: 16 + {d} runs past the end of the file ({d})", .{ h, len });
    if ((16 + h) % 64 != 0) return check.refuse(why, error.BadHeaderLength, "header length: 16 + {d} is not a multiple of 64", .{h});
    return h;
}

/// Checked header parts: text, parsed root, meta, tensors, entries, known records, skipped records, payload offset.
pub const Head = struct {
    text: []const u8,
    root: json.Node,
    meta: json.Node,
    tensors: json.Node,
    snapshot: ?[]const u8,
    entries: []check.Entry,
    records: []Record,
    skipped: []Skipped,
    data: usize,
};

/// SPEC §3.4 header checks over `bytes` (16-byte prefix + H header bytes), records in header order.
fn headOf(a: std.mem.Allocator, bytes: []const u8, every: bool, why: ?*Why) !Head {
    const raw = bytes[16..];
    const h = raw.len;
    const text = std.mem.trimEnd(u8, raw, " ");
    if (std.mem.alignForward(usize, 16 + text.len, 64) - 16 != raw.len)
        return check.refuse(why, error.BadHeaderPadding, "header padding: H = {d} is not minimal for a {d}-byte JSON text", .{ h, text.len });
    var fail: json.Fail = .{};
    const root = json.parse(a, text, &fail) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        else => |e| return check.refuse(why, e, "header: {s} at byte {d}", .{ fail.what, fail.at }),
    };
    const top = root.object() orelse return check.refuse(why, error.BadTopLevel, "header: not a JSON object", .{});
    const keys = [_][]const u8{ "format", "meta", "tensors", "version" };
    if (top.len != keys.len) return check.refuse(why, error.BadTopLevel, "header keys: not exactly format, meta, tensors, version", .{});
    for (top, keys) |m, k| if (!std.mem.eql(u8, m.key, k)) return check.refuse(why, error.BadTopLevel, "header keys: not exactly format, meta, tensors, version", .{});
    const fmt_name = root.get("format").?.string() orelse "";
    if (!std.mem.eql(u8, fmt_name, format_magic)) return check.refuse(why, error.BadFormatName, "format: '{s}' != '{s}'", .{ fmt_name, format_magic });
    if (root.get("version").?.uint() != 1) return check.refuse(why, error.BadVersion, "version: not the integer 1", .{});
    const meta = root.get("meta").?;
    if (meta.object() == null) return check.refuse(why, error.BadFieldType, "meta: not an object", .{});
    const snap = try snapshotOf(meta, why);
    try checkNames(meta, why);
    const tensors = root.get("tensors").?;
    const members = tensors.object() orelse return check.refuse(why, error.BadFieldType, "tensors: not an object", .{});
    if (members.len == 0) return check.refuse(why, error.EmptyTensors, "tensors: empty", .{});
    const entries = try a.alloc(check.Entry, members.len);
    var known: std.ArrayList(Record) = try .initCapacity(a, members.len);
    var skips: std.ArrayList(Skipped) = .empty;
    for (members, entries) |m, *e| {
        var local: Why = .{};
        if (check.record(a, m.key, m.node, tensors, &local)) |r| {
            known.appendAssumeCapacity(r);
            e.* = .{ .name = m.key, .role = r.role, .refs = r.refs, .record = &known.items[known.items.len - 1] };
        } else |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            else => |re| {
                if (!check.skippable(re)) return check.refuse(why, re, "{s}", .{local.text()});
                if (every) return check.refuse(why, re, "{s} (needed: every record)", .{local.text()});
                const s = try check.skipped(a, m.key, m.node, re, local.text(), why);
                try skips.append(a, s);
                e.* = .{ .name = m.key, .role = s.role, .refs = s.refs, .record = null };
            },
        }
    }
    return .{ .text = text, .root = root, .meta = meta, .tensors = tensors, .snapshot = snap, .entries = entries, .records = known.items, .skipped = skips.items, .data = bytes.len };
}

fn logSkipped(a: std.mem.Allocator, path: []const u8, skipped: []const Skipped) !void {
    if (skipped.len == 0) return;
    var list: std.ArrayList(u8) = .empty;
    for (skipped, 0..) |s, i| try list.print(a, "{s}{s}", .{ if (i > 0) "; " else "", s.why });
    std.log.warn("fitq: {s}: {d} records skipped (not indexed; a loader needing one is refused): {s}", .{ path, skipped.len, list.items });
}

/// Header-only FITQ reader (reads 16 + H bytes; checks header, extents and integrity without payload).
pub const Header = struct {
    arena: std.heap.ArenaAllocator,
    head: Head,
    file_bytes: u64,
    partial: ?Partial,
    weights_sha256: [32]u8,
    target: Target,

    pub fn read(gpa: std.mem.Allocator, io: Io, path: []const u8, why: ?*Why) !Header {
        var arena: std.heap.ArenaAllocator = .init(gpa);
        errdefer arena.deinit();
        const a = arena.allocator();
        const is_dir = if (Io.Dir.cwd().openDir(io, path, .{})) |d| blk: {
            d.close(io);
            break :blk true;
        } else |_| false;
        const weights: []const u8 = if (is_dir) (try resolveInDir(a, io, path, why)) orelse return error.FileNotFound else path;
        var file = try Io.Dir.cwd().openFile(io, weights, .{});
        defer file.close(io);
        const len = try file.length(io);
        if (len < 16) return check.refuse(why, error.BadHeaderLength, "prefix: file shorter than 16 bytes", .{});
        var prefix: [16]u8 = undefined;
        if (try file.readPositionalAll(io, &prefix, 0) != 16) return error.EndOfStream;
        const h = try headerSize(&prefix, len, why);
        const bytes = try a.alloc(u8, std.math.cast(usize, 16 + h) orelse return error.FileTooBig);
        if (try file.readPositionalAll(io, bytes, 0) != bytes.len) return error.EndOfStream;
        const head = try headOf(a, bytes, false, why);
        try payload_checks.extents(head.entries, len - head.data, why);
        const digests = try a.alloc([32]u8, head.entries.len);
        const w = try payload_checks.integrity(head.text, head.meta, head.tensors, head.entries, digests, why);
        try logSkipped(a, weights, head.skipped);
        return .{ .arena = arena, .head = head, .file_bytes = len, .partial = try layerSet(a, head.meta, why), .weights_sha256 = w, .target = targetOf(head.meta, w) };
    }

    pub fn deinit(self: *Header) void {
        self.arena.deinit();
        self.* = undefined;
    }

    pub fn index(self: *const Header) Index {
        return .{ .records = self.head.records, .skipped = self.head.skipped };
    }
};

fn byName(comptime T: type, items: []const T, name: []const u8) ?*const T {
    var lo: usize = 0;
    var hi = items.len;
    while (lo < hi) {
        const mid = (lo + hi) / 2;
        switch (std.mem.order(u8, items[mid].name, name)) {
            .eq => return &items[mid],
            .lt => lo = mid + 1,
            .gt => hi = mid,
        }
    }
    return null;
}

/// A file's records by name (sorted) and skipped unknown records (SPEC §4.3).
pub const Index = struct {
    records: []const Record,
    skipped: []const Skipped = &.{},

    pub fn find(self: Index, name: []const u8) ?*const Record {
        return byName(Record, self.records, name);
    }

    pub fn skip(self: Index, name: []const u8) ?*const Skipped {
        return byName(Skipped, self.skipped, name);
    }

    /// The record `name` a loader needs: null when absent; a skipped record is refused naming it and why.
    pub fn lookup(self: Index, name: []const u8, why: ?*Why) Refusal!?*const Record {
        if (self.find(name)) |r| return r;
        if (self.skip(name)) |s| return check.needed(why, s);
        return null;
    }
};

/// Target identity checked by `pairDrafter` (SPEC §4.2.4): inline value so it outlives `File`/`Checkpoint`.
pub const Target = struct {
    weights_sha256: [32]u8,
    signature: [32]u8,
    config_sha256: ?[32]u8 = null,
    model_type_buf: [128]u8 = @splat(0),
    model_type_len: u8 = 0,

    pub fn modelType(self: *const Target) ?[]const u8 {
        return if (self.model_type_len > 0) self.model_type_buf[0..self.model_type_len] else null;
    }

    pub fn setModelType(self: *Target, mt: []const u8) void {
        if (mt.len == 0 or mt.len > self.model_type_buf.len) {
            self.model_type_len = 0;
            return;
        }
        @memcpy(self.model_type_buf[0..mt.len], mt);
        self.model_type_len = @intCast(mt.len);
    }
};

fn lowerHex(s: []const u8) bool {
    if (s.len != 64) return false;
    for (s) |c| if (!((c >= '0' and c <= '9') or (c >= 'a' and c <= 'f'))) return false;
    return true;
}

fn targetOf(meta: json.Node, weights: [32]u8) Target {
    var out: Target = .{
        .weights_sha256 = weights,
        .signature = payload_checks.digestOf(meta.get("signature").?.string().?),
    };
    if (meta.get("model")) |m| {
        if (m.get("model_type")) |mt| if (mt.string()) |s| out.setModelType(s);
        if (m.get("config_sha256")) |cs| if (cs.string()) |hex| if (lowerHex(hex)) {
            out.config_sha256 = payload_checks.digestOf(hex);
        };
    }
    return out;
}

/// SPEC §4.2.4: `drafter` pairs with `target` by `(model_type, config_sha256)` and optional `weights_sha256`.
pub fn pairDrafter(drafter: *const File, target: Target, why: ?*Why) Refusal!void {
    const meta = drafter.root.get("meta").?;
    const t = if (meta.get("drafter")) |d| d.get("target") else null;
    if (t == null or t.?.object() == null)
        return check.refuse(why, error.DrafterTargetMismatch, "meta.drafter.target: missing (the drafter names no target)", .{});
    const d_mt_node = t.?.get("model_type") orelse
        return check.refuse(why, error.DrafterTargetMismatch, "meta.drafter.target.model_type: missing", .{});
    const d_mt = d_mt_node.string() orelse
        return check.refuse(why, error.BadFieldType, "meta.drafter.target.model_type: not a string", .{});
    if (d_mt.len == 0)
        return check.refuse(why, error.BadFieldType, "meta.drafter.target.model_type: empty string", .{});
    const d_cs_node = t.?.get("config_sha256") orelse
        return check.refuse(why, error.DrafterTargetMismatch, "meta.drafter.target.config_sha256: missing", .{});
    const d_cs_hex = d_cs_node.string() orelse "";
    if (!lowerHex(d_cs_hex))
        return check.refuse(why, error.BadFieldType, "meta.drafter.target.config_sha256: not 64 lowercase hex digits", .{});
    const t_mt = target.modelType() orelse
        return check.refuse(why, error.DrafterTargetMismatch, "meta.model.model_type: target has no model_type", .{});
    if (!std.mem.eql(u8, d_mt, t_mt))
        return check.refuse(why, error.DrafterTargetMismatch, "meta.drafter.target.model_type: '{s}'; the target's is '{s}'", .{ d_mt, t_mt });
    const t_cs = target.config_sha256 orelse
        return check.refuse(why, error.DrafterTargetMismatch, "meta.model.config_sha256: target has no config_sha256", .{});
    if (!std.mem.eql(u8, &payload_checks.digestOf(d_cs_hex), &t_cs))
        return check.refuse(why, error.DrafterTargetMismatch, "meta.drafter.target.config_sha256: {s}; the target's is {x}", .{ d_cs_hex, &t_cs });
    if (t.?.get("weights_sha256")) |w| {
        const hex = w.string() orelse "";
        if (!lowerHex(hex))
            return check.refuse(why, error.BadFieldType, "meta.drafter.target.weights_sha256: not 64 lowercase hex digits", .{});
        if (!std.mem.eql(u8, &payload_checks.digestOf(hex), &target.weights_sha256))
            return check.refuse(why, error.DrafterTargetMismatch, "meta.drafter.target.weights_sha256: {s}; the target's is {x}", .{ hex, &target.weights_sha256 });
    }
}

/// An open FITQ 1.0 file; `base` indexes exact records as tensors and other records as byte spans.
pub const File = struct {
    base: st.File,
    index: Index,
    header: []const u8,
    root: json.Node,
    source_files: []const SourceFile,
    folder: bool,
    partial: ?Partial,
    snapshot: ?[]const u8,
    weights_sha256: [32]u8,
    target: Target,
    checked: bool,

    /// Opens a `.fitq` file or a folder holding a unique `*.fitq` file and runs every SPEC §3.4 check.
    pub fn open(gpa: std.mem.Allocator, io: Io, path: []const u8, options: Options) !File {
        var arena: std.heap.ArenaAllocator = .init(gpa);
        errdefer arena.deinit();
        const a = arena.allocator();
        const is_dir = if (Io.Dir.cwd().openDir(io, path, .{})) |d| blk: {
            d.close(io);
            break :blk true;
        } else |_| false;
        const why = options.why;
        const weights = if (is_dir) (try resolveInDir(a, io, path, why)) orelse return error.FileNotFound else try a.dupeSentinel(u8, path, 0);
        const folder = if (is_dir) path else std.fs.path.dirname(path) orelse ".";
        var file = try Io.Dir.cwd().openFile(io, weights, .{});
        errdefer file.close(io);
        const len = std.math.cast(usize, try file.length(io)) orelse return error.FileTooBig;
        if (len < 16) return check.refuse(why, error.BadHeaderLength, "prefix: file shorter than 16 bytes", .{});
        var map = try Io.File.MemoryMap.create(io, file, .{ .len = len, .protection = .{ .read = true, .write = false }, .populate = false });
        errdefer map.destroy(io);
        const bytes = map.memory[0..len];
        const h = try headerSize(bytes[0..16], len, why);
        const head = try headOf(a, bytes[0 .. 16 + @as(usize, @intCast(h))], options.every, why);
        const recs = head.records;
        const pay = bytes[head.data..];
        const place = try options.records.place(a);
        const stamp: ?verified.Stamp = if (place == null) null else verified.Stamp.of(io, file, bytes[0..head.data]) catch |err| blk: {
            std.log.warn("fitq: {s}: no file identity ({t}); payload record not used", .{ weights, err });
            break :blk null;
        };
        var record_buf: [64]u8 = undefined;
        const record_path = if (stamp) |s| try std.fs.path.join(a, &.{ place.?.dir, verified.name(&record_buf, s.key) }) else "";
        const found: verified.Found = if (stamp) |s| (if (place.?.recheck) .none else verified.find(io, place.?.dir, s)) else .none;
        const skip = found == .match;
        const t0 = Io.Clock.awake.now(io);
        var pace: Pace = .{ .io = io, .file = file, .base = head.data, .len = pay.len };
        if (!skip) pace.start(gpa);
        defer pace.finish();
        try payload_checks.layout(head.entries, pay, if (skip) null else &pace, why);
        for (recs) |*r| check.bindParts(r, pay);
        const digests = try gpa.alloc([32]u8, head.entries.len);
        defer gpa.free(digests);
        const weights_sha256 = try payload_checks.integrity(head.text, head.meta, head.tensors, head.entries, digests, why);
        const sources = try payload_checks.sourceFiles(a, io, folder, head.meta, why);
        if (skip) {
            var when: [20]u8 = undefined;
            std.log.info("fitq: {d} records, {d} payload bytes: payload verified {s} (record {s}); skipped", .{ recs.len, pay.len, verified.utc(&when, found.match), record_path });
        } else {
            if (stamp != null) std.log.info("fitq: payload record {s}: {s}; full check", .{ record_path, if (place.?.recheck) "TENSORFOLD_FITQ_RECHECK=1" else found.why().? });
            const threads = @max(options.threads orelse payload_checks.envThreads(), 1);
            try payload_checks.contents(gpa, head.entries, pay, digests, threads, &pace, why);
            const ns = t0.durationTo(Io.Clock.awake.now(io)).toNanoseconds();
            std.log.info("fitq: {d} records, {d} payload bytes checked in {d:.1} s on {d} threads", .{ recs.len, pay.len, @as(f64, @floatFromInt(ns)) / 1e9, threads });
        }
        const partial = try layerSet(a, head.meta, why);
        try logSkipped(a, weights, head.skipped);
        var names: st.Header = .empty;
        for (recs) |r| {
            if (options.prefixes.len > 0) {
                for (options.prefixes) |p| {
                    if (std.mem.startsWith(u8, r.name, p)) break;
                } else continue;
            }
            const first = r.refs[0];
            const last = r.refs[r.refs.len - 1];
            const begin: usize = @intCast(first.offset);
            const end: usize = @intCast(last.offset + last.nbytes);
            const e: st.Entry = if (r.tensor()) |t|
                .{ .dtype = t.dtype, .rank = t.rank, .shape = t.shape, .begin = begin, .end = end }
            else
                .{ .dtype = .u8, .rank = 1, .shape = .{ end - begin, 1, 1, 1, 1 }, .begin = begin, .end = end };
            try names.put(a, r.name, e);
        }
        if (!skip) if (stamp) |s| verified.keep(io, place.?.dir, s, file, record_path);
        return .{
            .base = .{ .path = weights, .file = file, .map = map, .data = head.data, .names = names, .arena = arena },
            .index = .{ .records = recs, .skipped = head.skipped },
            .header = head.text,
            .root = head.root,
            .source_files = sources,
            .partial = partial,
            .snapshot = head.snapshot,
            .weights_sha256 = weights_sha256,
            .target = targetOf(head.meta, weights_sha256),
            .folder = is_dir,
            .checked = !skip,
        };
    }

    pub fn close(self: *File, io: Io) void {
        self.base.close(io);
        self.* = undefined;
    }

    pub fn record(self: *const File, name: []const u8) ?*const Record {
        return self.index.find(name);
    }

    pub fn records(self: *const File) []const Record {
        return self.index.records;
    }
};

test {
    _ = json;
    _ = codes;
    _ = decode;
    _ = @import("fitq_test.zig");
    _ = @import("fitq_pace.zig");
    _ = @import("fitq_verified_test.zig");
}
