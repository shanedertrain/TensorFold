//! FITQ admission dry run (tf-fitq-admit): the engine's admission over a FITQ header or planned map, no payload read.
const std = @import("std");
const core = @import("core");
const wt = @import("cuda_prompt_wt.zig");
const fl = @import("cuda_fitq_load.zig");
const fe = @import("cuda_fitq_experts.zig");
const embed = @import("cuda_embed.zig");
const ple = @import("cuda_ple.zig");
const ple_fitq = @import("cuda_ple_fitq.zig");
const cuda_store = @import("cuda_store.zig");
const fitq_bytes = @import("cuda_fitq_bytes.zig");

pub const resolveFitqInDir = core.fitq.resolveInDir;

const Record = core.fitq.Record;
const Kind = core.fitq.Kind;
const PartRef = core.fitq.PartRef;
const Value = std.json.Value;

/// A dry run's records by name: the engine's store calls (record, want, refuse) over a header, parts as zero bytes.
pub const Store = struct {
    arena: std.heap.ArenaAllocator,
    index: core.fitq.Index,
    /// The zero bytes every part is a prefix of (page-allocator memory, never touched).
    zeros: []u8,
    /// The input's `meta.partial` (a layer-set file): its decoder layers, and whether it also holds the ends.
    partial: ?core.fitq.Partial,

    pub fn deinit(s: *Store) void {
        if (s.zeros.len > 0) std.heap.page_allocator.free(s.zeros);
        s.arena.deinit();
    }

    pub fn fitq(_: *const Store) bool {
        return true;
    }

    pub fn contains(s: *const Store, name: []const u8) bool {
        return s.index.find(name) != null;
    }

    pub fn fitqIndex(s: *const Store) core.fitq.Index {
        return s.index;
    }

    /// The record named `requested` or its alias, as the engine's Store resolves it (a skipped record refused by name).
    pub fn record(s: *const Store, requested: []const u8) !Record {
        var buf: [512]u8 = undefined;
        return s.index.find(try cuda_store.fitqKey(s, requested, &buf)).?.*;
    }

    pub fn want(s: *const Store, requested: []const u8, kind: Kind, shape: []const usize) !Record {
        return cuda_store.wantOf(s, requested, kind, shape);
    }

    /// The engine Store's refusal, as a warning (the dry run's log function collects it).
    pub fn refuse(_: *const Store, err: anyerror, comptime fmt: []const u8, args: anytype) anyerror {
        std.log.warn("flashnext: " ++ fmt, args);
        return err;
    }
};

/// A FITQ file's JSON header text out of its first 16 + H bytes (`prefix`: at least the first 16).
pub fn headerLength(prefix: []const u8) !u64 {
    if (prefix.len < 16 or !std.mem.eql(u8, prefix[0..4], core.fitq.format_magic)) return error.NotFitq;
    if (std.mem.readInt(u32, prefix[4..8], .little) != 1) return error.BadContainerVersion;
    return std.mem.readInt(u64, prefix[8..16], .little);
}

fn bad(out: *std.Io.Writer, comptime fmt: []const u8, args: anytype) error{BadInput} {
    out.print("input: " ++ fmt ++ "\n", args) catch {};
    return error.BadInput;
}

fn uint(v: ?Value) ?u64 {
    return switch (v orelse return null) {
        .integer => |i| if (i >= 0) @intCast(i) else null,
        else => null,
    };
}

fn real(v: ?Value) ?f64 {
    return switch (v orelse return null) {
        .integer => |i| @floatFromInt(i),
        .float => |f| f,
        .number_string => |t| std.fmt.parseFloat(f64, t) catch null,
        else => null,
    };
}

fn str(v: ?Value) ?[]const u8 {
    return switch (v orelse return null) {
        .string => |t| t,
        else => null,
    };
}

/// A record the engine's reader skips (SPEC §4.3: unknown kind, code type or dtype): listed in `skips`, never indexed.
fn skipOf(a: std.mem.Allocator, skips: *std.ArrayList(core.fitq.Skipped), name: []const u8, o: std.json.ObjectMap, err: core.fitq.Refusal, comptime fmt: []const u8, args: anytype) !?Record {
    try skips.append(a, .{ .name = name, .err = err, .why = try std.fmt.allocPrint(a, fmt, args), .role = str(o.get("role")) orelse "", .refs = &.{} });
    return null;
}

/// `name`'s record from its header entry; absent `parts` take the sizes SPEC §5 gives the record (a converter's plan);
fn recordOf(a: std.mem.Allocator, name: []const u8, v: Value, out: *std.Io.Writer, snap01: bool, skips: *std.ArrayList(core.fitq.Skipped)) !?Record {
    const o = switch (v) {
        .object => |o| o,
        else => return bad(out, "tensors['{s}']: not an object", .{name}),
    };
    const kind_text = str(o.get("kind")) orelse return bad(out, "tensors['{s}'].kind: missing or not a string", .{name});
    const kind = Kind.parse(kind_text) orelse return skipOf(a, skips, name, o, error.UnknownKind, "tensors['{s}'].kind: unknown kind '{s}'", .{ name, kind_text });
    var r: Record = .{ .name = name, .kind = kind, .layer = -1, .role = str(o.get("role")) orelse "", .rank = 0, .shape = @splat(1) };
    if (o.get("layer")) |l| if (l == .integer) {
        r.layer = l.integer;
    };
    const shape = switch (o.get("shape") orelse return bad(out, "tensors['{s}'].shape: missing", .{name})) {
        .array => |arr| arr.items,
        else => return bad(out, "tensors['{s}'].shape: not an array", .{name}),
    };
    if (shape.len > core.safetensors.max_rank) return bad(out, "tensors['{s}'].shape: rank {d}", .{ name, shape.len });
    r.rank = @intCast(shape.len);
    for (shape, 0..) |d, i| r.shape[i] = @intCast(uint(d) orelse return bad(out, "tensors['{s}'].shape: not integers >= 0", .{name}));
    switch (kind) {
        .@"packed", .plain8 => {
            r.rot_in = @intCast(uint(o.get("rot_in")) orelse 1);
            r.rot_out = @intCast(uint(o.get("rot_out")) orelse 1);
            if (o.get("sign_in")) |sn| r.sign_in = switch (sn) {
                .string => |t| t,
                .null => null,
                else => return bad(out, "tensors['{s}'].sign_in: not a string or null", .{name}),
            };
        },
        .exact => {
            const t = str(o.get("dtype")) orelse "BF16";
            r.dtype = core.safetensors.DType.parse(t) orelse return skipOf(a, skips, name, o, error.UnknownDType, "tensors['{s}'].dtype: unknown dtype '{s}'", .{ name, t });
        },
        .signs => {
            r.n = @intCast(uint(o.get("n")) orelse r.shape[0]);
            r.block = @intCast(uint(o.get("block")) orelse return bad(out, "tensors['{s}'].block: missing", .{name}));
        },
        .int8row, .packedrow => {},
    }
    if (kind == .@"packed" or kind.codedRows()) {
        const t = str(o.get("code")) orelse return bad(out, "tensors['{s}'].code: missing", .{name});
        r.code = core.fitq.Code.parse(t) orelse return skipOf(a, skips, name, o, error.UnknownCode, "tensors['{s}'].code: unknown code type '{s}'", .{ name, t });
        _ = snap01;
        r.unit = real(o.get("unit")) orelse 1;
    }
    if (o.get("parts")) |p| {
        const parts = switch (p) {
            .object => |po| po,
            else => return bad(out, "tensors['{s}'].parts: not an object", .{name}),
        };
        const refs = try a.alloc(PartRef, parts.count());
        var it = parts.iterator();
        var i: usize = 0;
        while (it.next()) |e| : (i += 1) {
            const pair = switch (e.value_ptr.*) {
                .array => |arr| arr.items,
                else => &.{},
            };
            const nb = if (pair.len == 2) uint(pair[1]) else null;
            refs[i] = .{ .name = e.key_ptr.*, .offset = 0, .nbytes = nb orelse return bad(out, "tensors['{s}'].parts['{s}']: not [offset, nbytes]", .{ name, e.key_ptr.* }) };
        }
        r.refs = refs;
    } else {
        var buf: [3]PartRef = undefined;
        r.refs = try a.dupe(PartRef, core.fitq.expectedParts(&r, &buf) orelse return bad(out, "tensors['{s}'].shape: the size overflows", .{name}));
    }
    return r;
}

fn byName(_: void, x: Record, y: Record) bool {
    return std.mem.order(u8, x.name, y.name) == .lt;
}

fn skipByName(_: void, x: core.fitq.Skipped, y: core.fitq.Skipped) bool {
    return std.mem.order(u8, x.name, y.name) == .lt;
}

/// The store of `text` (a FITQ header or a JSON `tensors` map); a malformed entry is reported on `out` and refused.
pub fn parse(gpa: std.mem.Allocator, text: []const u8, out: *std.Io.Writer) !Store {
    var arena: std.heap.ArenaAllocator = .init(gpa);
    errdefer arena.deinit();
    const a = arena.allocator();
    const root = std.json.parseFromSliceLeaky(Value, a, text, .{ .duplicate_field_behavior = .@"error" }) catch |err|
        return bad(out, "not a JSON object ({s})", .{@errorName(err)});
    const top = switch (root) {
        .object => |o| o,
        else => return bad(out, "not a JSON object", .{}),
    };
    const tensors = switch (top.get("tensors") orelse return bad(out, "no tensors map", .{})) {
        .object => |o| o,
        else => return bad(out, "tensors: not an object", .{}),
    };
    // a FITQ header without meta.snapshot (or "0.1") is a 0.1 file; a bare tensors map (a converter's plan) is not
    const snap01 = if (top.get("meta")) |m| switch (m) {
        .object => |o| if (o.get("snapshot")) |s| (s == .string and std.mem.eql(u8, s.string, "0.1")) else true,
        else => false,
    } else false;
    var recs: std.ArrayList(Record) = try .initCapacity(a, tensors.count());
    var skips: std.ArrayList(core.fitq.Skipped) = .empty;
    var it = tensors.iterator();
    var most: u64 = 0;
    while (it.next()) |e| {
        const r = try recordOf(a, e.key_ptr.*, e.value_ptr.*, out, snap01, &skips) orelse continue;
        recs.appendAssumeCapacity(r);
        for (r.refs) |ref| most = @max(most, ref.nbytes);
    }
    std.mem.sort(Record, recs.items, {}, byName);
    std.mem.sort(core.fitq.Skipped, skips.items, {}, skipByName);
    for (skips.items) |s| try out.print("input: {s} (skipped: not indexed; refused if needed)\n", .{s.why});
    const partial = try partialOf(a, top, out);
    const zeros: []u8 = if (most > 0) try std.heap.page_allocator.alloc(u8, @intCast(most)) else &.{};
    for (recs.items) |*r| core.fitq.bindParts(r, zeros);
    return .{ .arena = arena, .index = .{ .records = recs.items, .skipped = skips.items }, .zeros = zeros, .partial = partial };
}

fn partialOf(a: std.mem.Allocator, top: std.json.ObjectMap, out: *std.Io.Writer) !?core.fitq.Partial {
    const meta = switch (top.get("meta") orelse return null) {
        .object => |o| o,
        else => return null,
    };
    const p = switch (meta.get("partial") orelse return null) {
        .object => |o| o,
        .null => return null,
        else => return bad(out, "meta.partial: not null or an object", .{}),
    };
    const list = switch (p.get("layers") orelse return bad(out, "meta.partial.layers: missing", .{})) {
        .array => |arr| arr.items,
        else => return bad(out, "meta.partial.layers: not an array", .{}),
    };
    const layers = try a.alloc(usize, list.len);
    for (list, layers) |v, *l| l.* = @intCast(uint(v) orelse return bad(out, "meta.partial.layers: not integers", .{}));
    const ends = if (p.get("ends")) |e| (e == .bool and e.bool) else false;
    return .{ .layers = layers, .ends = ends };
}

/// The engine's warnings while a group runs: a refusal prints them (the executable's log function fills it).
pub const Capture = struct {
    buf: [4096]u8 = undefined,
    len: usize = 0,

    pub fn text(c: *const Capture) []const u8 {
        return c.buf[0..c.len];
    }
};
pub var capture: Capture = .{};

/// `std_options.logFn` of a dry-run executable: every message into `capture`, joined by "; ".
pub fn logFn(comptime _: std.log.Level, comptime _: @EnumLiteral(), comptime format: []const u8, args: anytype) void {
    const c = &capture;
    var w: std.Io.Writer = .fixed(c.buf[c.len..]);
    if (c.len > 0) w.writeAll("; ") catch {};
    w.print(format, args) catch {};
    c.len += w.end;
}

pub const cap_mod = @import("cuda_fitq_admit_cap.zig");

/// The check on a whole file's card-resident weights: the engine's budget for each serving (computed), a fixed cap, or
pub const Cap = union(enum) { computed, fixed: u64, none };

/// What a run covers: decoder layers (null: meta.partial, else all), the ends, and the config dir for the n-gram hash.
pub const Options = struct {
    layers: ?[]const usize = null,
    ends: ?bool = null,
    config_dir: ?[]const u8 = null,
    /// Also print each admitted group.
    verbose: bool = false,
    cap: Cap = .computed,
    /// The servings the computed cap checks (default: the scoring configuration, drafting off), on one card, the
    serving: []const cap_mod.Serving = &cap_mod.scoring,
    placement: cap_mod.Placement = .one,
    /// User counts (and drafting) whose longest context a stream the computed cap reports on the placement.
    fits: []const cap_mod.Fit = &.{},
    /// Prompt rows a pass (TF_FLASHNEXT_CHUNK's default): the DFlash2 drafter's prompt taps are sized by it.
    chunk: usize = @import("cuda_batch_state.zig").default_chunk,
    /// Card free VRAM after CUDA context load (default: CMP 170HX 62.70 GiB; override via --card-gib).
    card_after_load: u64 = cap_mod.default_card_after_load,
};

pub const Summary = struct {
    admitted: usize = 0,
    refused: usize = 0,
    skipped: usize = 0,
    /// The input's card-resident weight bytes, by the engine's admission sum.
    card_bytes: u64 = 0,
    over_cap: bool = false,

    pub fn ok(s: Summary) bool {
        return s.refused == 0 and !s.over_cap;
    }
};

const Run = struct {
    out: *std.Io.Writer,
    verbose: bool,
    sum: Summary = .{},

    /// One group through the engine's admission `f(args)`: admitted, or refused with the engine's warnings.
    fn group(r: *Run, comptime label: []const u8, label_args: anytype, root: []const u8, comptime f: anytype, args: anytype) !void {
        capture.len = 0;
        if (@call(.auto, f, args)) |_| {
            r.sum.admitted += 1;
            if (r.verbose) try r.out.print("admitted " ++ label ++ " {s}\n", label_args ++ .{root});
        } else |err| {
            r.sum.refused += 1;
            const why = if (capture.len > 0) capture.text() else @errorName(err);
            try r.out.print("REFUSED " ++ label ++ " {s}: {s}\n", label_args ++ .{ root, why });
        }
    }

    fn skip(r: *Run, comptime what: []const u8, args: anytype) !void {
        r.sum.skipped += 1;
        try r.out.print("SKIPPED " ++ what ++ "\n", args);
    }

    /// A decoder layer's groups (`label`: "layer N" or "mtp layer") under `root`, its experts included.
    fn layer(r: *Run, s: *const Store, comptime label: []const u8, label_args: anytype, root: []const u8, linear: bool, with_ple: bool) !void {
        var buf: [200]u8 = undefined;
        try r.group(label ++ " attn read-out", label_args, root, fl.admitLayerGroup, .{ s, root, linear, with_ple, fl.LayerGroup.attn_readout, &buf });
        try r.group(label ++ " mlp read-out", label_args, root, fl.admitLayerGroup, .{ s, root, linear, with_ple, fl.LayerGroup.mlp_readout, &buf });
        if (linear) {
            try r.group(label ++ " DeltaNet", label_args, root, fl.admitLayerGroup, .{ s, root, linear, with_ple, fl.LayerGroup.mixer, &buf });
        } else try r.group(label ++ " attention", label_args, root, fl.admitLayerGroup, .{ s, root, linear, with_ple, fl.LayerGroup.mixer, &buf });
        if (with_ple) try r.group(label ++ " n-gram key/value", label_args, root, fl.admitLayerGroup, .{ s, root, linear, with_ple, fl.LayerGroup.ngram, &buf });
        try r.group(label ++ " shared expert", label_args, root, fl.admitLayerGroup, .{ s, root, linear, with_ple, fl.LayerGroup.shared_expert, &buf });
        const mlp = try std.fmt.bufPrint(&buf, "{s}.mlp", .{root});
        try r.group(label ++ " routed experts", label_args, mlp, fe.admit, .{ s, mlp, wt.experts_n, wt.moe_w, wt.dims });
    }
};

fn hasPrefix(s: *const Store, prefix: []const u8) bool {
    for (s.index.records) |r| if (std.mem.startsWith(u8, r.name, prefix)) return true;
    return false;
}

fn ngramTable(s: *const Store, want: ple_fitq.Want) !void {
    var recs: [ple_fitq.max_shards]Record = undefined;
    try ple_fitq.admit(s.index, want, &recs);
}

/// Every role group of `s` through the engine's admission, each refusal on `out` as `REFUSED <group> <root>: ...`.
pub fn run(gpa: std.mem.Allocator, io: std.Io, s: *const Store, opt: Options, out: *std.Io.Writer) !Summary {
    var r: Run = .{ .out = out, .verbose = opt.verbose };
    const all = blk: {
        var a: [wt.layers_n]usize = undefined;
        for (&a, 0..) |*l, i| l.* = i;
        break :blk a;
    };
    const layers: []const usize = opt.layers orelse if (s.partial) |p| p.layers else &all;
    const ends = opt.ends orelse if (opt.layers != null) false else if (s.partial) |p| p.ends else true;
    var root_buf: [96]u8 = undefined;
    for (layers) |i| {
        if (i >= wt.layers_n) {
            try r.skip("layer {d}: Flash Next has {d} decoder layers", .{ i, wt.layers_n });
            continue;
        }
        const root = try std.fmt.bufPrint(&root_buf, "language_model.model.layers.{d}", .{i});
        try r.layer(s, "layer {d}", .{i}, root, wt.linearLayer(i), i == wt.ple_layer);
        if (i != wt.ple_layer) continue;
        // the table's shards are written with the ends (a converter's layer-set file holds only its constants)
        if (!ends) {
            try r.skip("n-gram table: written with the ends (this run has none)", .{});
            continue;
        }
        const dir = opt.config_dir orelse {
            try r.skip("n-gram table: no config.json (--config DIR) for its hash", .{});
            continue;
        };
        var g = ple.Ngram.hashed(gpa, io, dir) catch |err| {
            try r.skip("n-gram table: {s}/config.json gives no n-gram hash ({s})", .{ dir, @errorName(err) });
            continue;
        };
        defer g.deinit();
        try r.group("n-gram table", .{}, "model.language_model.layers.1.ple.ple_embedding", ngramTable, .{ s, g.hash.fitqWant() });
    }
    if (ends) {
        try r.group("embedding", .{}, embed.weight_name, embed.admitFitq, .{ s, wt.vocab, wt.dims });
        try r.group("final mixer", .{}, fl.final_mixer, fl.admitMixer, .{ s, fl.final_mixer, fl.mix_down });
        try r.group("lm_head", .{}, fl.head_name, fl.admit, .{ s, "", fl.head_role });
        if (hasPrefix(s, "mtp.") or hasPrefix(s, fl.mtp_root ++ ".")) {
            try r.group("mtp fc", .{}, fl.mtp_root, fl.admitFc, .{s});
            try r.group("mtp mixer", .{}, fl.mtp_mixer, fl.admitMixer, .{ s, fl.mtp_mixer, fl.mix_down });
            try r.layer(s, "mtp layer", .{}, fl.mtp_layer, false, false);
        } else try r.skip("mtp head: the file holds no MTP record (served with drafts off)", .{});
    }
    var sum = r.sum;
    sum.card_bytes = try fitq_bytes.recordsBytes(s.index.records);
    const gib = @as(f64, @floatFromInt(sum.card_bytes)) / (1 << 30);
    if (s.partial != null or opt.layers != null) {
        try out.print("card-resident: {d:.2} GiB in these records only (a layer set); the cap needs the whole file or plan\n", .{gib});
    } else switch (opt.cap) {
        .fixed => |cap| {
            sum.over_cap = sum.card_bytes > cap;
            const capg = @as(f64, @floatFromInt(cap)) / (1 << 30);
            if (sum.over_cap) {
                try out.print("REFUSED card-resident: {d:.2} GiB ({d} B) > the cap {d:.2} GiB\n", .{ gib, sum.card_bytes, capg });
            } else try out.print("card-resident: {d:.2} GiB ({d} B), cap {d:.2} GiB\n", .{ gib, sum.card_bytes, capg });
        },
        .none => try out.print("card-resident: {d:.2} GiB ({d} B), no cap\n", .{ gib, sum.card_bytes }),
        .computed => {
            try out.print("card-resident: {d:.2} GiB ({d} B) drafting off, one card\n", .{ gib, sum.card_bytes });
            // drafting streams keep pending DeltaNet rows as the load sets it: not at --tp 2 (cuda_lanes_load)
            const Draft = @import("cuda_mtp_draft.zig").Draft;
            Draft.late_on = (Draft.lateWanted() orelse true) and opt.placement != .tp2;
            for (opt.serving) |sv| {
                var cs: [2]cap_mod.Card = undefined;
                const n = cap_mod.cardsBudget(s.index.records, sv, opt.placement, opt.chunk, opt.card_after_load, &cs);
                for (cs[0..n], 0..) |c, i| {
                    try cap_mod.print(out, sv, i, c);
                    sum.over_cap = sum.over_cap or c.over();
                }
            }
            for (opt.fits) |f| try out.print("{d} streams, drafting {s}, {s}: at most {d} tokens a stream\n", .{ f.users, @tagName(f.drafting), @tagName(opt.placement), cap_mod.maxContextBudget(s.index.records, f.users, f.drafting, opt.placement, opt.chunk, opt.card_after_load) });
        },
    }
    try out.print("{s}: {d} groups admitted, {d} refused, {d} skipped\n", .{ if (sum.ok()) "ADMITTED" else "REFUSED", sum.admitted, sum.refused, sum.skipped });
    return sum;
}

test {
    _ = @import("cuda_fitq_admit_test.zig");
    _ = cap_mod;
}
