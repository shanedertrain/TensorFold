//! A FITQ header's or a converter's planned `tensors` map as records, without the payload: sizes from the parts, or
const std = @import("std");
const core = @import("core");

const Record = core.fitq.Record;
const Kind = core.fitq.Kind;
const PartRef = core.fitq.PartRef;
const Value = std.json.Value;

/// The records of a header or map (by name), the ones a reader skips (SPEC §4.3: unknown kind, code type or dtype
pub const Map = struct {
    records: []Record,
    skipped: []core.fitq.Skipped,
    partial: ?core.fitq.Partial,
    most: u64,
};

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

/// A record a reader skips: listed in `skips`, never indexed.
fn skipOf(a: std.mem.Allocator, skips: *std.ArrayList(core.fitq.Skipped), name: []const u8, o: std.json.ObjectMap, err: core.fitq.Refusal, comptime fmt: []const u8, args: anytype) !?Record {
    try skips.append(a, .{ .name = name, .err = err, .why = try std.fmt.allocPrint(a, fmt, args), .role = str(o.get("role")) orelse "", .refs = &.{} });
    return null;
}

/// `name`'s record from its header entry; absent `parts` take the sizes SPEC §5 gives the record (a converter's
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
    if (kind == .@"packed" or kind == .packedrow) {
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

/// The records of `text` (a FITQ header or a JSON `tensors` map) in `a`; a malformed entry is reported on `out` and
pub fn read(a: std.mem.Allocator, text: []const u8, out: *std.Io.Writer) !Map {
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
        .object => |mo| if (mo.get("snapshot")) |s| (s == .string and std.mem.eql(u8, s.string, "0.1")) else true,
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
    return .{ .records = recs.items, .skipped = skips.items, .partial = try partialOf(a, top, out), .most = most };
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
