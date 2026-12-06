//! A layer check's reference files (one decoder layer's inputs and outputs, safetensors) read, checked and written.
const std = @import("std");
const core = @import("core");
const plan = @import("cuda_layer_plan.zig");

const st = core.safetensors;
const refuse = plan.refuse;

/// Hyper-connection streams a token row holds, and the routed experts a token takes.
pub const streams = 4;
pub const topk = 10;

/// One layer's reference: token ids i32, streams in and out [rows, tokens, 4, dims] bf16, router top-10 ids, weights.
pub const Ref = struct {
    file: st.File,
    layer: usize,
    rows: usize,
    tokens: usize,
    dims: usize,
    ids: []const u8,
    h_in: []const u8,
    h_out: []const u8,
    router_ids: []const u8,
    router_weights: []const u8,

    /// `path` as layer `layer`'s reference of width `dims`; another layer, shape or dtype is refused naming it.
    pub fn open(gpa: std.mem.Allocator, io: std.Io, path: []const u8, layer: usize, dims: usize, why: ?*plan.Why) !Ref {
        var f = try st.File.open(gpa, io, path);
        errdefer f.close(io);
        const ids = f.get("ids") orelse return refuse(why, error.RefMissingTensor, "{s}: no tensor ids", .{path});
        if (ids.dtype != .i32 or ids.rank != 2) return refuse(why, error.RefShape, "{s}: ids is not i32 [rows, tokens]", .{path});
        const rows = ids.dim(0);
        const tokens = ids.dim(1);
        if (rows == 0 or tokens == 0) return refuse(why, error.RefShape, "{s}: ids is empty", .{path});
        const want = [_]struct { name: []const u8, dtype: st.DType, shape: []const usize }{
            .{ .name = "h_in", .dtype = .bf16, .shape = &.{ rows, tokens, streams, dims } },
            .{ .name = "h_out", .dtype = .bf16, .shape = &.{ rows, tokens, streams, dims } },
            .{ .name = "router_ids", .dtype = .i32, .shape = &.{ rows, tokens, topk } },
            .{ .name = "router_weights", .dtype = .f32, .shape = &.{ rows, tokens, topk } },
        };
        var got: [want.len][]const u8 = undefined;
        for (want, &got) |w, *g| {
            const t = f.get(w.name) orelse return refuse(why, error.RefMissingTensor, "{s}: no tensor {s}", .{ path, w.name });
            if (!t.is(w.dtype, w.shape)) return refuse(why, error.RefShape, "{s}: {s} is {t} {any}, expected {t} {any}", .{ path, w.name, t.dtype, t.shape[0..t.rank], w.dtype, w.shape });
            g.* = t.bytes;
        }
        if (try metaLayer(gpa, f.map.memory[8..f.data])) |at| if (at != layer)
            return refuse(why, error.RefLayer, "{s}: __metadata__.layer is {d}, expected {d}", .{ path, at, layer });
        return .{ .file = f, .layer = layer, .rows = rows, .tokens = tokens, .dims = dims, .ids = ids.bytes, .h_in = got[0], .h_out = got[1], .router_ids = got[2], .router_weights = got[3] };
    }

    pub fn close(r: *Ref, io: std.Io) void {
        r.file.close(io);
        r.* = undefined;
    }

    /// Row `b`'s token `t`.
    pub fn id(r: *const Ref, b: usize, t: usize) u32 {
        return @bitCast(std.mem.readInt(i32, r.ids[(b * r.tokens + t) * 4 ..][0..4], .little));
    }

    /// Bytes of one token's streams (bf16).
    pub fn tokenBytes(r: *const Ref) usize {
        return streams * r.dims * 2;
    }

    /// Whether `o` covers the same token ids (its first `rows` rows and `tokens` tokens).
    pub fn sameIds(r: *const Ref, o: *const Ref) bool {
        return r.rows == o.rows and r.tokens == o.tokens and std.mem.eql(u8, r.ids, o.ids);
    }
};

/// `__metadata__.layer` of a safetensors header (a decimal string), or null when absent.
fn metaLayer(gpa: std.mem.Allocator, header: []const u8) !?usize {
    const parsed = std.json.parseFromSlice(std.json.Value, gpa, header, .{}) catch return error.BadSafetensors;
    defer parsed.deinit();
    if (parsed.value != .object) return error.BadSafetensors;
    const meta = parsed.value.object.get("__metadata__") orelse return null;
    if (meta != .object) return error.BadSafetensors;
    const v = meta.object.get("layer") orelse return null;
    if (v != .string) return error.RefLayer;
    return std.fmt.parseInt(usize, v.string, 10) catch error.RefLayer;
}

/// One tensor of a written file.
pub const Entry = struct { name: []const u8, dtype: []const u8, shape: []const usize, bytes: []const u8 };

/// A safetensors file of `entries` with `meta` (string pairs) as its __metadata__.
pub fn write(gpa: std.mem.Allocator, io: std.Io, path: []const u8, entries: []const Entry, meta: []const [2][]const u8) !void {
    var header: std.ArrayList(u8) = .empty;
    defer header.deinit(gpa);
    try header.appendSlice(gpa, "{\"__metadata__\":{");
    for (meta, 0..) |m, i| try header.print(gpa, "{s}\"{s}\":\"{s}\"", .{ if (i > 0) "," else "", m[0], m[1] });
    try header.append(gpa, '}');
    var offset: usize = 0;
    for (entries) |e| {
        try header.print(gpa, ",\"{s}\":{{\"dtype\":\"{s}\",\"shape\":[", .{ e.name, e.dtype });
        for (e.shape, 0..) |d, j| try header.print(gpa, "{s}{d}", .{ if (j > 0) "," else "", d });
        try header.print(gpa, "],\"data_offsets\":[{d},{d}]}}", .{ offset, offset + e.bytes.len });
        offset += e.bytes.len;
    }
    try header.append(gpa, '}');
    // the data region starts 8-byte aligned (the header padded with spaces)
    while ((8 + header.items.len) % 8 != 0) try header.append(gpa, ' ');
    var file = try std.Io.Dir.cwd().createFile(io, path, .{});
    defer file.close(io);
    var len: [8]u8 = undefined;
    std.mem.writeInt(u64, &len, header.items.len, .little);
    try file.writePositionalAll(io, &len, 0);
    try file.writePositionalAll(io, header.items, 8);
    var at: u64 = 8 + header.items.len;
    for (entries) |e| {
        try file.writePositionalAll(io, e.bytes, at);
        at += e.bytes.len;
    }
}

const testing = std.testing;

/// A reference of `rows` x `tokens` tokens at width `dims` for layer `layer`, with one tensor optionally reshaped.
fn fixture(a: std.mem.Allocator, io: std.Io, path: []const u8, layer: []const u8, rows: usize, tokens: usize, dims: usize, bad: ?[]const u8) !void {
    const n = rows * tokens;
    const ids = try a.alloc(i32, n);
    for (ids, 0..) |*v, i| v.* = @intCast(1000 + i);
    const h = try a.alloc(u16, n * streams * dims);
    for (h, 0..) |*v, i| v.* = @truncate(0x3F80 + i % 64);
    const rid = try a.alloc(i32, n * topk);
    for (rid, 0..) |*v, i| v.* = @intCast(i % 512);
    const rw = try a.alloc(f32, n * topk);
    @memset(rw, 0.1);
    const short = [_]usize{ rows, tokens, streams, dims - 1 };
    const full = [_]usize{ rows, tokens, streams, dims };
    const cut = bad != null and std.mem.eql(u8, bad.?, "h_out");
    var entries: std.ArrayList(Entry) = .empty;
    try entries.append(a, .{ .name = "ids", .dtype = "I32", .shape = &.{ rows, tokens }, .bytes = std.mem.sliceAsBytes(ids) });
    try entries.append(a, .{ .name = "h_in", .dtype = "BF16", .shape = &full, .bytes = std.mem.sliceAsBytes(h) });
    const h_out = std.mem.sliceAsBytes(h)[0 .. n * streams * (if (cut) dims - 1 else dims) * 2];
    try entries.append(a, .{ .name = "h_out", .dtype = "BF16", .shape = if (cut) &short else &full, .bytes = h_out });
    if (bad == null or !std.mem.eql(u8, bad.?, "router_ids"))
        try entries.append(a, .{ .name = "router_ids", .dtype = "I32", .shape = &.{ rows, tokens, topk }, .bytes = std.mem.sliceAsBytes(rid) });
    try entries.append(a, .{ .name = "router_weights", .dtype = "F32", .shape = &.{ rows, tokens, topk }, .bytes = std.mem.sliceAsBytes(rw) });
    try write(a, io, path, entries.items, &.{ .{ "layer", layer }, .{ "route", "a8" } });
}

fn tmpPath(buf: []u8, tmp: anytype, name: []const u8) ![]const u8 {
    return std.fmt.bufPrint(buf, ".zig-cache/tmp/{s}/{s}", .{ tmp.sub_path, name });
}

test "FITQ layer check: a reference file reads back as written, its ids and streams in place" {
    var arena: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const io = testing.io;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var buf: [128]u8 = undefined;
    const path = try tmpPath(&buf, tmp, "L3.safetensors");
    try fixture(a, io, path, "3", 2, 5, 8, null);
    var r = try Ref.open(testing.allocator, io, path, 3, 8, null);
    defer r.close(io);
    try testing.expectEqual(@as(usize, 2), r.rows);
    try testing.expectEqual(@as(usize, 5), r.tokens);
    try testing.expectEqual(@as(u32, 1007), r.id(1, 2));
    try testing.expectEqual(@as(usize, 2 * 5 * streams * 8 * 2), r.h_in.len);
    try testing.expectEqual(@as(usize, streams * 8 * 2), r.tokenBytes());
    try testing.expectEqual(@as(u16, 0x3F80 + 33 % 64), std.mem.readInt(u16, r.h_out[33 * 2 ..][0..2], .little));
    try testing.expectEqual(@as(usize, 2 * 5 * topk * 4), r.router_weights.len);
    var same = try Ref.open(testing.allocator, io, path, 3, 8, null);
    defer same.close(io);
    try testing.expect(r.sameIds(&same));
}

test "FITQ layer check: another layer's file, a missing tensor and a wrong width are refused" {
    var arena: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const io = testing.io;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var buf: [128]u8 = undefined;
    const path = try tmpPath(&buf, tmp, "L1.safetensors");
    try fixture(a, io, path, "1", 1, 4, 8, null);
    var why: plan.Why = .{};
    try testing.expectError(error.RefLayer, Ref.open(testing.allocator, io, path, 0, 8, &why));
    try testing.expect(std.mem.endsWith(u8, why.text(), "L1.safetensors: __metadata__.layer is 1, expected 0"));
    try testing.expectError(error.RefShape, Ref.open(testing.allocator, io, path, 1, 16, &why));
    try testing.expect(std.mem.endsWith(u8, why.text(), "h_in is bf16 { 1, 4, 4, 8 }, expected bf16 { 1, 4, 4, 16 }"));
    try fixture(a, io, path, "1", 1, 4, 8, "router_ids");
    try testing.expectError(error.RefMissingTensor, Ref.open(testing.allocator, io, path, 1, 8, &why));
    try testing.expect(std.mem.endsWith(u8, why.text(), "no tensor router_ids"));
    try fixture(a, io, path, "1", 1, 4, 8, "h_out");
    try testing.expectError(error.RefShape, Ref.open(testing.allocator, io, path, 1, 8, &why));
    try testing.expect(std.mem.endsWith(u8, why.text(), "h_out is bf16 { 1, 4, 4, 7 }, expected bf16 { 1, 4, 4, 8 }"));
    try fixture(a, io, path, "x", 1, 4, 8, null);
    try testing.expectError(error.RefLayer, Ref.open(testing.allocator, io, path, 1, 8, &why));
}
