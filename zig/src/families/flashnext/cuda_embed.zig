//! The token table: MLX 4-bit group-32 (host dequant matches glue._embed), dense BF16, or FITQ rows (int8row,

const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const Store = @import("cuda_store.zig").Store;
const fitq_rows = @import("cuda_fitq_rows.zig");

const Tensor = core.safetensors.Tensor;

pub const weight_name = "language_model.model.embed_tokens.weight";
pub const scales_name = "language_model.model.embed_tokens.scales";
pub const biases_name = "language_model.model.embed_tokens.biases";

/// A FITQ store's token table record [vocab, dims] (int8row, packedrow or exact BF16: rows the
pub fn admitFitq(store: anytype, vocab: usize, dims: usize) !core.fitq.Record {
    const r = try store.record(weight_name);
    if (r.rank != 2 or r.shape[0] != vocab or r.shape[1] != dims)
        return store.refuse(error.UnexpectedTensor, "{s}: shape {any}, expected {any}", .{ r.name, r.shape[0..r.rank], &[_]usize{ vocab, dims } });
    rowsFit(&r) catch return store.refuse(error.WrongFitqKind, "{s}: a FITQ {t} record, expected int8row, packedrow or exact BF16 rows [{d}, {d}]", .{ r.name, r.kind, vocab, dims });
    return r;
}

/// A table record [rows, dims] the lookup widens: some rows, dims a multiple of 8 (32 for packedrow).
fn rowsFit(r: *const core.fitq.Record) !void {
    try fitq_rows.check(r);
    if (r.shape[0] == 0 or r.shape[1] % 8 != 0) return error.UnexpectedTensor;
}

/// A packedrow record's code type as the gather takes it.
pub fn codedOf(r: *const core.fitq.Record) cuda.embed_rows.EmbedRows.Coded {
    const c = r.code.?;
    const s = c.spec();
    return .{ .code = @intFromEnum(c), .V = s.V, .L = s.L, .kS = s.kS, .W = s.W, .centre = @floatCast(s.centre()), .unit = r.unit32() };
}

/// The checkpoint's MLX embedding table, and any other tensor by name, through the engine's Store until `close`.
pub const Mapped = struct {
    gpa: std.mem.Allocator,
    store: *Store,
    weight: Tensor,
    scales: Tensor,
    biases: Tensor,

    pub fn open(gpa: std.mem.Allocator, io: std.Io, dir: []const u8) !Mapped {
        const store = try gpa.create(Store);
        errdefer gpa.destroy(store);
        store.* = try Store.open(gpa, io, dir);
        var m: Mapped = .{ .gpa = gpa, .store = store, .weight = undefined, .scales = undefined, .biases = undefined };
        errdefer store.deinit();
        m.weight = try m.lookup(gpa, weight_name, .u32);
        m.scales = try m.lookup(gpa, scales_name, .bf16);
        m.biases = try m.lookup(gpa, biases_name, .bf16);
        return m;
    }

    /// One named tensor of the dtype asked for, rank 1 to 4, held until `close`.
    pub fn lookup(self: *const Mapped, gpa: std.mem.Allocator, name: []const u8, dtype: core.safetensors.DType) !Tensor {
        _ = gpa;
        const t = try self.store.hold(name);
        if (t.dtype != dtype or t.rank == 0 or t.rank > 4) return error.UnexpectedTensor;
        return t;
    }

    pub fn close(self: *Mapped) void {
        self.store.deinit();
        self.gpa.destroy(self.store);
        self.* = undefined;
    }
};

/// How the card holds the token table: MLX 4-bit affine (w, s, b), bf16 rows (w), or FITQ rows as stored (w the
pub const Kind = enum { affine4, bf16, int8row, coded };

/// A resident table's device pointers and form, what a pass's lookup reads (cuda_launch.Tri.embedRows); `coded` the
pub const Rows = struct { w: u64 = 0, s: u64 = 0, b: u64 = 0, kind: Kind = .affine4, coded: ?cuda.embed_rows.EmbedRows.Coded = null };

pub const Table = struct {
    w: cuda.DeviceBuffer,
    s: cuda.DeviceBuffer,
    b: cuda.DeviceBuffer,
    rows: usize,
    dims: usize,
    kind: Kind = .affine4,
    coded: ?cuda.embed_rows.EmbedRows.Coded = null,

    /// The pointers and form a lookup reads.
    pub fn view(t: *const Table) Rows {
        return .{ .w = t.w.ptr, .s = t.s.ptr, .b = t.b.ptr, .kind = t.kind, .coded = t.coded };
    }

    /// The store's token table [vocab, dims]: FITQ rows and fp16 scales or dense BF16 as stored, or MLX affine; the
    pub fn load(d: *const cuda.Driver, store: *Store, vocab: usize, dims: usize) !Table {
        var buf: [64]u8 = undefined;
        var line: [200]u8 = undefined;
        if (store.fitq()) {
            const r = try admitFitq(store, vocab, dims);
            const t = try uploadRows(d, &r);
            std.log.info("{s}", .{fitq_rows.tokenTableLine(&line, fitq_rows.label(&r, &buf), t.rows, t.dims, @tagName(t.kind))});
            return t;
        }
        const weight = try store.tensor(weight_name);
        const t = if (weight.dtype == .bf16)
            try uploadDense(d, weight)
        else if (weight.dtype == .u32 and weight.rank == 2 and weight.dim(1) == dims / 4)
            try @import("cuda_tfq3.zig").uploadEmbedMlx8(store.gpa, d, store)
        else
            try upload(d, weight, try store.tensor(scales_name), try store.tensor(biases_name));
        std.log.info("{s}", .{fitq_rows.tokenTableLine(&line, if (t.kind == .bf16) "safetensors bf16" else "MLX affine 4-bit", t.rows, t.dims, @tagName(t.kind))});
        return t;
    }

    /// Copies the three tensors. `dims` is hidden size (eight values per stored word).
    pub fn upload(d: *const cuda.Driver, weight: Tensor, scales: Tensor, biases: Tensor) !Table {
        if (weight.dtype != .u32 or scales.dtype != .bf16 or biases.dtype != .bf16) return error.UnsupportedQuantization;
        if (weight.rank != 2 or scales.rank != 2 or biases.rank != 2) return error.UnexpectedTensor;
        const rows = weight.dim(0);
        const dims = weight.dim(1) * 8;
        if (dims == 0 or dims % 32 != 0 or scales.dim(0) != rows or biases.dim(0) != rows) return error.UnexpectedTensor;
        if (scales.dim(1) != dims / 32 or biases.dim(1) != dims / 32) return error.UnexpectedTensor;
        var w = try cuda.DeviceBuffer.fromHost(d, weight.bytes);
        errdefer w.free();
        var s = try cuda.DeviceBuffer.fromHost(d, scales.bytes);
        errdefer s.free();
        var b = try cuda.DeviceBuffer.fromHost(d, biases.bytes);
        errdefer b.free();
        return .{ .w = w, .s = s, .b = b, .rows = rows, .dims = dims };
    }

    /// Own a dense table without converting any BF16 values.
    pub fn uploadDense(d: *const cuda.Driver, weight: Tensor) !Table {
        if (weight.dtype != .bf16 or weight.rank != 2 or weight.dim(0) == 0 or weight.dim(1) == 0 or weight.dim(1) % 8 != 0)
            return error.UnexpectedTensor;
        const count = try std.math.mul(usize, weight.dim(0), weight.dim(1));
        if (weight.bytes.len != try std.math.mul(usize, count, 2)) return error.UnexpectedTensor;
        const zero: cuda.DeviceBuffer = .{ .d = d, .ptr = 0, .len = 0 };
        return .{ .w = try cuda.DeviceBuffer.fromHost(d, weight.bytes), .s = zero, .b = zero, .rows = weight.dim(0), .dims = weight.dim(1), .kind = .bf16 };
    }

    /// A FITQ table as stored (int8row u8 or packedrow streams, with the fp16 row scales; an
    pub fn uploadRows(d: *const cuda.Driver, r: *const core.fitq.Record) !Table {
        try rowsFit(r);
        if (r.kind == .exact) return uploadDense(d, r.tensor().?);
        const rows = r.shape[0];
        const dims = r.shape[1];
        const kind: Kind = switch (r.kind) {
            .int8row => .int8row,
            .packedrow => .coded,
            else => unreachable, // rowsFit
        };
        const data = switch (kind) {
            .int8row => r.parts.u8,
            else => r.parts.streams,
        };
        if (r.parts.scale.len != try std.math.mul(usize, rows, 2)) return error.UnexpectedTensor;
        var w = try cuda.DeviceBuffer.fromHost(d, data);
        errdefer w.free();
        var s = try cuda.DeviceBuffer.fromHost(d, r.parts.scale);
        errdefer s.free();
        const zero: cuda.DeviceBuffer = .{ .d = d, .ptr = 0, .len = 0 };
        return .{ .w = w, .s = s, .b = zero, .rows = rows, .dims = dims, .kind = kind, .coded = if (kind == .coded) codedOf(r) else null };
    }

    pub fn deinit(self: *Table) void {
        self.w.free();
        self.s.free();
        self.b.free();
        self.* = undefined;
    }
};

/// fp32 to bf16, round to nearest even, the rounding Triton uses.
const toBf16 = core.bf16_round.bits;

fn f32FromBf16(b: []const u8, i: usize) f32 {
    return @bitCast(@as(u32, std.mem.readInt(u16, b[2 * i ..][0..2], .little)) << 16);
}

/// One token row: each group of 32 is `nibble * scale + bias`, stored bf16. Same order as glue._embed.
pub fn dequant(weight: []const u8, scales: []const u8, biases: []const u8, dims: usize, token: usize, out: []u16) !void {
    if (dims == 0 or dims % 32 != 0 or out.len != dims) return error.UnexpectedTensor;
    const groups = dims / 32;
    const words = dims / 8;
    const woff = token * words * 4;
    const soff = token * groups * 2;
    if (woff + words * 4 > weight.len or soff + groups * 2 > scales.len or soff + groups * 2 > biases.len) return error.UnexpectedTensor;
    for (0..groups) |g| {
        const scale = f32FromBf16(scales[soff..], g);
        const bias = f32FromBf16(biases[soff..], g);
        for (0..4) |i| {
            const word = std.mem.readInt(u32, weight[woff + (g * 4 + i) * 4 ..][0..4], .little);
            for (0..8) |j| {
                const q: f32 = @floatFromInt((word >> @intCast(j * 4)) & 0xF);
                out[g * 32 + i * 8 + j] = toBf16(q * scale + bias);
            }
        }
    }
}

test "one embedding group dequants nibbles with scale and bias" {
    var weight: [16]u8 = @splat(0);
    std.mem.writeInt(u32, weight[0..4], 0x21, .little);
    var scales: [2]u8 = undefined;
    std.mem.writeInt(u16, &scales, 0x3f80, .little);
    const biases: [2]u8 = @splat(0);
    var out: [32]u16 = undefined;
    try dequant(&weight, &scales, &biases, 32, 0, &out);
    try std.testing.expectEqual(@as(u16, 0x3f80), out[0]);
    try std.testing.expectEqual(@as(u16, 0x4000), out[1]);
    try std.testing.expectEqual(@as(u16, 0), out[2]);
}
