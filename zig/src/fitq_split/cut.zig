//! Host-side FITQ 1.0 record cutting to a rank's share in file order (SPEC §5.1) for CUDA A8 repack.
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");

const fq = cuda.fitq;
const Record = core.fitq.Record;

/// A rank's part of a record: stacked row ranges and optional input column slice.
pub const Cut = struct { rows: []const [2]usize, cols: ?[2]usize = null };

/// File-order bytes as zero-copy slices or arena-gathered pieces.
pub const Bytes = struct {
    pieces: []const []const u8 = &.{},

    pub fn len(b: Bytes) usize {
        var n: usize = 0;
        for (b.pieces) |p| n += p.len;
        return n;
    }

    pub fn copyTo(b: Bytes, out: []u8) void {
        var at: usize = 0;
        for (b.pieces) |p| {
            @memcpy(out[at..][0..p.len], p);
            at += p.len;
        }
    }
};

const Pieces = struct {
    buf: [][]const u8,
    count: usize = 0,

    fn init(a: std.mem.Allocator, cap: usize) !Pieces {
        return .{ .buf = try a.alloc([]const u8, cap) };
    }

    fn add(p: *Pieces, bytes: []const u8) void {
        p.buf[p.count] = bytes;
        p.count += 1;
    }

    fn done(p: Pieces) Bytes {
        return .{ .pieces = p.buf[0..p.count] };
    }
};

/// A cut matrix ready for CUDA upload and repack (`streams` for packed, `u8` for plain8).
pub const Sliced = struct {
    code: fq.Code,
    n: u32,
    k: u32,
    rot_in: u32,
    rot_out: u32,
    unit: f64,
    tiles: Bytes,
    s_row: Bytes,
    out_signs: []const u8,
    sign_in: []const u8,
    sign_name: ?[]const u8,

    pub fn matrix(s: Sliced, w: u64, srow: u64, osign: u64) fq.Matrix {
        return .{ .code = s.code, .w = w, .n = s.n, .k = s.k, .srow = srow, .osign = osign, .rot_in = s.rot_in, .rot_out = s.rot_out, .unit = s.unit };
    }
};

fn refuse(name: []const u8, comptime what: []const u8, args: anytype) error{FitqCut} {
    if (!@import("builtin").is_test) std.log.err("FITQ record {s}: " ++ what, .{name} ++ args);
    return error.FitqCut;
}

/// Admit record `r` as a packed or plain8 [n, k] FITQ 1.0 matrix and return its CUDA decode code.
pub fn admit(name: []const u8, r: Record, signs: ?Record, n: usize, k: usize) !fq.Code {
    if ((r.kind != .@"packed" and r.kind != .plain8) or r.rank != 2 or r.shape[0] != n or r.shape[1] != k)
        return refuse(name, "{t} {any}, expected packed or plain8 [{d}, {d}]", .{ r.kind, r.shape[0..r.rank], n, k });
    const code: fq.Code = switch (r.kind) {
        .plain8 => .plain8,
        else => fq.Code.parse(@tagName(r.code.?)) orelse return refuse(name, "code {s} has no kernel", .{r.code.?.name()}),
    };
    if (n % 16 != 0 or k % 16 != 0 or n > std.math.maxInt(u32) or k > fq.host.max_k) return refuse(name, "[{d}, {d}] is not a shape the kernels take", .{ n, k });
    const src = filePart(r);
    const osigns = if (r.rot_out > 1) (n + 31) / 32 * 4 else 0;
    if (src.len != fq.fileBytes(code, @intCast(n), @intCast(k)) or r.parts.s_row.len != 2 * n or r.parts.out_signs.len != osigns)
        return refuse(name, "parts of {d}, {d} and {d} bytes do not fit [{d}, {d}]", .{ src.len, r.parts.s_row.len, r.parts.out_signs.len, n, k });
    if (r.kind == .@"packed" and !(r.unit > 0 and std.math.isFinite(r.unit))) return refuse(name, "unit {d}", .{r.unit});
    if (!std.math.isPowerOfTwo(r.rot_in) or k % r.rot_in != 0 or !std.math.isPowerOfTwo(r.rot_out) or n % r.rot_out != 0)
        return refuse(name, "blocks {d} in, {d} out do not divide [{d}, {d}]", .{ r.rot_in, r.rot_out, n, k });
    if (r.rot_out > fq.host.max_rot_out) return refuse(name, "output rotation block {d} exceeds {d}", .{ r.rot_out, fq.host.max_rot_out });
    if ((r.rot_in > 1) != (r.sign_in != null)) return refuse(name, "input block {d} with input signs {?s}", .{ r.rot_in, r.sign_in });
    if (r.rot_in > 1) {
        const sr = signs orelse return refuse(name, "input signs {s} not given", .{r.sign_in.?});
        if (sr.kind != .signs or sr.n != k or sr.block != r.rot_in or sr.parts.bits.len != (k + 31) / 32 * 4)
            return refuse(name, "input signs {s} ({t}, n {d}, block {d}) do not match k {d}, block {d}", .{ r.sign_in.?, sr.kind, sr.n, sr.block, k, r.rot_in });
    }
    return code;
}

/// Record bytes fed into repack (`u8` for plain8, `streams` for packed).
pub fn filePart(r: Record) []const u8 {
    return if (r.kind == .plain8) r.parts.u8 else r.parts.streams;
}

fn bit(bits: []const u8, i: usize) u1 {
    return @truncate(bits[i / 8] >> @intCast(i % 8));
}

fn gatherBits(a: std.mem.Allocator, bits: []const u8, ranges: []const [2]usize) ![]u8 {
    var count: usize = 0;
    for (ranges) |r| count += r[1] - r[0];
    const out = try a.alloc(u8, (count + 31) / 32 * 4);
    @memset(out, 0);
    var j: usize = 0;
    for (ranges) |r| for (r[0]..r[1]) |i| {
        out[j / 8] |= @as(u8, bit(bits, i)) << @intCast(j % 8);
        j += 1;
    };
    return out;
}

/// Largest power of two dividing both ends of [lo, hi), at most 4096.
pub fn blockFor(lo: usize, hi: usize) usize {
    const both = lo | hi;
    if (both == 0) return 4096;
    return @min(4096, @as(usize, 1) << @intCast(@ctz(both)));
}

/// Cut an admitted record `r` to `c` using `a` for any gathered buffers.
pub fn slice(a: std.mem.Allocator, name: []const u8, r: Record, signs: ?Record, code: fq.Code, c: Cut) !Sliced {
    const n_all = r.shape[0];
    const k_all = r.shape[1];
    if (c.rows.len == 0) return refuse(name, "no row ranges", .{});
    const cols = c.cols orelse [2]usize{ 0, k_all };
    const klo = cols[0];
    const khi = cols[1];
    if (klo >= khi or khi > k_all or klo % 16 != 0 or khi % 16 != 0) return refuse(name, "inputs [{d}, {d}) of {d} leave 16-column tiles", .{ klo, khi, k_all });
    if (klo % r.rot_in != 0 or khi % r.rot_in != 0)
        return refuse(name, "inputs [{d}, {d}) cut input rotation blocks of {d}; convert with --rot-in-max {d}", .{ klo, khi, r.rot_in, blockFor(klo, khi) });
    if (r.rot_in > fq.host.max_rot_in)
        return refuse(name, "input rotation block {d} exceeds {d}", .{ r.rot_in, fq.host.max_rot_in });
    var n: usize = 0;
    for (c.rows) |rg| {
        if (rg[0] >= rg[1] or rg[1] > n_all or rg[0] % 16 != 0 or rg[1] % 16 != 0) return refuse(name, "rows [{d}, {d}) of {d} leave 16-row tiles", .{ rg[0], rg[1], n_all });
        if (rg[0] % r.rot_out != 0 or rg[1] % r.rot_out != 0) return refuse(name, "rows [{d}, {d}) cut output rotation blocks of {d}", .{ rg[0], rg[1], r.rot_out });
        n += rg[1] - rg[0];
    }
    const k = khi - klo;
    const whole_k = k == k_all;
    var tiles = try Pieces.init(a, c.rows.len);
    var s_row = try Pieces.init(a, c.rows.len);
    if (code == .plain8) {
        const src = filePart(r);
        if (whole_k) {
            for (c.rows) |rg| tiles.add(src[rg[0] * k_all .. rg[1] * k_all]);
        } else {
            const own = try a.alloc(u8, n * k);
            var at: usize = 0;
            for (c.rows) |rg| for (rg[0]..rg[1]) |i| {
                @memcpy(own[at..][0..k], src[i * k_all + klo ..][0..k]);
                at += k;
            };
            tiles.add(own);
        }
    } else {
        const tb: usize = code.words() * 4;
        const per = k_all / 16;
        const src = r.parts.streams;
        if (whole_k) {
            for (c.rows) |rg| tiles.add(src[rg[0] / 16 * per * tb .. rg[1] / 16 * per * tb]);
        } else {
            const take = k / 16 * tb;
            const own = try a.alloc(u8, n / 16 * take);
            var at: usize = 0;
            for (c.rows) |rg| {
                var i = rg[0] / 16;
                while (i < rg[1] / 16) : (i += 1) {
                    @memcpy(own[at..][0..take], src[(i * per + klo / 16) * tb ..][0..take]);
                    at += take;
                }
            }
            tiles.add(own);
        }
    }
    for (c.rows) |rg| s_row.add(r.parts.s_row[2 * rg[0] .. 2 * rg[1]]);
    const out_signs: []const u8 = if (r.rot_out > 1) try gatherBits(a, r.parts.out_signs, c.rows) else &.{};
    const sign_in: []const u8 = if (r.rot_in == 1) &.{} else if (whole_k) signs.?.parts.bits else try gatherBits(a, signs.?.parts.bits, &.{cols});
    const s: Sliced = .{
        .code = code,
        .n = @intCast(n),
        .k = @intCast(k),
        .rot_in = @intCast(r.rot_in),
        .rot_out = @intCast(r.rot_out),
        .unit = if (code == .plain8) 1 else r.unit,
        .tiles = tiles.done(),
        .s_row = s_row.done(),
        .out_signs = out_signs,
        .sign_in = sign_in,
        .sign_name = if (r.rot_in > 1 and whole_k) r.sign_in.? else null,
    };
    _ = fq.segment(s.matrix(256, 256, if (s.rot_out > 1) 256 else 0), .{ .xq = 256, .ldx = fq.rowPitch(s.k), .amax = 256, .sum = 256 }, .{ .y = 256, .ldo = std.mem.alignForward(u32, s.n, 8), .acc = 256, .cnt = 256 }) catch
        return refuse(name, "cut [{d}, {d}] (blocks {d} in, {d} out) is not a kernel shape", .{ s.n, s.k, s.rot_in, s.rot_out });
    return s;
}

/// Expert gate_up cut: gate rows [lo, hi) followed by up rows [width + lo, width + hi).
pub fn gateUpRows(width: usize, lo: usize, hi: usize) [2][2]usize {
    return .{ .{ lo, hi }, .{ width + lo, width + hi } };
}

test "FITQ cut: blockFor returns largest power-of-two rotation block keeping a cut whole" {
    try std.testing.expectEqual(@as(usize, 1024), blockFor(1024, 2048));
    try std.testing.expectEqual(@as(usize, 128), blockFor(768, 1408));
    try std.testing.expectEqual(@as(usize, 2048), blockFor(6144, 12288));
    try std.testing.expectEqual(@as(usize, 4096), blockFor(0, 8192));
}
