//! A layer check's numbers: relative L2 a token, the worst element, router top-10 sets, and bit equality.
const std = @import("std");

pub fn bf16(raw: u16) f32 {
    return @bitCast(@as(u32, raw) << 16);
}

fn half(bytes: []const u8, i: usize) f32 {
    return bf16(std.mem.readInt(u16, bytes[2 * i ..][0..2], .little));
}

/// Streams against a reference: relative L2 a token (median, p99, max) and the largest absolute element difference.
pub const Streams = struct {
    tokens: usize = 0,
    median: f64 = 0,
    p99: f64 = 0,
    max: f64 = 0,
    /// The worst element: its flat index (token * width + element), |got - want|, and both values.
    worst_at: usize = 0,
    worst_abs: f64 = 0,
    worst_got: f32 = 0,
    worst_want: f32 = 0,
    /// Elements that are not finite in got.
    nonfinite: usize = 0,
};

/// `got` and `want` [tokens][width] bf16: each token's ||got - want|| / ||want|| in f64 (0 / 0 is 0, x / 0 infinite).
pub fn streams(gpa: std.mem.Allocator, got: []const u8, want: []const u8, width: usize) !Streams {
    if (got.len != want.len or width == 0 or got.len % (2 * width) != 0) return error.UnexpectedTensor;
    const tokens = got.len / (2 * width);
    const rel = try gpa.alloc(f64, tokens);
    defer gpa.free(rel);
    var out: Streams = .{ .tokens = tokens };
    for (0..tokens) |t| {
        var sq: f64 = 0;
        var den: f64 = 0;
        for (0..width) |e| {
            const i = t * width + e;
            const g = half(got, i);
            const w = half(want, i);
            if (!std.math.isFinite(g)) out.nonfinite += 1;
            const d = @as(f64, g) - @as(f64, w);
            sq += d * d;
            den += @as(f64, w) * @as(f64, w);
            const ad = @abs(d);
            // a NaN element is the worst and stays so
            if (!std.math.isNan(out.worst_abs) and (std.math.isNan(ad) or ad > out.worst_abs)) {
                out.worst_abs = ad;
                out.worst_at = i;
                out.worst_got = g;
                out.worst_want = w;
            }
        }
        rel[t] = if (sq == 0) 0 else if (den == 0) std.math.inf(f64) else @sqrt(sq / den);
    }
    if (tokens == 0) return out;
    std.mem.sort(f64, rel, {}, lessNan);
    out.median = if (tokens % 2 == 1) rel[tokens / 2] else (rel[tokens / 2 - 1] + rel[tokens / 2]) / 2;
    out.p99 = rel[@min(tokens - 1, (tokens * 99 + 99) / 100 - 1)];
    out.max = rel[tokens - 1];
    return out;
}

/// Ascending with NaN last (a NaN token counts as the worst).
fn lessNan(_: void, a: f64, b: f64) bool {
    if (std.math.isNan(a)) return false;
    if (std.math.isNan(b)) return true;
    return a < b;
}

/// The router's top-10 against a reference: tokens whose id SET is equal, and the largest weight gap among those.
pub const Router = struct {
    tokens: usize = 0,
    same_set: usize = 0,
    weight_max_abs: f64 = 0,
};

/// `got_ids` / `got_wts` [tokens][topk] i32 / f32 and the reference's (little-endian bytes of the same shapes).
pub fn router(got_ids: []const i32, got_wts: []const f32, want_ids: []const u8, want_wts: []const u8, topk: usize) !Router {
    if (got_ids.len != got_wts.len or want_ids.len != 4 * got_ids.len or want_wts.len != 4 * got_ids.len or topk == 0 or got_ids.len % topk != 0)
        return error.UnexpectedTensor;
    var out: Router = .{ .tokens = got_ids.len / topk };
    for (0..out.tokens) |t| {
        var same = true;
        var gap: f64 = 0;
        for (0..topk) |j| {
            const w_id = std.mem.readInt(i32, want_ids[4 * (t * topk + j) ..][0..4], .little);
            const w_wt: f32 = @bitCast(std.mem.readInt(u32, want_wts[4 * (t * topk + j) ..][0..4], .little));
            const at = std.mem.indexOfScalar(i32, got_ids[t * topk ..][0..topk], w_id) orelse {
                same = false;
                break;
            };
            gap = @max(gap, @abs(@as(f64, got_wts[t * topk + at]) - @as(f64, w_wt)));
        }
        if (!same) continue;
        out.same_set += 1;
        out.weight_max_abs = @max(out.weight_max_abs, gap);
    }
    return out;
}

/// Tokens of `token_bytes` each that are bit-equal between `a` and `b`.
pub fn sameTokens(a: []const u8, b: []const u8, token_bytes: usize) usize {
    if (a.len != b.len or token_bytes == 0) return 0;
    var n: usize = 0;
    var at: usize = 0;
    while (at + token_bytes <= a.len) : (at += token_bytes) n += @intFromBool(std.mem.eql(u8, a[at..][0..token_bytes], b[at..][0..token_bytes]));
    return n;
}

/// A JSON number, or null when it is not finite.
pub fn num(gpa: std.mem.Allocator, out: *std.ArrayList(u8), v: f64) !void {
    if (std.math.isFinite(v)) try out.print(gpa, "{e}", .{v}) else try out.appendSlice(gpa, "null");
}

/// `s` as a JSON object; its worst element placed by row, token, stream and feature (`tokens` a row, `dims` a stream).
pub fn writeStreams(gpa: std.mem.Allocator, out: *std.ArrayList(u8), s: Streams, tokens: usize, streams_n: usize, dims: usize) !void {
    const width = streams_n * dims;
    const tok = s.worst_at / width;
    const e = s.worst_at % width;
    try out.print(gpa, "{{\"tokens\":{d},\"rel_l2\":{{\"median\":", .{s.tokens});
    try num(gpa, out, s.median);
    try out.appendSlice(gpa, ",\"p99\":");
    try num(gpa, out, s.p99);
    try out.appendSlice(gpa, ",\"max\":");
    try num(gpa, out, s.max);
    try out.print(gpa, "}},\"worst\":{{\"row\":{d},\"token\":{d},\"stream\":{d},\"dim\":{d},\"got\":", .{ tok / tokens, tok % tokens, e / dims, e % dims });
    try num(gpa, out, s.worst_got);
    try out.appendSlice(gpa, ",\"want\":");
    try num(gpa, out, s.worst_want);
    try out.appendSlice(gpa, ",\"abs\":");
    try num(gpa, out, s.worst_abs);
    try out.print(gpa, "}},\"nonfinite\":{d}}}", .{s.nonfinite});
}

/// `r` as a JSON object: tokens, tokens whose top-10 set is the reference's, their share, the largest weight gap.
pub fn writeRouter(gpa: std.mem.Allocator, out: *std.ArrayList(u8), r: Router) !void {
    try out.print(gpa, "{{\"tokens\":{d},\"same_set\":{d},\"share\":", .{ r.tokens, r.same_set });
    try num(gpa, out, if (r.tokens == 0) 0 else @as(f64, @floatFromInt(r.same_set)) / @as(f64, @floatFromInt(r.tokens)));
    try out.appendSlice(gpa, ",\"weight_max_abs\":");
    try num(gpa, out, r.weight_max_abs);
    try out.append(gpa, '}');
}

const testing = std.testing;

fn bits(v: f32) u16 {
    return @truncate(@as(u32, @bitCast(v)) >> 16);
}

test "FITQ layer check: relative L2 a token, its median, p99 and max, and the worst element" {
    // three tokens of width 2: exact, (1, 1) against (1, 0), and (0, 2) against (0, 1)
    const want = [_]u16{ bits(1), bits(2), bits(1), bits(0), bits(0), bits(1) };
    const got = [_]u16{ bits(1), bits(2), bits(1), bits(1), bits(0), bits(2) };
    const s = try streams(testing.allocator, std.mem.sliceAsBytes(&got), std.mem.sliceAsBytes(&want), 2);
    try testing.expectEqual(@as(usize, 3), s.tokens);
    try testing.expectEqual(@as(f64, 1), s.median);
    try testing.expectEqual(@as(f64, 1), s.max);
    try testing.expectEqual(@as(f64, 1), s.p99);
    try testing.expectEqual(@as(usize, 3), s.worst_at);
    try testing.expectEqual(@as(f32, 1), s.worst_got);
    const lone = try streams(testing.allocator, std.mem.sliceAsBytes(got[0..2]), std.mem.sliceAsBytes(want[0..2]), 2);
    try testing.expectEqual(@as(f64, 0), lone.max);
    const zero = [_]u16{ 0, 0 };
    const inf = try streams(testing.allocator, std.mem.sliceAsBytes(got[2..4]), std.mem.sliceAsBytes(&zero), 2);
    try testing.expect(std.math.isInf(inf.max));
    const nan = [_]u16{ 0x7FC0, bits(2) };
    const bad = try streams(testing.allocator, std.mem.sliceAsBytes(&nan), std.mem.sliceAsBytes(want[0..2]), 2);
    try testing.expect(std.math.isNan(bad.max) and bad.nonfinite == 1 and bad.worst_at == 0);
    try testing.expectError(error.UnexpectedTensor, streams(testing.allocator, std.mem.sliceAsBytes(got[0..3]), std.mem.sliceAsBytes(want[0..3]), 2));
}

test "FITQ layer check: p99 of a hundred tokens is the 99th, the router set ignores order, bit-equal tokens" {
    var want: [200]u16 = undefined;
    var got: [200]u16 = undefined;
    for (0..100) |t| {
        want[2 * t] = bits(1);
        want[2 * t + 1] = bits(0);
        got[2 * t] = bits(1);
        got[2 * t + 1] = bits(@as(f32, @floatFromInt(t)) / 128);
    }
    const s = try streams(testing.allocator, std.mem.sliceAsBytes(&got), std.mem.sliceAsBytes(&want), 2);
    try testing.expectEqual(@as(f64, 98.0 / 128.0), s.p99);
    try testing.expectEqual(@as(f64, 99.0 / 128.0), s.max);
    const w_ids = [_]i32{ 1, 2, 3, 4, 5, 6 };
    const w_wts = [_]f32{ 0.5, 0.3, 0.2, 0.5, 0.3, 0.2 };
    const g_ids = [_]i32{ 3, 1, 2, 4, 5, 7 };
    const g_wts = [_]f32{ 0.25, 0.5, 0.3, 0.5, 0.3, 0.2 };
    const r = try router(&g_ids, &g_wts, std.mem.sliceAsBytes(&w_ids), std.mem.sliceAsBytes(&w_wts), 3);
    try testing.expectEqual(@as(usize, 2), r.tokens);
    try testing.expectEqual(@as(usize, 1), r.same_set);
    try testing.expectApproxEqAbs(@as(f64, 0.05), r.weight_max_abs, 1e-7);
    try testing.expectEqual(@as(usize, 100), sameTokens(std.mem.sliceAsBytes(&got), std.mem.sliceAsBytes(&got), 4));
    try testing.expectEqual(@as(usize, 1), sameTokens(std.mem.sliceAsBytes(&got), std.mem.sliceAsBytes(&want), 4));
}

test "FITQ layer check: the summary's objects are JSON, the worst element placed, non-finite numbers null" {
    const a = testing.allocator;
    var out: std.ArrayList(u8) = .empty;
    defer out.deinit(a);
    // width 2 x 3 = 6, 4 tokens a row: element 6 * 5 + 4 is row 1, token 1, stream 1, feature 1
    try writeStreams(a, &out, .{ .tokens = 8, .median = 0.5, .p99 = 1, .max = std.math.inf(f64), .worst_at = 6 * 5 + 4, .worst_abs = 2, .worst_got = 3, .worst_want = 1, .nonfinite = 1 }, 4, 2, 3);
    try out.append(a, ',');
    try writeRouter(a, &out, .{ .tokens = 4, .same_set = 3, .weight_max_abs = 0.25 });
    const text = try std.fmt.allocPrint(a, "[{s}]", .{out.items});
    defer a.free(text);
    const v = try std.json.parseFromSlice(std.json.Value, a, text, .{});
    defer v.deinit();
    const s = v.value.array.items[0].object;
    try testing.expect(s.get("rel_l2").?.object.get("max").? == .null);
    const w = s.get("worst").?.object;
    try testing.expectEqual(@as(i64, 1), w.get("row").?.integer);
    try testing.expectEqual(@as(i64, 1), w.get("token").?.integer);
    try testing.expectEqual(@as(i64, 1), w.get("stream").?.integer);
    try testing.expectEqual(@as(i64, 1), w.get("dim").?.integer);
    try testing.expectEqual(@as(f64, 0.75), v.value.array.items[1].object.get("share").?.float);
}
