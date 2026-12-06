//! --drafter-bits 4: the DFlash2 drafter's bf16 projections as 4-bit affine codes (fn_dflash2.metal's df_q4_*).
const std = @import("std");

fn bf(x: u16) f32 {
    return @bitCast(@as(u32, x) << 16);
}

fn tobf(x: f32) u16 {
    const u: u32 = @bitCast(x);
    return @intCast((u +% 0x7fff +% ((u >> 16) & 1)) >> 16);
}

/// Rows [n][k] of bf16 weights as 4-bit affine codes, 8 a word in input order: each 64 inputs' range over 15 steps
pub fn quantize(src: []align(1) const u16, n: usize, k: usize, codes: []u32, scales: []u16, biases: []u16) void {
    for (0..n) |row| for (0..k / 64) |g| {
        const x = src[row * k + g * 64 ..][0..64];
        var lo: f32 = std.math.inf(f32);
        var hi: f32 = -std.math.inf(f32);
        for (x) |v| {
            lo = @min(lo, bf(v));
            hi = @max(hi, bf(v));
        }
        const at = row * (k / 64) + g;
        scales[at] = tobf(if (hi > lo) (hi - lo) / 15 else 1);
        biases[at] = tobf(lo);
        const s = bf(scales[at]);
        const b = bf(biases[at]);
        for (0..8) |word| {
            var v: u32 = 0;
            for (0..8) |j| {
                const q: u32 = @intFromFloat(std.math.clamp(@round((bf(x[word * 8 + j]) - b) / s), 0, 15));
                v |= q << @intCast(4 * j);
            }
            codes[(row * k + g * 64) / 8 + word] = v;
        }
    };
}

test "4-bit codes rebuild each group's weights within about half a step of its range" {
    var src: [2 * 128]u16 = undefined;
    for (&src, 0..) |*v, i| v.* = tobf(@as(f32, @floatFromInt(@as(i32, @intCast(i % 37)) - 18)) / 7.0);
    var codes: [2 * 128 / 8]u32 = undefined;
    var scales: [4]u16 = undefined;
    var biases: [4]u16 = undefined;
    quantize(&src, 2, 128, &codes, &scales, &biases);
    for (0..2) |row| for (0..128) |i| {
        const g = row * 2 + i / 64;
        const q = (codes[(row * 128 + i) / 8] >> @intCast(4 * (i % 8))) & 15;
        const back = bf(scales[g]) * @as(f32, @floatFromInt(q)) + bf(biases[g]);
        try std.testing.expect(@abs(back - bf(src[row * 128 + i])) <= bf(scales[g]) * 0.6 + 0.02);
    };
}

test "a constant group keeps its value exactly" {
    var src: [64]u16 = @splat(tobf(0.75));
    var codes: [8]u32 = undefined;
    var scales: [1]u16 = undefined;
    var biases: [1]u16 = undefined;
    quantize(&src, 1, 64, &codes, &scales, &biases);
    for (codes) |c| try std.testing.expectEqual(@as(u32, 0), c);
    try std.testing.expectEqual(@as(f32, 0.75), bf(biases[0]));
}
