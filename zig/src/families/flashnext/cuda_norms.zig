//! Classify the checkpoint-wide centered or direct RMSNorm convention, rejecting ambiguous mixtures.
const std = @import("std");

/// The offset every norm weight takes (0 direct, 1 centered) from each decoder layer's mean HC norm weight.
pub fn offset(input: []f64) !f32 {
    if (input.len == 0) return error.InvalidNormConvention;
    var above: usize = 0;
    for (input) |mean| {
        if (!std.math.isFinite(mean)) return error.InvalidNormConvention;
        if (mean > 0.5) above += 1;
    }
    std.mem.sort(f64, input, {}, std.sort.asc(f64));
    const n = input.len;
    const median = if (n % 2 == 1) input[n / 2] else (input[n / 2 - 1] + input[n / 2]) / 2;
    if (above * 10 >= n * 9 and median >= 0.75 and median <= 1.5) return 0;
    if (above * 10 <= n and median >= -0.5 and median <= 0.25) return 1;
    return error.InvalidNormConvention;
}

test "centered and direct norms have distinct offsets; mixed and nonfinite conventions fail" {
    var centered: [48]f64 = @splat(-0.1);
    try std.testing.expectEqual(@as(f32, 1), try offset(&centered));
    var direct: [48]f64 = @splat(1.05);
    try std.testing.expectEqual(@as(f32, 0), try offset(&direct));
    var mixed: [48]f64 = @splat(1.0);
    @memset(mixed[0 .. 48 / 2], 0);
    try std.testing.expectError(error.InvalidNormConvention, offset(&mixed));
    mixed[0] = std.math.nan(f64);
    try std.testing.expectError(error.InvalidNormConvention, offset(&mixed));
}

test "a FITQ layer set's few layers classify the same way; none is refused" {
    var five: [5]f64 = .{ 1.1, 0.9, 1.0, 1.2, 0.95 };
    try std.testing.expectEqual(@as(f32, 0), try offset(&five));
    var low: [5]f64 = .{ -0.1, 0.05, 0.0, -0.2, 0.1 };
    try std.testing.expectEqual(@as(f32, 1), try offset(&low));
    var one_off: [5]f64 = .{ 1.1, 0.9, 0.1, 1.2, 0.95 };
    try std.testing.expectError(error.InvalidNormConvention, offset(&one_off));
    try std.testing.expectError(error.InvalidNormConvention, offset(&.{}));
}
