//! Llama (Nanbeige4.3-33B) on CUDA: FITQ 1.0 and BF16 via the shared cuda_dense engine.
const std = @import("std");
const dense = @import("cuda_dense");

pub const config = @import("config.zig");
pub const recipe = @import("cuda_recipe.zig");
pub const weights = @import("cuda_weights.zig");
pub const kernels = @import("cuda_kernels.zig");
pub const dflash2_config = @import("dflash2_config.zig");
pub const dflash2_weights = @import("cuda_dflash2_weights.zig");
pub const dflash2 = @import("cuda_dflash2.zig");
pub const native = dense.Native(recipe);

test {
    _ = weights;
    _ = recipe;
    _ = dflash2_config;
    _ = dflash2_weights;
}

test "Llama CUDA geometry for Nanbeige4.3-33B: 56/8 x 128 uses hpc=7 prompt attention and native decls" {
    const q = config.qualified[0];
    const c: config.Config = .{ .hidden = q.hidden, .intermediate = q.intermediate, .layers = q.layers, .heads = q.heads, .kv_heads = q.kv_heads, .vocab = q.vocab, .eps = 1e-6, .theta = q.theta, .context = q.context };
    const g = recipe.geometryOf(c);
    try std.testing.expectEqual(@as(usize, 7168), g.hidden);
    try std.testing.expectEqual(@as(usize, 52), g.layers);
    try std.testing.expectEqual(@as(usize, 7), g.group());
    const shape = try dense.recipe.attentionShape(g);
    try std.testing.expect(shape.hpc == 7 and shape.rows == 16 and shape.grid_y == 8 and shape.threads == 224);
    try std.testing.expectEqualStrings("llama", native.model_type);
    try std.testing.expectEqual(@as(usize, 2), native.formats.len);
    try std.testing.expectEqualStrings("fitq", native.formats[0]);
    try std.testing.expectEqualStrings("bf16", native.formats[1]);
    const hooks = .{ &native.open, &native.openDrafter, &native.attach, &native.fits, &native.ledgerPool, &native.textWeightBytes };
    inline for (hooks) |h| try std.testing.expect(@intFromPtr(h) != 0);
    try std.testing.expect(native.takes_drafter);
    for ([_]anyerror{ error.UnqualifiedLlamaCheckpoint, error.UnsupportedLlamaPrecision, error.UnexpectedLlamaTensor, error.NotDFlash2, error.DFlash2TargetMismatch }) |e|
        try std.testing.expect(native.explain(null, e) != null);
}
