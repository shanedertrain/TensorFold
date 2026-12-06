//! incoai/Qwen3.8-Flash-Next-DFlash2's config.json: the one shape this drafter port runs, every other refused by field.
const std = @import("std");

/// The target layers whose completed outputs (the mean of the 4 hyper-connection streams) the drafter reads.
pub const taps = [5]u32{ 5, 15, 25, 35, 45 };

/// The published drafter's shape; `parse` refuses any config that differs.
pub const Config = struct {
    hidden: u32 = 2560,
    intermediate: u32 = 7680,
    layers: u32 = 5,
    heads: u32 = 32,
    kv_heads: u32 = 8,
    head_dim: u32 = 128,
    vocab: u32 = 248320,
    target_layers: u32 = 48,
    block: u32 = 8,
    mask: u32 = 248077,
    window: u32 = 2048,
    group: u32 = 16,
    conv: u32 = 2,
    rank: u32 = 256,
    topk: u32 = 16,
    eps: f32 = 1e-6,
    theta: f32 = 10000,

    /// A row of taps: the five layers' hidden rows side by side.
    pub fn tapWidth(c: Config) u32 {
        return @as(u32, taps.len) * c.hidden;
    }
};

pub const Refusal = error{ FlashNextDFlash2Schema, FlashNextDFlash2Shape, FlashNextDFlash2Taps, FlashNextDFlash2Attention };

fn object(v: ?std.json.Value) Refusal!std.json.ObjectMap {
    const x = v orelse return error.FlashNextDFlash2Schema;
    return if (x == .object) x.object else error.FlashNextDFlash2Schema;
}

fn integer(o: std.json.ObjectMap, name: []const u8) Refusal!u32 {
    const v = o.get(name) orelse return error.FlashNextDFlash2Schema;
    if (v != .integer or v.integer < 0 or v.integer > std.math.maxInt(u32)) return error.FlashNextDFlash2Schema;
    return @intCast(v.integer);
}

fn number(o: std.json.ObjectMap, name: []const u8) Refusal!f64 {
    const v = o.get(name) orelse return error.FlashNextDFlash2Schema;
    return switch (v) {
        .integer => |n| @floatFromInt(n),
        .float => |n| n,
        else => error.FlashNextDFlash2Schema,
    };
}

fn text(o: std.json.ObjectMap, name: []const u8, wanted: []const u8) Refusal!void {
    const v = o.get(name) orelse return error.FlashNextDFlash2Schema;
    if (v != .string or !std.mem.eql(u8, v.string, wanted)) return error.FlashNextDFlash2Schema;
}

/// The drafter's config.json text as the published Flash Next DFlash2, or the refusal naming what differs.
pub fn parse(gpa: std.mem.Allocator, raw: []const u8) !Config {
    const p = try std.json.parseFromSlice(std.json.Value, gpa, raw, .{});
    defer p.deinit();
    const o = try object(p.value);
    const d = try object(o.get("dflash_config"));
    const arch = o.get("architectures") orelse return error.FlashNextDFlash2Schema;
    if (arch != .array or arch.array.items.len != 1 or arch.array.items[0] != .string or !std.mem.eql(u8, arch.array.items[0].string, "DFlash2DraftModel")) return error.FlashNextDFlash2Schema;
    try text(o, "model_type", "qwen3");
    try text(o, "hidden_act", "silu");
    const causal = o.get("is_causal") orelse return error.FlashNextDFlash2Schema;
    if (causal != .bool or causal.bool) return error.FlashNextDFlash2Attention;
    const rope = try object(o.get("rope_parameters"));
    try text(rope, "rope_type", "default");
    if (o.get("rope_scaling")) |v| if (v != .null) return error.FlashNextDFlash2Attention;
    const c = Config{
        .hidden = try integer(o, "hidden_size"),
        .intermediate = try integer(o, "intermediate_size"),
        .layers = try integer(o, "num_hidden_layers"),
        .heads = try integer(o, "num_attention_heads"),
        .kv_heads = try integer(o, "num_key_value_heads"),
        .head_dim = try integer(o, "head_dim"),
        .vocab = try integer(o, "vocab_size"),
        .target_layers = try integer(o, "num_target_layers"),
        .block = try integer(d, "block_size"),
        .mask = try integer(d, "mask_token_id"),
        .window = try integer(o, "sliding_window"),
        .group = try integer(d, "conv_group_size"),
        .conv = try integer(d, "conv_kernel_size"),
        .rank = try integer(d, "selector_rank"),
        .topk = try integer(d, "selector_top_k"),
        .eps = @floatCast(try number(o, "rms_norm_eps")),
        .theta = @floatCast(try number(rope, "rope_theta")),
    };
    const ids = d.get("target_layer_ids") orelse return error.FlashNextDFlash2Schema;
    if (ids != .array or ids.array.items.len != taps.len) return error.FlashNextDFlash2Taps;
    for (ids.array.items, taps) |v, want| if (v != .integer or v.integer != want) return error.FlashNextDFlash2Taps;
    const types = o.get("layer_types") orelse return error.FlashNextDFlash2Schema;
    if (types != .array or types.array.items.len != c.layers) return error.FlashNextDFlash2Schema;
    for (types.array.items) |v| if (v != .string or !std.mem.eql(u8, v.string, "sliding_attention")) return error.FlashNextDFlash2Attention;
    if (!std.meta.eql(c, Config{})) return error.FlashNextDFlash2Shape;
    return c;
}

const fixture =
    \\{"architectures":["DFlash2DraftModel"],"attention_bias":false,"attention_dropout":0.0,"bos_token_id":248044,
    \\"dflash_config":{"block_size":8,"conv_group_size":16,"conv_kernel_size":2,"mask_token_id":248077,
    \\"selector_rank":256,"selector_top_k":16,"target_layer_ids":[5,15,25,35,45]},"dtype":"bfloat16",
    \\"eos_token_id":248044,"head_dim":128,"hidden_act":"silu","hidden_size":2560,"initializer_range":0.02,
    \\"intermediate_size":7680,"is_causal":false,"layer_types":["sliding_attention","sliding_attention",
    \\"sliding_attention","sliding_attention","sliding_attention"],"max_position_embeddings":262144,
    \\"max_window_layers":5,"model_type":"qwen3","num_attention_heads":32,"num_hidden_layers":5,
    \\"num_key_value_heads":8,"num_target_layers":48,"pad_token_id":null,"rms_norm_eps":1e-06,
    \\"rope_parameters":{"rope_theta":10000,"rope_type":"default"},"sliding_window":2048,
    \\"tie_word_embeddings":false,"transformers_version":"5.12.1","use_cache":false,"use_sliding_window":true,
    \\"vocab_size":248320}
;

test "the published Flash Next DFlash2 config reads as the one supported shape" {
    const c = try parse(std.testing.allocator, fixture);
    try std.testing.expectEqualDeep(Config{}, c);
    try std.testing.expectEqual(@as(u32, 12800), c.tapWidth());
}

test "another tap list, a causal reading or another shape is refused by what differs" {
    const a = std.testing.allocator;
    const shifted = try std.mem.replaceOwned(u8, a, fixture, "[5,15,25,35,45]", "[5,14,24,33,42]");
    defer a.free(shifted);
    try std.testing.expectError(error.FlashNextDFlash2Taps, parse(a, shifted));
    const causal = try std.mem.replaceOwned(u8, a, fixture, "\"is_causal\":false", "\"is_causal\":true");
    defer a.free(causal);
    try std.testing.expectError(error.FlashNextDFlash2Attention, parse(a, causal));
    const wide = try std.mem.replaceOwned(u8, a, fixture, "\"hidden_size\":2560", "\"hidden_size\":4096");
    defer a.free(wide);
    try std.testing.expectError(error.FlashNextDFlash2Shape, parse(a, wide));
    const vocab = try std.mem.replaceOwned(u8, a, fixture, "\"vocab_size\":248320", "\"vocab_size\":154880");
    defer a.free(vocab);
    try std.testing.expectError(error.FlashNextDFlash2Shape, parse(a, vocab));
}
