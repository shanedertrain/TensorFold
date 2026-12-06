//! DFlash2 drafter configuration for Llama (ProCreations/Nanbeige4.3-33B-DFlash2), shared by CUDA and Metal.
const std = @import("std");
const cfg = @import("config.zig");

pub const max_taps = 8;
pub const max_layers = 8;
pub const max_top_k = 32;
pub const max_group = 8;

pub const Error = error{
    NotDFlash2,
    BadDFlash2Config,
    UnsupportedDFlash2Shape,
    DFlash2TargetMismatch,
} || std.json.ParseError(std.json.Scanner);

pub const Config = struct {
    hidden: usize,
    intermediate: usize,
    layers: usize,
    heads: usize,
    kv_heads: usize,
    head_dim: usize,
    vocab: usize,
    eps: f32,
    theta: f64,
    block: usize,
    mask_id: u32,
    conv_k: usize,
    conv_g: usize,
    sel_rank: usize,
    sel_top_k: usize,
    out_mult: f32,
    softcap: f32,
    window: usize, // 0: full attention over the absorbed context
    context: usize,
    taps: [max_taps]u32 = @splat(0),
    tap_count: usize = 0,
    eos: [cfg.max_eos]u32 = @splat(0),
    eos_count: usize = 0,

    pub fn tapList(c: *const Config) []const u32 {
        return c.taps[0..c.tap_count];
    }

    pub fn queryWidth(c: Config) usize {
        return c.heads * c.head_dim;
    }

    pub fn kvWidth(c: Config) usize {
        return c.kv_heads * c.head_dim;
    }

    pub fn group(c: Config) usize {
        return c.heads / c.kv_heads;
    }

    pub fn convGroups(c: Config) usize {
        return c.hidden / c.conv_g;
    }

    pub fn convProjWidth(c: Config) usize {
        return 2 * c.conv_k * c.convGroups();
    }

    pub fn scale(c: Config) f32 {
        return 1.0 / @sqrt(@as(f32, @floatFromInt(c.head_dim)));
    }

    /// NeoX RoPE inverse frequencies [head_dim / 2] in fp32: 1 / theta^(2i / head_dim).
    pub fn inverseFrequencies(c: Config, out: []f32) void {
        for (out, 0..) |*f, i| {
            const e: f64 = @as(f64, @floatFromInt(2 * i)) / @as(f64, @floatFromInt(c.head_dim));
            f.* = @floatCast(1.0 / std.math.pow(f64, c.theta, e));
        }
    }

    /// Check that this drafter matches a served Llama target's geometry and vocabulary.
    pub fn admitTarget(c: *const Config, hidden: usize, vocab: usize, target_layers: usize) Error!void {
        if (c.hidden != hidden or c.vocab != vocab or c.mask_id >= vocab) return error.DFlash2TargetMismatch;
        for (c.tapList()) |t| if (t >= target_layers) return error.DFlash2TargetMismatch;
    }

    /// Read and parse `dir/config.json`.
    pub fn read(gpa: std.mem.Allocator, io: std.Io, dir: []const u8) !Config {
        const path = try std.fs.path.join(gpa, &.{ dir, "config.json" });
        defer gpa.free(path);
        const bytes = try std.Io.Dir.cwd().readFileAlloc(io, path, gpa, .limited(1 << 20));
        defer gpa.free(bytes);
        return parse(gpa, bytes);
    }

    /// Parse a DFlash2DraftModel config.json, refusing unsupported shapes or flags by name.
    pub fn parse(gpa: std.mem.Allocator, bytes: []const u8) Error!Config {
        const parsed = try std.json.parseFromSlice(std.json.Value, gpa, bytes, .{});
        defer parsed.deinit();
        const top = if (parsed.value == .object) parsed.value.object else return error.BadDFlash2Config;
        if (!hasArch(top, "DFlash2DraftModel")) return error.NotDFlash2;
        const df: ?std.json.ObjectMap = if (top.get("dflash_config")) |v| (if (v == .object) v.object else return error.BadDFlash2Config) else null;
        if (isTrue(top, "attention_bias")) return error.UnsupportedDFlash2Shape;
        if (top.get("hidden_act")) |a| if (!isStr(a, "silu")) return error.UnsupportedDFlash2Shape;
        if (top.get("is_causal")) |v| if (v != .bool or v.bool) return error.UnsupportedDFlash2Shape;
        if (pickNum(df, top, "input_embedding_scale", 1.0) != 1.0) return error.UnsupportedDFlash2Shape;
        if (pickInt(df, top, "tap_shift") orelse 0 != 0) return error.UnsupportedDFlash2Shape;

        const layers = try reqPos(top, "num_hidden_layers");
        const hidden = try reqPos(top, "hidden_size");
        const inter = try reqPos(top, "intermediate_size");
        const heads = try reqPos(top, "num_attention_heads");
        const kv_heads = try reqPos(top, "num_key_value_heads");
        const head_dim = try reqPos(top, "head_dim");
        const vocab = try reqPos(top, "vocab_size");
        const eps: f32 = @floatCast(try reqNum(top, "rms_norm_eps"));
        const theta = try parseTheta(top);
        const block = try reqPick(df, top, "block_size");
        const mask_raw = pickInt(df, top, "mask_token_id") orelse return error.BadDFlash2Config;
        if (mask_raw < 0 or mask_raw >= vocab) return error.BadDFlash2Config;
        const conv_k = pickPos(df, top, "conv_kernel_size") orelse 2;
        const conv_g = pickPos(df, top, "conv_group_size") orelse 16;
        const sel_rank = try reqPick(df, top, "selector_rank");
        const sel_top_k = try reqPick(df, top, "selector_top_k");
        const out_mult: f32 = @floatCast(pickNum(df, top, "output_multiplier", 1.0));
        const softcap: f32 = @floatCast(pickNum(df, top, "final_logit_softcapping", 0.0));
        const context = optPos(top, "max_position_embeddings") orelse 524288;
        const window = try parseWindow(top, layers);

        var c: Config = .{
            .hidden = hidden,
            .intermediate = inter,
            .layers = layers,
            .heads = heads,
            .kv_heads = kv_heads,
            .head_dim = head_dim,
            .vocab = vocab,
            .eps = eps,
            .theta = theta,
            .block = block,
            .mask_id = @intCast(mask_raw),
            .conv_k = conv_k,
            .conv_g = conv_g,
            .sel_rank = sel_rank,
            .sel_top_k = sel_top_k,
            .out_mult = out_mult,
            .softcap = softcap,
            .window = window,
            .context = context,
        };
        const ids = (if (df) |d| d.get("target_layer_ids") else null) orelse top.get("target_layer_ids") orelse return error.BadDFlash2Config;
        if (ids != .array or ids.array.items.len == 0 or ids.array.items.len > max_taps) return error.BadDFlash2Config;
        for (ids.array.items, 0..) |v, i| {
            if (v != .integer or v.integer < 0) return error.BadDFlash2Config;
            c.taps[i] = @intCast(v.integer);
            if (i > 0 and c.taps[i] <= c.taps[i - 1]) return error.BadDFlash2Config;
        }
        c.tap_count = ids.array.items.len;
        if (top.get("eos_token_id")) |ev| try parseEos(ev, &c);
        if (c.layers == 0 or c.layers > max_layers) return error.UnsupportedDFlash2Shape;
        if (c.head_dim != cfg.head_dim) return error.UnsupportedDFlash2Shape;
        if (c.heads % c.kv_heads != 0 or c.group() > max_group) return error.UnsupportedDFlash2Shape;
        if (c.block < 2 or c.block > 16 or c.conv_k != 2) return error.UnsupportedDFlash2Shape;
        if (c.conv_g == 0 or c.hidden % c.conv_g != 0) return error.UnsupportedDFlash2Shape;
        if (c.hidden % 128 != 0 or c.intermediate % 128 != 0) return error.UnsupportedDFlash2Shape;
        if (c.sel_rank == 0 or c.sel_rank % 32 != 0 or c.sel_rank > 512) return error.UnsupportedDFlash2Shape;
        if (c.sel_top_k == 0 or c.sel_top_k > max_top_k) return error.UnsupportedDFlash2Shape;
        if (!(c.eps > 0) or !(c.theta > 0) or !(c.out_mult > 0) or c.softcap < 0) return error.BadDFlash2Config;
        return c;
    }

    /// Build a Llama-shaped Config summary (for Metal budget/refusal compatibility).
    pub fn asLlamaConfig(c: Config) cfg.Config {
        return .{
            .hidden = c.hidden,
            .intermediate = c.intermediate,
            .layers = c.layers,
            .heads = c.heads,
            .kv_heads = c.kv_heads,
            .vocab = c.vocab,
            .eps = c.eps,
            .theta = c.theta,
            .context = c.context,
            .weights = .bf16,
            .eos = c.eos,
            .eos_count = c.eos_count,
        };
    }
};

/// Fast check whether `dir/config.json` names a `DFlash2DraftModel` architecture.
pub fn isDFlash2(gpa: std.mem.Allocator, io: std.Io, dir: []const u8) !bool {
    const path = try std.fs.path.join(gpa, &.{ dir, "config.json" });
    defer gpa.free(path);
    const bytes = try std.Io.Dir.cwd().readFileAlloc(io, path, gpa, .limited(1 << 20));
    defer gpa.free(bytes);
    const parsed = std.json.parseFromSlice(std.json.Value, gpa, bytes, .{}) catch return false;
    defer parsed.deinit();
    if (parsed.value != .object) return false;
    return hasArch(parsed.value.object, "DFlash2DraftModel");
}

fn hasArch(top: std.json.ObjectMap, want: []const u8) bool {
    const a = top.get("architectures") orelse return false;
    if (a != .array or a.array.items.len == 0) return false;
    return isStr(a.array.items[0], want);
}

fn isStr(v: std.json.Value, want: []const u8) bool {
    return v == .string and std.mem.eql(u8, v.string, want);
}

fn isTrue(o: std.json.ObjectMap, k: []const u8) bool {
    const v = o.get(k) orelse return false;
    return v == .bool and v.bool;
}

fn numVal(v: std.json.Value) Error!f64 {
    return switch (v) {
        .integer => |i| @floatFromInt(i),
        .float => |f| f,
        else => error.BadDFlash2Config,
    };
}

fn reqNum(o: std.json.ObjectMap, k: []const u8) Error!f64 {
    return numVal(o.get(k) orelse return error.BadDFlash2Config);
}

fn optInt(o: std.json.ObjectMap, k: []const u8) ?i64 {
    const v = o.get(k) orelse return null;
    return if (v == .integer) v.integer else null;
}

fn optPos(o: std.json.ObjectMap, k: []const u8) ?usize {
    const v = optInt(o, k) orelse return null;
    return if (v > 0) @intCast(v) else null;
}

fn reqPos(o: std.json.ObjectMap, k: []const u8) Error!usize {
    return optPos(o, k) orelse error.BadDFlash2Config;
}

fn pickInt(df: ?std.json.ObjectMap, top: std.json.ObjectMap, k: []const u8) ?i64 {
    if (df) |d| if (optInt(d, k)) |v| return v;
    return optInt(top, k);
}

fn pickPos(df: ?std.json.ObjectMap, top: std.json.ObjectMap, k: []const u8) ?usize {
    const v = pickInt(df, top, k) orelse return null;
    return if (v > 0) @intCast(v) else null;
}

fn reqPick(df: ?std.json.ObjectMap, top: std.json.ObjectMap, k: []const u8) Error!usize {
    return pickPos(df, top, k) orelse error.BadDFlash2Config;
}

fn pickNum(df: ?std.json.ObjectMap, top: std.json.ObjectMap, k: []const u8, default: f64) f64 {
    if (df) |d| if (d.get(k)) |v| return numVal(v) catch default;
    if (top.get(k)) |v| return numVal(v) catch default;
    return default;
}

fn parseTheta(top: std.json.ObjectMap) Error!f64 {
    var theta: f64 = if (top.get("rope_theta")) |v| try numVal(v) else 0;
    if (top.get("rope_parameters")) |rp| if (rp == .object) {
        if (rp.object.get("rope_theta")) |v| theta = try numVal(v);
        if (rp.object.get("rope_type")) |rt| if (!isStr(rt, "default")) return error.UnsupportedDFlash2Shape;
    };
    return if (theta > 0) theta else 10000.0;
}

fn parseWindow(top: std.json.ObjectMap, layers: usize) Error!usize {
    const lt = top.get("layer_types") orelse return 0;
    if (lt != .array or lt.array.items.len != layers) return error.BadDFlash2Config;
    var all_full = true;
    var all_slide = true;
    for (lt.array.items) |it| {
        if (!isStr(it, "full_attention")) all_full = false;
        if (!isStr(it, "sliding_attention")) all_slide = false;
    }
    if (all_full) return 0;
    if (all_slide) return optPos(top, "sliding_window") orelse return error.BadDFlash2Config;
    return error.UnsupportedDFlash2Shape;
}

fn parseEos(v: std.json.Value, c: *Config) Error!void {
    switch (v) {
        .integer => |i| {
            if (i < 0 or i >= c.vocab or c.eos_count == c.eos.len) return error.BadDFlash2Config;
            c.eos[c.eos_count] = @intCast(i);
            c.eos_count += 1;
        },
        .array => |a| for (a.items) |x| try parseEos(x, c),
        else => return error.BadDFlash2Config,
    }
}

pub const nanbeige_fixture =
    \\{"architectures":["DFlash2DraftModel"],"attention_bias":false,"bos_token_id":166100,
    \\"dflash_config":{"block_size":8,"conv_group_size":16,"conv_kernel_size":2,"mask_token_id":0,
    \\"output_multiplier":1.0,"selector_rank":128,"selector_top_k":32,"target_layer_ids":[1,25,49]},
    \\"dtype":"bfloat16","eos_token_id":166101,"head_dim":128,"hidden_act":"silu","hidden_size":7168,
    \\"intermediate_size":8192,"is_causal":false,"layer_types":["full_attention","full_attention","full_attention"],
    \\"max_position_embeddings":524288,"model_type":"qwen3","num_attention_heads":28,"num_hidden_layers":3,
    \\"num_key_value_heads":4,"num_target_layers":52,"rms_norm_eps":1e-05,
    \\"rope_parameters":{"rope_theta":120000000.0,"rope_type":"default"},"sliding_window":null,
    \\"tie_word_embeddings":false,"use_sliding_window":false,"vocab_size":166912}
;

test "Nanbeige4.3-33B-DFlash2 config parses and admits Nanbeige4.3-33B target" {
    const c = try Config.parse(std.testing.allocator, nanbeige_fixture);
    try std.testing.expectEqual(@as(usize, 3), c.layers);
    try std.testing.expectEqual(@as(usize, 7168), c.hidden);
    try std.testing.expectEqual(@as(usize, 8192), c.intermediate);
    try std.testing.expectEqual(@as(usize, 28), c.heads);
    try std.testing.expectEqual(@as(usize, 4), c.kv_heads);
    try std.testing.expectEqual(@as(usize, 7), c.group());
    try std.testing.expectEqual(@as(usize, 8), c.block);
    try std.testing.expectEqual(@as(u32, 0), c.mask_id);
    try std.testing.expectEqual(@as(usize, 448), c.convGroups());
    try std.testing.expectEqual(@as(usize, 1792), c.convProjWidth());
    try std.testing.expectEqual(@as(usize, 128), c.sel_rank);
    try std.testing.expectEqual(@as(usize, 32), c.sel_top_k);
    try std.testing.expectEqual(@as(usize, 0), c.window);
    try std.testing.expectEqual(@as(f64, 120000000.0), c.theta);
    try std.testing.expectEqualSlices(u32, &.{ 1, 25, 49 }, c.tapList());
    try std.testing.expectEqualSlices(u32, &.{166101}, c.eos[0..c.eos_count]);
    try c.admitTarget(7168, 166912, 52);
    try std.testing.expectError(error.DFlash2TargetMismatch, c.admitTarget(4096, 166912, 52));
    try std.testing.expectError(error.DFlash2TargetMismatch, c.admitTarget(7168, 166912, 40));
}

test "DFlash2 config refuses non-DFlash2 and unsupported shapes by name" {
    const a = std.testing.allocator;
    const cases = .{
        .{ "\"DFlash2DraftModel\"", "\"LlamaForCausalLM\"", error.NotDFlash2 },
        .{ "\"is_causal\":false", "\"is_causal\":true", error.UnsupportedDFlash2Shape },
        .{ "\"selector_top_k\":32", "\"selector_top_k\":64", error.UnsupportedDFlash2Shape },
        .{ "\"head_dim\":128", "\"head_dim\":64", error.UnsupportedDFlash2Shape },
        .{ "[1,25,49]", "[25,1,49]", error.BadDFlash2Config },
        .{ "\"conv_kernel_size\":2", "\"conv_kernel_size\":3", error.UnsupportedDFlash2Shape },
    };
    inline for (cases) |k| {
        const s = try std.mem.replaceOwned(u8, a, nanbeige_fixture, k[0], k[1]);
        defer a.free(s);
        try std.testing.expectError(k[2], Config.parse(a, s));
    }
}
