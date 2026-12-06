//! The checkpoint's config.json against what the CUDA path is built for: another shape or setting is refused at load.

const std = @import("std");
const wt = @import("cuda_prompt_wt.zig");
const gdn = @import("cuda_gdn.zig");
const widths = @import("cuda_widths.zig");

/// One config field and the value the kernels and buffers assume.
const Want = struct { name: []const u8, value: i64 };

/// The text config's shapes the CUDA path's constants hold.
const shapes = [_]Want{
    .{ .name = "hidden_size", .value = wt.dims },
    .{ .name = "num_hidden_layers", .value = wt.layers_n },
    .{ .name = "full_attention_interval", .value = 4 },
    .{ .name = "vocab_size", .value = wt.vocab },
    .{ .name = "num_attention_heads", .value = wt.q_heads },
    .{ .name = "num_key_value_heads", .value = wt.kv_heads },
    .{ .name = "head_dim", .value = wt.head_dim },
    .{ .name = "num_experts", .value = wt.experts_n },
    .{ .name = "moe_intermediate_size", .value = wt.moe_w },
    .{ .name = "hc_count", .value = wt.streams },
    .{ .name = "hc_lowrank", .value = wt.low },
    .{ .name = "linear_num_key_heads", .value = gdn.nk },
    .{ .name = "linear_num_value_heads", .value = gdn.nv },
    .{ .name = "linear_key_head_dim", .value = gdn.dk },
    .{ .name = "linear_value_head_dim", .value = gdn.dv },
    .{ .name = "linear_conv_kernel_dim", .value = gdn.taps },
    .{ .name = "indexer_n_heads", .value = wt.index_heads },
    .{ .name = "indexer_head_dim", .value = wt.index_dim },
    .{ .name = "indexer_compress_ratio", .value = wt.index_ratio },
    .{ .name = "mtp_num_hidden_layers", .value = 1 },
};

/// RoPE's base: Scratch.inv's 10,000,000 (the Python engine's default when the config names none).
pub const rope_theta: f64 = 10_000_000;
/// The rotated share of a head: 64 of 256 features, `wt.half` pairs.
pub const partial_rotary: f64 = @as(f64, @floatFromInt(2 * wt.half)) / @as(f64, @floatFromInt(wt.head_dim));

/// Settings the kernels fix, absent meaning the value they assume: a whole number, a float, a word or a flag.
const Fixed = struct { name: []const u8, value: union(enum) { int: i64, float: f64, word: []const u8, flag: bool } };

/// The text config's semantic settings the evaluation hard-codes (norms, gates, activations, layer roles, n-grams).
const fixed = [_]Fixed{
    .{ .name = "output_gate_type", .value = .{ .word = "sigmoid" } },
    .{ .name = "hidden_act", .value = .{ .word = "silu" } },
    .{ .name = "attention_bias", .value = .{ .flag = false } },
    .{ .name = "attn_output_gate", .value = .{ .flag = true } },
    .{ .name = "norm_topk_prob", .value = .{ .flag = true } },
    .{ .name = "mamba_ssm_dtype", .value = .{ .word = "float32" } },
    .{ .name = "tie_word_embeddings", .value = .{ .flag = false } },
    .{ .name = "mtp_use_dedicated_embeddings", .value = .{ .flag = false } },
    .{ .name = "indexer_budget", .value = .{ .int = wt.index_top * wt.index_ratio } },
    .{ .name = "indexer_kv_heads", .value = .{ .int = 1 } },
    .{ .name = "ple_embed_dim", .value = .{ .int = wt.dims } },
    .{ .name = "ple_conv_kernel_size", .value = .{ .int = 4 } },
    .{ .name = "ngram_size", .value = .{ .int = 3 } },
};

fn int(o: std.json.ObjectMap, name: []const u8) ?i64 {
    const v = o.get(name) orelse return null;
    return if (v == .integer) v.integer else null;
}

pub fn float(v: std.json.Value) ?f64 {
    return switch (v) {
        .integer => |i| @floatFromInt(i),
        .float => |f| f,
        else => null,
    };
}

pub fn object(o: std.json.ObjectMap, name: []const u8) ?std.json.ObjectMap {
    const v = o.get(name) orelse return null;
    return if (v == .object) v.object else null;
}

/// A value present and not null.
fn given(o: std.json.ObjectMap, name: []const u8) ?std.json.Value {
    const v = o.get(name) orelse return null;
    return if (v == .null) null else v;
}

fn holds(v: std.json.Value, want: @FieldType(Fixed, "value")) bool {
    return switch (want) {
        .int => |i| v == .integer and v.integer == i,
        .float => |f| float(v) == f,
        .word => |w| v == .string and std.mem.eql(u8, v.string, w),
        .flag => |b| v == .bool and v.bool == b,
    };
}

/// The first config value that differs from what the CUDA path serves, or null when every one matches.
pub fn mismatch(text: std.json.ObjectMap, quant: ?std.json.ObjectMap) ?[]const u8 {
    const q = quant orelse return "quantization";
    if (int(q, "bits") != 4) return "quantization.bits";
    if (int(q, "group_size") != 32) return "quantization.group_size";
    if (q.get("mode")) |m| if (m != .string or !std.mem.eql(u8, m.string, "affine")) return "quantization.mode";
    if (geometry(text)) |field| return field;
    // the MLX path's experts and captured kernels route top-10 with a 640-wide shared expert only
    return if (widthsOf(text).widths.isDefault()) null else "num_experts_per_tok";
}

/// The routing and shared widths `text` names: a supported shape, or the field whose value has none.
pub fn widthsOf(text: std.json.ObjectMap) widths.Selected {
    return widths.select(int(text, "num_experts_per_tok"), int(text, "shared_expert_intermediate_size"), int(text, learned_key) orelse 0);
}

pub fn geometry(text: std.json.ObjectMap) ?[]const u8 {
    // a folder Living Weights taught widens the shared expert by its pocket (a whole number of groups, 128 at most)
    const learned = int(text, learned_key) orelse 0;
    if (!widths.learnedOk(learned)) return learned_key;
    for (shapes) |w| if (int(text, w.name) != w.value) return w.name;
    switch (widthsOf(text)) {
        .field => |field| return field,
        .widths => {},
    }
    return semantics(text);
}

/// The weights' format: MLX affine, ModelOpt, TFQ3, or a FITQ folder (its model.fitq says).
pub const Mode = enum { affine, modelopt, tfq3, fitq };

fn tfq3Mismatch(text: std.json.ObjectMap, quant: ?std.json.ObjectMap) ?[]const u8 {
    if (quant) |q| {
        const bits = int(q, "bits") orelse return "quantization.bits";
        if (bits != 4 and bits != 8) return "quantization.bits";
        if (int(q, "group_size") != 32) return "quantization.group_size";
        if (q.get("mode")) |m| if (m != .string or !std.mem.eql(u8, m.string, "affine")) return "quantization.mode";
    }
    return geometry(text);
}

/// A FITQ folder serves on one rank or split over two (tensor split at load); more ranks are refused before a load.
pub fn serves(m: Mode, ranks: usize) !void {
    switch (m) {
        .affine, .modelopt => {},
        .tfq3 => if (ranks != 1) return error.UnsupportedQuantization,
        .fitq => if (ranks != 1 and ranks != 2) return error.FlashNextRanksOverTwo,
    }
}

pub fn projection(q: std.json.ObjectMap, name: []const u8, algo: []const u8, group: i64) bool {
    const p = object(q, name) orelse return false;
    return holds(p.get("quant_algo") orelse return false, .{ .word = algo }) and int(p, "group_size") == group;
}

pub fn modeloptMismatch(text: std.json.ObjectMap, quant: std.json.ObjectMap) ?[]const u8 {
    if (!holds(quant.get("quant_method") orelse return "quantization_config.quant_method", .{ .word = "modelopt" })) return "quantization_config.quant_method";
    if (!holds(quant.get("quant_algo") orelse return "quantization_config.quant_algo", .{ .word = "MIXED_PRECISION" })) return "quantization_config.quant_algo";
    if (given(quant, "kv_cache_quant_algo") != null) return "quantization_config.kv_cache_quant_algo";
    if (geometry(text)) |field| return field;
    const entries = object(quant, "quantized_layers") orelse return "quantization_config.quantized_layers";
    var buf: [256]u8 = undefined;
    for (0..wt.layers_n) |layer| {
        const routed = std.fmt.bufPrint(&buf, "model.language_model.layers.{d}.mlp.experts", .{layer}) catch unreachable;
        if (!projection(entries, routed, "NVFP4", 16)) return "quantization_config.routed_experts";
        const p = object(entries, routed).?;
        if (given(p, "weight_scale_encoding")) |encoding| if (!holds(encoding, .{ .word = "csf" })) return "quantization_config.weight_scale_encoding";
        // each projection MXFP8/32 (FP4-Local) or unlisted (BF16, NVIDIA's NVFP4); a stitched group one or the other
        for ([_][]const u8{ "gate_proj", "up_proj", "down_proj" }) |part| {
            if (declared(entries, layer, "mlp.shared_expert", &.{part}) == null) return "quantization_config.shared_expert";
        }
        const linear = wt.linearLayer(layer);
        const prefix = if (linear) "linear_attn" else "self_attn";
        const stitched: []const []const u8 = if (linear) &.{ "in_proj_qkv", "in_proj_z", "in_proj_b", "in_proj_a" } else &.{ "q_proj", "k_proj", "v_proj", "indexer.index_qk_proj" };
        if (declared(entries, layer, prefix, stitched) == null) return "quantization_config.attention_projection";
        if (declared(entries, layer, prefix, &.{if (linear) "out_proj" else "o_proj"}) == null) return "quantization_config.attention_projection";
    }
    return null;
}

/// One loaded projection's parts: all MXFP8/32, or none listed (BF16); null when mixed or another format.
pub fn declared(entries: std.json.ObjectMap, layer: usize, prefix: []const u8, parts: []const []const u8) ?enum { mxfp8, bf16 } {
    var listed: usize = 0;
    var buf: [256]u8 = undefined;
    for (parts) |part| {
        const name = std.fmt.bufPrint(&buf, "model.language_model.layers.{d}.{s}.{s}", .{ layer, prefix, part }) catch unreachable;
        if (entries.get(name) == null) continue;
        if (!projection(entries, name, "MXFP8", 32)) return null;
        listed += 1;
    }
    return if (listed == 0) .bf16 else if (listed == parts.len) .mxfp8 else null;
}

/// The neurons a Living Weights pocket adds to each shared expert: cuda_widths.zig owns the limits and the name.
const learned_key = widths.learned_key;

/// The first semantic setting the kernels would ignore: eps, RoPE, gates, activations, layer roles, the head's layer.
pub fn semantics(text: std.json.ObjectMap) ?[]const u8 {
    const eps = float(given(text, "rms_norm_eps") orelse return "rms_norm_eps") orelse return "rms_norm_eps";
    if (@as(f32, @floatCast(eps)) != wt.eps) return "rms_norm_eps"; // the kernels take eps as fp32
    for (fixed) |f| if (given(text, f.name)) |v| if (!holds(v, f.value)) return f.name;
    if (rope(text)) |field| return field;
    if (given(text, "layer_types")) |v| {
        if (v != .array or v.array.items.len != wt.layers_n) return "layer_types";
        for (v.array.items, 0..) |kind, i| {
            const want = if (wt.linearLayer(i)) "linear_attention" else "full_attention";
            if (!holds(kind, .{ .word = want })) return "layer_types";
        }
    }
    const ple = given(text, "ple_layer_ids") orelse return "ple_layer_ids";
    if (ple != .array or ple.array.items.len != 1 or !holds(ple.array.items[0], .{ .int = wt.ple_layer + 1 })) return "ple_layer_ids";
    if (object(text, "mtp")) |m| {
        if (given(m, "rope_theta")) |v| if (float(v) != rope_theta) return "mtp.rope_theta";
        if (given(m, "num_hidden_layers")) |v| if (!holds(v, .{ .int = 1 })) return "mtp.num_hidden_layers";
        if (given(m, "layer_types")) |v| {
            if (v != .array or v.array.items.len != 1 or !holds(v.array.items[0], .{ .word = "full_attention" })) return "mtp.layer_types";
        }
    }
    return null;
}

/// RoPE as the kernels apply it: base 10,000,000 on 64 of 256 features, no scaling (text positions only).
fn rope(text: std.json.ObjectMap) ?[]const u8 {
    if (given(text, "rope_scaling") != null) return "rope_scaling";
    const params = object(text, "rope_parameters");
    const theta = (if (params) |p| given(p, "rope_theta") else null) orelse given(text, "rope_theta");
    if (theta) |v| if (float(v) != rope_theta) return "rope_theta";
    const partial = (if (params) |p| given(p, "partial_rotary_factor") else null) orelse given(text, "partial_rotary_factor");
    if (partial) |v| if (float(v) != partial_rotary) return "partial_rotary_factor";
    const p = params orelse return null;
    for ([_][]const u8{ "rope_type", "type" }) |name| if (given(p, name)) |v| if (!holds(v, .{ .word = "default" })) return "rope_parameters.rope_type";
    if (given(p, "factor")) |v| if (float(v) != 1) return "rope_parameters.factor";
    return null;
}

/// Reads `dir`/config.json; error.UnsupportedCheckpoint names the field in a log line when one differs.
pub fn check(gpa: std.mem.Allocator, io: std.Io, dir: []const u8) !void {
    _ = try read(gpa, io, dir);
}

pub fn mode(gpa: std.mem.Allocator, io: std.Io, dir: []const u8) !Mode {
    return (try read(gpa, io, dir)).mode;
}

/// What a checked config.json selects: the quantization's mode and the routing and shared widths.
pub const Checked = struct { mode: Mode, widths: widths.Widths };

pub fn read(gpa: std.mem.Allocator, io: std.Io, dir: []const u8) !Checked {
    const parsed = try parse(gpa, io, dir);
    defer parsed.deinit();
    if (parsed.value != .object) return error.UnsupportedCheckpoint;
    const root = parsed.value.object;
    const text = textOf(root);
    const is_fitq = try @import("core").fitq.present(io, dir);
    const is_tfq3 = !is_fitq and @import("cuda_tfq3.zig").isTfq3(gpa, io, dir);
    const got = selectWith(root, is_fitq, is_tfq3);
    if (got.field == null) return .{ .mode = got.mode, .widths = widthsOf(text).widths };
    std.log.err("flashnext: config.json's {s} differs from the supported Flash Next CUDA layout", .{got.field.?});
    return error.UnsupportedCheckpoint;
}

pub const Selected = struct { mode: Mode, field: ?[]const u8 };

/// The folder's mode and the first config field the CUDA path does not serve; a FITQ folder refuses a quantization key.
pub fn select(root: std.json.ObjectMap, fitq: bool) Selected {
    return selectWith(root, fitq, false);
}

fn selectWith(root: std.json.ObjectMap, fitq: bool, is_tfq3: bool) Selected {
    const text = textOf(root);
    const quant = if (root.get("quantization")) |v| (if (v == .object) v.object else null) else null;
    const qc = object(root, "quantization_config");
    const selected: Mode = if (fitq) .fitq else if (is_tfq3) .tfq3 else if (quant != null) .affine else .modelopt;
    var field = switch (selected) {
        .tfq3 => tfq3Mismatch(text, quant),
        .affine => mismatch(text, quant),
        .modelopt => if (qc) |q| modeloptMismatch(text, q) else "quantization",
        .fitq => if (root.get("quantization") != null) "quantization" else if (root.get("quantization_config") != null) "quantization_config" else geometry(text),
    };
    if (field == null) if (given(root, "tie_word_embeddings")) |v| if (!holds(v, .{ .flag = false })) {
        field = "tie_word_embeddings";
    };
    return .{ .mode = selected, .field = field };
}

/// The routing and shared widths `dir`/config.json selects; a width outside the supported list is refused by name.
pub fn widthsIn(gpa: std.mem.Allocator, io: std.Io, dir: []const u8) !widths.Widths {
    const parsed = try parse(gpa, io, dir);
    defer parsed.deinit();
    switch (widthsOf(textOf(parsed.value.object))) {
        .widths => |w| return w,
        .field => |field| {
            std.log.err("flashnext: config.json's {s} differs from the supported Flash Next CUDA layout", .{field});
            return error.UnsupportedCheckpoint;
        },
    }
}

fn parse(gpa: std.mem.Allocator, io: std.Io, dir: []const u8) !std.json.Parsed(std.json.Value) {
    const path = try std.fs.path.join(gpa, &.{ dir, "config.json" });
    defer gpa.free(path);
    const bytes = try std.Io.Dir.cwd().readFileAlloc(io, path, gpa, .limited(1 << 24));
    defer gpa.free(bytes);
    const parsed = try std.json.parseFromSlice(std.json.Value, gpa, bytes, .{});
    if (parsed.value != .object) {
        parsed.deinit();
        return error.UnsupportedCheckpoint;
    }
    return parsed;
}

pub fn textOf(root: std.json.ObjectMap) std.json.ObjectMap {
    return if (root.get("text_config")) |v| (if (v == .object) v.object else root) else root;
}

/// The served config's text fields, as the checked-in checkpoint has them (a test's base to change one at a time).
pub fn served(gpa: std.mem.Allocator, text: *std.json.ObjectMap, rope_params: *std.json.ObjectMap, mtp: *std.json.ObjectMap, kinds: *std.json.Array, ple: *std.json.Array) !void {
    for (shapes) |w| try text.put(gpa, w.name, .{ .integer = w.value });
    try text.put(gpa, "num_experts_per_tok", .{ .integer = @intCast(widths.default.top_k) });
    try text.put(gpa, "shared_expert_intermediate_size", .{ .integer = @intCast(widths.default.shared) });
    try text.put(gpa, "rms_norm_eps", .{ .float = 1e-06 });
    try text.put(gpa, "output_gate_type", .{ .string = "sigmoid" });
    try text.put(gpa, "hidden_act", .{ .string = "silu" });
    try text.put(gpa, "attention_bias", .{ .bool = false });
    try text.put(gpa, "partial_rotary_factor", .{ .float = 0.25 });
    try text.put(gpa, "indexer_budget", .{ .integer = 2048 });
    try text.put(gpa, "ple_conv_kernel_size", .{ .integer = 4 });
    try text.put(gpa, "ngram_size", .{ .integer = 3 });
    for (0..wt.layers_n) |i| try kinds.append(.{ .string = if (wt.linearLayer(i)) "linear_attention" else "full_attention" });
    try text.put(gpa, "layer_types", .{ .array = kinds.* });
    try ple.append(.{ .integer = 2 });
    try text.put(gpa, "ple_layer_ids", .{ .array = ple.* });
    try rope_params.put(gpa, "rope_theta", .{ .integer = 10_000_000 });
    try rope_params.put(gpa, "partial_rotary_factor", .{ .float = 0.25 });
    try rope_params.put(gpa, "type", .{ .string = "default" });
    try text.put(gpa, "rope_parameters", .{ .object = rope_params.* });
    try mtp.put(gpa, "rope_theta", .{ .integer = 10_000_000 });
    try text.put(gpa, "mtp", .{ .object = mtp.* });
}


test {
    _ = @import("cuda_config_test.zig");
}
