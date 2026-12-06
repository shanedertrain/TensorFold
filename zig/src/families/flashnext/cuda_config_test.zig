//! Host tests for Flash-Next CUDA config admission and FITQ/ModelOpt selection.
const std = @import("std");
const cfg = @import("cuda_config.zig");
const wt = @import("cuda_prompt_wt.zig");
const Mode = cfg.Mode;
const select = cfg.select;
const serves = cfg.serves;
const served = cfg.served;
const geometry = cfg.geometry;
const projection = cfg.projection;
const modeloptMismatch = cfg.modeloptMismatch;
const declared = cfg.declared;
const widthsOf = cfg.widthsOf;
const float = cfg.float;
const object = cfg.object;
const mismatch = cfg.mismatch;
const widths = @import("cuda_widths.zig");
const semantics = @import("cuda_config.zig").semantics;
const widthsIn = cfg.widthsIn;
const learned_key = @import("cuda_widths.zig").learned_key;

test "the served shapes pass and a 6-bit checkpoint or another width is named" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const gpa = arena.allocator();
    var text: std.json.ObjectMap = .empty;
    var rope_params: std.json.ObjectMap = .empty;
    var mtp: std.json.ObjectMap = .empty;
    var kinds: std.json.Array = .init(gpa);
    var ple: std.json.Array = .init(gpa);
    try served(gpa, &text, &rope_params, &mtp, &kinds, &ple);
    var quant: std.json.ObjectMap = .empty;
    try quant.put(gpa, "bits", .{ .integer = 4 });
    try quant.put(gpa, "group_size", .{ .integer = 32 });
    try std.testing.expectEqual(@as(?[]const u8, null), mismatch(text, quant));
    try quant.put(gpa, "bits", .{ .integer = 6 });
    try std.testing.expectEqualStrings("quantization.bits", mismatch(text, quant).?);
    try quant.put(gpa, "bits", .{ .integer = 4 });
    try text.put(gpa, "hidden_size", .{ .integer = 4096 });
    try std.testing.expectEqualStrings("hidden_size", mismatch(text, quant).?);
    try std.testing.expectEqualStrings("quantization", mismatch(text, null).?);
}

test "a top-5 config with a 1280-wide shared expert selects that shape, and the MLX path refuses it by name" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const gpa = arena.allocator();
    var text: std.json.ObjectMap = .empty;
    var rope_params: std.json.ObjectMap = .empty;
    var mtp: std.json.ObjectMap = .empty;
    var kinds: std.json.Array = .init(gpa);
    var ple: std.json.Array = .init(gpa);
    try served(gpa, &text, &rope_params, &mtp, &kinds, &ple);
    try std.testing.expectEqual(widths.default, widthsOf(text).widths);
    try text.put(gpa, "num_experts_per_tok", .{ .integer = 5 });
    try text.put(gpa, "shared_expert_intermediate_size", .{ .integer = 1280 });
    try std.testing.expectEqual(@as(?[]const u8, null), geometry(text));
    try std.testing.expectEqual(widths.Widths{ .top_k = 5, .shared = 1280 }, widthsOf(text).widths);
    var quant: std.json.ObjectMap = .empty;
    try quant.put(gpa, "bits", .{ .integer = 4 });
    try quant.put(gpa, "group_size", .{ .integer = 32 });
    try std.testing.expectEqualStrings("num_experts_per_tok", mismatch(text, quant).?);
    try text.put(gpa, "shared_expert_intermediate_size", .{ .integer = 640 });
    try std.testing.expectEqualStrings("shared_expert_intermediate_size", geometry(text).?);
    try text.put(gpa, "num_experts_per_tok", .{ .integer = 8 });
    try std.testing.expectEqualStrings("num_experts_per_tok", geometry(text).?);
}

test "a taught folder's wider shared expert passes with its pocket's count, and not without it" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const gpa = arena.allocator();
    var text: std.json.ObjectMap = .empty;
    var rope_params: std.json.ObjectMap = .empty;
    var mtp: std.json.ObjectMap = .empty;
    var kinds: std.json.Array = .init(gpa);
    var ple: std.json.Array = .init(gpa);
    try served(gpa, &text, &rope_params, &mtp, &kinds, &ple);
    var quant: std.json.ObjectMap = .empty;
    try quant.put(gpa, "bits", .{ .integer = 4 });
    try quant.put(gpa, "group_size", .{ .integer = 32 });
    try text.put(gpa, "shared_expert_intermediate_size", .{ .integer = wt.moe_w + 64 });
    try std.testing.expectEqualStrings("shared_expert_intermediate_size", mismatch(text, quant).?);
    try text.put(gpa, learned_key, .{ .integer = 64 });
    try std.testing.expectEqual(@as(?[]const u8, null), mismatch(text, quant));
    try text.put(gpa, learned_key, .{ .integer = 40 });
    try std.testing.expectEqualStrings(learned_key, mismatch(text, quant).?);
}

test "the standalone width read takes a taught pocket count and its selection refuses the signed maximum" {
    const io = std.testing.io;
    const gpa = std.testing.allocator;
    // a folder taught 64 neurons: 704 shared rows, read from config.json as the standalone engine reads it
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const taught =
        \\{"text_config": {"num_experts_per_tok": 10, "shared_expert_intermediate_size": 704, "tensorfold_learned_neurons": 64}}
    ;
    try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = taught });
    const dir = try tmp.dir.realPathFileAlloc(io, ".", gpa);
    defer gpa.free(dir);
    try std.testing.expectEqual(widths.default, try widthsIn(gpa, io, dir));
    // the same fields with the signed maximum: the selection names the field rather than summing it into the width
    const parsed = try std.json.parseFromSlice(std.json.Value, gpa,
        \\{"num_experts_per_tok": 10, "shared_expert_intermediate_size": 640, "tensorfold_learned_neurons": 9223372036854775807}
    , .{});
    defer parsed.deinit();
    try std.testing.expectEqualStrings(learned_key, widthsOf(parsed.value.object).field);
}

test "a changed epsilon, RoPE, gate, activation or layer role is refused by name" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const gpa = arena.allocator();
    const Change = struct { field: []const u8, value: std.json.Value, refused: []const u8 };
    const changes = [_]Change{
        .{ .field = "rms_norm_eps", .value = .{ .float = 1e-5 }, .refused = "rms_norm_eps" },
        .{ .field = "output_gate_type", .value = .{ .string = "silu" }, .refused = "output_gate_type" },
        .{ .field = "hidden_act", .value = .{ .string = "gelu" }, .refused = "hidden_act" },
        .{ .field = "attention_bias", .value = .{ .bool = true }, .refused = "attention_bias" },
        .{ .field = "attn_output_gate", .value = .{ .bool = false }, .refused = "attn_output_gate" },
        .{ .field = "norm_topk_prob", .value = .{ .bool = false }, .refused = "norm_topk_prob" },
        .{ .field = "rope_scaling", .value = .{ .string = "yarn" }, .refused = "rope_scaling" },
        .{ .field = "indexer_budget", .value = .{ .integer = 4096 }, .refused = "indexer_budget" },
        .{ .field = "ngram_size", .value = .{ .integer = 4 }, .refused = "ngram_size" },
        .{ .field = "ple_layer_ids", .value = .{ .array = .init(gpa) }, .refused = "ple_layer_ids" },
        .{ .field = "layer_types", .value = .{ .array = .init(gpa) }, .refused = "layer_types" },
    };
    for (changes) |c| {
        var text: std.json.ObjectMap = .empty;
        var rope_params: std.json.ObjectMap = .empty;
        var mtp: std.json.ObjectMap = .empty;
        var kinds: std.json.Array = .init(gpa);
        var ple: std.json.Array = .init(gpa);
        try served(gpa, &text, &rope_params, &mtp, &kinds, &ple);
        try std.testing.expectEqual(@as(?[]const u8, null), semantics(text));
        try text.put(gpa, c.field, c.value);
        try std.testing.expectEqualStrings(c.refused, semantics(text) orelse "accepted");
    }
}

test "each layer's label is exactly the role the kernels run: a sliding or misspelt one is refused" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const gpa = arena.allocator();
    const full = 3; // the first full-attention layer
    try std.testing.expect(!wt.linearLayer(full) and wt.linearLayer(0));
    const Case = struct { layer: usize, label: []const u8 };
    const cases = [_]Case{
        .{ .layer = full, .label = "sliding_attention" },
        .{ .layer = full, .label = "attention" },
        .{ .layer = full, .label = "Full_Attention" },
        .{ .layer = wt.layers_n - 1, .label = "sliding_attention" },
        .{ .layer = 0, .label = "full_attention" },
        .{ .layer = 0, .label = "sliding_attention" },
    };
    for (cases) |c| {
        var text: std.json.ObjectMap = .empty;
        var rope_params: std.json.ObjectMap = .empty;
        var mtp: std.json.ObjectMap = .empty;
        var kinds: std.json.Array = .init(gpa);
        var ple: std.json.Array = .init(gpa);
        try served(gpa, &text, &rope_params, &mtp, &kinds, &ple);
        try std.testing.expectEqual(@as(?[]const u8, null), semantics(text));
        kinds.items[c.layer] = .{ .string = c.label };
        try text.put(gpa, "layer_types", .{ .array = kinds });
        try std.testing.expectEqualStrings("layer_types", semantics(text) orelse "accepted");
    }
}

test "RoPE's base and type inside rope_parameters, and the MTP layer's base, are checked too" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const gpa = arena.allocator();
    const Case = struct { in_mtp: bool, field: []const u8, value: std.json.Value, refused: []const u8 };
    const cases = [_]Case{
        .{ .in_mtp = false, .field = "rope_theta", .value = .{ .integer = 1_000_000 }, .refused = "rope_theta" },
        .{ .in_mtp = false, .field = "partial_rotary_factor", .value = .{ .float = 0.5 }, .refused = "partial_rotary_factor" },
        .{ .in_mtp = false, .field = "type", .value = .{ .string = "yarn" }, .refused = "rope_parameters.rope_type" },
        .{ .in_mtp = false, .field = "factor", .value = .{ .float = 4 }, .refused = "rope_parameters.factor" },
        .{ .in_mtp = true, .field = "rope_theta", .value = .{ .integer = 5_000_000 }, .refused = "mtp.rope_theta" },
        .{ .in_mtp = true, .field = "layer_types", .value = .{ .array = .init(gpa) }, .refused = "mtp.layer_types" },
    };
    for (cases) |c| {
        var text: std.json.ObjectMap = .empty;
        var rope_params: std.json.ObjectMap = .empty;
        var mtp: std.json.ObjectMap = .empty;
        var kinds: std.json.Array = .init(gpa);
        var ple: std.json.Array = .init(gpa);
        try served(gpa, &text, &rope_params, &mtp, &kinds, &ple);
        if (c.in_mtp) {
            try mtp.put(gpa, c.field, c.value);
            try text.put(gpa, "mtp", .{ .object = mtp });
        } else {
            try rope_params.put(gpa, c.field, c.value);
            try text.put(gpa, "rope_parameters", .{ .object = rope_params });
        }
        try std.testing.expectEqualStrings(c.refused, semantics(text) orelse "accepted");
    }
}

test "mixed precision requires every routed, shared and attention declaration and refuses altered formats" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var text: std.json.ObjectMap = .empty;
    var rope_params: std.json.ObjectMap = .empty;
    var mtp: std.json.ObjectMap = .empty;
    var kinds: std.json.Array = .init(a);
    var ple: std.json.Array = .init(a);
    try served(a, &text, &rope_params, &mtp, &kinds, &ple);
    var quant: std.json.ObjectMap = .empty;
    try quant.put(a, "quant_method", .{ .string = "modelopt" });
    try quant.put(a, "quant_algo", .{ .string = "MIXED_PRECISION" });
    var entries: std.json.ObjectMap = .empty;
    for (0..wt.layers_n) |layer| {
        const routed = try std.fmt.allocPrint(a, "model.language_model.layers.{d}.mlp.experts", .{layer});
        var nv: std.json.ObjectMap = .empty;
        try nv.put(a, "quant_algo", .{ .string = "NVFP4" });
        try nv.put(a, "group_size", .{ .integer = 16 });
        try nv.put(a, "weight_scale_encoding", .{ .string = "csf" });
        try entries.put(a, routed, .{ .object = nv });
        const prefix = if (wt.linearLayer(layer)) "linear_attn" else "self_attn";
        const parts: []const []const u8 = if (wt.linearLayer(layer)) &.{ "in_proj_qkv", "in_proj_z", "in_proj_b", "in_proj_a", "out_proj" } else &.{ "q_proj", "k_proj", "v_proj", "indexer.index_qk_proj", "o_proj" };
        for (parts) |part| try addMxfp8(a, &entries, layer, prefix, part);
        for ([_][]const u8{ "gate_proj", "up_proj", "down_proj" }) |part| try addMxfp8(a, &entries, layer, "mlp.shared_expert", part);
    }
    try quant.put(a, "quantized_layers", .{ .object = entries });
    try std.testing.expect(modeloptMismatch(text, quant) == null);
    const cases = [_]struct { name: []const u8, field: []const u8, value: std.json.Value, refused: []const u8 }{
        .{ .name = "model.language_model.layers.47.mlp.experts", .field = "group_size", .value = .{ .integer = 32 }, .refused = "quantization_config.routed_experts" },
        .{ .name = "model.language_model.layers.0.mlp.experts", .field = "weight_scale_encoding", .value = .{ .string = "other" }, .refused = "quantization_config.weight_scale_encoding" },
        .{ .name = "model.language_model.layers.17.mlp.shared_expert.down_proj", .field = "quant_algo", .value = .{ .string = "NVFP4" }, .refused = "quantization_config.shared_expert" },
        .{ .name = "model.language_model.layers.0.linear_attn.in_proj_b", .field = "group_size", .value = .{ .integer = 16 }, .refused = "quantization_config.attention_projection" },
        .{ .name = "model.language_model.layers.47.self_attn.indexer.index_qk_proj", .field = "quant_algo", .value = .{ .string = "FP8" }, .refused = "quantization_config.attention_projection" },
    };
    for (cases) |c| {
        const entry = entries.getPtr(c.name).?;
        const original = entry.object.get(c.field).?;
        try entry.object.put(a, c.field, c.value);
        try std.testing.expectEqualStrings(c.refused, modeloptMismatch(text, quant) orelse "accepted");
        try entry.object.put(a, c.field, original);
    }
    try quant.put(a, "kv_cache_quant_algo", .{ .string = "FP8" });
    try std.testing.expectEqualStrings("quantization_config.kv_cache_quant_algo", modeloptMismatch(text, quant).?);
    try quant.put(a, "kv_cache_quant_algo", .null);
    try std.testing.expect(modeloptMismatch(text, quant) == null);
    // a projection loaded alone may be BF16 (unlisted); a stitched group may not mix MXFP8 and BF16 parts
    _ = entries.swapRemove("model.language_model.layers.47.self_attn.o_proj");
    _ = entries.swapRemove("model.language_model.layers.3.mlp.shared_expert.up_proj");
    try quant.put(a, "quantized_layers", .{ .object = entries });
    try std.testing.expect(modeloptMismatch(text, quant) == null);
    _ = entries.swapRemove("model.language_model.layers.47.self_attn.k_proj");
    try quant.put(a, "quantized_layers", .{ .object = entries });
    try std.testing.expectEqualStrings("quantization_config.attention_projection", modeloptMismatch(text, quant).?);
    try addMxfp8(a, &entries, 47, "self_attn", "k_proj");
    _ = entries.swapRemove("model.language_model.layers.0.linear_attn.in_proj_a");
    try quant.put(a, "quantized_layers", .{ .object = entries });
    try std.testing.expectEqualStrings("quantization_config.attention_projection", modeloptMismatch(text, quant).?);
}

test "NVIDIA's NVFP4 layout passes: routed experts NVFP4 with plain scales, every other projection BF16 (unlisted)" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var text: std.json.ObjectMap = .empty;
    var rope_params: std.json.ObjectMap = .empty;
    var mtp: std.json.ObjectMap = .empty;
    var kinds: std.json.Array = .init(a);
    var ple: std.json.Array = .init(a);
    try served(a, &text, &rope_params, &mtp, &kinds, &ple);
    var quant: std.json.ObjectMap = .empty;
    try quant.put(a, "quant_method", .{ .string = "modelopt" });
    try quant.put(a, "quant_algo", .{ .string = "MIXED_PRECISION" });
    var entries: std.json.ObjectMap = .empty;
    for (0..wt.layers_n) |layer| {
        var nv: std.json.ObjectMap = .empty;
        try nv.put(a, "quant_algo", .{ .string = "NVFP4" });
        try nv.put(a, "group_size", .{ .integer = 16 });
        try entries.put(a, try std.fmt.allocPrint(a, "model.language_model.layers.{d}.mlp.experts", .{layer}), .{ .object = nv });
    }
    try quant.put(a, "quantized_layers", .{ .object = entries });
    try std.testing.expect(modeloptMismatch(text, quant) == null);
    // one shared projection declared in another format is still refused
    var nv: std.json.ObjectMap = .empty;
    try nv.put(a, "quant_algo", .{ .string = "NVFP4" });
    try nv.put(a, "group_size", .{ .integer = 16 });
    try entries.put(a, "model.language_model.layers.5.mlp.shared_expert.gate_proj", .{ .object = nv });
    try quant.put(a, "quantized_layers", .{ .object = entries });
    try std.testing.expectEqualStrings("quantization_config.shared_expert", modeloptMismatch(text, quant).?);
}

fn addMxfp8(a: std.mem.Allocator, entries: *std.json.ObjectMap, layer: usize, prefix: []const u8, part: []const u8) !void {
    var p: std.json.ObjectMap = .empty;
    try p.put(a, "quant_algo", .{ .string = "MXFP8" });
    try p.put(a, "group_size", .{ .integer = 32 });
    const name = try std.fmt.allocPrint(a, "model.language_model.layers.{d}.{s}.{s}", .{ layer, prefix, part });
    try entries.put(a, name, .{ .object = p });
}

test {
    _ = @import("cuda_widths.zig");
}

test "Flash Next FITQ: a FITQ folder's own config is admitted with every fixed shape, a quantization key is refused" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const gpa = arena.allocator();
    var text: std.json.ObjectMap = .empty;
    var rope_params: std.json.ObjectMap = .empty;
    var mtp: std.json.ObjectMap = .empty;
    var kinds: std.json.Array = .init(gpa);
    var ple: std.json.Array = .init(gpa);
    try served(gpa, &text, &rope_params, &mtp, &kinds, &ple);
    var root: std.json.ObjectMap = .empty;
    try root.put(gpa, "text_config", .{ .object = text });
    const ok = select(root, true);
    try std.testing.expectEqual(Mode.fitq, ok.mode);
    try std.testing.expect(ok.field == null);
    // the same folder without model.fitq is no ModelOpt checkpoint
    try std.testing.expectEqualStrings("quantization", select(root, false).field.?);
    var quant: std.json.ObjectMap = .empty;
    try quant.put(gpa, "bits", .{ .integer = 4 });
    try quant.put(gpa, "group_size", .{ .integer = 32 });
    try root.put(gpa, "quantization", .{ .object = quant });
    try std.testing.expectEqualStrings("quantization", select(root, true).field.?);
    try std.testing.expectEqual(Mode.affine, select(root, false).mode);
    _ = root.swapRemove("quantization");
    try root.put(gpa, "quantization_config", .{ .object = .empty });
    try std.testing.expectEqualStrings("quantization_config", select(root, true).field.?);
    _ = root.swapRemove("quantization_config");
    try text.put(gpa, "hidden_size", .{ .integer = 128 });
    try root.put(gpa, "text_config", .{ .object = text });
    try std.testing.expectEqualStrings("hidden_size", select(root, true).field.?);
}

test "Flash Next FITQ: one or two ranks serve, more are refused by name; other formats pass through" {
    try serves(.fitq, 1);
    try serves(.fitq, 2);
    try std.testing.expectError(error.FlashNextRanksOverTwo, serves(.fitq, 3));
    try serves(.modelopt, 2);
    try serves(.affine, 1);
}

test "Flash Next: an EXL3 folder is refused by its quantization_config.quant_method, as a ModelOpt one would be" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const gpa = arena.allocator();
    var qc: std.json.ObjectMap = .empty;
    try qc.put(gpa, "quant_method", .{ .string = "exl3" });
    var root: std.json.ObjectMap = .empty;
    try root.put(gpa, "quantization_config", .{ .object = qc });
    const got = select(root, false);
    try std.testing.expectEqual(Mode.modelopt, got.mode);
    try std.testing.expectEqualStrings("quantization_config.quant_method", got.field.?);
}
