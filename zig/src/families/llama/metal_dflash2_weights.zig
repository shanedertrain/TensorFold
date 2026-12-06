//! Metal weight loader for Llama DFlash2: BF16 safetensors or FITQ 1.0 model.fitq.
const std = @import("std");
const mtl = @import("metal");
const core_fitq = @import("../../core/fitq.zig");
const fx = @import("../../core/fitq_experts_metal.zig");
const ck = @import("../../core/checkpoint_metal.zig");
const shards = @import("../../core/checkpoint.zig");
const wts = @import("weights.zig");
const fitq_w = @import("fitq_weights.zig");
const dc = @import("dflash2_config.zig");

/// One drafter linear projection on Metal: exact BF16 or FITQ 1.0 coded matrix.
pub const Linear = union(enum) {
    bf16: wts.Dense,
    coded: fitq_w.Dense,
};

pub const Layer = struct {
    in_norm: ck.Tensor,
    post_norm: ck.Tensor,
    q_norm: ck.Tensor,
    k_norm: ck.Tensor,
    q: Linear,
    k: Linear,
    v: Linear,
    o: Linear,
    gate: Linear,
    up: Linear,
    down: Linear,
    aconv_base: ck.Tensor,
    aconv_proj: Linear,
    mconv_base: ck.Tensor,
    mconv_proj: Linear,
};

pub const Loaded = struct {
    gpa: std.mem.Allocator,
    config: dc.Config,
    checkpoint: ck.Checkpoint,
    fitq: ?*fitq_w.State = null,
    layers: []Layer,
    fc: Linear,
    hidden_norm: ck.Tensor,
    norm: ck.Tensor,
    hidden_proj: Linear,
    pred_cb: ck.Tensor,
    succ_cb: ck.Tensor,

    pub fn deinit(self: *Loaded) void {
        self.gpa.free(self.layers);
        if (self.fitq) |fq| fq.deinit();
        self.checkpoint.deinit();
    }

    pub fn residentBytes(self: *const Loaded) u64 {
        return self.checkpoint.residentBytes() + if (self.fitq) |fq| fq.residentBytes() else 0;
    }
};

fn expectTensor(c: *ck.Checkpoint, used: *std.StringHashMapUnmanaged(void), gpa: std.mem.Allocator, name: []const u8, shape: []const usize) !ck.Tensor {
    const t = c.get(name) orelse return error.MissingDFlash2Tensor;
    if (t.dtype != .bf16 or t.rank != shape.len) return error.UnexpectedDFlash2Tensor;
    for (shape, 0..) |dim, i| if (t.shape[i] != dim) return error.UnexpectedDFlash2Tensor;
    try used.put(gpa, name, {});
    return t;
}

fn expectDense(c: *ck.Checkpoint, used: *std.StringHashMapUnmanaged(void), gpa: std.mem.Allocator, name: []const u8, n: usize, k: usize) !Linear {
    const t = try expectTensor(c, used, gpa, name, &.{ n, k });
    return .{ .bf16 = .{ .buf = t.buffer, .off = t.offset, .n = n, .k = k } };
}

fn fitqLin(st: *fitq_w.State, device: mtl.Device, file: *const core_fitq.File, signs: *std.StringHashMapUnmanaged(fx.View), seen: *usize, name: []const u8, n: usize, k: usize) !Linear {
    const res = try fitq_w.loadDrafterLinear(st, device, file, signs, name, n, k);
    seen.* += 1;
    return if (res.coded) |cd| .{ .coded = cd } else .{ .bf16 = res.bf16 };
}

fn fitqVec(st: *fitq_w.State, device: mtl.Device, file: *const core_fitq.File, seen: *usize, name: []const u8, shape: []const usize) !ck.Tensor {
    const t = try fitq_w.loadDrafterExact(st, device, file, name, shape);
    seen.* += 1;
    return t;
}

fn fitqFolder(io: std.Io, dir: []const u8) !bool {
    const coded = try core_fitq.present(io, dir);
    var d = try std.Io.Dir.cwd().openDir(io, dir, .{});
    defer d.close(io);
    const plain = blk: {
        d.access(io, "model.safetensors", .{}) catch |err| switch (err) {
            error.FileNotFound => break :blk false,
            else => return err,
        };
        break :blk true;
    };
    if (coded and plain) return error.DrafterFolderAmbiguous;
    return coded;
}

/// Load all 51 DFlash2 tensors from `dir` (FITQ `model.fitq` or BF16 safetensors).
pub fn load(gpa: std.mem.Allocator, io: std.Io, device: mtl.Device, dir: []const u8, config: dc.Config) !Loaded {
    const h = config.hidden;
    const qw = config.queryWidth();
    const kvw = config.kvWidth();
    const m = config.intermediate;
    const cp = config.convProjWidth();
    var buf: [128]u8 = undefined;

    if (try fitqFolder(io, dir)) {
        var file = try core_fitq.File.open(gpa, io, dir, .{ .records = .home });
        defer file.close(io);
        if (file.partial != null) return error.DrafterFitqPartial;
        var total_arena: usize = 0;
        for (file.records()) |rec| {
            for (rec.refs) |pr| total_arena += std.mem.alignForward(usize, @max(@as(usize, @intCast(pr.nbytes)), 256), 256);
            total_arena += 256;
        }
        const st = try fitq_w.initDrafter(gpa, device, total_arena);
        errdefer st.deinit();
        var signs: std.StringHashMapUnmanaged(fx.View) = .empty;
        defer signs.deinit(gpa);
        var seen: usize = 0;
        const fc = try fitqLin(st, device, &file, &signs, &seen, "fc.weight", h, config.tap_count * h);
        const hidden_norm = try fitqVec(st, device, &file, &seen, "hidden_norm.weight", &.{h});
        const norm = try fitqVec(st, device, &file, &seen, "norm.weight", &.{h});
        const hidden_proj = try fitqLin(st, device, &file, &signs, &seen, "candidate_selector.hidden_projection.weight", config.sel_rank, h);
        const pred_cb = try fitqVec(st, device, &file, &seen, "candidate_selector.predecessor_codebook", &.{ config.vocab, config.sel_rank });
        const succ_cb = try fitqVec(st, device, &file, &seen, "candidate_selector.successor_codebook", &.{ config.vocab, config.sel_rank });
        const layers = try gpa.alloc(Layer, config.layers);
        errdefer gpa.free(layers);
        for (layers, 0..) |*ly, i| {
            ly.* = .{
                .in_norm = try fitqVec(st, device, &file, &seen, try std.fmt.bufPrint(&buf, "layers.{d}.input_layernorm.weight", .{i}), &.{h}),
                .post_norm = try fitqVec(st, device, &file, &seen, try std.fmt.bufPrint(&buf, "layers.{d}.post_attention_layernorm.weight", .{i}), &.{h}),
                .q_norm = try fitqVec(st, device, &file, &seen, try std.fmt.bufPrint(&buf, "layers.{d}.self_attn.q_norm.weight", .{i}), &.{config.head_dim}),
                .k_norm = try fitqVec(st, device, &file, &seen, try std.fmt.bufPrint(&buf, "layers.{d}.self_attn.k_norm.weight", .{i}), &.{config.head_dim}),
                .q = try fitqLin(st, device, &file, &signs, &seen, try std.fmt.bufPrint(&buf, "layers.{d}.self_attn.q_proj.weight", .{i}), qw, h),
                .k = try fitqLin(st, device, &file, &signs, &seen, try std.fmt.bufPrint(&buf, "layers.{d}.self_attn.k_proj.weight", .{i}), kvw, h),
                .v = try fitqLin(st, device, &file, &signs, &seen, try std.fmt.bufPrint(&buf, "layers.{d}.self_attn.v_proj.weight", .{i}), kvw, h),
                .o = try fitqLin(st, device, &file, &signs, &seen, try std.fmt.bufPrint(&buf, "layers.{d}.self_attn.o_proj.weight", .{i}), h, qw),
                .gate = try fitqLin(st, device, &file, &signs, &seen, try std.fmt.bufPrint(&buf, "layers.{d}.mlp.gate_proj.weight", .{i}), m, h),
                .up = try fitqLin(st, device, &file, &signs, &seen, try std.fmt.bufPrint(&buf, "layers.{d}.mlp.up_proj.weight", .{i}), m, h),
                .down = try fitqLin(st, device, &file, &signs, &seen, try std.fmt.bufPrint(&buf, "layers.{d}.mlp.down_proj.weight", .{i}), h, m),
                .aconv_base = try fitqVec(st, device, &file, &seen, try std.fmt.bufPrint(&buf, "layers.{d}.attention_conv.base_kernel", .{i}), &.{ 2, config.conv_k, h }),
                .aconv_proj = try fitqLin(st, device, &file, &signs, &seen, try std.fmt.bufPrint(&buf, "layers.{d}.attention_conv.kernel_projection.weight", .{i}), cp, h),
                .mconv_base = try fitqVec(st, device, &file, &seen, try std.fmt.bufPrint(&buf, "layers.{d}.mlp_conv.base_kernel", .{i}), &.{ 2, config.conv_k, h }),
                .mconv_proj = try fitqLin(st, device, &file, &signs, &seen, try std.fmt.bufPrint(&buf, "layers.{d}.mlp_conv.kernel_projection.weight", .{i}), cp, h),
            };
        }
        var non_signs: usize = 0;
        for (file.records()) |r| if (r.kind != .signs) {
            non_signs += 1;
        };
        if (non_signs != seen) return error.UnusedDFlash2Tensors;
        const max_k: u32 = @intCast(@max(config.tap_count * h, @max(qw, m)));
        try fitq_w.finishDrafter(st, device, max_k);
        return .{ .gpa = gpa, .config = config, .checkpoint = ck.Checkpoint.init(gpa), .fitq = st, .layers = layers, .fc = fc, .hidden_norm = hidden_norm, .norm = norm, .hidden_proj = hidden_proj, .pred_cb = pred_cb, .succ_cb = succ_cb };
    }

    var checkpoint = ck.Checkpoint.init(gpa);
    errdefer checkpoint.deinit();
    const files = try shards.shardFiles(gpa, io, dir);
    defer shards.freeShardFiles(gpa, files);
    for (files) |path| try checkpoint.addFile(device, path, "");
    var used: std.StringHashMapUnmanaged(void) = .empty;
    defer used.deinit(gpa);
    const fc = try expectDense(&checkpoint, &used, gpa, "fc.weight", h, config.tap_count * h);
    const hidden_norm = try expectTensor(&checkpoint, &used, gpa, "hidden_norm.weight", &.{h});
    const norm = try expectTensor(&checkpoint, &used, gpa, "norm.weight", &.{h});
    const hidden_proj = try expectDense(&checkpoint, &used, gpa, "candidate_selector.hidden_projection.weight", config.sel_rank, h);
    const pred_cb = try expectTensor(&checkpoint, &used, gpa, "candidate_selector.predecessor_codebook", &.{ config.vocab, config.sel_rank });
    const succ_cb = try expectTensor(&checkpoint, &used, gpa, "candidate_selector.successor_codebook", &.{ config.vocab, config.sel_rank });
    const layers = try gpa.alloc(Layer, config.layers);
    errdefer gpa.free(layers);
    for (layers, 0..) |*ly, i| {
        ly.* = .{
            .in_norm = try expectTensor(&checkpoint, &used, gpa, try std.fmt.bufPrint(&buf, "layers.{d}.input_layernorm.weight", .{i}), &.{h}),
            .post_norm = try expectTensor(&checkpoint, &used, gpa, try std.fmt.bufPrint(&buf, "layers.{d}.post_attention_layernorm.weight", .{i}), &.{h}),
            .q_norm = try expectTensor(&checkpoint, &used, gpa, try std.fmt.bufPrint(&buf, "layers.{d}.self_attn.q_norm.weight", .{i}), &.{config.head_dim}),
            .k_norm = try expectTensor(&checkpoint, &used, gpa, try std.fmt.bufPrint(&buf, "layers.{d}.self_attn.k_norm.weight", .{i}), &.{config.head_dim}),
            .q = try expectDense(&checkpoint, &used, gpa, try std.fmt.bufPrint(&buf, "layers.{d}.self_attn.q_proj.weight", .{i}), qw, h),
            .k = try expectDense(&checkpoint, &used, gpa, try std.fmt.bufPrint(&buf, "layers.{d}.self_attn.k_proj.weight", .{i}), kvw, h),
            .v = try expectDense(&checkpoint, &used, gpa, try std.fmt.bufPrint(&buf, "layers.{d}.self_attn.v_proj.weight", .{i}), kvw, h),
            .o = try expectDense(&checkpoint, &used, gpa, try std.fmt.bufPrint(&buf, "layers.{d}.self_attn.o_proj.weight", .{i}), h, qw),
            .gate = try expectDense(&checkpoint, &used, gpa, try std.fmt.bufPrint(&buf, "layers.{d}.mlp.gate_proj.weight", .{i}), m, h),
            .up = try expectDense(&checkpoint, &used, gpa, try std.fmt.bufPrint(&buf, "layers.{d}.mlp.up_proj.weight", .{i}), m, h),
            .down = try expectDense(&checkpoint, &used, gpa, try std.fmt.bufPrint(&buf, "layers.{d}.mlp.down_proj.weight", .{i}), h, m),
            .aconv_base = try expectTensor(&checkpoint, &used, gpa, try std.fmt.bufPrint(&buf, "layers.{d}.attention_conv.base_kernel", .{i}), &.{ 2, config.conv_k, h }),
            .aconv_proj = try expectDense(&checkpoint, &used, gpa, try std.fmt.bufPrint(&buf, "layers.{d}.attention_conv.kernel_projection.weight", .{i}), cp, h),
            .mconv_base = try expectTensor(&checkpoint, &used, gpa, try std.fmt.bufPrint(&buf, "layers.{d}.mlp_conv.base_kernel", .{i}), &.{ 2, config.conv_k, h }),
            .mconv_proj = try expectDense(&checkpoint, &used, gpa, try std.fmt.bufPrint(&buf, "layers.{d}.mlp_conv.kernel_projection.weight", .{i}), cp, h),
        };
    }
    if (checkpoint.tensors.count() != used.count()) return error.UnusedDFlash2Tensors;
    return .{ .gpa = gpa, .config = config, .checkpoint = checkpoint, .layers = layers, .fc = fc, .hidden_norm = hidden_norm, .norm = norm, .hidden_proj = hidden_proj, .pred_cb = pred_cb, .succ_cb = succ_cb };
}
