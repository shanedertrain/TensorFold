//! Validated config.json and model.safetensors CUDA loader for incoai/Inkling-2-Mini-DFlash2.
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");

const DeviceBuffer = cuda.DeviceBuffer;
const Lane = cuda.qmmf.Weight;
const fd = cuda.fitq_dense;

/// Up to 3 stacked FITQ matrices sharing one input activation and contiguous output row stride `ldo`.
pub const FitqLin = struct {
    mats: [3]fd.Mat = undefined,
    offs: [3]u32 = @splat(0),
    ldo: u32 = 0,
    n: u8 = 0,

    pub fn add(fl: *FitqLin, mat: fd.Mat, col_off: u32, ldo: u32) void {
        fl.mats[fl.n] = mat;
        fl.offs[fl.n] = col_off;
        fl.ldo = ldo;
        fl.n += 1;
    }

    pub fn toCall(fl: FitqLin, out_base: u64, max_rows: u32) !fd.Call {
        var c: fd.Call = .{ .max_rows = max_rows };
        for (0..fl.n) |i| try c.add(fl.mats[i], out_base + @as(u64, fl.offs[i]) * 2, fl.ldo);
        return c;
    }
};

/// One drafter linear projection: packed BF16 (qmmf) or FITQ 1.0 coded matrices.
pub const Linear = union(enum) {
    bf16: Lane,
    fitq: FitqLin,
};

pub const hidden: usize = 2304;
pub const taps_n: usize = 4;
pub const layers_n: usize = 5;
pub const q_heads: usize = 32;
pub const kv_heads: usize = 8;
pub const head_dim: usize = 128;
pub const query_width: usize = q_heads * head_dim;
pub const kv_width: usize = kv_heads * head_dim;
pub const intermediate: usize = 6912;
pub const conv_group_size: usize = 16;
pub const conv_groups: usize = hidden / conv_group_size;
pub const dyn_width: usize = 4 * conv_groups;
pub const block_size: usize = 8;
pub const depth: usize = block_size - 1;
pub const window_size: usize = 2048;
pub const ring_size: usize = std.mem.alignForward(usize, window_size + block_size, 128);
pub const max_chunks: usize = (window_size + block_size + 127) / 128;
pub const rank: usize = 256;
pub const top_k: usize = 16;
pub const padded_vocab: usize = 201024;
pub const valid_vocab: usize = 200058;
pub const taps = [_]u32{ 5, 23, 41, 48 };

pub const Config = struct {
    layers: u32 = layers_n,
    heads: u32 = q_heads,
    kv_heads: u32 = kv_heads,
    hidden: u32 = hidden,
    ffn: u32 = intermediate,
    window: u32 = window_size,
    block: u32 = block_size,
    mask: u32 = 200056,
    rank: u32 = rank,
    top_k: u32 = top_k,
    conv_group_size: u32 = conv_group_size,
    taps: [taps_n]u32 = taps,
    theta: f32 = 10000.0,
    eps: f32 = 1e-6,
    softcap: f32 = 30.0,

    pub fn parse(gpa: std.mem.Allocator, text: []const u8) !Config {
        var doc = try std.json.parseFromSlice(std.json.Value, gpa, text, .{});
        defer doc.deinit();
        if (doc.value != .object) return error.BadDFlash2Config;
        const root = doc.value.object;
        const arch = root.get("architectures") orelse return error.NotDFlash2Config;
        if (arch != .array or arch.array.items.len == 0 or arch.array.items[0] != .string or
            !std.mem.eql(u8, arch.array.items[0].string, "DFlash2DraftModel")) return error.NotDFlash2Config;
        const dc_val = root.get("dflash_config") orelse return error.BadDFlash2Config;
        if (dc_val != .object) return error.BadDFlash2Config;
        const dc = dc_val.object;
        const readNum = struct {
            fn of(o: std.json.ObjectMap, k: []const u8) !u32 {
                const v = o.get(k) orelse return error.BadDFlash2Config;
                if (v != .integer or v.integer <= 0) return error.BadDFlash2Config;
                return @intCast(v.integer);
            }
            fn flt(o: std.json.ObjectMap, k: []const u8) !f32 {
                const v = o.get(k) orelse return error.BadDFlash2Config;
                return switch (v) {
                    .integer => |i| @floatFromInt(i),
                    .float => |f| @floatCast(f),
                    else => error.BadDFlash2Config,
                };
            }
        };
        const theta: f32 = if (root.get("rope_parameters")) |rp| blk: {
            if (rp != .object) return error.BadDFlash2Config;
            break :blk try readNum.flt(rp.object, "rope_theta");
        } else try readNum.flt(root, "rope_theta");
        const mode = dc.get("selector_softcap_mode") orelse return error.BadDFlash2Config;
        if (mode != .string or !std.mem.eql(u8, mode.string, "after_correction")) return error.UnsupportedDFlash2Config;
        var c: Config = .{
            .layers = try readNum.of(root, "num_hidden_layers"),
            .heads = try readNum.of(root, "num_attention_heads"),
            .kv_heads = try readNum.of(root, "num_key_value_heads"),
            .hidden = try readNum.of(root, "hidden_size"),
            .ffn = try readNum.of(root, "intermediate_size"),
            .window = try readNum.of(root, "sliding_window"),
            .block = try readNum.of(dc, "block_size"),
            .mask = try readNum.of(dc, "mask_token_id"),
            .rank = try readNum.of(dc, "selector_rank"),
            .top_k = try readNum.of(dc, "selector_top_k"),
            .conv_group_size = try readNum.of(dc, "conv_group_size"),
            .theta = theta,
            .eps = try readNum.flt(root, "rms_norm_eps"),
            .softcap = try readNum.flt(dc, "final_logit_softcapping"),
        };
        const taps_v = dc.get("target_layer_ids") orelse return error.BadDFlash2Config;
        if (taps_v != .array or taps_v.array.items.len != taps_n) return error.UnsupportedDFlash2Config;
        for (taps_v.array.items, &c.taps) |item, *dst| {
            if (item != .integer or item.integer < 0) return error.BadDFlash2Config;
            dst.* = @intCast(item.integer);
        }
        if ((try readNum.of(root, "head_dim")) != head_dim or
            (try readNum.of(root, "vocab_size")) != padded_vocab or
            (try readNum.of(dc, "conv_kernel_size")) != 2 or
            c.layers != layers_n or c.heads != q_heads or c.kv_heads != kv_heads or
            c.hidden != hidden or c.ffn != intermediate or c.window != window_size or
            c.block != block_size or c.rank != rank or c.top_k != top_k or
            c.conv_group_size != conv_group_size or c.mask >= padded_vocab or
            !std.mem.eql(u32, &c.taps, &taps))
            return error.UnsupportedDFlash2Config;
        return c;
    }
};

/// Returns true when `dir` holds a DFlash2DraftModel config.json rather than a DSpark checkpoint.
pub fn isDFlash2Dir(gpa: std.mem.Allocator, io: std.Io, dir: []const u8) bool {
    if (std.mem.endsWith(u8, dir, ".safetensors")) return false;
    const path = std.fs.path.join(gpa, &.{ dir, "config.json" }) catch return false;
    defer gpa.free(path);
    const bytes = std.Io.Dir.cwd().readFileAlloc(io, path, gpa, .limited(1 << 20)) catch return false;
    defer gpa.free(bytes);
    var doc = std.json.parseFromSlice(std.json.Value, gpa, bytes, .{}) catch return false;
    defer doc.deinit();
    if (doc.value != .object) return false;
    const arch = doc.value.object.get("architectures") orelse return false;
    if (arch != .array or arch.array.items.len == 0 or arch.array.items[0] != .string) return false;
    return std.mem.eql(u8, arch.array.items[0].string, "DFlash2DraftModel");
}

pub const Layer = struct {
    in_norm: u64,
    post_norm: u64,
    q_norm: u64,
    k_norm: u64,
    ctx_kv: Linear,
    qkv: Linear,
    o: Linear,
    gu: Linear,
    down: Linear,
    attn_conv_base: u64,
    attn_conv_proj: Linear,
    mlp_conv_base: u64,
    mlp_conv_proj: Linear,
};

pub const Weights = struct {
    config: Config,
    is_fitq: bool = false,
    code_name: []const u8 = "bf16",
    fc: Linear,
    hidden_norm: u64,
    norm: u64,
    hidden_proj: Linear,
    pred_cb: u64,
    succ_cb: u64,
    layers: [layers_n]Layer,
    buffers: std.ArrayList(DeviceBuffer) = .empty,

    pub fn deinit(w: *Weights, gpa: std.mem.Allocator) void {
        for (w.buffers.items) |*b| b.free();
        w.buffers.deinit(gpa);
        w.* = undefined;
    }
};

pub fn readConfig(gpa: std.mem.Allocator, io: std.Io, dir: []const u8) !Config {
    const cfg_path = try std.fs.path.join(gpa, &.{ dir, "config.json" });
    defer gpa.free(cfg_path);
    const cfg_text = try std.Io.Dir.cwd().readFileAlloc(io, cfg_path, gpa, .limited(1 << 20));
    defer gpa.free(cfg_text);
    return Config.parse(gpa, cfg_text);
}

const Loader = struct {
    gpa: std.mem.Allocator,
    d: *const cuda.Driver,
    ck: *core.checkpoint.Checkpoint,
    w: *Weights,

    fn tensor(l: Loader, name: []const u8, dims: []const usize) !core.checkpoint.Tensor {
        const t = l.ck.get(name) catch |e| {
            std.log.err("inkling2 dflash2: model.safetensors has no {s}", .{name});
            return e;
        };
        if (t.dtype != .bf16 or t.rank != dims.len) return error.DFlash2TensorShape;
        for (dims, 0..) |n, i| if (t.dim(i) != n) return error.DFlash2TensorShape;
        return t;
    }

    fn upload(l: Loader, bytes: []const u8) !u64 {
        var b = try DeviceBuffer.fromHost(l.d, bytes);
        errdefer b.free();
        try l.w.buffers.append(l.gpa, b);
        return b.ptr;
    }

    fn raw(l: Loader, name: []const u8, dims: []const usize) !u64 {
        return l.upload((try l.tensor(name, dims)).bytes);
    }

    const Piece = struct { name: []const u8, rows: usize };

    fn packJoined(l: Loader, pieces: []const Piece, k: usize) !Linear {
        var n: usize = 0;
        for (pieces) |p| n += p.rows;
        const src = try l.gpa.alloc(u16, n * k);
        defer l.gpa.free(src);
        var at: usize = 0;
        for (pieces) |p| {
            const t = try l.tensor(p.name, &.{ p.rows, k });
            @memcpy(std.mem.sliceAsBytes(src[at..][0 .. p.rows * k]), t.bytes);
            at += p.rows * k;
        }
        const dest = try l.gpa.alloc(u16, cuda.modelopt.padded(n) * k);
        defer l.gpa.free(dest);
        cuda.qmmf.packBf16(dest, src, n, k);
        return .{ .bf16 = cuda.modelopt.bf16Weight(try l.upload(std.mem.sliceAsBytes(dest)), n, k) };
    }

    fn layerPacked(l: Loader, layer: usize, suffixes: []const struct { s: []const u8, rows: usize }, k: usize) !Linear {
        var names: [3][128]u8 = undefined;
        var pieces: [3]Piece = undefined;
        for (suffixes, 0..) |sf, i| {
            pieces[i] = .{ .name = try std.fmt.bufPrint(&names[i], "layers.{d}.{s}", .{ layer, sf.s }), .rows = sf.rows };
        }
        return l.packJoined(pieces[0..suffixes.len], k);
    }
};

pub fn load(gpa: std.mem.Allocator, io: std.Io, d: *const cuda.Driver, dir: []const u8) !Weights {
    const config = try readConfig(gpa, io, dir);
    var ck: core.checkpoint.Checkpoint = .{ .gpa = gpa, .io = io };
    defer ck.close();
    ck.add(dir, "model.safetensors") catch |e| {
        std.log.err("inkling2 dflash2: no model.safetensors in {s}", .{dir});
        return e;
    };
    var w: Weights = undefined;
    w.config = config;
    w.is_fitq = false;
    w.code_name = "bf16";
    w.buffers = .empty;
    errdefer w.deinit(gpa);
    const l: Loader = .{ .gpa = gpa, .d = d, .ck = &ck, .w = &w };
    w.fc = try l.packJoined(&.{.{ .name = "fc.weight", .rows = hidden }}, taps_n * hidden);
    w.hidden_norm = try l.raw("hidden_norm.weight", &.{hidden});
    w.norm = try l.raw("norm.weight", &.{hidden});
    w.hidden_proj = try l.packJoined(&.{.{ .name = "candidate_selector.hidden_projection.weight", .rows = rank }}, hidden);
    w.pred_cb = try l.raw("candidate_selector.predecessor_codebook", &.{ padded_vocab, rank });
    w.succ_cb = try l.raw("candidate_selector.successor_codebook", &.{ padded_vocab, rank });
    for (0..layers_n) |i| {
        var b: [128]u8 = undefined;
        const n = struct {
            fn at(buf: []u8, layer: usize, s: []const u8) ![]const u8 {
                return std.fmt.bufPrint(buf, "layers.{d}.{s}", .{ layer, s });
            }
        }.at;
        w.layers[i] = .{
            .in_norm = try l.raw(try n(&b, i, "input_layernorm.weight"), &.{hidden}),
            .post_norm = try l.raw(try n(&b, i, "post_attention_layernorm.weight"), &.{hidden}),
            .q_norm = try l.raw(try n(&b, i, "self_attn.q_norm.weight"), &.{head_dim}),
            .k_norm = try l.raw(try n(&b, i, "self_attn.k_norm.weight"), &.{head_dim}),
            .ctx_kv = try l.layerPacked(i, &.{
                .{ .s = "self_attn.k_proj.weight", .rows = kv_width },
                .{ .s = "self_attn.v_proj.weight", .rows = kv_width },
            }, hidden),
            .qkv = try l.layerPacked(i, &.{
                .{ .s = "self_attn.q_proj.weight", .rows = query_width },
                .{ .s = "self_attn.k_proj.weight", .rows = kv_width },
                .{ .s = "self_attn.v_proj.weight", .rows = kv_width },
            }, hidden),
            .o = try l.layerPacked(i, &.{.{ .s = "self_attn.o_proj.weight", .rows = hidden }}, query_width),
            .gu = try l.layerPacked(i, &.{
                .{ .s = "mlp.gate_proj.weight", .rows = intermediate },
                .{ .s = "mlp.up_proj.weight", .rows = intermediate },
            }, hidden),
            .down = try l.layerPacked(i, &.{.{ .s = "mlp.down_proj.weight", .rows = hidden }}, intermediate),
            .attn_conv_base = try l.raw(try n(&b, i, "attention_conv.base_kernel"), &.{ 2, 2, hidden }),
            .attn_conv_proj = try l.layerPacked(i, &.{.{ .s = "attention_conv.kernel_projection.weight", .rows = dyn_width }}, hidden),
            .mlp_conv_base = try l.raw(try n(&b, i, "mlp_conv.base_kernel"), &.{ 2, 2, hidden }),
            .mlp_conv_proj = try l.layerPacked(i, &.{.{ .s = "mlp_conv.kernel_projection.weight", .rows = dyn_width }}, hidden),
        };
    }
    return w;
}

test "CUDA DFlash2 config parser accepts Inkling-2-Mini-DFlash2 and refuses mismatched shapes" {
    const valid =
        \\{"architectures":["DFlash2DraftModel"],"head_dim":128,"hidden_size":2304,"intermediate_size":6912,
        \\"num_attention_heads":32,"num_hidden_layers":5,"num_key_value_heads":8,"rms_norm_eps":1e-6,
        \\"rope_parameters":{"rope_theta":10000.0},"sliding_window":2048,"vocab_size":201024,
        \\"dflash_config":{"block_size":8,"conv_group_size":16,"conv_kernel_size":2,"final_logit_softcapping":30.0,
        \\"mask_token_id":200056,"selector_rank":256,"selector_softcap_mode":"after_correction",
        \\"selector_top_k":16,"target_layer_ids":[5,23,41,48]}}
    ;
    const c = try Config.parse(std.testing.allocator, valid);
    try std.testing.expectEqual(@as(u32, 200056), c.mask);
    try std.testing.expectEqual(@as(u32, 16), c.top_k);
    try std.testing.expectEqual(@as(f32, 30.0), c.softcap);
    try std.testing.expectEqual(@as(usize, 2176), ring_size);
    try std.testing.expectEqual(@as(usize, 17), max_chunks);
    const bad =
        \\{"architectures":["DSparkDraftModel"]}
    ;
    try std.testing.expectError(error.NotDFlash2Config, Config.parse(std.testing.allocator, bad));
}
