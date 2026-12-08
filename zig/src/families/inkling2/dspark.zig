//! Inkling 2 DSpark checkpoint weights and committed per-stream caches (Mini & Small).
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const config = @import("config.zig");
const wts = @import("loop_weights.zig");
const loop_math = @import("loop_math_cuda.zig");
const loop_fitq = @import("loop_fitq.zig");
const dfw = @import("dflash2_weights.zig");

const DeviceBuffer = cuda.DeviceBuffer;
const Lane = cuda.qmmf.Weight;

pub const hidden = 2304;
pub const query = 3072;
pub const kv = 1024;
pub const inter = 9216;
pub const rank = 256;
pub const markov_vocab = 201024;
pub const max_layers = 8;
pub const max_taps = 8;
/// The block's rows: the pending token, then seven masks; each mask row drafts one step.
pub const rows = 8;
pub const depth = rows - 1;
/// Context rows one absorb launch set takes.
pub const absorb_rows = 64;
pub const taps = [_]u32{ 5, 23, 41, 48 };
/// The local rings retain the last 1,024 committed keys plus eight transient draft keys.
pub const local_ring = 1024 + rows;

/// The global ring retains `capacity` committed keys plus eight transient draft keys.
pub fn globalRing(capacity: u32) u32 {
    return capacity + rows;
}

/// Target-Anchored PHOTON (C=8, W_loc=128, R=4) constants for DSpark global layer.
pub const photon_c: u32 = 8;
pub const photon_wloc: u32 = 128;
pub const photon_local_ring: u32 = photon_wloc + photon_c + rows; // 144
pub const photon_r: usize = 4;
pub const photon_pool_rank: usize = 512;

pub fn photonCoarseRing(capacity: u32) u32 {
    return capacity / photon_c + 2;
}

pub const Geometry = struct {
    hidden: usize,
    layers: usize,
    q_heads: usize,
    kv_heads: usize,
    query: usize,
    kv: usize,
    inter: usize,
    taps_n: usize,
    taps: [max_taps]u32 = @splat(0),
    local: [max_layers]bool = @splat(false),
    window: u32,
    rope_theta: f32,

    pub fn fromConfig(c: *const config.Config) !Geometry {
        const mtp = c.mtp orelse return error.DSparkNotConfigured;
        if (mtp.layers == 0 or mtp.layers > max_layers or mtp.head_dim != 128 or
            mtp.kv_heads != 8 or mtp.q_heads == 0 or (mtp.q_heads % mtp.kv_heads) != 0 or
            rows * (mtp.q_heads / mtp.kv_heads) > 48 or
            mtp.window == 0 or mtp.block != rows or mtp.rank != rank or
            mtp.taps_n == 0 or mtp.taps_n > max_taps)
            return error.UnsupportedDSparkConfig;
        var g: Geometry = .{
            .hidden = c.text.hidden,
            .layers = mtp.layers,
            .q_heads = mtp.q_heads,
            .kv_heads = mtp.kv_heads,
            .query = @as(usize, mtp.q_heads) * mtp.head_dim,
            .kv = @as(usize, mtp.kv_heads) * mtp.head_dim,
            .inter = mtp.inter,
            .taps_n = mtp.taps_n,
            .window = mtp.window,
            .rope_theta = mtp.rope_theta,
        };
        for (0..mtp.taps_n) |i| g.taps[i] = mtp.taps[i];
        for (0..mtp.layers) |i| g.local[i] = mtp.local[i];
        return g;
    }

    pub fn ringFor(g: Geometry, layer: usize, capacity: u32) u32 {
        return if (g.local[layer]) g.window + rows else globalRing(capacity);
    }

    /// Bytes for one K or V cache buffer of `layer` (`kv_int8` stores global layers as symmetric int8 + fp16 scale).
    pub fn layerBytes(g: Geometry, layer: usize, capacity: u32, kv_int8: bool) usize {
        const ring: usize = g.ringFor(layer, capacity);
        if (kv_int8 and !g.local[layer]) {
            return ring * (g.kv + g.kv_heads * 2);
        }
        return ring * g.kv * 2;
    }

    pub fn streamBytesWithOpts(g: Geometry, capacity: u32, kv_int8: bool) usize {
        var total: usize = g.hidden * 2;
        for (0..g.layers) |i| total += 2 * g.layerBytes(i, capacity, kv_int8);
        return total;
    }

    pub fn streamBytesPhoton(g: Geometry, capacity: u32, photon_layer: usize) usize {
        var total: usize = g.hidden * 2; // newest
        for (0..g.layers) |i| {
            if (i == photon_layer) {
                const cr: usize = photonCoarseRing(capacity);
                total += 2 * cr * (g.kv + g.kv_heads * 2);
                total += 2 * @as(usize, photon_local_ring) * g.kv * 2;
                total += (@as(usize, photon_c) - 1) * g.hidden * 2;
                total += (photon_r - 1) * g.hidden * 4;
            } else {
                total += 2 * g.layerBytes(i, capacity, false);
            }
        }
        return total;
    }

    pub fn streamBytes(g: Geometry, capacity: u32) usize {
        return g.streamBytesWithOpts(capacity, false);
    }
};

pub const PhotonWeights = struct {
    layer: usize,
    pool_gate: u64,
    pool_bias: u64,
    pool_norm: u64,
    pool_down: Lane,
    pool_up: Lane,
    conv_w: u64,
    ctx_kv_coarse: Lane,
    k_norm_coarse: u64,
    beta_coarse: u64,
};

pub const Linear = union(enum) { bf16: Lane, fitq: dfw.FitqLin };
pub const Proj = struct { qkv: Linear, ctx_kv: Linear, o: Linear, gu: Linear, down: Linear };
const Norms = struct { input: u64, post: u64, q: u64, k: u64, k_ctx: u64 };

pub const Weights = struct {
    g: Geometry,
    is_fitq: bool = false,
    code_name: []const u8 = "bf16",
    proj: [max_layers]Proj = undefined,
    norms: [max_layers]Norms = undefined,
    alpha: u64,
    dflare: u64,
    mask: u64,
    norm: u64,
    hidden_w: u64,
    hidden_b: u64,
    markov: u64,
    rnn: u64,
    rnn_b: u64,
    unembed: ?Lane = null,
    draft_unembed: ?@import("dflash2_weights.zig").FitqLin = null,
    hot_vocab: u64 = 0,
    hot_vocab_len: usize = 0,
    photon: ?PhotonWeights = null,
    buffers: std.ArrayList(DeviceBuffer) = .empty,

    pub fn deinit(w: *Weights, gpa: std.mem.Allocator) void {
        for (w.buffers.items) |*b| b.free();
        w.buffers.deinit(gpa);
    }
};

const Loader = struct {
    gpa: std.mem.Allocator,
    d: *const cuda.Driver,
    ck: *core.checkpoint.Checkpoint,
    w: *Weights,

    fn tensor(l: Loader, name: []const u8, dims: []const usize) !core.checkpoint.Tensor {
        const t = l.ck.get(name) catch |e| {
            std.log.err("inkling2 dspark: mtp.safetensors has no {s}", .{name});
            return e;
        };
        if (t.dtype != .bf16 or t.rank != dims.len) return error.DSparkTensorShape;
        for (dims, 0..) |n, i| if (t.dim(i) != n) return error.DSparkTensorShape;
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

    const Piece = struct { suffix: []const u8, rows: usize };

    fn joined(l: Loader, layer: usize, pieces: []const Piece, k: usize) !Lane {
        var n: usize = 0;
        for (pieces) |piece| n += piece.rows;
        const src = try l.gpa.alloc(u16, n * k);
        defer l.gpa.free(src);
        var at: usize = 0;
        for (pieces) |piece| {
            var name: [96]u8 = undefined;
            const key = try std.fmt.bufPrint(&name, "layers.{d}.{s}", .{ layer, piece.suffix });
            const t = try l.tensor(key, &.{ piece.rows, k });
            @memcpy(std.mem.sliceAsBytes(src[at..][0 .. piece.rows * k]), t.bytes);
            at += piece.rows * k;
        }
        const dest = try l.gpa.alloc(u16, cuda.modelopt.padded(n) * k);
        defer l.gpa.free(dest);
        cuda.qmmf.packBf16(dest, src, n, k);
        return cuda.modelopt.bf16Weight(try l.upload(std.mem.sliceAsBytes(dest)), n, k);
    }
};

pub fn load(gpa: std.mem.Allocator, io: std.Io, d: *const cuda.Driver, g: Geometry, target_dir: []const u8, dir: []const u8, vocab: usize, valid: usize, use_target_fitq: bool) !Weights {
    var ck: core.checkpoint.Checkpoint = .{ .gpa = gpa, .io = io };
    defer ck.close();
    ck.add(dir, "mtp.safetensors") catch |e| {
        std.log.err("inkling2 dspark: no mtp.safetensors in {s}", .{dir});
        return e;
    };
    var w: Weights = undefined;
    w.g = g;
    w.is_fitq = false;
    w.code_name = "bf16";
    w.unembed = null;
    w.draft_unembed = null;
    w.hot_vocab = 0;
    w.hot_vocab_len = 0;
    w.photon = null;
    w.buffers = .empty;
    errdefer w.deinit(gpa);
    const l: Loader = .{ .gpa = gpa, .d = d, .ck = &ck, .w = &w };
    const fusions = g.layers + 1;
    const dflare = try gpa.alloc(u16, fusions * g.hidden);
    defer gpa.free(dflare);
    for (0..g.layers) |i| {
        var b: [96]u8 = undefined;
        const n = struct {
            fn at(buf: []u8, layer: usize, s: []const u8) ![]const u8 {
                return std.fmt.bufPrint(buf, "layers.{d}.{s}", .{ layer, s });
            }
        }.at;
        w.proj[i] = .{
            .qkv = .{ .bf16 = try l.joined(i, &.{
                .{ .suffix = "self_attn.q_proj.weight", .rows = g.query },
                .{ .suffix = "self_attn.k_proj.weight", .rows = g.kv },
                .{ .suffix = "self_attn.v_proj.weight", .rows = g.kv },
            }, g.hidden) },
            .ctx_kv = .{ .bf16 = try l.joined(i, &.{
                .{ .suffix = "self_attn.k_proj_ctx.weight", .rows = g.kv },
                .{ .suffix = "self_attn.v_proj_ctx.weight", .rows = g.kv },
            }, g.hidden) },
            .o = .{ .bf16 = try l.joined(i, &.{.{ .suffix = "self_attn.o_proj.weight", .rows = g.hidden }}, g.query) },
            .gu = .{ .bf16 = try l.joined(i, &.{
                .{ .suffix = "mlp.gate_proj.weight", .rows = g.inter },
                .{ .suffix = "mlp.up_proj.weight", .rows = g.inter },
            }, g.hidden) },
            .down = .{ .bf16 = try l.joined(i, &.{.{ .suffix = "mlp.down_proj.weight", .rows = g.hidden }}, g.inter) },
        };
        w.norms[i] = .{
            .input = try l.raw(try n(&b, i, "input_layernorm.weight"), &.{g.hidden}),
            .post = try l.raw(try n(&b, i, "post_attention_layernorm.weight"), &.{g.hidden}),
            .q = try l.raw(try n(&b, i, "self_attn.q_norm.weight"), &.{128}),
            .k = try l.raw(try n(&b, i, "self_attn.k_norm.weight"), &.{128}),
            .k_ctx = try l.raw(try n(&b, i, "self_attn.k_norm_ctx.weight"), &.{128}),
        };
        @memcpy(std.mem.sliceAsBytes(dflare[i * g.hidden ..][0..g.hidden]), (try l.tensor(try n(&b, i, "dflare_norm.weight"), &.{g.hidden})).bytes);
    }
    @memcpy(std.mem.sliceAsBytes(dflare[g.layers * g.hidden ..][0..g.hidden]), (try l.tensor("markov_head.dflare_norm.weight", &.{g.hidden})).bytes);
    w.dflare = try l.upload(std.mem.sliceAsBytes(dflare));
    const fuse = try l.tensor("fuse_weight", &.{ fusions, g.taps_n });
    const fuse_src: [*]align(1) const u16 = @ptrCast(fuse.bytes.ptr);
    const alpha = try gpa.alloc(f32, fusions * g.taps_n);
    defer gpa.free(alpha);
    for (0..fusions) |f| {
        var peak: f32 = -std.math.inf(f32);
        for (0..g.taps_n) |j| {
            const v: f32 = @bitCast(@as(u32, fuse_src[f * g.taps_n + j]) << 16);
            peak = @max(peak, v);
            alpha[f * g.taps_n + j] = v;
        }
        var sum: f32 = 0;
        for (0..g.taps_n) |j| {
            alpha[f * g.taps_n + j] = @exp(alpha[f * g.taps_n + j] - peak);
            sum += alpha[f * g.taps_n + j];
        }
        for (0..g.taps_n) |j| alpha[f * g.taps_n + j] /= sum;
    }
    w.alpha = try l.upload(std.mem.sliceAsBytes(alpha));
    w.mask = try l.raw("mask_embed", &.{g.hidden});
    w.norm = try l.raw("norm.weight", &.{g.hidden});
    w.hidden_w = try l.raw("markov_head.hidden_out.weight", &.{ g.hidden, rank });
    w.hidden_b = try l.raw("markov_head.hidden_out.bias", &.{g.hidden});
    w.markov = try l.raw("markov_head.markov_w1.weight", &.{ markov_vocab, rank });
    w.rnn = try l.raw("markov_head.rnn_proj.weight", &.{ 3 * rank, 2 * g.hidden + 2 * rank });
    w.rnn_b = try l.raw("markov_head.rnn_proj.bias", &.{3 * rank});
    if (!use_target_fitq) {
        var target = try core.Checkpoint.openModelPrefixes(gpa, io, target_dir, &.{"model.llm.unembed.weight"});
        defer target.close();
        const source = try target.expect("model.llm.unembed.weight", .bf16, &.{ vocab, g.hidden });
        if (valid == 0 or valid > vocab) return error.UnsupportedDSparkVocab;
        var aligned: ?[]u16 = null;
        defer if (aligned) |buf| gpa.free(buf);
        const src: []const u16 = if (@intFromPtr(source.bytes.ptr) % @alignOf(u16) == 0)
            @as([*]const u16, @ptrCast(@alignCast(source.bytes.ptr)))[0 .. valid * g.hidden]
        else blk: {
            const buf = try gpa.alloc(u16, valid * g.hidden);
            @memcpy(std.mem.sliceAsBytes(buf), source.bytes[0 .. valid * g.hidden * 2]);
            aligned = buf;
            break :blk buf;
        };
        const table = try gpa.alloc(u16, cuda.modelopt.padded(valid) * g.hidden);
        defer gpa.free(table);
        cuda.qmmf.packBf16(table, src, valid, g.hidden);
        w.unembed = cuda.modelopt.bf16Weight(try l.upload(std.mem.sliceAsBytes(table)), valid, g.hidden);
    }
    return w;
}

pub const Kernels = @import("dspark_ops.zig").Kernels;

pub const Context = struct {
    g: Geometry,
    k: [max_layers]DeviceBuffer = undefined,
    v: [max_layers]DeviceBuffer = undefined,
    rings: [max_layers]u32 = @splat(0),
    global_ring: u32 = 0,
    limit: u32,
    kv_int8: bool = false,
    photon_layer: ?usize = null,
    k_loc: ?DeviceBuffer = null,
    v_loc: ?DeviceBuffer = null,
    photon_pend: ?DeviceBuffer = null,
    photon_hist: ?DeviceBuffer = null,
    photon_pend_len: u32 = 0,
    photon_chunks: u64 = 0,
    newest: DeviceBuffer,
    from: u64 = 0,
    end: u64 = 0,

    pub fn init(d: *const cuda.Driver, g: Geometry, capacity: u32) !Context {
        return initWithOpts(d, g, capacity, false);
    }

    pub fn initWithOpts(d: *const cuda.Driver, g: Geometry, capacity: u32, kv_int8: bool) !Context {
        if (capacity == 0 or capacity > std.math.maxInt(u32) - rows) return error.DSparkContextFull;
        var c: Context = .{
            .g = g,
            .global_ring = globalRing(capacity),
            .limit = capacity,
            .kv_int8 = kv_int8,
            .newest = undefined,
        };
        for (0..g.layers) |i| c.rings[i] = g.ringFor(i, capacity);
        var made: usize = 0;
        errdefer for (0..made) |i| {
            c.k[i].free();
            c.v[i].free();
        };
        for (0..g.layers) |i| {
            const bytes = g.layerBytes(i, capacity, kv_int8);
            c.k[i] = try DeviceBuffer.alloc(d, bytes);
            c.v[i] = DeviceBuffer.alloc(d, bytes) catch |e| {
                c.k[i].free();
                return e;
            };
            made += 1;
        }
        c.newest = try DeviceBuffer.alloc(d, g.hidden * 2);
        return c;
    }

    pub fn initPhoton(d: *const cuda.Driver, g: Geometry, capacity: u32, photon_layer: usize) !Context {
        if (capacity == 0 or capacity > std.math.maxInt(u32) - rows or photon_layer >= g.layers) return error.DSparkContextFull;
        var c: Context = .{
            .g = g,
            .global_ring = globalRing(capacity),
            .limit = capacity,
            .kv_int8 = true,
            .photon_layer = photon_layer,
            .newest = undefined,
        };
        for (0..g.layers) |i| {
            c.rings[i] = if (i == photon_layer) photonCoarseRing(capacity) else g.ringFor(i, capacity);
        }
        var made: usize = 0;
        errdefer {
            if (c.k_loc) |*b| b.free();
            if (c.v_loc) |*b| b.free();
            if (c.photon_pend) |*b| b.free();
            if (c.photon_hist) |*b| b.free();
            for (0..made) |i| {
                c.k[i].free();
                c.v[i].free();
            }
        }
        for (0..g.layers) |i| {
            const bytes: usize = if (i == photon_layer)
                @as(usize, c.rings[i]) * (g.kv + g.kv_heads * 2)
            else
                g.layerBytes(i, capacity, false);
            c.k[i] = try DeviceBuffer.alloc(d, bytes);
            c.v[i] = DeviceBuffer.alloc(d, bytes) catch |e| {
                c.k[i].free();
                return e;
            };
            made += 1;
        }
        c.k_loc = try DeviceBuffer.alloc(d, @as(usize, photon_local_ring) * g.kv * 2);
        c.v_loc = try DeviceBuffer.alloc(d, @as(usize, photon_local_ring) * g.kv * 2);
        c.photon_pend = try DeviceBuffer.alloc(d, (@as(usize, photon_c) - 1) * g.hidden * 2);
        c.photon_hist = try DeviceBuffer.alloc(d, (photon_r - 1) * g.hidden * 4);
        c.newest = try DeviceBuffer.alloc(d, g.hidden * 2);
        return c;
    }

    pub fn deinit(c: *Context) void {
        c.newest.free();
        if (c.k_loc) |*b| b.free();
        if (c.v_loc) |*b| b.free();
        if (c.photon_pend) |*b| b.free();
        if (c.photon_hist) |*b| b.free();
        for (0..c.g.layers) |i| {
            c.k[i].free();
            c.v[i].free();
        }
    }

    pub const Span = struct { from: u64, end: u64 };

    pub fn admit(c: *const Context, start: u64, n: usize) !Span {
        if (start < c.end) return error.DraftContextGap;
        const from = if (start > c.end) start else c.from;
        if (start + n - from > c.limit) return error.DSparkContextFull;
        return .{ .from = from, .end = start + n };
    }
};

pub const Target = struct {
    w: *const wts.Weights,
    lane: *const cuda.qmmf.Lane,
    unembed: ?Lane = null,
    fitq_k: ?*const cuda.fitq.Kernels = null,
    loop_k: ?*const loop_math.Kernels = null,
    fitq_s: ?*const loop_fitq.Scratch = null,
};
pub const Head = @import("dspark_head.zig").Head;

test "dspark geometry: global KV INT8 halves global layer bytes while leaving local SWA layers BF16" {
    var g: Geometry = .{
        .hidden = 4608,
        .layers = 5,
        .q_heads = 48,
        .kv_heads = 8,
        .query = 48 * 128,
        .kv = 8 * 128,
        .inter = 18432,
        .taps_n = 8,
        .window = 1024,
        .rope_theta = 1_000_000.0,
    };
    g.local[0] = true;
    g.local[1] = true;
    g.local[2] = false;
    g.local[3] = true;
    g.local[4] = true;
    // Local layer unchanged under kv_int8.
    try std.testing.expectEqual(@as(usize, (1024 + 8) * 1024 * 2), g.layerBytes(0, 131_072, false));
    try std.testing.expectEqual(@as(usize, (1024 + 8) * 1024 * 2), g.layerBytes(0, 131_072, true));
    // Global layer 2: BF16 = 131080 * 2048 B/tensor; INT8 = 131080 * 1040 B/tensor (130 B/head).
    try std.testing.expectEqual(@as(usize, 131_080 * 2048), g.layerBytes(2, 131_072, false));
    try std.testing.expectEqual(@as(usize, 131_080 * 1040), g.layerBytes(2, 131_072, true));
    const bf16_131k = g.streamBytes(131_072);
    const i8_131k = g.streamBytesWithOpts(131_072, true);
    try std.testing.expectEqual(bf16_131k - 2 * 131_080 * (2048 - 1040), i8_131k);
}
