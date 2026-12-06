//! Inkling 2 Mini's text checkpoint on one CUDA rank. Every scheduled visit shares these physical layer weights.
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const config = @import("config.zig");
const plan_ = @import("plan.zig");
const modelopt = @import("modelopt.zig");
const weights = @import("weights.zig");
const loop_fitq = @import("loop_fitq.zig");

pub const Controller = weights.Controller;
pub const Attention = weights.Attention;

/// Controller order is q, k, v and MLP, matching loop_math_cuda.messages' message layout.
pub const Layer = struct {
    attn: Attention,
    attn_conv: u64,
    mlp_norm: u64,
    mlp_conv: u64,
    router: u64,
    router_bias: u64,
    experts: modelopt.Layer,
    tfq3_experts: ?cuda.tfq3.MoeLayer = null,
    controllers: [4]Controller,
};

pub const Weights = struct {
    gpa: std.mem.Allocator,
    c: config.Config,
    full_text: config.Text,
    tp: config.Tp = .{},
    local_experts: u32 = 0,
    p: plan_.Plan,
    embed: u64 = 0,
    embed_norm: u64 = 0,
    norm: u64 = 0,
    unembed: u64 = 0,
    output_query: u64 = 0,
    attn_queries: []u64 = &.{},
    mlp_queries: []u64 = &.{},
    cross_qm: u64 = 0,
    cross_kv: u64 = 0,
    layers: []Layer = &.{},
    fitq: ?loop_fitq.Weights = null,
    buffers: std.ArrayList(cuda.DeviceBuffer) = .empty,
    tfq3_tables: ?cuda.DeviceBuffer = null,
    tfq4_tables: ?cuda.tfq4.UploadedTables = null,
    tfq3_layers: std.ArrayList(cuda.tfq3.OwnedMoeLayer) = .empty,
    bytes: usize = 0,

    pub fn hasTfq3(w: *const Weights) bool {
        return w.tfq3_tables != null or w.tfq4_tables != null or w.tfq3_layers.items.len > 0;
    }

    pub fn deinit(w: *Weights) void {
        if (w.fitq) |*f| f.deinit();
        for (w.tfq3_layers.items) |*l| l.deinit();
        w.tfq3_layers.deinit(w.gpa);
        if (w.tfq4_tables) |*t| t.free();
        if (w.tfq3_tables) |*t| t.free();
        for (w.buffers.items) |*b| b.free();
        w.buffers.deinit(w.gpa);
        w.gpa.free(w.layers);
        w.gpa.free(w.attn_queries);
        w.gpa.free(w.mlp_queries);
        w.* = undefined;
    }
};

/// All text tensors occupy one aligned device arena; expert uploads use this same bump allocator.
const Loader = struct {
    w: *Weights,
    arena: cuda.DeviceBuffer,
    used: usize = 0,
    d: *const cuda.Driver,
    io: ?std.Io,
    dir: ?[]const u8,
    is_fitq: bool = false,
    tp: config.Tp = .{},

    pub fn experts(l: *Loader, ck: *core.Checkpoint, c: *const config.Config, p: plan_.Plan, i: u32, out: *Layer) !void {
        out.tfq3_experts = null;
        if (l.is_fitq) {
            out.experts = std.mem.zeroes(modelopt.Layer);
            return;
        }
        if (p.layers[i].precision == .tfq3) {
            out.experts = std.mem.zeroes(modelopt.Layer);
            var fname_buf: [32]u8 = undefined;
            const fname = try std.fmt.bufPrint(&fname_buf, "layer_{d:0>2}.tffpw", .{i});
            const layer_path = try std.fs.path.join(l.w.gpa, &.{ l.dir.?, fname });
            defer l.w.gpa.free(layer_path);
            const t3_ptr: u64 = if (l.w.tfq3_tables) |t| t.ptr else 0;
            const t4_ptr: u64 = if (l.w.tfq4_tables) |t| t.lutPtr() else 0;
            const t4_kind: u32 = if (l.w.tfq4_tables) |t| t.table_kind else 0;
            var owned = try cuda.tfq3.uploadTfpwLayerHybrid(
                l.io.?,
                l.d,
                layer_path,
                t3_ptr,
                t4_ptr,
                t4_kind,
                c.text.experts,
                c.text.hidden,
                c.text.expert_inter,
                i,
            );
            errdefer owned.deinit();
            const layer_bytes = owned.w_buf.len + owned.s_buf.len + owned.m_buf.len;
            try l.w.tfq3_layers.append(l.w.gpa, owned);
            out.tfq3_experts = owned.layer;
            l.w.bytes += layer_bytes;
        } else {
            var prefix: [96]u8 = undefined;
            out.experts = try modelopt.load(l, ck, try std.fmt.bufPrint(&prefix, "model.llm.layers.{d}.mlp.experts.", .{i}), if (p.layers[i].precision == .nvfp4) .nvfp4 else .mxfp8, c.text.experts, c.text.hidden, c.text.expert_inter);
        }
    }

    pub fn alloc(l: *Loader, len: usize) !u64 {
        const at = std.mem.alignForward(usize, l.used, 256);
        const end = try std.math.add(usize, at, len);
        if (end > l.arena.len) return error.LoopWeightsOverflow;
        l.used = end;
        l.w.bytes += len;
        return l.arena.ptr + at;
    }

    pub fn put(l: *Loader, bytes: []const u8) !u64 {
        const p = try l.alloc(bytes.len);
        try l.arena.upload(p - l.arena.ptr, bytes);
        return p;
    }

    fn f32ToBf16(v: u32) u16 {
        const lsb = (v >> 16) & 1;
        return @truncate((v +% 0x7fff +% lsb) >> 16);
    }

    fn fetchBytes(l: *Loader, ck: *core.Checkpoint, name: []const u8, dtype: core.safetensors.DType, dims: []const usize, owned: *?[]u8) ![]const u8 {
        owned.* = null;
        if (ck.expect(name, dtype, dims)) |t| return t.bytes else |err| {
            if (!l.is_fitq or (dtype != .bf16 and dtype != .f32)) return err;
            const alt: core.safetensors.DType = if (dtype == .bf16) .f32 else .bf16;
            const t = try ck.expect(name, alt, dims);
            const n = if (alt == .f32) t.bytes.len / 4 else t.bytes.len / 2;
            if (dtype == .bf16) {
                const out = try l.w.gpa.alloc(u8, n * 2);
                owned.* = out;
                for (0..n) |i| {
                    const u = std.mem.readInt(u32, t.bytes[i * 4 ..][0..4], .little);
                    std.mem.writeInt(u16, out[i * 2 ..][0..2], f32ToBf16(u), .little);
                }
                return out;
            } else {
                const out = try l.w.gpa.alloc(u8, n * 4);
                owned.* = out;
                for (0..n) |i| {
                    const h = std.mem.readInt(u16, t.bytes[i * 2 ..][0..2], .little);
                    std.mem.writeInt(u32, out[i * 4 ..][0..4], @as(u32, h) << 16, .little);
                }
                return out;
            }
        }
    }

    pub fn tensor(l: *Loader, ck: *core.Checkpoint, comptime fmt: []const u8, args: anytype, dtype: core.safetensors.DType, dims: []const usize) !u64 {
        var buf: [256]u8 = undefined;
        const name = try std.fmt.bufPrint(&buf, fmt, args);
        if (l.is_fitq and isFitqManaged(name)) return 0;
        var owned: ?[]u8 = null;
        defer if (owned) |b| l.w.gpa.free(b);
        return l.put(try l.fetchBytes(ck, name, dtype, dims, &owned));
    }

    pub fn tensorRows(l: *Loader, ck: *core.Checkpoint, comptime fmt: []const u8, args: anytype, dtype: core.safetensors.DType, dims: []const usize, r0: usize, r1: usize) !u64 {
        var buf: [256]u8 = undefined;
        const name = try std.fmt.bufPrint(&buf, fmt, args);
        if (l.is_fitq and isFitqManaged(name)) return 0;
        var owned: ?[]u8 = null;
        defer if (owned) |b| l.w.gpa.free(b);
        const bytes = try l.fetchBytes(ck, name, dtype, dims, &owned);
        if (r0 == 0 and r1 == dims[0]) return l.put(bytes);
        const row_bytes = bytes.len / dims[0];
        return l.put(bytes[r0 * row_bytes .. r1 * row_bytes]);
    }

    pub fn tensorCols2d(l: *Loader, ck: *core.Checkpoint, comptime fmt: []const u8, args: anytype, dtype: core.safetensors.DType, rows_n: usize, cols_n: usize, c0: usize, c1: usize) !u64 {
        var buf: [256]u8 = undefined;
        const name = try std.fmt.bufPrint(&buf, fmt, args);
        if (l.is_fitq and isFitqManaged(name)) return 0;
        var owned: ?[]u8 = null;
        defer if (owned) |b| l.w.gpa.free(b);
        const bytes = try l.fetchBytes(ck, name, dtype, &.{ rows_n, cols_n }, &owned);
        if (c0 == 0 and c1 == cols_n) return l.put(bytes);
        const elem_bytes = bytes.len / (rows_n * cols_n);
        const out_row = (c1 - c0) * elem_bytes;
        const tmp = try l.w.gpa.alloc(u8, rows_n * out_row);
        defer l.w.gpa.free(tmp);
        for (0..rows_n) |r| {
            const src_off = (r * cols_n + c0) * elem_bytes;
            @memcpy(tmp[r * out_row ..][0..out_row], bytes[src_off..][0..out_row]);
        }
        return l.put(tmp);
    }
};

fn isFitqManaged(name: []const u8) bool {
    if (std.mem.eql(u8, name, "model.llm.embed.weight") or std.mem.eql(u8, name, "model.llm.unembed.weight")) return true;
    inline for (.{ ".attn.wq_du.weight", ".attn.wk_dv.weight", ".attn.wv_dv.weight", ".attn.wr_du.weight", ".attn.wo_ud.weight", ".attn.gate_attn.weight" }) |suf| {
        if (std.mem.endsWith(u8, name, suf)) return true;
    }
    return false;
}

fn checkpointBytes(ck: *const core.Checkpoint) !usize {
    var total: usize = 0;
    for (ck.files.items) |file| for (file.names.keys(), file.names.values()) |name, entry| {
        if (!std.mem.startsWith(u8, name, "model.llm.")) continue;
        if (ck.records) |idx| {
            const r = idx.find(name) orelse continue;
            if (r.kind != .exact or isFitqManaged(name)) continue;
        }
        const padded = std.mem.alignForward(usize, entry.end - entry.begin, 256);
        total = try std.math.add(usize, total, padded);
    };
    return total;
}

/// Load every text tensor (ModelOpt NVFP4/MXFP8 or FITQ 1.0 exact parts; coded parts via loop_fitq.load).
pub fn load(gpa: std.mem.Allocator, d: *const cuda.Driver, ck: *core.Checkpoint, c: *const config.Config, p: plan_.Plan) !Weights {
    return loadImpl(gpa, null, d, ck, c, p, null, .{});
}

/// Load every text tensor plus any directory-backed TFQ3 (`TFPW` v3 + `pw_v3_tables.bin`) expert layers.
pub fn loadWith(gpa: std.mem.Allocator, io: std.Io, d: *const cuda.Driver, ck: *core.Checkpoint, c: *const config.Config, p: plan_.Plan, dir: []const u8) !Weights {
    return loadImpl(gpa, io, d, ck, c, p, dir, .{});
}

/// Load text tensors sharded for TP rank `tp` (supports unlooped Inkling-2-Small FITQ at tp in {1, 2, 4, 8}).
pub fn loadWithTp(gpa: std.mem.Allocator, io: std.Io, d: *const cuda.Driver, ck: *core.Checkpoint, c: *const config.Config, p: plan_.Plan, dir: []const u8, tp: config.Tp) !Weights {
    return loadImpl(gpa, io, d, ck, c, p, dir, tp);
}

fn loadImpl(gpa: std.mem.Allocator, io_opt: ?std.Io, d: *const cuda.Driver, ck: *core.Checkpoint, c: *const config.Config, p: plan_.Plan, dir_opt: ?[]const u8, tp: config.Tp) !Weights {
    try tp.validate();
    const is_fitq = ck.records != null;
    if (c.text.loop == null and !is_fitq) return error.Inkling2LoopRequired;
    const local_text = try c.text.localText(tp.world);
    var local_c = c.*;
    local_c.text = local_text;
    const local_p = if (tp.world == 1) p else try plan_.build(&local_c.text, blk: {
        var precs: [config.max_layers]plan_.Precision = undefined;
        for (0..c.text.layers) |li| precs[li] = p.layers[li].precision;
        break :blk precs[0..c.text.layers];
    });
    var any_tfq3 = false;
    if (!is_fitq) for (p.layers[0..c.text.layers]) |layer| {
        switch (layer.precision) {
            .nvfp4, .mxfp8 => {},
            .tfq3 => any_tfq3 = true,
            .exl3 => return error.UnsupportedExpertFormat,
        }
    };
    if (any_tfq3 and (io_opt == null or dir_opt == null)) return error.UnsupportedExpertFormat;
    const total = try checkpointBytes(ck);
    var arena = try cuda.DeviceBuffer.alloc(d, @max(total, 256));
    var w: Weights = .{ .gpa = gpa, .c = local_c, .full_text = c.text, .tp = tp, .local_experts = c.text.experts / tp.world, .p = local_p };
    errdefer w.deinit();
    w.buffers.append(gpa, arena) catch |err| {
        arena.free();
        return err;
    };
    if (any_tfq3) {
        if (cuda.tfq3_format.hasTables(gpa, io_opt.?, dir_opt.?)) {
            const tables = try cuda.tfq3.uploadTables(gpa, io_opt.?, d, dir_opt.?);
            w.tfq3_tables = tables;
            w.bytes += tables.len;
        }
        if (try cuda.tfq4.uploadTablesOptional(gpa, io_opt.?, d, dir_opt.?)) |t4| {
            w.tfq4_tables = t4;
            w.bytes += t4.buf.len;
        }
        if (w.tfq3_tables == null and w.tfq4_tables == null) return error.MissingTfq3Tables;
    }
    w.layers = try gpa.alloc(Layer, c.text.layers);
    w.attn_queries = try gpa.alloc(u64, c.text.layers);
    w.mlp_queries = try gpa.alloc(u64, c.text.layers);
    var l: Loader = .{ .w = &w, .arena = arena, .d = d, .io = io_opt, .dir = dir_opt, .is_fitq = is_fitq, .tp = tp };
    try weights.fill(&l, ck, c, p);
    return w;
}
