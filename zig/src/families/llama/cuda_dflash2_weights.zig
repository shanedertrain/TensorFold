//! CUDA weight loader for Llama DFlash2 checkpoints: BF16 safetensors or FITQ 1.0 model.fitq (plain8/t6/t5/t4/exact).
const std = @import("std");
const core = @import("core");
const cuda = @import("cuda");
const dc = @import("dflash2_config.zig");

const DeviceBuffer = cuda.DeviceBuffer;
const Weight = cuda.qmmf.Weight;
const fq = cuda.fitq;
const fqd = cuda.fitq_dense;
const Record = core.fitq.Record;

/// One drafter linear projection: exact BF16 lane weight or repacked FITQ 1.0 matrix.
pub const Linear = union(enum) {
    exact: Weight,
    coded: fqd.Mat,
};

pub const Layer = struct {
    in_norm: u64,
    post_norm: u64,
    q_norm: u64,
    k_norm: u64,
    q: Linear,
    k: Linear,
    v: Linear,
    o: Linear,
    gate: Linear,
    up: Linear,
    down: Linear,
    aconv_base: u64,
    aconv_proj: Linear,
    mconv_base: u64,
    mconv_proj: Linear,
    qkv_tab: ?usize = null,
    kv_tab: ?usize = null,
    q_tab: ?usize = null,
    k_tab: ?usize = null,
    v_tab: ?usize = null,
    o_tab: ?usize = null,
    gu_tab: ?usize = null,
    gate_tab: ?usize = null,
    up_tab: ?usize = null,
    down_tab: ?usize = null,
    aconv_tab: ?usize = null,
    mconv_tab: ?usize = null,
};

pub const Weights = struct {
    gpa: std.mem.Allocator,
    config: dc.Config,
    buffers: std.ArrayList(DeviceBuffer) = .empty,
    layers: []Layer = &.{},
    fc: Linear = undefined,
    fc_tab: ?usize = null,
    hidden_norm: u64 = 0,
    norm: u64 = 0,
    hidden_proj: Linear = undefined,
    hidden_proj_tab: ?usize = null,
    pred_cb: u64 = 0,
    succ_cb: u64 = 0,
    fitq_kit: ?fqd.Kit = null,
    coded_count: usize = 0,
    has_exact: bool = false,
    total_bytes: u64 = 0,

    pub fn deinit(w: *Weights) void {
        if (w.fitq_kit) |*kit| kit.deinit();
        for (w.buffers.items) |*b| b.free();
        w.buffers.deinit(w.gpa);
        w.gpa.free(w.layers);
    }

    fn alloc(w: *Weights, d: *const cuda.Driver, bytes: usize) !DeviceBuffer {
        try w.buffers.ensureUnusedCapacity(w.gpa, 1);
        const b = try DeviceBuffer.alloc(d, @max(bytes, 256));
        w.buffers.appendAssumeCapacity(b);
        w.total_bytes += b.len;
        return b;
    }

    fn uploadBytes(w: *Weights, d: *const cuda.Driver, bytes: []const u8) !u64 {
        const b = try w.alloc(d, bytes.len);
        if (bytes.len > 0) try b.upload(0, bytes);
        return b.ptr;
    }
};

fn admitCoded(index: core.fitq.Index, r: *const Record, n: usize, k: usize) !void {
    if ((r.kind != .@"packed" and r.kind != .plain8) or r.rank != 2 or r.shape[0] != n or r.shape[1] != k)
        return error.UnexpectedDFlash2Tensor;
    const code: fq.Code = switch (r.kind) {
        .plain8 => .plain8,
        else => fq.Code.parse(@tagName(r.code orelse return error.UnexpectedDFlash2Tensor)) orelse return error.UnexpectedDFlash2Tensor,
    };
    _ = try fq.layout(code, @intCast(n), @intCast(k));
    if (!std.math.isPowerOfTwo(r.rot_in) or r.rot_in > fq.host.max_rot_in or k % r.rot_in != 0)
        return error.UnexpectedDFlash2Tensor;
    if (r.rot_out != 0 and (!std.math.isPowerOfTwo(r.rot_out) or n % r.rot_out != 0))
        return error.UnexpectedDFlash2Tensor;
    if (r.sign_in) |sn| {
        const sr = index.find(sn) orelse return error.UnexpectedDFlash2Tensor;
        if (sr.kind != .signs or sr.rank != 1 or sr.shape[0] != k) return error.UnexpectedDFlash2Tensor;
    }
}

fn admitLin(index: core.fitq.Index, name: []const u8, n: usize, k: usize, seen: *usize) !void {
    const r = index.find(name) orelse return error.MissingDFlash2Tensor;
    if (r.kind == .exact) {
        if (r.dtype != .bf16 or r.rank != 2 or r.shape[0] != n or r.shape[1] != k) return error.UnexpectedDFlash2Tensor;
    } else {
        try admitCoded(index, r, n, k);
    }
    seen.* += 1;
}

fn admitExact(index: core.fitq.Index, name: []const u8, shape: []const usize, seen: *usize) !void {
    const r = index.find(name) orelse return error.MissingDFlash2Tensor;
    if (r.kind != .exact or r.dtype != .bf16 or r.rank != shape.len) return error.UnexpectedDFlash2Tensor;
    for (shape, 0..) |dim, i| if (r.shape[i] != dim) return error.UnexpectedDFlash2Tensor;
    seen.* += 1;
}

/// Pure host-side FITQ 1.0 schema admission for a DFlash2 drafter (exact 51 tensors + optional sign vectors).
pub fn admitFitq(index: core.fitq.Index, c: dc.Config) !void {
    const h = c.hidden;
    const qw = c.queryWidth();
    const kvw = c.kvWidth();
    const m = c.intermediate;
    const cp = c.convProjWidth();
    var seen: usize = 0;
    try admitLin(index, "fc.weight", h, c.tap_count * h, &seen);
    try admitExact(index, "hidden_norm.weight", &.{h}, &seen);
    try admitExact(index, "norm.weight", &.{h}, &seen);
    try admitLin(index, "candidate_selector.hidden_projection.weight", c.sel_rank, h, &seen);
    try admitExact(index, "candidate_selector.predecessor_codebook", &.{ c.vocab, c.sel_rank }, &seen);
    try admitExact(index, "candidate_selector.successor_codebook", &.{ c.vocab, c.sel_rank }, &seen);
    var buf: [128]u8 = undefined;
    for (0..c.layers) |i| {
        try admitExact(index, try std.fmt.bufPrint(&buf, "layers.{d}.input_layernorm.weight", .{i}), &.{h}, &seen);
        try admitExact(index, try std.fmt.bufPrint(&buf, "layers.{d}.post_attention_layernorm.weight", .{i}), &.{h}, &seen);
        try admitExact(index, try std.fmt.bufPrint(&buf, "layers.{d}.self_attn.q_norm.weight", .{i}), &.{c.head_dim}, &seen);
        try admitExact(index, try std.fmt.bufPrint(&buf, "layers.{d}.self_attn.k_norm.weight", .{i}), &.{c.head_dim}, &seen);
        try admitLin(index, try std.fmt.bufPrint(&buf, "layers.{d}.self_attn.q_proj.weight", .{i}), qw, h, &seen);
        try admitLin(index, try std.fmt.bufPrint(&buf, "layers.{d}.self_attn.k_proj.weight", .{i}), kvw, h, &seen);
        try admitLin(index, try std.fmt.bufPrint(&buf, "layers.{d}.self_attn.v_proj.weight", .{i}), kvw, h, &seen);
        try admitLin(index, try std.fmt.bufPrint(&buf, "layers.{d}.self_attn.o_proj.weight", .{i}), h, qw, &seen);
        try admitLin(index, try std.fmt.bufPrint(&buf, "layers.{d}.mlp.gate_proj.weight", .{i}), m, h, &seen);
        try admitLin(index, try std.fmt.bufPrint(&buf, "layers.{d}.mlp.up_proj.weight", .{i}), m, h, &seen);
        try admitLin(index, try std.fmt.bufPrint(&buf, "layers.{d}.mlp.down_proj.weight", .{i}), h, m, &seen);
        try admitExact(index, try std.fmt.bufPrint(&buf, "layers.{d}.attention_conv.base_kernel", .{i}), &.{ 2, c.conv_k, h }, &seen);
        try admitLin(index, try std.fmt.bufPrint(&buf, "layers.{d}.attention_conv.kernel_projection.weight", .{i}), cp, h, &seen);
        try admitExact(index, try std.fmt.bufPrint(&buf, "layers.{d}.mlp_conv.base_kernel", .{i}), &.{ 2, c.conv_k, h }, &seen);
        try admitLin(index, try std.fmt.bufPrint(&buf, "layers.{d}.mlp_conv.kernel_projection.weight", .{i}), cp, h, &seen);
    }
    var non_signs: usize = 0;
    for (index.records) |r| if (r.kind != .signs) {
        non_signs += 1;
    };
    if (non_signs != seen) return error.UnusedDFlash2Tensors;
}

fn fitqFolder(io: std.Io, dir: []const u8) !bool {
    const coded = try core.fitq.present(io, dir);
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

const Loader = struct {
    gpa: std.mem.Allocator,
    w: *Weights,
    d: *const cuda.Driver,
    s: cuda.Stream,
    pack: *const cuda.modelopt.Packer,
    fk: ?*const fq.Kernels = null,
    stage: ?DeviceBuffer = null,
    ones: ?DeviceBuffer = null,
    signs: std.StringHashMapUnmanaged(u64) = .empty,

    fn deinit(l: *Loader) void {
        if (l.ones) |*b| b.free();
        if (l.stage) |*b| b.free();
        l.signs.deinit(l.gpa);
    }

    fn ensureStage(l: *Loader, len: usize) !*DeviceBuffer {
        if (l.stage == null or l.stage.?.len < len) {
            if (l.stage) |*old| old.free();
            l.stage = try DeviceBuffer.alloc(l.d, @max(len, 256));
        }
        return &l.stage.?;
    }

    fn ensureOnes(l: *Loader, k: u32) !u64 {
        const need = fq.rowPitch(k);
        if (l.ones == null or l.ones.?.len < need) {
            if (l.ones) |*old| {
                try l.s.synchronize();
                old.free();
            }
            const b = try DeviceBuffer.alloc(l.d, @max(need, 256));
            try b.fill8(1, l.s.handle);
            l.ones = b;
        }
        return l.ones.?.ptr;
    }

    fn packBf16(l: *Loader, bytes: []const u8, n: usize, k: usize) !Weight {
        const stg = try l.ensureStage(bytes.len);
        try stg.upload(0, bytes);
        const b = try l.w.alloc(l.d, cuda.modelopt.padded(n) * k * 2);
        try l.pack.bf16Lane(l.s, stg.ptr, b.ptr, n, k);
        try l.s.synchronize();
        return cuda.modelopt.bf16Weight(b.ptr, n, k);
    }

    fn signPtr(l: *Loader, file: *const core.fitq.File, name: []const u8) !u64 {
        if (l.signs.get(name)) |ptr| return ptr;
        const r = file.record(name) orelse return error.UnexpectedDFlash2Tensor;
        if (r.kind != .signs) return error.UnexpectedDFlash2Tensor;
        const ptr = try l.w.uploadBytes(l.d, r.parts.bits);
        try l.signs.put(l.gpa, name, ptr);
        return ptr;
    }

    fn fitqLin(l: *Loader, file: *const core.fitq.File, name: []const u8, n: usize, k: usize) !Linear {
        const r = file.record(name) orelse return error.MissingDFlash2Tensor;
        if (r.kind == .exact) {
            l.w.has_exact = true;
            return .{ .exact = try l.packBf16(r.parts.data, n, k) };
        }
        const code: fq.Code = if (r.kind == .plain8) .plain8 else fq.Code.parse(@tagName(r.code.?)).?;
        const src = if (r.kind == .plain8) r.parts.u8 else r.parts.streams;
        const stg = try l.ensureStage(src.len);
        try stg.upload(0, src);
        const wb = try l.w.alloc(l.d, try fq.layout(code, @intCast(n), @intCast(k)));
        try l.fk.?.repack(l.s, code, stg.ptr, @intCast(n), @intCast(k), wb.ptr);
        try l.s.synchronize();
        const srow = try l.w.uploadBytes(l.d, r.parts.s_row);
        const osign: u64 = if (r.rot_out > 1) try l.w.uploadBytes(l.d, r.parts.out_signs) else 0;
        const isign: u64 = if (r.sign_in) |sn| try l.signPtr(file, sn) else 0;
        var mat: fq.Matrix = .{ .code = code, .n = @intCast(n), .k = @intCast(k), .w = wb.ptr, .srow = srow, .osign = osign, .unit = if (r.kind == .@"packed") r.unit else 1.0, .rot_in = @intCast(r.rot_in), .rot_out = @intCast(@max(r.rot_out, 1)) };
        if (code.hasVsum()) {
            const vb = try l.w.alloc(l.d, fq.host.rows128(@intCast(n)) * 4);
            try fqd.rowSumsInto(l.s, l.fk.?, try l.ensureOnes(@intCast(k)), mat, vb.ptr);
            mat.vsum = vb.ptr;
        }
        l.w.coded_count += 1;
        return .{ .coded = .{ .m = mat, .isign = isign } };
    }

    fn fitqVec(l: *Loader, file: *const core.fitq.File, name: []const u8) !u64 {
        const r = file.record(name) orelse return error.MissingDFlash2Tensor;
        return l.w.uploadBytes(l.d, r.parts.data);
    }

    fn ckMat(l: *Loader, ck: *core.Checkpoint, name: []const u8, n: usize, k: usize) !Linear {
        const t = try ck.expect(name, .bf16, &.{ n, k });
        l.w.has_exact = true;
        return .{ .exact = try l.packBf16(t.bytes, n, k) };
    }

    fn ckVec(l: *Loader, ck: *core.Checkpoint, name: []const u8, shape: []const usize) !u64 {
        const t = try ck.expect(name, .bf16, shape);
        return l.w.uploadBytes(l.d, t.bytes);
    }
};

fn addCall(gpa: std.mem.Allocator, calls: *std.ArrayList(fqd.Call), lin: Linear, n: usize, max_rows: u32) !?usize {
    if (lin != .coded) return null;
    var c = try fqd.Call.of(lin.coded, 0, @intCast(n));
    c.max_rows = max_rows;
    const idx = calls.items.len;
    try calls.append(gpa, c);
    return idx;
}

fn buildCalls(gpa: std.mem.Allocator, calls: *std.ArrayList(fqd.Call), w: *Weights, block_rows: u32) !void {
    const c = w.config;
    const h = c.hidden;
    const qw = c.queryWidth();
    const kvw = c.kvWidth();
    const m = c.intermediate;
    const cp = c.convProjWidth();
    w.fc_tab = try addCall(gpa, calls, w.fc, h, 256);
    w.hidden_proj_tab = try addCall(gpa, calls, w.hidden_proj, c.sel_rank, block_rows);
    for (w.layers) |*ly| {
        if (ly.q == .coded and ly.k == .coded and ly.v == .coded) {
            var qkv: fqd.Call = .{ .max_rows = block_rows };
            try qkv.add(ly.q.coded, 0, @intCast(qw));
            try qkv.add(ly.k.coded, 0, @intCast(kvw));
            try qkv.add(ly.v.coded, 0, @intCast(kvw));
            ly.qkv_tab = calls.items.len;
            try calls.append(gpa, qkv);
        } else {
            ly.q_tab = try addCall(gpa, calls, ly.q, qw, block_rows);
            ly.k_tab = try addCall(gpa, calls, ly.k, kvw, 256);
            ly.v_tab = try addCall(gpa, calls, ly.v, kvw, 256);
        }
        if (ly.k == .coded and ly.v == .coded) {
            var kv: fqd.Call = .{ .max_rows = 256 };
            try kv.add(ly.k.coded, 0, @intCast(kvw));
            try kv.add(ly.v.coded, 0, @intCast(kvw));
            ly.kv_tab = calls.items.len;
            try calls.append(gpa, kv);
        } else {
            if (ly.k_tab == null) ly.k_tab = try addCall(gpa, calls, ly.k, kvw, 256);
            if (ly.v_tab == null) ly.v_tab = try addCall(gpa, calls, ly.v, kvw, 256);
        }
        ly.o_tab = try addCall(gpa, calls, ly.o, h, block_rows);
        if (ly.gate == .coded and ly.up == .coded) {
            var gu: fqd.Call = .{ .max_rows = block_rows };
            try gu.add(ly.gate.coded, 0, @intCast(m));
            try gu.add(ly.up.coded, 0, @intCast(m));
            ly.gu_tab = calls.items.len;
            try calls.append(gpa, gu);
        } else {
            ly.gate_tab = try addCall(gpa, calls, ly.gate, m, block_rows);
            ly.up_tab = try addCall(gpa, calls, ly.up, m, block_rows);
        }
        ly.down_tab = try addCall(gpa, calls, ly.down, h, block_rows);
        ly.aconv_tab = try addCall(gpa, calls, ly.aconv_proj, cp, block_rows);
        ly.mconv_tab = try addCall(gpa, calls, ly.mconv_proj, cp, block_rows);
    }
}

/// Load all 51 DFlash2 tensors from `dir` (FITQ `model.fitq` or BF16 safetensors) into device buffers.
pub fn load(gpa: std.mem.Allocator, io: std.Io, d: *const cuda.Driver, s: cuda.Stream, fk: *const fq.Kernels, dir: []const u8, c: dc.Config, fitq_target: ?core.fitq.Target, block_rows: u32, kit_cap: u32) !Weights {
    var w: Weights = .{ .gpa = gpa, .config = c };
    errdefer w.deinit();
    w.layers = try gpa.alloc(Layer, c.layers);
    var pack = try cuda.modelopt.Packer.load(d);
    defer pack.unload();
    const h = c.hidden;
    const qw = c.queryWidth();
    const kvw = c.kvWidth();
    const m = c.intermediate;
    const cp = c.convProjWidth();
    var buf: [128]u8 = undefined;

    if (try fitqFolder(io, dir)) {
        var file = try core.fitq.File.open(gpa, io, dir, .{ .records = .home });
        defer file.close(io);
        if (file.partial != null) return error.DrafterFitqPartial;
        if (fitq_target) |ft| {
            var why: core.fitq.Why = .{};
            core.fitq.pairDrafter(&file, ft, &why) catch |err| {
                std.log.err("llama dflash2: {s} does not pair with served FITQ target: {s}", .{ dir, why.text() });
                return err;
            };
        }
        try admitFitq(file.index, c);
        var l: Loader = .{ .gpa = gpa, .w = &w, .d = d, .s = s, .pack = &pack, .fk = fk };
        defer l.deinit();
        w.fc = try l.fitqLin(&file, "fc.weight", h, c.tap_count * h);
        w.hidden_norm = try l.fitqVec(&file, "hidden_norm.weight");
        w.norm = try l.fitqVec(&file, "norm.weight");
        w.hidden_proj = try l.fitqLin(&file, "candidate_selector.hidden_projection.weight", c.sel_rank, h);
        w.pred_cb = try l.fitqVec(&file, "candidate_selector.predecessor_codebook");
        w.succ_cb = try l.fitqVec(&file, "candidate_selector.successor_codebook");
        for (w.layers, 0..) |*ly, i| {
            ly.* = .{
                .in_norm = try l.fitqVec(&file, try std.fmt.bufPrint(&buf, "layers.{d}.input_layernorm.weight", .{i})),
                .post_norm = try l.fitqVec(&file, try std.fmt.bufPrint(&buf, "layers.{d}.post_attention_layernorm.weight", .{i})),
                .q_norm = try l.fitqVec(&file, try std.fmt.bufPrint(&buf, "layers.{d}.self_attn.q_norm.weight", .{i})),
                .k_norm = try l.fitqVec(&file, try std.fmt.bufPrint(&buf, "layers.{d}.self_attn.k_norm.weight", .{i})),
                .q = try l.fitqLin(&file, try std.fmt.bufPrint(&buf, "layers.{d}.self_attn.q_proj.weight", .{i}), qw, h),
                .k = try l.fitqLin(&file, try std.fmt.bufPrint(&buf, "layers.{d}.self_attn.k_proj.weight", .{i}), kvw, h),
                .v = try l.fitqLin(&file, try std.fmt.bufPrint(&buf, "layers.{d}.self_attn.v_proj.weight", .{i}), kvw, h),
                .o = try l.fitqLin(&file, try std.fmt.bufPrint(&buf, "layers.{d}.self_attn.o_proj.weight", .{i}), h, qw),
                .gate = try l.fitqLin(&file, try std.fmt.bufPrint(&buf, "layers.{d}.mlp.gate_proj.weight", .{i}), m, h),
                .up = try l.fitqLin(&file, try std.fmt.bufPrint(&buf, "layers.{d}.mlp.up_proj.weight", .{i}), m, h),
                .down = try l.fitqLin(&file, try std.fmt.bufPrint(&buf, "layers.{d}.mlp.down_proj.weight", .{i}), h, m),
                .aconv_base = try l.fitqVec(&file, try std.fmt.bufPrint(&buf, "layers.{d}.attention_conv.base_kernel", .{i})),
                .aconv_proj = try l.fitqLin(&file, try std.fmt.bufPrint(&buf, "layers.{d}.attention_conv.kernel_projection.weight", .{i}), cp, h),
                .mconv_base = try l.fitqVec(&file, try std.fmt.bufPrint(&buf, "layers.{d}.mlp_conv.base_kernel", .{i})),
                .mconv_proj = try l.fitqLin(&file, try std.fmt.bufPrint(&buf, "layers.{d}.mlp_conv.kernel_projection.weight", .{i}), cp, h),
            };
        }
        try s.synchronize();
        var calls: std.ArrayList(fqd.Call) = .empty;
        defer calls.deinit(gpa);
        try buildCalls(gpa, &calls, &w, block_rows);
        if (calls.items.len > 0) w.fitq_kit = try fqd.Kit.init(gpa, d, fk, kit_cap, calls.items);
        return w;
    }

    var ck = try core.Checkpoint.openModel(gpa, io, dir);
    defer ck.close();
    var l: Loader = .{ .gpa = gpa, .w = &w, .d = d, .s = s, .pack = &pack };
    defer l.deinit();
    w.fc = try l.ckMat(&ck, "fc.weight", h, c.tap_count * h);
    w.hidden_norm = try l.ckVec(&ck, "hidden_norm.weight", &.{h});
    w.norm = try l.ckVec(&ck, "norm.weight", &.{h});
    w.hidden_proj = try l.ckMat(&ck, "candidate_selector.hidden_projection.weight", c.sel_rank, h);
    w.pred_cb = try l.ckVec(&ck, "candidate_selector.predecessor_codebook", &.{ c.vocab, c.sel_rank });
    w.succ_cb = try l.ckVec(&ck, "candidate_selector.successor_codebook", &.{ c.vocab, c.sel_rank });
    for (w.layers, 0..) |*ly, i| {
        ly.* = .{
            .in_norm = try l.ckVec(&ck, try std.fmt.bufPrint(&buf, "layers.{d}.input_layernorm.weight", .{i}), &.{h}),
            .post_norm = try l.ckVec(&ck, try std.fmt.bufPrint(&buf, "layers.{d}.post_attention_layernorm.weight", .{i}), &.{h}),
            .q_norm = try l.ckVec(&ck, try std.fmt.bufPrint(&buf, "layers.{d}.self_attn.q_norm.weight", .{i}), &.{c.head_dim}),
            .k_norm = try l.ckVec(&ck, try std.fmt.bufPrint(&buf, "layers.{d}.self_attn.k_norm.weight", .{i}), &.{c.head_dim}),
            .q = try l.ckMat(&ck, try std.fmt.bufPrint(&buf, "layers.{d}.self_attn.q_proj.weight", .{i}), qw, h),
            .k = try l.ckMat(&ck, try std.fmt.bufPrint(&buf, "layers.{d}.self_attn.k_proj.weight", .{i}), kvw, h),
            .v = try l.ckMat(&ck, try std.fmt.bufPrint(&buf, "layers.{d}.self_attn.v_proj.weight", .{i}), kvw, h),
            .o = try l.ckMat(&ck, try std.fmt.bufPrint(&buf, "layers.{d}.self_attn.o_proj.weight", .{i}), h, qw),
            .gate = try l.ckMat(&ck, try std.fmt.bufPrint(&buf, "layers.{d}.mlp.gate_proj.weight", .{i}), m, h),
            .up = try l.ckMat(&ck, try std.fmt.bufPrint(&buf, "layers.{d}.mlp.up_proj.weight", .{i}), m, h),
            .down = try l.ckMat(&ck, try std.fmt.bufPrint(&buf, "layers.{d}.mlp.down_proj.weight", .{i}), h, m),
            .aconv_base = try l.ckVec(&ck, try std.fmt.bufPrint(&buf, "layers.{d}.attention_conv.base_kernel", .{i}), &.{ 2, c.conv_k, h }),
            .aconv_proj = try l.ckMat(&ck, try std.fmt.bufPrint(&buf, "layers.{d}.attention_conv.kernel_projection.weight", .{i}), cp, h),
            .mconv_base = try l.ckVec(&ck, try std.fmt.bufPrint(&buf, "layers.{d}.mlp_conv.base_kernel", .{i}), &.{ 2, c.conv_k, h }),
            .mconv_proj = try l.ckMat(&ck, try std.fmt.bufPrint(&buf, "layers.{d}.mlp_conv.kernel_projection.weight", .{i}), cp, h),
        };
    }
    if (ck.unused() != 0) return error.UnusedDFlash2Tensors;
    return w;
}

/// Largest `lane.matmul` partial-sum scratch needed across exact BF16 drafter matrices.
pub fn maxPartBytes(lane: *const cuda.qmmf.Lane, c: dc.Config, block_rows: usize, absorb_rows: usize) usize {
    const h = c.hidden;
    const shapes_block = [_][2]usize{
        .{ c.queryWidth(), h }, .{ c.kvWidth(), h }, .{ h, c.queryWidth() },
        .{ c.intermediate, h }, .{ h, c.intermediate }, .{ c.convProjWidth(), h }, .{ c.sel_rank, h },
    };
    const shapes_absorb = [_][2]usize{ .{ h, c.tap_count * h }, .{ c.kvWidth(), h } };
    var part: usize = 0;
    for (shapes_block) |nk| for (1..block_rows + 1) |r| {
        part = @max(part, lane.partBytes(r, cuda.modelopt.bf16Weight(0, nk[0], nk[1])));
    };
    for (shapes_absorb) |nk| for (1..absorb_rows + 1) |r| {
        part = @max(part, lane.partBytes(r, cuda.modelopt.bf16Weight(0, nk[0], nk[1])));
    };
    return part;
}

test "DFlash2 FITQ host admission accepts plain8/t4/t6 3-layer Nanbeige drafter and catches planted faults" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const c = try dc.Config.parse(a, dc.nanbeige_fixture);
    var list: std.ArrayList(Record) = .empty;
    const add = struct {
        fn rec(al: std.mem.Allocator, ls: *std.ArrayList(Record), comptime fmt: []const u8, args: anytype, r: Record) !void {
            var x = r;
            x.name = try std.fmt.allocPrint(al, fmt, args);
            try ls.append(al, x);
        }
        fn ex(shape: [5]usize, rank: u8) Record {
            return .{ .name = "", .kind = .exact, .dtype = .bf16, .layer = -1, .role = "drafter", .rank = rank, .shape = shape };
        }
        fn p8(n: usize, k: usize, rot_in: usize, sn: ?[]const u8) Record {
            return .{ .name = "", .kind = .plain8, .layer = -1, .role = "drafter", .rank = 2, .shape = .{ n, k, 1, 1, 1 }, .rot_in = rot_in, .sign_in = sn };
        }
        fn pk(cd: core.fitq.Code, n: usize, k: usize, rot_in: usize, sn: ?[]const u8) Record {
            return .{ .name = "", .kind = .@"packed", .code = cd, .layer = -1, .role = "drafter", .rank = 2, .shape = .{ n, k, 1, 1, 1 }, .rot_in = rot_in, .sign_in = sn };
        }
    };
    try add.rec(a, &list, "DRAFT.in.h", .{}, .{ .name = "", .kind = .signs, .layer = -1, .role = "signs", .rank = 1, .shape = .{ c.hidden, 1, 1, 1, 1 }, .n = c.hidden, .block = 1024 });
    try add.rec(a, &list, "fc.weight", .{}, add.p8(c.hidden, c.tap_count * c.hidden, 1024, null));
    try add.rec(a, &list, "hidden_norm.weight", .{}, add.ex(.{ c.hidden, 1, 1, 1, 1 }, 1));
    try add.rec(a, &list, "norm.weight", .{}, add.ex(.{ c.hidden, 1, 1, 1, 1 }, 1));
    try add.rec(a, &list, "candidate_selector.hidden_projection.weight", .{}, add.p8(c.sel_rank, c.hidden, 1024, "DRAFT.in.h"));
    try add.rec(a, &list, "candidate_selector.predecessor_codebook", .{}, add.ex(.{ c.vocab, c.sel_rank, 1, 1, 1 }, 2));
    try add.rec(a, &list, "candidate_selector.successor_codebook", .{}, add.ex(.{ c.vocab, c.sel_rank, 1, 1, 1 }, 2));
    for (0..c.layers) |i| {
        try add.rec(a, &list, "layers.{d}.input_layernorm.weight", .{i}, add.ex(.{ c.hidden, 1, 1, 1, 1 }, 1));
        try add.rec(a, &list, "layers.{d}.post_attention_layernorm.weight", .{i}, add.ex(.{ c.hidden, 1, 1, 1, 1 }, 1));
        try add.rec(a, &list, "layers.{d}.self_attn.q_norm.weight", .{i}, add.ex(.{ c.head_dim, 1, 1, 1, 1 }, 1));
        try add.rec(a, &list, "layers.{d}.self_attn.k_norm.weight", .{i}, add.ex(.{ c.head_dim, 1, 1, 1, 1 }, 1));
        try add.rec(a, &list, "layers.{d}.self_attn.q_proj.weight", .{i}, add.pk(.t4, c.queryWidth(), c.hidden, 1024, "DRAFT.in.h"));
        try add.rec(a, &list, "layers.{d}.self_attn.k_proj.weight", .{i}, add.pk(.t4, c.kvWidth(), c.hidden, 1024, "DRAFT.in.h"));
        try add.rec(a, &list, "layers.{d}.self_attn.v_proj.weight", .{i}, add.pk(.t4, c.kvWidth(), c.hidden, 1024, "DRAFT.in.h"));
        try add.rec(a, &list, "layers.{d}.self_attn.o_proj.weight", .{i}, add.pk(.t6, c.hidden, c.queryWidth(), 512, null));
        try add.rec(a, &list, "layers.{d}.mlp.gate_proj.weight", .{i}, add.pk(.t4, c.intermediate, c.hidden, 1024, "DRAFT.in.h"));
        try add.rec(a, &list, "layers.{d}.mlp.up_proj.weight", .{i}, add.pk(.t4, c.intermediate, c.hidden, 1024, "DRAFT.in.h"));
        try add.rec(a, &list, "layers.{d}.mlp.down_proj.weight", .{i}, add.pk(.t5, c.hidden, c.intermediate, 1024, null));
        try add.rec(a, &list, "layers.{d}.attention_conv.base_kernel", .{i}, add.ex(.{ 2, c.conv_k, c.hidden, 1, 1 }, 3));
        try add.rec(a, &list, "layers.{d}.attention_conv.kernel_projection.weight", .{i}, add.p8(c.convProjWidth(), c.hidden, 1024, "DRAFT.in.h"));
        try add.rec(a, &list, "layers.{d}.mlp_conv.base_kernel", .{i}, add.ex(.{ 2, c.conv_k, c.hidden, 1, 1 }, 3));
        try add.rec(a, &list, "layers.{d}.mlp_conv.kernel_projection.weight", .{i}, add.p8(c.convProjWidth(), c.hidden, 1024, "DRAFT.in.h"));
    }
    const lt = struct {
        fn f(_: void, x: Record, y: Record) bool {
            return std.mem.order(u8, x.name, y.name) == .lt;
        }
    }.f;
    std.mem.sort(Record, list.items, {}, lt);
    const idx: core.fitq.Index = .{ .records = list.items };
    try admitFitq(idx, c);
    for (list.items) |*r| if (std.mem.eql(u8, r.name, "layers.0.self_attn.q_proj.weight")) {
        r.rot_in = 8192;
        try std.testing.expectError(error.UnexpectedDFlash2Tensor, admitFitq(idx, c));
        r.rot_in = 1024;
    };
    try add.rec(a, &list, "extra.weight", .{}, add.ex(.{ c.hidden, 1, 1, 1, 1 }, 1));
    std.mem.sort(Record, list.items, {}, lt);
    try std.testing.expectError(error.UnusedDFlash2Tensors, admitFitq(.{ .records = list.items }, c));
}
