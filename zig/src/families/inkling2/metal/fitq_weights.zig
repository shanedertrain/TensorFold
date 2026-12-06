//! FITQ 1.0 Metal loader and dispatch for Inkling-2-Mini.
const std = @import("std");
const mtl = @import("metal");
const core_fitq = @import("core").fitq;
const cfg = @import("../config.zig");
const layer_plan = @import("../plan.zig");
const ck = @import("../../../core/checkpoint_metal.zig");
const fx = @import("../../../core/fitq_experts_metal.zig");
const glue = @import("glue.zig");
const experts_mod = @import("experts.zig");
const state = @import("state.zig");
const model_file = @import("model.zig");

const Record = core_fitq.Record;
const Ref = state.Ref;

const DenseKey = struct { k: u32, rot_in: u32, code_mask: u32 };
const ExpertKey = [3]u32;

pub const DensePipes = struct {
    lib: mtl.Library,
    plan: mtl.Pipeline,
    rot_in: mtl.Pipeline,
    gemm: mtl.Pipeline,
    plan_sorted: ?mtl.Pipeline = null,
    rot: ?mtl.Pipeline = null,
    pgemm2: ?mtl.Pipeline = null,
};

pub const Dense = struct {
    n: u32,
    k: u32,
    rot_in: u32,
    signs: ?fx.View,
    table: fx.View,
    pipes: *const DensePipes,
};

pub const Layer = struct {
    qrg: ?Dense = null,
    kv: ?Dense = null,
    wq: ?Dense = null,
    wk: ?Dense = null,
    wv: ?Dense = null,
    wr: ?Dense = null,
    wo: ?Dense = null,
    gate: ?Dense = null,
    pipes: *const fx.Pipelines,
    tables: fx.Tables,
};

const DensePart = enum { picks0, items, head, sorted, pos, plans, xq, amax, xsum, tq, tamax, tsum };
const dense_chunk: u32 = 16;
const prompt_chunk: u32 = 64;
const prompt_batch: usize = 512;
const plan_stride: usize = 256;
const arena_cap: usize = 2 << 30;

pub const State = struct {
    gpa: std.mem.Allocator,
    opts: fx.Options,
    groups: u32,
    cores: u32 = 0,
    reduce: ?mtl.Pipeline = null,
    split: ?mtl.Buffer = null,
    buffers: std.ArrayList(mtl.Buffer) = .empty,
    bytes: u64 = 0,
    cur_arena: ?mtl.Buffer = null,
    arena_pos: usize = 0,
    arena_rem: usize = 0,
    embed_u8: ?fx.View = null,
    embed_scale: ?fx.View = null,
    unembed: ?Dense = null,
    layers: [24]Layer = undefined,
    dense_pipes: std.AutoHashMapUnmanaged(DenseKey, *DensePipes) = .empty,
    expert_pipes: std.AutoHashMapUnmanaged(ExpertKey, *fx.Pipelines) = .empty,
    dense_scratch: mtl.Buffer = undefined,
    dense_stride: usize = 0,
    dense_off: [@typeInfo(DensePart).@"enum".field_names.len]usize = undefined,
    moe_work: fx.Work = undefined,
    logits_bf16: mtl.Buffer = undefined,
    qrg_buf: mtl.Buffer = undefined,
    kv_buf: mtl.Buffer = undefined,
    gate_norm3: mtl.Buffer = undefined,
    gate_zeta3: mtl.Buffer = undefined,

    pub fn deinit(st: *State) void {
        if (st.split) |b| b.deinit();
        if (st.reduce) |p| p.deinit();
        for ([_]mtl.Buffer{ st.gate_zeta3, st.gate_norm3, st.kv_buf, st.qrg_buf, st.logits_bf16, st.dense_scratch }) |b| b.deinit();
        st.moe_work.deinit();
        var dit = st.dense_pipes.valueIterator();
        while (dit.next()) |p| {
            if (p.*.pgemm2) |x| x.deinit();
            if (p.*.rot) |x| x.deinit();
            if (p.*.plan_sorted) |x| x.deinit();
            for ([_]mtl.Pipeline{ p.*.gemm, p.*.rot_in, p.*.plan }) |x| x.deinit();
            p.*.lib.deinit();
            st.gpa.destroy(p.*);
        }
        st.dense_pipes.deinit(st.gpa);
        var eit = st.expert_pipes.valueIterator();
        while (eit.next()) |p| { p.*.deinit(); st.gpa.destroy(p.*); }
        st.expert_pipes.deinit(st.gpa);
        for (st.buffers.items) |b| b.deinit();
        st.buffers.deinit(st.gpa);
        st.gpa.destroy(st);
    }

    pub fn residentBytes(st: *const State) u64 { return st.bytes + st.dense_scratch.length() + st.moe_work.buf.length() + (if (st.moe_work.split) |b| b.length() else 0) + (if (st.split) |b| b.length() else 0) + st.logits_bf16.length(); }
    /// Declare all contiguous 2 GiB weight arenas resident for one command encoder.
    pub fn useArenas(st: *const State, e: mtl.ComputeEncoder) void { for (st.buffers.items) |b| e.useResource(b, mtl.ResourceUsage.read); }

    fn allocZero(st: *State, device: mtl.Device, nbytes: usize) !fx.View {
        const need = std.mem.alignForward(usize, @max(nbytes, 256), 256);
        if (st.cur_arena == null or st.arena_pos + need > st.cur_arena.?.length()) {
            const b = try device.buffer(@max(need, @min(arena_cap, @max(st.arena_rem, need))), mtl.ResourceOptions.shared);
            errdefer b.deinit();
            try st.buffers.append(st.gpa, b);
            st.bytes += b.length(); st.cur_arena = b; st.arena_pos = 0;
        }
        const off = st.arena_pos; st.arena_pos += need; st.arena_rem -|= need;
        return .{ .buffer = st.cur_arena.?, .offset = off };
    }

    fn allocView(st: *State, device: mtl.Device, bytes: []const u8) !fx.View {
        const v = try st.allocZero(device, bytes.len);
        if (bytes.len > 0) @memcpy(v.buffer.contents()[v.offset..][0..bytes.len], bytes);
        return v;
    }

    fn allocBuf(st: *State, device: mtl.Device, bytes: []const u8) !mtl.Buffer {
        const b = try device.buffer(@max(bytes.len, 256), mtl.ResourceOptions.shared);
        errdefer b.deinit();
        if (bytes.len > 0) @memcpy(b.contents()[0..bytes.len], bytes);
        try st.buffers.append(st.gpa, b); st.bytes += b.length();
        return b;
    }

    fn densePipesFor(st: *State, device: mtl.Device, k: u32, rot_in: u32, mask: u32) !*const DensePipes {
        const key: DenseKey = .{ .k = k, .rot_in = rot_in, .code_mask = mask };
        if (st.dense_pipes.get(key)) |p| return p;
        var o = st.opts; o.code_mask = mask;
        const text = try fx.libraryText(st.gpa, o, fx.valuesPerThread(k), rot_in);
        defer st.gpa.free(text);
        const lib = try mtl.Library.fromSource(device, text, mtl.CompileOptions.mlx());
        errdefer lib.deinit();
        const p = try st.gpa.create(DensePipes);
        errdefer st.gpa.destroy(p);
        p.* = .{
            .lib = lib, .plan = try mtl.Pipeline.init(device, lib, "fitq_moe_plan", false), .rot_in = try mtl.Pipeline.init(device, lib, "fitq_moe_rot_in", false), .gemm = try mtl.Pipeline.init(device, lib, "fitq_moe_gemm", false),
            .plan_sorted = if (st.opts.mpp) try mtl.Pipeline.init(device, lib, "fitq_moe_plan_sorted", false) else null,
            .rot = if (st.opts.mpp) try mtl.Pipeline.init(device, lib, "fitq_rot", false) else null,
            .pgemm2 = if (st.opts.mpp) try mtl.Pipeline.init(device, lib, "fitq_moe_pgemm2", false) else null,
        };
        if (st.opts.mpp and st.reduce == null) {
            st.reduce = try mtl.Pipeline.init(device, lib, "fitq_moe_reduce", false);
            st.cores = fx.gpuCores(device);
            st.split = try device.buffer(dense_chunk * 2 * fx.units_per_core * @as(usize, st.cores) * 128 * 4, mtl.ResourceOptions.shared);
        }
        try st.dense_pipes.put(st.gpa, key, p);
        return p;
    }

    fn splitCap(st: *const State, units: u32, kt: u32, rows: u32, n: u32, cap_bytes: usize, cap_waves: bool) u32 {
        if (st.split == null) return 1;
        const row_bytes = @as(usize, rows) * ((@as(usize, n) + 127) / 128 * 128) * 4;
        if (row_bytes == 0) return 1;
        var fit: u32 = @intCast(@min(@as(usize, fx.dense_ksplit_max), cap_bytes / row_bytes));
        if (cap_waves and units >= 16 and st.cores > 0) fit = @min(fit, @max((fx.resident_per_core * st.cores + units - 1) / units, 1));
        return if (fit <= 1) 1 else fx.ksplitOfMax(units, kt, st.cores, 0, fit);
    }

    fn splitOf(st: *const State, units: u32, kt: u32, rows: u32, n: u32) u32 {
        const b = st.split orelse return 1;
        return st.splitCap(units, kt, rows, n, b.length(), true);
    }

    fn expertPipesFor(st: *State, device: mtl.Device, gu_rot: u32, dn_rot: u32, mask: u32) !*const fx.Pipelines {
        const key: ExpertKey = .{ gu_rot, dn_rot, mask };
        if (st.expert_pipes.get(key)) |p| return p;
        var o = st.opts; o.code_mask = mask;
        const p = try st.gpa.create(fx.Pipelines);
        errdefer st.gpa.destroy(p);
        p.* = try fx.Pipelines.load(st.gpa, device, .{ .experts = 128, .dims = state.hidden, .width = state.intermediate, .gu_rot_in = gu_rot, .dn_rot_in = dn_rot }, o, st.groups);
        try st.expert_pipes.put(st.gpa, key, p);
        return p;
    }

    fn atSlot(st: *const State, slot: usize, p: DensePart) u64 { return st.dense_scratch.gpuAddress() + slot * st.dense_stride + st.dense_off[@intFromEnum(p)]; }
    fn at(st: *const State, p: DensePart) u64 { return st.atSlot(0, p); }
};

fn parseCode(r: *const Record) !fx.Code {
    return switch (r.kind) {
        .plain8 => .plain8,
        .@"packed" => std.meta.stringToEnum(fx.Code, @tagName(r.code orelse return error.UnexpectedInkling2Tensor)) orelse error.UnexpectedInkling2Tensor,
        else => error.UnexpectedInkling2Tensor,
    };
}

fn exactTensor(st: *State, device: mtl.Device, file: *const core_fitq.File, comptime fmt: []const u8, args: anytype, dtype: ck.DType, dims: []const usize) !ck.Tensor {
    var buf: [256]u8 = undefined;
    const name = try std.fmt.bufPrint(&buf, fmt, args);
    const r = file.record(name) orelse return error.UnexpectedInkling2Tensor;
    if (r.kind != .exact or r.dtype != dtype or r.rank != dims.len) return error.UnexpectedInkling2Tensor;
    for (dims, 0..) |d, i| if (r.shape[i] != d) return error.UnexpectedInkling2Tensor;
    const v = try st.allocView(device, r.parts.data);
    var shape: [5]usize = @splat(1);
    for (dims, 0..) |d, i| shape[i] = d;
    return .{ .buffer = v.buffer, .offset = v.offset, .dtype = dtype, .rank = @intCast(dims.len), .shape = shape, .bytes = r.parts.data.len };
}

fn loadSign(st: *State, device: mtl.Device, file: *const core_fitq.File, signs: *std.StringHashMapUnmanaged(fx.View), name: []const u8) !fx.View {
    if (signs.get(name)) |v| return v;
    const r = file.record(name) orelse return error.UnexpectedInkling2Tensor;
    if (r.kind != .signs) return error.UnexpectedInkling2Tensor;
    const v = try st.allocView(device, r.parts.bits);
    try signs.put(st.gpa, name, v);
    return v;
}

fn loadMatrix(st: *State, device: mtl.Device, file: *const core_fitq.File, signs: *std.StringHashMapUnmanaged(fx.View), r: *const Record, n: usize, k: usize) !struct { m: fx.Matrix, sg: ?fx.View } {
    if (r.rank != 2 or r.shape[0] != n or r.shape[1] != k) return error.UnexpectedInkling2Tensor;
    const code = try parseCode(r);
    const wb = try st.allocView(device, if (r.kind == .plain8) r.parts.u8 else r.parts.streams);
    const sb = try st.allocView(device, r.parts.s_row);
    const ob: ?fx.View = if (r.rot_out > 1) try st.allocView(device, r.parts.out_signs) else null;
    const sg: ?fx.View = if (r.sign_in) |sn| try loadSign(st, device, file, signs, sn) else null;
    return .{ .m = .{ .code = code, .n = @intCast(n), .k = @intCast(k), .w = wb, .srow = sb, .osign = ob, .unit = if (r.kind == .@"packed") r.unit else 1.0, .rot_in = @intCast(r.rot_in), .rot_out = @intCast(@max(r.rot_out, 1)) }, .sg = sg };
}

fn tryFuse(st: *State, device: mtl.Device, file: *const core_fitq.File, signs: *std.StringHashMapUnmanaged(fx.View), recs: []const *const Record, k: usize) !?Dense {
    if (!st.opts.mpp) return null;
    const r0 = recs[0];
    if (r0.kind == .exact or r0.rank != 2 or r0.shape[1] != k) return null;
    const code0 = try parseCode(r0);
    const rot_out0: u32 = @intCast(@max(r0.rot_out, 1));
    const unit0: f64 = if (r0.kind == .@"packed") r0.unit else 1.0;
    var total_n: usize = 0;
    var total_w: usize = 0;
    for (recs) |rr| {
        if (rr.kind == .exact or rr.rank != 2 or rr.shape[1] != k or (try parseCode(rr)) != code0) return null;
        if (rr.rot_in != r0.rot_in or @max(rr.rot_out, 1) != rot_out0 or (if (rr.kind == .@"packed") rr.unit else 1.0) != unit0) return null;
        if (rr.shape[0] % 32 != 0 or rr.shape[0] % rot_out0 != 0 or (rr.sign_in == null) != (r0.sign_in == null)) return null;
        if (rr.sign_in) |sn| if (!std.mem.eql(u8, sn, r0.sign_in.?)) return null;
        total_n += rr.shape[0];
        total_w += (if (rr.kind == .plain8) rr.parts.u8 else rr.parts.streams).len;
    }
    const wb = try st.allocZero(device, total_w);
    const sb = try st.allocZero(device, total_n * 2);
    const ob: ?fx.View = if (rot_out0 > 1) try st.allocZero(device, (total_n / 32) * 4) else null;
    var wp: usize = 0; var sp: usize = 0; var op: usize = 0;
    for (recs) |rr| {
        const wd = if (rr.kind == .plain8) rr.parts.u8 else rr.parts.streams;
        @memcpy(wb.buffer.contents()[wb.offset + wp ..][0..wd.len], wd); wp += wd.len;
        @memcpy(sb.buffer.contents()[sb.offset + sp ..][0..rr.parts.s_row.len], rr.parts.s_row); sp += rr.parts.s_row.len;
        if (ob) |ov| { @memcpy(ov.buffer.contents()[ov.offset + op ..][0..rr.parts.out_signs.len], rr.parts.out_signs); op += rr.parts.out_signs.len; }
    }
    const sg: ?fx.View = if (r0.sign_in) |sn| try loadSign(st, device, file, signs, sn) else null;
    const mx: fx.Matrix = .{ .code = code0, .n = @intCast(total_n), .k = @intCast(k), .w = wb, .srow = sb, .osign = ob, .unit = unit0, .rot_in = @intCast(r0.rot_in), .rot_out = rot_out0 };
    const desc = try fx.descriptor(mx);
    const tb = try st.allocView(device, std.mem.asBytes(&desc));
    return .{ .n = mx.n, .k = mx.k, .rot_in = mx.rot_in, .signs = sg, .table = tb, .pipes = try st.densePipesFor(device, mx.k, mx.rot_in, mx.code.maskBit()) };
}

fn loadProj(st: *State, device: mtl.Device, file: *const core_fitq.File, signs: *std.StringHashMapUnmanaged(fx.View), comptime fmt: []const u8, args: anytype, n: usize, k: usize, out_dense: *?Dense) !ck.Tensor {
    var buf: [256]u8 = undefined;
    const name = try std.fmt.bufPrint(&buf, fmt, args);
    const r = file.record(name) orelse return error.UnexpectedInkling2Tensor;
    if (r.kind == .exact) {
        out_dense.* = null;
        return exactTensor(st, device, file, "{s}", .{name}, .bf16, &.{ n, k });
    }
    const mx = try loadMatrix(st, device, file, signs, r, n, k);
    const desc = try fx.descriptor(mx.m);
    const tb = try st.allocView(device, std.mem.asBytes(&desc));
    out_dense.* = .{ .n = mx.m.n, .k = mx.m.k, .rot_in = mx.m.rot_in, .signs = mx.sg, .table = tb, .pipes = try st.densePipesFor(device, mx.m.k, mx.m.rot_in, mx.m.code.maskBit()) };
    return undefined;
}

/// Load a FITQ 1.0 Inkling-2-Mini folder into contiguous 2 GiB Metal arenas and pipelines.
pub fn load(gpa: std.mem.Allocator, io: std.Io, device: mtl.Device, dir: []const u8, config: *const cfg.Config, wp: *const layer_plan.Plan) !struct { weights: model_file.Weights, state: *State } {
    var file = try core_fitq.File.open(gpa, io, dir, .{ .prefixes = &.{"model.llm."} });
    defer file.close(io);
    var total_arena: usize = 0;
    for (file.records()) |rec| {
        for (rec.refs) |pr| total_arena += std.mem.alignForward(usize, @max(@as(usize, @intCast(pr.nbytes)), 256), 256);
        total_arena += 256;
    }
    const st = try gpa.create(State);
    errdefer gpa.destroy(st);
    const mpp = device.tensorUnits();
    st.* = .{ .gpa = gpa, .opts = .{ .mpp = mpp, .right_kn = true, .fill = if (mpp) 3 else 0 }, .groups = fx.defaultGroups(fx.gpuCores(device)), .arena_rem = total_arena };
    errdefer {
        for (st.buffers.items) |b| b.deinit();
        st.buffers.deinit(gpa);
    }
    var signs: std.StringHashMapUnmanaged(fx.View) = .empty;
    defer signs.deinit(gpa);
    var w: model_file.Weights = undefined;
    const emb = file.record("model.llm.embed.weight") orelse return error.UnexpectedInkling2Tensor;
    if (emb.kind == .int8row) {
        st.embed_u8 = try st.allocView(device, emb.parts.u8);
        st.embed_scale = try st.allocView(device, emb.parts.scale);
        w.embed = undefined;
    } else w.embed = try exactTensor(st, device, &file, "model.llm.embed.weight", .{}, .bf16, &.{ 201024, 2304 });
    w.embed_norm = try exactTensor(st, device, &file, "model.llm.embed_norm.weight", .{}, .bf16, &.{2304});
    w.norm = try exactTensor(st, device, &file, "model.llm.norm.weight", .{}, .bf16, &.{2304});
    w.unembed = try loadProj(st, device, &file, &signs, "model.llm.unembed.weight", .{}, 201024, 2304, &st.unembed);
    w.output_query = try exactTensor(st, device, &file, "model.llm.attn_res.output_query", .{}, .f32, &.{2304});
    w.cross_queries = try exactTensor(st, device, &file, "model.llm.middle_cycle_cross_pass_queries", .{}, .f32, &.{ 24, 2304 });
    w.cross_kv_queries = try exactTensor(st, device, &file, "model.llm.middle_cycle_cross_pass_kv_queries", .{}, .f32, &.{ 24, 2304 });
    for (&w.attn_queries, 0..) |*q, i| {
        const dims: []const usize = if (cfg.isGlobal(@intCast(i + 1))) &.{ 3, 2304 } else &.{2304};
        q.* = try exactTensor(st, device, &file, "model.llm.attn_res.attn_queries.{d}", .{i}, .f32, dims);
    }
    for (&w.mlp_queries, 0..) |*q, i| q.* = try exactTensor(st, device, &file, "model.llm.attn_res.mlp_queries.{d}", .{i}, .f32, &.{2304});
    var buf: [160]u8 = undefined;
    for (&w.layers, &st.layers, 0..) |*l, *fl, i| {
        const layer: u32 = @intCast(i);
        const p = wp.at(layer);
        const global = p.kind == .global;
        const qw: usize = @as(usize, p.heads.q) * p.heads.dim;
        const loc_n = if (!global) try exactTensor(st, device, &file, "model.llm.layers.{d}.attn_norm.weight", .{layer}, .bf16, &.{2304}) else undefined;
        var nb: [3][128]u8 = undefined;
        const rq = file.record(try std.fmt.bufPrint(&nb[0], "model.llm.layers.{d}.attn.wq_du.weight", .{layer})) orelse return error.UnexpectedInkling2Tensor;
        const rr = file.record(try std.fmt.bufPrint(&nb[1], "model.llm.layers.{d}.attn.wr_du.weight", .{layer})) orelse return error.UnexpectedInkling2Tensor;
        const rg = file.record(try std.fmt.bufPrint(&nb[2], "model.llm.layers.{d}.attn.gate_attn.weight", .{layer})) orelse return error.UnexpectedInkling2Tensor;
        fl.qrg = if (rq.shape[0] == qw and rr.shape[0] == 384 and rg.shape[0] == qw) try tryFuse(st, device, &file, &signs, &.{ rq, rr, rg }, 2304) else null;
        const always_ungated = !global and if (config.text.loop) |lp| (layer < lp.core_start or layer >= lp.core_end) else true;
        fl.kv = if (always_ungated) blk: {
            const rk = file.record(try std.fmt.bufPrint(&nb[0], "model.llm.layers.{d}.attn.wk_dv.weight", .{layer})) orelse return error.UnexpectedInkling2Tensor;
            const rv = file.record(try std.fmt.bufPrint(&nb[1], "model.llm.layers.{d}.attn.wv_dv.weight", .{layer})) orelse return error.UnexpectedInkling2Tensor;
            break :blk if (rk.shape[0] == 1024 and rv.shape[0] == 1024) try tryFuse(st, device, &file, &signs, &.{ rk, rv }, 2304) else null;
        } else null;
        l.attn = .{
            .wq = if (fl.qrg != null) undefined else try loadProj(st, device, &file, &signs, "model.llm.layers.{d}.attn.wq_du.weight", .{layer}, qw, 2304, &fl.wq),
            .wk = if (fl.kv != null) undefined else try loadProj(st, device, &file, &signs, "model.llm.layers.{d}.attn.wk_dv.weight", .{layer}, 1024, 2304, &fl.wk),
            .wv = if (fl.kv != null) undefined else try loadProj(st, device, &file, &signs, "model.llm.layers.{d}.attn.wv_dv.weight", .{layer}, 1024, 2304, &fl.wv),
            .wr = if (fl.qrg != null) undefined else try loadProj(st, device, &file, &signs, "model.llm.layers.{d}.attn.wr_du.weight", .{layer}, 384, 2304, &fl.wr),
            .wo = try loadProj(st, device, &file, &signs, "model.llm.layers.{d}.attn.wo_ud.weight", .{layer}, 2304, qw, &fl.wo),
            .gate = if (fl.qrg != null) undefined else try loadProj(st, device, &file, &signs, "model.llm.layers.{d}.attn.gate_attn.weight", .{layer}, qw, 2304, &fl.gate),
            .sink = try exactTensor(st, device, &file, "model.llm.layers.{d}.attn.attn_sink_proj.weight", .{layer}, .bf16, &.{ 24, 2304 }),
            .q_scale = try exactTensor(st, device, &file, "model.llm.layers.{d}.attn.q_l2_clip.scale", .{layer}, .bf16, &.{ 24, 128 }),
            .rel_scale = try exactTensor(st, device, &file, "model.llm.layers.{d}.attn.rel_l2_clip.scale", .{layer}, .bf16, &.{ 24, 16 }),
            .rel_projection = try exactTensor(st, device, &file, "model.llm.layers.{d}.attn.rel_logits_proj.proj", .{layer}, .bf16, &.{ 16, p.extent }),
            .k_conv = if (global) .{ .dynamic = .{ .static_w = try exactTensor(st, device, &file, "model.llm.layers.{d}.attn.k_sconv.static_w", .{layer}, .bf16, &.{ 4, 1024 }), .projection = try exactTensor(st, device, &file, "model.llm.layers.{d}.attn.k_sconv.weight_proj", .{layer}, .bf16, &.{ 32, 2304 }) } } else .{ .static = try exactTensor(st, device, &file, "model.llm.layers.{d}.attn.k_sconv.weight", .{layer}, .bf16, &.{ 1024, 1, 4 }) },
            .v_conv = if (global) .{ .dynamic = .{ .static_w = try exactTensor(st, device, &file, "model.llm.layers.{d}.attn.v_sconv.static_w", .{layer}, .bf16, &.{ 4, 1024 }), .projection = try exactTensor(st, device, &file, "model.llm.layers.{d}.attn.v_sconv.weight_proj", .{layer}, .bf16, &.{ 32, 2304 }) } } else .{ .static = try exactTensor(st, device, &file, "model.llm.layers.{d}.attn.v_sconv.weight", .{layer}, .bf16, &.{ 1024, 1, 4 }) },
            .q_norm = if (global) try exactTensor(st, device, &file, "model.llm.layers.{d}.q_input_norm.weight", .{layer}, .bf16, &.{2304}) else loc_n,
            .k_norm = if (global) try exactTensor(st, device, &file, "model.llm.layers.{d}.k_input_norm.weight", .{layer}, .bf16, &.{2304}) else loc_n,
            .v_norm = if (global) try exactTensor(st, device, &file, "model.llm.layers.{d}.v_input_norm.weight", .{layer}, .bf16, &.{2304}) else loc_n,
        };
        l.attn_conv = try exactTensor(st, device, &file, "model.llm.layers.{d}.attn_sconv.weight", .{layer}, .bf16, &.{ 2304, 1, 4 });
        l.mlp_norm = try exactTensor(st, device, &file, "model.llm.layers.{d}.mlp_norm.weight", .{layer}, .bf16, &.{2304});
        l.mlp_conv = try exactTensor(st, device, &file, "model.llm.layers.{d}.mlp_sconv.weight", .{layer}, .bf16, &.{ 2304, 1, 4 });
        l.router_weight = try exactTensor(st, device, &file, "model.llm.layers.{d}.mlp.gate.weight", .{layer}, .bf16, &.{ 128, 2304 });
        l.router_bias = try exactTensor(st, device, &file, "model.llm.layers.{d}.mlp.gate.bias", .{layer}, .f32, &.{128});
        l.gu = undefined;
        l.down = undefined;
        l.controllers = null;
        if (config.text.loop) |lp| if (layer >= lp.core_start and layer < lp.core_end) {
            var ctls: [4]model_file.Controller = undefined;
            inline for (.{ "attn", "k", "v", "mlp" }, 0..) |role, j| ctls[j] = .{
                .down = try exactTensor(st, device, &file, "model.llm.layers.{d}.controllers." ++ role ++ ".down_weight", .{layer}, .bf16, &.{ 64, 4608 }),
                .forget = try exactTensor(st, device, &file, "model.llm.layers.{d}.controllers." ++ role ++ ".forget_weight", .{layer}, .bf16, &.{ 2304, 64 }),
                .gain = try exactTensor(st, device, &file, "model.llm.layers.{d}.controllers." ++ role ++ ".gain_weight", .{layer}, .bf16, &.{ 2304, 64 }),
            };
            l.controllers = ctls;
        };
        const tbl = try st.allocBuf(device, &@as([2 * 128 * @sizeOf(fx.MoeW)]u8, @splat(0)));
        const descs = std.mem.bytesAsSlice(fx.MoeW, tbl.contents()[0 .. 2 * 128 * @sizeOf(fx.MoeW)]);
        const sstride: u32 = (state.intermediate + 31) / 32;
        const dn_sg_buf = try st.allocBuf(device, &@as([128 * ((state.intermediate + 31) / 32) * 4]u8, @splat(0)));
        var gu_rot: u32 = 1; var dn_rot: u32 = 1; var gu_sg: ?fx.View = null; var has_dn_sg = false; var mask: u32 = 0;
        for (0..128) |e| {
            const r_gu = file.record(try std.fmt.bufPrint(&buf, "model.llm.layers.{d}.mlp.experts.{d}.gate_up", .{ layer, e })) orelse return error.UnexpectedInkling2Tensor;
            const m_gu = try loadMatrix(st, device, &file, &signs, r_gu, 2304, 2304);
            const r_dn = file.record(try std.fmt.bufPrint(&buf, "model.llm.layers.{d}.mlp.experts.{d}.down", .{ layer, e })) orelse return error.UnexpectedInkling2Tensor;
            const m_dn = try loadMatrix(st, device, &file, &signs, r_dn, 2304, 1152);
            descs[e] = try fx.descriptor(m_gu.m);
            descs[128 + e] = try fx.descriptor(m_dn.m);
            mask |= m_gu.m.code.maskBit() | m_dn.m.code.maskBit();
            if (e == 0) { gu_rot = m_gu.m.rot_in; dn_rot = m_dn.m.rot_in; gu_sg = m_gu.sg; }
            if (m_dn.sg) |v| { has_dn_sg = true; @memcpy(dn_sg_buf.contents()[e * sstride * 4 ..][0 .. sstride * 4], v.buffer.contents()[v.offset..][0 .. sstride * 4]); }
        }
        fl.pipes = try st.expertPipesFor(device, gu_rot, dn_rot, mask);
        fl.tables = .{ .w = .{ .buffer = tbl }, .gu_signs = gu_sg, .dn_signs = if (has_dn_sg) .{ .buffer = dn_sg_buf } else null, .sstride = sstride };
    }
    const pitch = fx.rowPitch(3072);
    const cap_r: usize = if (mpp) prompt_batch else dense_chunk;
    const lens = [_]usize{ cap_r * 4, cap_r * 12, 16, cap_r * 4, cap_r * 4, dense_chunk * plan_stride, cap_r * pitch, cap_r * 4, cap_r * 4, dense_chunk * pitch, dense_chunk * 4, dense_chunk * 4 };
    var end: usize = 0;
    for (lens, &st.dense_off) |len, *o| { o.* = end; end = std.mem.alignForward(usize, end + len, 256); }
    st.dense_stride = end;
    st.dense_scratch = try device.buffer(3 * end, mtl.ResourceOptions.shared);
    @memset(st.dense_scratch.contents()[0 .. 3 * end], 0);
    const pbase = st.dense_scratch.contents()[st.dense_off[@intFromEnum(DensePart.plans)]..];
    for (1..dense_chunk + 1) |nr| {
        const ints = std.mem.bytesAsSlice(i32, pbase[(nr - 1) * plan_stride ..][0..plan_stride]);
        ints[0] = 0; ints[1] = 0; ints[2] = @intCast(nr); ints[4] = 1; ints[5] = @intCast(nr);
        for (0..dense_chunk) |j| { ints[8 + j] = @intCast(j); ints[24 + j] = @intCast(j); }
    }
    const moe_geo: fx.Geometry = .{ .experts = 128, .dims = state.hidden, .width = state.intermediate, .gu_rot_in = 1, .dn_rot_in = 1 };
    st.moe_work = try fx.Work.init(device, moe_geo, state.prompt_rows, glue.top);
    if (mpp) try st.moe_work.addSplit(device, moe_geo);
    st.logits_bf16 = try device.buffer(state.batch_rows * 201024 * 2, mtl.ResourceOptions.shared);
    st.qrg_buf = try device.buffer(state.max_rows * (state.query_width + state.rel_width + state.query_width) * 2, mtl.ResourceOptions.shared);
    st.kv_buf = try device.buffer(state.max_rows * (2 * state.kv_width) * 2, mtl.ResourceOptions.shared);
    st.gate_norm3 = try device.buffer(3 * state.max_rows * 2 * state.hidden * 2, mtl.ResourceOptions.shared);
    st.gate_zeta3 = try device.buffer(3 * state.max_rows * 64 * 4, mtl.ResourceOptions.shared);
    return .{ .weights = w, .state = st };
}

fn sameInput(a: Dense, b: Dense) bool {
    if (a.k != b.k or a.rot_in != b.rot_in) return false;
    const sa = a.signs orelse return b.signs == null;
    const sb = b.signs orelse return false;
    return sa.buffer.id == sb.buffer.id and sa.offset == sb.offset;
}

/// Dispatch one coded FITQ projection: multi-item pgemm2 on M5 prefill, K-split direct gemm on M5 decode.
pub fn dense(st: *const State, e: mtl.ComputeEncoder, d: Dense, input: Ref, out: Ref, rows: usize) void { denseWith(st, e, d, input, out, rows, false); }

/// Dispatch a projection reusing the exact rotated input already in dense_scratch when inputs match.
pub fn denseReuse(st: *const State, e: mtl.ComputeEncoder, prev: Dense, d: Dense, input: Ref, out: Ref, rows: usize) void {
    const cap: usize = if (rows > dense_chunk and d.pipes.pgemm2 != null and prev.pipes.pgemm2 != null) prompt_batch else dense_chunk;
    denseWith(st, e, d, input, out, rows, rows <= cap and sameInput(prev, d));
}

/// Dispatch three independent coded FITQ projections (qrg, wk, wv) concurrently across 3 barriers instead of 9.
pub fn dense3(st: *const State, e: mtl.ComputeEncoder, ds: [3]Dense, ins: [3]Ref, outs: [3]Ref, rows: usize) void {
    const use_pg = rows > dense_chunk and ds[0].pipes.pgemm2 != null and ds[1].pipes.pgemm2 != null and ds[2].pipes.pgemm2 != null;
    const step_rows: usize = if (use_pg) prompt_batch else dense_chunk;
    const sp_len: usize = if (st.split) |b| (b.length() / 4) & ~@as(usize, 255) else 0;
    const sp_offs = [3]usize{ 0, 2 * sp_len, 3 * sp_len };
    const sp_caps = [3]usize{ 2 * sp_len, sp_len, sp_len };
    var base: usize = 0;
    while (base < rows) {
        const take: u32 = @intCast(@min(rows - base, step_rows));
        e.useResource(st.dense_scratch, mtl.ResourceUsage.read | mtl.ResourceUsage.write);
        for (0..3) |j| {
            e.useResource(ds[j].table.buffer, mtl.ResourceUsage.read);
            e.useResource(ins[j].buf, mtl.ResourceUsage.read);
            e.useResource(outs[j].buf, mtl.ResourceUsage.write);
            if (ds[j].signs) |sg| e.useResource(sg.buffer, mtl.ResourceUsage.read);
        }
        if (use_pg) {
            for (0..3) |j| {
                const d = ds[j]; const pitch: i32 = @intCast(fx.rowPitch(d.k));
                const ps: fx.PlanSorted = .{ .off = st.atSlot(j, .picks0), .experts = 1, .pairs = @intCast(take), .items = st.atSlot(j, .items), .head = st.atSlot(j, .head), .sorted = st.atSlot(j, .sorted), .picks = st.atSlot(j, .pos), .tile = prompt_chunk };
                e.setPipeline(d.pipes.plan_sorted.?); e.setValue(ps, 0); e.dispatchGroups(mtl.Size.of(1, 1, 1), mtl.Size.of(fx.plan_threads, 1, 1));
                const ra: fx.RotArgs = .{ .in = ins[j].buf.gpuAddress() + ins[j].off + base * d.k * 2, .ldi = @intCast(d.k), .d = @intCast(d.k), .sg = if (d.signs) |v| v.buffer.gpuAddress() + v.offset else 0, .q = st.atSlot(j, .xq), .ldq = pitch, .xamax = st.atSlot(j, .amax), .xsum = st.atSlot(j, .xsum) };
                e.setPipeline(d.pipes.rot.?); e.setValue(ra, 0); e.dispatchGroups(mtl.Size.of(take, 1, 1), mtl.Size.of(fx.producerThreads(d.k), 1, 1));
            }
            e.barrier();
            const items: u32 = (take + prompt_chunk - 1) / prompt_chunk;
            for (0..3) |j| {
                const d = ds[j]; const pitch: i32 = @intCast(fx.rowPitch(d.k));
                const plan: fx.PlanArgs = .{ .picks = st.atSlot(j, .pos), .rows = @intCast(take), .topk = 1, .experts = 1, .items = st.atSlot(j, .items), .head = st.atSlot(j, .head), .sorted = st.atSlot(j, .sorted), .pos = st.atSlot(j, .pos) };
                const side: fx.Side = .{ .w = d.table.buffer.gpuAddress() + d.table.offset, .n = @intCast(d.n), .kt = @intCast(d.k / 64), .xq = st.atSlot(j, .xq), .ldx = pitch, .xamax = st.atSlot(j, .amax), .xsum = st.atSlot(j, .xsum), .out = outs[j].buf.gpuAddress() + outs[j].off + base * d.n * 2, .ldo = @intCast(d.n), .out_by_pair = 0, .acc = 0, .stage = fx.stage_dense };
                e.setPipeline(d.pipes.pgemm2.?); e.setValue(plan, 0); e.setValue(side, 1); e.dispatchGroups(mtl.Size.of(((d.n + 127) / 128) * items, 1, 1), mtl.Size.of(fx.gemm_threads, 1, 1));
            }
        } else {
            const pbase = st.at(.plans) + @as(u64, take - 1) * plan_stride;
            const plan: fx.PlanArgs = .{ .picks = st.at(.picks0), .rows = @intCast(take), .topk = 1, .experts = 1, .items = pbase, .head = pbase + 16, .sorted = pbase + 32, .pos = pbase + 96 };
            for (0..3) |j| {
                const d = ds[j]; const pitch: i32 = @intCast(fx.rowPitch(d.k));
                if (d.pipes.rot) |rot_p| {
                    const ra: fx.RotArgs = .{ .in = ins[j].buf.gpuAddress() + ins[j].off + base * d.k * 2, .ldi = @intCast(d.k), .d = @intCast(d.k), .sg = if (d.signs) |v| v.buffer.gpuAddress() + v.offset else 0, .q = st.atSlot(j, .xq), .ldq = pitch, .xamax = st.atSlot(j, .amax), .xsum = st.atSlot(j, .xsum) };
                    e.setPipeline(rot_p); e.setValue(ra, 0); e.dispatchGroups(mtl.Size.of(take, 1, 1), mtl.Size.of(fx.producerThreads(d.k), 1, 1));
                } else {
                    const ri: fx.RotIn = .{ .x = ins[j].buf.gpuAddress() + ins[j].off + base * d.k * 2, .ldi = @intCast(d.k), .d = @intCast(d.k), .sg = if (d.signs) |v| v.buffer.gpuAddress() + v.offset else 0, .xq_tok = st.atSlot(j, .tq), .amax_tok = st.atSlot(j, .tamax), .sum_tok = st.atSlot(j, .tsum), .xq = st.atSlot(j, .xq), .ldq = pitch, .plan = 0, .xamax = st.atSlot(j, .amax), .xsum = st.atSlot(j, .xsum) };
                    e.setPipeline(d.pipes.rot_in); e.setValue(plan, 0); e.setValue(ri, 1); e.dispatchGroups(mtl.Size.of(take, 1, 1), mtl.Size.of(fx.producerThreads(d.k), 1, 1));
                }
            }
            e.barrier();
            var nks: [3]u32 = undefined;
            var sides: [3]fx.Side = undefined;
            var any_red = false;
            for (0..3) |j| {
                const d = ds[j]; const nblk: u32 = (d.n + 127) / 128; const pitch: i32 = @intCast(fx.rowPitch(d.k));
                nks[j] = st.splitCap(nblk, d.k / 64, take, d.n, sp_caps[j], true);
                if (nks[j] > 1) { any_red = true; e.useResource(st.split.?, mtl.ResourceUsage.read | mtl.ResourceUsage.write); }
                sides[j] = .{ .w = d.table.buffer.gpuAddress() + d.table.offset, .n = @intCast(d.n), .kt = @intCast(d.k / 64), .xq = st.atSlot(j, .xq), .ldx = pitch, .xamax = st.atSlot(j, .amax), .xsum = st.atSlot(j, .xsum), .out = outs[j].buf.gpuAddress() + outs[j].off + base * d.n * 2, .ldo = @intCast(d.n), .out_by_pair = 1, .acc = 0, .stage = fx.stage_dense, .part = if (nks[j] > 1) st.split.?.gpuAddress() + sp_offs[j] else 0, .ksplit = @intCast(nks[j]) };
                e.setPipeline(d.pipes.gemm); e.setValue(plan, 0); e.setValue(sides[j], 1); e.dispatchGroups(mtl.Size.of(nblk * nks[j], 1, 1), mtl.Size.of(fx.gemm_threads, 1, 1));
            }
            if (any_red) {
                e.barrier();
                const chunks: u32 = (@min(take, 16) + 3) / 4;
                e.setPipeline(st.reduce.?);
                for (0..3) |j| if (nks[j] > 1) {
                    e.setValue(plan, 0); e.setValue(sides[j], 1); e.dispatchGroups(mtl.Size.of(((ds[j].n + 127) / 128) * chunks, 1, 1), mtl.Size.of(fx.gemm_threads, 1, 1));
                };
            }
        }
        base += take;
        if (base < rows) e.barrier();
    }
}

fn denseWith(st: *const State, e: mtl.ComputeEncoder, d: Dense, input: Ref, out: Ref, rows: usize, reuse: bool) void {
    const pitch: i32 = @intCast(fx.rowPitch(d.k));
    const nblk: u32 = (d.n + 127) / 128;
    const use_pg = rows > dense_chunk and d.pipes.pgemm2 != null;
    const step_rows: usize = if (use_pg) prompt_batch else dense_chunk;
    var base: usize = 0;
    while (base < rows) {
        const take: u32 = @intCast(@min(rows - base, step_rows));
        e.useResource(st.dense_scratch, mtl.ResourceUsage.read | mtl.ResourceUsage.write);
        e.useResource(d.table.buffer, mtl.ResourceUsage.read);
        e.useResource(input.buf, mtl.ResourceUsage.read);
        e.useResource(out.buf, mtl.ResourceUsage.write);
        if (d.signs) |sg| e.useResource(sg.buffer, mtl.ResourceUsage.read);
        if (use_pg) {
            if (!reuse) {
                const ps: fx.PlanSorted = .{ .off = st.at(.picks0), .experts = 1, .pairs = @intCast(take), .items = st.at(.items), .head = st.at(.head), .sorted = st.at(.sorted), .picks = st.at(.pos), .tile = prompt_chunk };
                e.setPipeline(d.pipes.plan_sorted.?); e.setValue(ps, 0); e.dispatchGroups(mtl.Size.of(1, 1, 1), mtl.Size.of(fx.plan_threads, 1, 1));
                const ra: fx.RotArgs = .{ .in = input.buf.gpuAddress() + input.off + base * d.k * 2, .ldi = @intCast(d.k), .d = @intCast(d.k), .sg = if (d.signs) |v| v.buffer.gpuAddress() + v.offset else 0, .q = st.at(.xq), .ldq = pitch, .xamax = st.at(.amax), .xsum = st.at(.xsum) };
                e.setPipeline(d.pipes.rot.?); e.setValue(ra, 0); e.dispatchGroups(mtl.Size.of(take, 1, 1), mtl.Size.of(fx.producerThreads(d.k), 1, 1));
                e.barrier();
            }
            const items: u32 = (take + prompt_chunk - 1) / prompt_chunk;
            const plan: fx.PlanArgs = .{ .picks = st.at(.pos), .rows = @intCast(take), .topk = 1, .experts = 1, .items = st.at(.items), .head = st.at(.head), .sorted = st.at(.sorted), .pos = st.at(.pos) };
            const side: fx.Side = .{ .w = d.table.buffer.gpuAddress() + d.table.offset, .n = @intCast(d.n), .kt = @intCast(d.k / 64), .xq = st.at(.xq), .ldx = pitch, .xamax = st.at(.amax), .xsum = st.at(.xsum), .out = out.buf.gpuAddress() + out.off + base * d.n * 2, .ldo = @intCast(d.n), .out_by_pair = 0, .acc = 0, .stage = fx.stage_dense };
            e.setPipeline(d.pipes.pgemm2.?); e.setValue(plan, 0); e.setValue(side, 1); e.dispatchGroups(mtl.Size.of(nblk * items, 1, 1), mtl.Size.of(fx.gemm_threads, 1, 1));
        } else {
            const pbase = st.at(.plans) + @as(u64, take - 1) * plan_stride;
            const plan: fx.PlanArgs = .{ .picks = st.at(.picks0), .rows = @intCast(take), .topk = 1, .experts = 1, .items = pbase, .head = pbase + 16, .sorted = pbase + 32, .pos = pbase + 96 };
            if (!reuse) {
                if (d.pipes.rot) |rot_p| {
                    const ra: fx.RotArgs = .{ .in = input.buf.gpuAddress() + input.off + base * d.k * 2, .ldi = @intCast(d.k), .d = @intCast(d.k), .sg = if (d.signs) |v| v.buffer.gpuAddress() + v.offset else 0, .q = st.at(.xq), .ldq = pitch, .xamax = st.at(.amax), .xsum = st.at(.xsum) };
                    e.setPipeline(rot_p); e.setValue(ra, 0); e.dispatchGroups(mtl.Size.of(take, 1, 1), mtl.Size.of(fx.producerThreads(d.k), 1, 1));
                } else {
                    const ri: fx.RotIn = .{ .x = input.buf.gpuAddress() + input.off + base * d.k * 2, .ldi = @intCast(d.k), .d = @intCast(d.k), .sg = if (d.signs) |v| v.buffer.gpuAddress() + v.offset else 0, .xq_tok = st.at(.tq), .amax_tok = st.at(.tamax), .sum_tok = st.at(.tsum), .xq = st.at(.xq), .ldq = pitch, .plan = 0, .xamax = st.at(.amax), .xsum = st.at(.xsum) };
                    e.setPipeline(d.pipes.rot_in); e.setValue(plan, 0); e.setValue(ri, 1); e.dispatchGroups(mtl.Size.of(take, 1, 1), mtl.Size.of(fx.producerThreads(d.k), 1, 1));
                }
                e.barrier();
            }
            const nks = st.splitOf(nblk, d.k / 64, take, d.n);
            if (nks > 1) e.useResource(st.split.?, mtl.ResourceUsage.read | mtl.ResourceUsage.write);
            const side: fx.Side = .{ .w = d.table.buffer.gpuAddress() + d.table.offset, .n = @intCast(d.n), .kt = @intCast(d.k / 64), .xq = st.at(.xq), .ldx = pitch, .xamax = st.at(.amax), .xsum = st.at(.xsum), .out = out.buf.gpuAddress() + out.off + base * d.n * 2, .ldo = @intCast(d.n), .out_by_pair = 1, .acc = 0, .stage = fx.stage_dense, .part = if (nks > 1) st.split.?.gpuAddress() else 0, .ksplit = @intCast(nks) };
            e.setPipeline(d.pipes.gemm); e.setValue(plan, 0); e.setValue(side, 1); e.dispatchGroups(mtl.Size.of(nblk * nks, 1, 1), mtl.Size.of(fx.gemm_threads, 1, 1));
            if (nks > 1) {
                e.barrier();
                const chunks: u32 = (@min(take, 16) + 3) / 4;
                e.setPipeline(st.reduce.?); e.setValue(plan, 0); e.setValue(side, 1); e.dispatchGroups(mtl.Size.of(nblk * chunks, 1, 1), mtl.Size.of(fx.gemm_threads, 1, 1));
            }
        }
        base += take;
        if (base < rows) e.barrier();
    }
}

/// Dispatch Inkling-2-Mini FITQ routed experts (K-split direct TGs on M5, persistent on M1-M4).
pub fn routedExperts(st: *const State, glue_p: *const glue.Pipelines, ex_p: *const experts_mod.Pipelines, e: mtl.ComputeEncoder, s: *state.Scratch, layer: usize, rows: usize) !void {
    const fl = &st.layers[layer]; const p = fl.pipes; const t = fl.tables; const wk = &st.moe_work; const g = p.geo;
    const lh: i32 = @intCast(fx.rowPitch(g.dims)); const li: i32 = @intCast(fx.rowPitch(g.width));
    var base: usize = 0;
    while (base < rows) {
        const take: u32 = @intCast(@min(rows - base, state.prompt_rows));
        const pairs = take * glue.top;
        const items_bound = fx.itemBound(pairs, g.experts, dense_chunk);
        const gu_units = items_bound * ((2 * g.width + 127) / 128);
        const dn_units = items_bound * ((g.dims + 127) / 128);
        const ks_gu: u32 = if (take <= dense_chunk and p.reduce != null and wk.split != null) fx.ksplitOf(gu_units, g.dims / 64, p.cores, 0) else 1;
        const ks_dn: u32 = if (take <= dense_chunk and p.reduce != null and wk.split != null) fx.ksplitOf(dn_units, g.width / 64, p.cores, 0) else 1;
        const chunks: u32 = (@min(take, 16) + 3) / 4;
        const plan: fx.PlanArgs = .{ .picks = s.route_ids.gpuAddress() + base * glue.top * 4, .rows = @intCast(take), .topk = glue.top, .experts = @intCast(g.experts), .items = wk.at(.items), .head = wk.at(.head), .sorted = wk.at(.sorted), .pos = wk.at(.pos) };
        e.useResource(wk.buf, mtl.ResourceUsage.read | mtl.ResourceUsage.write);
        if (ks_gu > 1 or ks_dn > 1) e.useResource(wk.split.?, mtl.ResourceUsage.read | mtl.ResourceUsage.write);
        for ([_]mtl.Buffer{ s.mlp_normed, s.route_ids, t.w.buffer }) |b| e.useResource(b, mtl.ResourceUsage.read);
        e.useResource(s.down, mtl.ResourceUsage.write);
        if (t.gu_signs) |v| e.useResource(v.buffer, mtl.ResourceUsage.read);
        if (t.dn_signs) |v| e.useResource(v.buffer, mtl.ResourceUsage.read);
        const inline_plan = (take <= dense_chunk and p.reduce != null);
        if (!inline_plan) {
            e.setPipeline(p.plan); e.setValue(plan, 0); e.dispatchGroups(mtl.Size.of(1, 1, 1), mtl.Size.of(fx.plan_threads, 1, 1)); e.barrier();
        }
        const ri: fx.RotIn = .{ .x = s.mlp_normed.gpuAddress() + base * state.hidden * 2, .ldi = @intCast(g.dims), .d = @intCast(g.dims), .sg = if (t.gu_signs) |v| v.buffer.gpuAddress() + v.offset else 0, .xq_tok = wk.at(.xq_tok), .amax_tok = wk.at(.am_tok), .sum_tok = wk.at(.sum_tok), .xq = wk.at(.xq_gu), .ldq = lh, .plan = @intFromBool(inline_plan), .xamax = wk.at(.am_gu), .xsum = wk.at(.sum_gu) };
        e.setPipeline(p.rot_in); e.setValue(plan, 0); e.setValue(ri, 1); e.dispatchGroups(mtl.Size.of(take, 1, 1), mtl.Size.of(fx.producerThreads(g.dims), 1, 1)); e.barrier();
        const gu: fx.Side = .{ .w = t.w.buffer.gpuAddress() + t.w.offset, .n = @intCast(2 * g.width), .kt = @intCast(g.dims / 64), .xq = wk.at(.xq_gu), .ldx = lh, .xamax = wk.at(.am_gu), .xsum = wk.at(.sum_gu), .out = wk.at(.h), .ldo = @intCast(2 * g.width), .out_by_pair = 0, .acc = 0, .part = if (ks_gu > 1) wk.split.?.gpuAddress() else 0, .ksplit = @intCast(ks_gu) };
        e.setPipeline(p.gemm); e.setValue(plan, 0); e.setValue(gu, 1); e.dispatchGroups(mtl.Size.of(if (p.reduce != null) gu_units * ks_gu else p.groups, 1, 1), mtl.Size.of(fx.gemm_threads, 1, 1)); e.barrier();
        if (ks_gu > 1) {
            e.setPipeline(p.reduce.?); e.setValue(plan, 0); e.setValue(gu, 1); e.dispatchGroups(mtl.Size.of(gu_units * chunks, 1, 1), mtl.Size.of(fx.gemm_threads, 1, 1)); e.barrier();
        }
        glue.fitqSwiglu(glue_p, e, .{ .buf = wk.buf, .off = wk.off[@intFromEnum(fx.Work.Part.h)] }, .{ .buf = wk.buf, .off = wk.off[@intFromEnum(fx.Work.Part.act)] }, pairs, g.width); e.barrier();
        const ar: fx.ActRot = .{ .h = wk.at(.h), .ldh = @intCast(2 * g.width), .i = @intCast(g.width), .act = wk.at(.act), .lda = @intCast(g.width), .signs = if (t.dn_signs) |v| v.buffer.gpuAddress() + v.offset else 0, .sstride = @intCast(t.sstride), .xq = wk.at(.xq_dn), .ldq = li, .xamax = wk.at(.am_dn), .xsum = wk.at(.sum_dn) };
        e.setPipeline(p.rot_act); e.setValue(plan, 0); e.setValue(ar, 1); e.dispatchGroups(mtl.Size.of(pairs, 1, 1), mtl.Size.of(fx.producerThreads(g.width), 1, 1)); e.barrier();
        const dn: fx.Side = .{ .w = t.w.buffer.gpuAddress() + t.w.offset + g.experts * @sizeOf(fx.MoeW), .n = @intCast(g.dims), .kt = @intCast(g.width / 64), .xq = wk.at(.xq_dn), .ldx = li, .xamax = wk.at(.am_dn), .xsum = wk.at(.sum_dn), .out = s.down.gpuAddress() + base * glue.top * state.hidden * 2, .ldo = @intCast(g.dims), .out_by_pair = 1, .acc = 0, .part = if (ks_dn > 1) wk.split.?.gpuAddress() else 0, .ksplit = @intCast(ks_dn) };
        e.setPipeline(p.gemm); e.setValue(plan, 0); e.setValue(dn, 1); e.dispatchGroups(mtl.Size.of(if (p.reduce != null) dn_units * ks_dn else p.groups, 1, 1), mtl.Size.of(fx.gemm_threads, 1, 1)); e.barrier();
        if (ks_dn > 1) {
            e.setPipeline(p.reduce.?); e.setValue(plan, 0); e.setValue(dn, 1); e.dispatchGroups(mtl.Size.of(dn_units * chunks, 1, 1), mtl.Size.of(fx.gemm_threads, 1, 1)); e.barrier();
        }
        base += take;
    }
    const call: experts_mod.Call = .{ .rows = @intCast(rows), .k = state.intermediate, .n = state.hidden, .format = .mxfp8 };
    try experts_mod.combine(ex_p, e, .{ .buf = s.down }, .{ .buf = s.route_ids }, .{ .buf = s.route_weights }, .{ .buf = s.mlp_out }, call);
}
