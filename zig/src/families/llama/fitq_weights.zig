//! FITQ 1.0 Metal loader and dispatch for Llama/Nanbeige.
const std = @import("std");
const mtl = @import("metal");
const core_fitq = @import("../../core/fitq.zig");
const ck = @import("../../core/checkpoint_metal.zig");
const fx = @import("../../core/fitq_experts_metal.zig");
const cfg = @import("config.zig");
const wts = @import("weights.zig");

const Record = core_fitq.Record;
const DenseKey = struct { k: u32, rot_in: u32, code_mask: u32 };
const DensePart = enum { picks0, items, head, sorted, pos, plans, xq, amax, xsum, tq, tamax, tsum };
const dense_chunk: u32 = 16;
const prompt_chunk: u32 = 64;
const prompt_batch: usize = 2048;
const plan_stride: usize = 256;
const arena_cap: usize = 2 << 30;

const embed_i8_src =
    \\#include <metal_stdlib>
    \\using namespace metal;
    \\struct ll_i8_args { uint rows, width; };
    \\kernel void ll_embed_i8(device const uint* ids [[buffer(0)]], device const uchar* u [[buffer(1)]],
    \\                        device const half* sc [[buffer(2)]], constant ll_i8_args& a [[buffer(3)]],
    \\                        device bfloat* out [[buffer(4)]], uint2 gid [[thread_position_in_grid]]) {
    \\    if (gid.x >= a.width || gid.y >= a.rows) return;
    \\    ulong r = ids[gid.y];
    \\    float v = (float(u[r * a.width + gid.x]) - 128.0f) * float(sc[r]);
    \\    out[(ulong)gid.y * a.width + gid.x] = bfloat(v);
    \\}
;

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
    rot_out: u32 = 1,
    code: fx.Code = .plain8,
    w: fx.View = undefined,
    srow: fx.View = undefined,
    unit: f64 = 1.0,
    signs: ?fx.View,
    table: fx.View,
    pipes: *const DensePipes,
};

pub const LayerFitq = struct {
    qkv: ?Dense = null,
    q: ?Dense = null,
    k: ?Dense = null,
    v: ?Dense = null,
    o: ?Dense = null,
    gate_up: ?Dense = null,
    gate: ?Dense = null,
    up: ?Dense = null,
    down: ?Dense = null,
};

pub const State = struct {
    gpa: std.mem.Allocator,
    opts: fx.Options,
    buffers: std.ArrayList(mtl.Buffer) = .empty,
    bytes: u64 = 0,
    arena_pos: usize = 0,
    arena_rem: usize = 0,
    embed_u8: ?fx.View = null,
    embed_scale: ?fx.View = null,
    embed_i8: ?mtl.Pipeline = null,
    head: ?Dense = null,
    layers: []LayerFitq = &.{},
    dense_pipes: std.AutoHashMapUnmanaged(DenseKey, *DensePipes) = .empty,
    reduce: ?mtl.Pipeline = null,
    cores: u32 = 0,
    split: ?mtl.Buffer = null,
    scratch: mtl.Buffer = undefined,
    off: [@typeInfo(DensePart).@"enum".field_names.len]usize = undefined,

    pub fn deinit(st: *State) void {
        if (st.split) |b| b.deinit();
        if (st.reduce) |p| p.deinit();
        st.scratch.deinit();
        if (st.embed_i8) |p| p.deinit();
        var it = st.dense_pipes.valueIterator();
        while (it.next()) |p| {
            if (p.*.pgemm2) |x| x.deinit();
            if (p.*.rot) |x| x.deinit();
            if (p.*.plan_sorted) |x| x.deinit();
            p.*.gemm.deinit();
            p.*.rot_in.deinit();
            p.*.plan.deinit();
            p.*.lib.deinit();
            st.gpa.destroy(p.*);
        }
        st.dense_pipes.deinit(st.gpa);
        st.gpa.free(st.layers);
        for (st.buffers.items) |b| b.deinit();
        st.buffers.deinit(st.gpa);
        st.gpa.destroy(st);
    }

    pub fn residentBytes(st: *const State) u64 {
        return st.bytes + st.scratch.length() + (if (st.split) |b| b.length() else 0);
    }

    /// Declare all contiguous weight arenas resident for one command encoder.
    pub fn useArenas(st: *const State, e: mtl.ComputeEncoder) void {
        for (st.buffers.items) |b| e.useResource(b, mtl.ResourceUsage.read);
    }

    fn allocView(st: *State, device: mtl.Device, data: []const u8) !fx.View {
        const need = std.mem.alignForward(usize, @max(data.len, 256), 256);
        if (st.buffers.items.len == 0 or st.arena_pos + need > st.buffers.items[st.buffers.items.len - 1].length()) {
            const cap = @max(need, @min(arena_cap, @max(st.arena_rem, need)));
            const b = try device.buffer(cap, mtl.ResourceOptions.shared);
            errdefer b.deinit();
            try st.buffers.append(st.gpa, b);
            st.bytes += b.length();
            st.arena_pos = 0;
        }
        const cur = st.buffers.items[st.buffers.items.len - 1];
        const off = st.arena_pos;
        if (data.len > 0) @memcpy(cur.contents()[off .. off + data.len], data);
        st.arena_pos += need;
        st.arena_rem -|= need;
        return .{ .buffer = cur, .offset = off };
    }

    fn pipesFor(st: *State, device: mtl.Device, k: u32, rot_in: u32, mask: u32) !*const DensePipes {
        const key: DenseKey = .{ .k = k, .rot_in = rot_in, .code_mask = mask };
        if (st.dense_pipes.get(key)) |p| return p;
        var o = st.opts;
        o.code_mask = mask;
        const text = try fx.libraryText(st.gpa, o, fx.valuesPerThread(k), rot_in);
        defer st.gpa.free(text);
        const lib = try mtl.Library.fromSource(device, text, mtl.CompileOptions.mlx());
        errdefer lib.deinit();
        const p = try st.gpa.create(DensePipes);
        errdefer st.gpa.destroy(p);
        p.* = .{
            .lib = lib,
            .plan = try mtl.Pipeline.init(device, lib, "fitq_moe_plan", false),
            .rot_in = try mtl.Pipeline.init(device, lib, "fitq_moe_rot_in", false),
            .gemm = try mtl.Pipeline.init(device, lib, "fitq_moe_gemm", false),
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

    fn splitOf(st: *const State, units: u32, kt: u32, rows: u32, n: u32) u32 {
        const b = st.split orelse return 1;
        const row_bytes = @as(usize, rows) * ((@as(usize, n) + 127) / 128 * 128) * 4;
        if (row_bytes == 0) return 1;
        const fit: u32 = @intCast(@min(@as(usize, fx.dense_ksplit_max), b.length() / row_bytes));
        if (fit <= 1) return 1;
        return fx.ksplitOfMax(units, kt, st.cores, 0, fit);
    }

    fn at(st: *const State, p: DensePart) u64 {
        return st.scratch.gpuAddress() + st.off[@intFromEnum(p)];
    }

    /// Gather FITQ int8row token embeddings into bf16 out[rows, width].
    pub fn embed(st: *const State, e: mtl.ComputeEncoder, ids_buf: mtl.Buffer, ids_off: usize, out: mtl.Buffer, rows: usize, width: usize) void {
        const Args = extern struct { rows: u32, width: u32 };
        const eu = st.embed_u8.?;
        const es = st.embed_scale.?;
        e.setPipeline(st.embed_i8.?);
        e.setBuffer(ids_buf, ids_off, 0);
        e.setBuffer(eu.buffer, eu.offset, 1);
        e.setBuffer(es.buffer, es.offset, 2);
        e.setValue(Args{ .rows = @intCast(rows), .width = @intCast(width) }, 3);
        e.setBuffer(out, 0, 4);
        e.dispatchThreads(mtl.Size.of(width, rows, 1), mtl.Size.of(256, 1, 1));
    }

    fn sameInput(a: Dense, b: Dense) bool {
        if (a.k != b.k or a.rot_in != b.rot_in) return false;
        const sa = a.signs orelse return b.signs == null;
        const sb = b.signs orelse return false;
        return sa.buffer.id == sb.buffer.id and sa.offset == sb.offset;
    }

    /// Dispatch one coded FITQ dense projection: multi-item pgemm2 on M5 prefill, K-split direct gemm on M5 decode.
    pub fn dense(st: *const State, e: mtl.ComputeEncoder, d: Dense, in_buf: mtl.Buffer, out_buf: mtl.Buffer, out_off: usize, rows: usize, ldy: usize) void {
        st.denseWith(e, d, in_buf, 0, out_buf, out_off, rows, ldy, false);
    }

    /// As `dense`, reading input rows starting at byte offset `in_off` in `in_buf`.
    pub fn denseOff(st: *const State, e: mtl.ComputeEncoder, d: Dense, in_buf: mtl.Buffer, in_off: usize, out_buf: mtl.Buffer, out_off: usize, rows: usize, ldy: usize) void {
        st.denseWith(e, d, in_buf, in_off, out_buf, out_off, rows, ldy, false);
    }

    /// Dispatch a projection reusing rotated input in scratch (skips plan + rot when valid).
    pub fn denseReuse(st: *const State, e: mtl.ComputeEncoder, prev: Dense, d: Dense, in_buf: mtl.Buffer, out_buf: mtl.Buffer, out_off: usize, rows: usize, ldy: usize) void {
        const use_pg = rows > dense_chunk and d.pipes.pgemm2 != null and prev.pipes.pgemm2 != null;
        const cap: usize = if (use_pg) prompt_batch else dense_chunk;
        st.denseWith(e, d, in_buf, 0, out_buf, out_off, rows, ldy, rows <= cap and sameInput(prev, d));
    }

    fn denseWith(st: *const State, e: mtl.ComputeEncoder, d: Dense, in_buf: mtl.Buffer, in_off: usize, out_buf: mtl.Buffer, out_off: usize, rows: usize, ldy: usize, reuse: bool) void {
        const pitch: i32 = @intCast(fx.rowPitch(d.k));
        const nblk: u32 = (d.n + 127) / 128;
        const use_pg = rows > dense_chunk and d.pipes.pgemm2 != null;
        const step_rows: usize = if (use_pg) prompt_batch else dense_chunk;
        var base: usize = 0;
        while (base < rows) {
            const take: u32 = @intCast(@min(rows - base, step_rows));
            e.useResource(st.scratch, mtl.ResourceUsage.read | mtl.ResourceUsage.write);
            e.useResource(d.table.buffer, mtl.ResourceUsage.read);
            e.useResource(in_buf, mtl.ResourceUsage.read);
            e.useResource(out_buf, mtl.ResourceUsage.write);
            if (d.signs) |sg| e.useResource(sg.buffer, mtl.ResourceUsage.read);
            if (use_pg) {
                if (!reuse) {
                    const ps: fx.PlanSorted = .{ .off = st.at(.picks0), .experts = 1, .pairs = @intCast(take), .items = st.at(.items), .head = st.at(.head), .sorted = st.at(.sorted), .picks = st.at(.pos), .tile = prompt_chunk };
                    e.setPipeline(d.pipes.plan_sorted.?);
                    e.setValue(ps, 0);
                    e.dispatchGroups(mtl.Size.of(1, 1, 1), mtl.Size.of(fx.plan_threads, 1, 1));
                    const ra: fx.RotArgs = .{ .in = in_buf.gpuAddress() + in_off + base * d.k * 2, .ldi = @intCast(d.k), .d = @intCast(d.k), .sg = if (d.signs) |v| v.buffer.gpuAddress() + v.offset else 0, .q = st.at(.xq), .ldq = pitch, .xamax = st.at(.amax), .xsum = st.at(.xsum) };
                    e.setPipeline(d.pipes.rot.?);
                    e.setValue(ra, 0);
                    e.dispatchGroups(mtl.Size.of(take, 1, 1), mtl.Size.of(fx.producerThreads(d.k), 1, 1));
                }
                const items: u32 = (take + prompt_chunk - 1) / prompt_chunk;
                const plan: fx.PlanArgs = .{ .picks = st.at(.pos), .rows = @intCast(take), .topk = 1, .experts = 1, .items = st.at(.items), .head = st.at(.head), .sorted = st.at(.sorted), .pos = st.at(.pos) };
                const side: fx.Side = .{ .w = d.table.buffer.gpuAddress() + d.table.offset, .n = @intCast(d.n), .kt = @intCast(d.k / 64), .xq = st.at(.xq), .ldx = pitch, .xamax = st.at(.amax), .xsum = st.at(.xsum), .out = out_buf.gpuAddress() + out_off + base * ldy * 2, .ldo = @intCast(ldy), .out_by_pair = 0, .acc = 0, .stage = fx.stage_dense };
                e.setPipeline(d.pipes.pgemm2.?);
                e.setValue(plan, 0);
                e.setValue(side, 1);
                e.dispatchGroups(mtl.Size.of(nblk * items, 1, 1), mtl.Size.of(fx.gemm_threads, 1, 1));
            } else {
                const pbase = st.at(.plans) + @as(u64, take - 1) * plan_stride;
                const plan: fx.PlanArgs = .{ .picks = st.at(.picks0), .rows = @intCast(take), .topk = 1, .experts = 1, .items = pbase, .head = pbase + 16, .sorted = pbase + 32, .pos = pbase + 96 };
                if (!reuse) {
                    if (d.pipes.rot) |rot_p| {
                        const ra: fx.RotArgs = .{ .in = in_buf.gpuAddress() + in_off + base * d.k * 2, .ldi = @intCast(d.k), .d = @intCast(d.k), .sg = if (d.signs) |v| v.buffer.gpuAddress() + v.offset else 0, .q = st.at(.xq), .ldq = pitch, .xamax = st.at(.amax), .xsum = st.at(.xsum) };
                        e.setPipeline(rot_p);
                        e.setValue(ra, 0);
                        e.dispatchGroups(mtl.Size.of(take, 1, 1), mtl.Size.of(fx.producerThreads(d.k), 1, 1));
                    } else {
                        const ri: fx.RotIn = .{ .x = in_buf.gpuAddress() + in_off + base * d.k * 2, .ldi = @intCast(d.k), .d = @intCast(d.k), .sg = if (d.signs) |v| v.buffer.gpuAddress() + v.offset else 0, .xq_tok = st.at(.tq), .amax_tok = st.at(.tamax), .sum_tok = st.at(.tsum), .xq = st.at(.xq), .ldq = pitch, .plan = 0, .xamax = st.at(.amax), .xsum = st.at(.xsum) };
                        e.setPipeline(d.pipes.rot_in);
                        e.setValue(plan, 0);
                        e.setValue(ri, 1);
                        e.dispatchGroups(mtl.Size.of(take, 1, 1), mtl.Size.of(fx.producerThreads(d.k), 1, 1));
                    }
                }
                const nks = st.splitOf(nblk, d.k / 64, take, d.n);
                if (nks > 1) e.useResource(st.split.?, mtl.ResourceUsage.read | mtl.ResourceUsage.write);
                const side: fx.Side = .{ .w = d.table.buffer.gpuAddress() + d.table.offset, .n = @intCast(d.n), .kt = @intCast(d.k / 64), .xq = st.at(.xq), .ldx = pitch, .xamax = st.at(.amax), .xsum = st.at(.xsum), .out = out_buf.gpuAddress() + out_off + base * ldy * 2, .ldo = @intCast(ldy), .out_by_pair = 1, .acc = 0, .stage = fx.stage_dense, .part = if (nks > 1) st.split.?.gpuAddress() else 0, .ksplit = @intCast(nks) };
                e.setPipeline(d.pipes.gemm);
                e.setValue(plan, 0);
                e.setValue(side, 1);
                e.dispatchGroups(mtl.Size.of(nblk * nks, 1, 1), mtl.Size.of(fx.gemm_threads, 1, 1));
                if (nks > 1) {
                    const chunks: u32 = (@min(take, 16) + 3) / 4;
                    e.setPipeline(st.reduce.?);
                    e.setValue(plan, 0);
                    e.setValue(side, 1);
                    e.dispatchGroups(mtl.Size.of(nblk * chunks, 1, 1), mtl.Size.of(fx.gemm_threads, 1, 1));
                }
            }
            base += take;
        }
    }
};

fn parseCode(r: *const Record) !fx.Code {
    return switch (r.kind) {
        .plain8 => .plain8,
        .@"packed" => std.meta.stringToEnum(fx.Code, @tagName(r.code orelse return error.UnexpectedLlamaTensor)) orelse error.UnexpectedLlamaTensor,
        else => error.UnexpectedLlamaTensor,
    };
}

fn loadNorm(st: *State, device: mtl.Device, file: *const core_fitq.File, comptime fmt: []const u8, args: anytype, h: usize) !ck.Tensor {
    var buf: [256]u8 = undefined;
    const r = file.record(try std.fmt.bufPrint(&buf, fmt, args)) orelse return error.UnexpectedLlamaTensor;
    if (r.kind != .exact or r.dtype != .bf16 or r.rank != 1 or r.shape[0] != h) return error.UnexpectedLlamaTensor;
    const v = try st.allocView(device, r.parts.data);
    return .{ .buffer = v.buffer, .offset = v.offset, .dtype = .bf16, .rank = 1, .shape = .{ h, 1, 1, 1, 1 }, .bytes = r.parts.data.len };
}

fn loadSign(st: *State, device: mtl.Device, file: *const core_fitq.File, signs: *std.StringHashMapUnmanaged(fx.View), name: []const u8) !fx.View {
    if (signs.get(name)) |v| return v;
    const r = file.record(name) orelse return error.UnexpectedLlamaTensor;
    if (r.kind != .signs) return error.UnexpectedLlamaTensor;
    const v = try st.allocView(device, r.parts.bits);
    try signs.put(st.gpa, name, v);
    return v;
}

fn allocZero(st: *State, device: mtl.Device, nbytes: usize) !fx.View {
    const need = std.mem.alignForward(usize, @max(nbytes, 256), 256);
    if (st.buffers.items.len == 0 or st.arena_pos + need > st.buffers.items[st.buffers.items.len - 1].length()) {
        const cap = @max(need, @min(arena_cap, @max(st.arena_rem, need)));
        const b = try device.buffer(cap, mtl.ResourceOptions.shared);
        errdefer b.deinit();
        try st.buffers.append(st.gpa, b);
        st.bytes += b.length();
        st.arena_pos = 0;
    }
    const cur = st.buffers.items[st.buffers.items.len - 1];
    const off = st.arena_pos;
    st.arena_pos += need;
    st.arena_rem -|= need;
    return .{ .buffer = cur, .offset = off };
}

fn tryFuseRecords(st: *State, device: mtl.Device, file: *const core_fitq.File, signs: *std.StringHashMapUnmanaged(fx.View), recs: []const *const Record, k: usize) !?Dense {
    if (!st.opts.mpp) return null;
    const r0 = recs[0];
    if (r0.kind == .exact or r0.rank != 2 or r0.shape[1] != k) return null;
    const code0 = try parseCode(r0);
    const rot_out0: u32 = @intCast(@max(r0.rot_out, 1));
    const unit0: f64 = if (r0.kind == .@"packed") r0.unit else 1.0;
    var total_n: usize = 0;
    var total_w: usize = 0;
    for (recs) |rr| {
        if (rr.kind == .exact or rr.rank != 2 or rr.shape[1] != k) return null;
        if ((try parseCode(rr)) != code0) return null;
        if (rr.rot_in != r0.rot_in or @max(rr.rot_out, 1) != rot_out0) return null;
        if ((if (rr.kind == .@"packed") rr.unit else 1.0) != unit0) return null;
        if (rr.shape[0] % 32 != 0 or rr.shape[0] % rot_out0 != 0) return null;
        if ((rr.sign_in == null) != (r0.sign_in == null)) return null;
        if (rr.sign_in) |sn| if (!std.mem.eql(u8, sn, r0.sign_in.?)) return null;
        total_n += rr.shape[0];
        total_w += (if (rr.kind == .plain8) rr.parts.u8 else rr.parts.streams).len;
    }
    const wb = try allocZero(st, device, total_w);
    const sb = try allocZero(st, device, total_n * 2);
    const ob: ?fx.View = if (rot_out0 > 1) try allocZero(st, device, (total_n / 32) * 4) else null;
    var wp: usize = 0;
    var sp: usize = 0;
    var op: usize = 0;
    for (recs) |rr| {
        const wd = if (rr.kind == .plain8) rr.parts.u8 else rr.parts.streams;
        @memcpy(wb.buffer.contents()[wb.offset + wp ..][0..wd.len], wd);
        wp += wd.len;
        @memcpy(sb.buffer.contents()[sb.offset + sp ..][0..rr.parts.s_row.len], rr.parts.s_row);
        sp += rr.parts.s_row.len;
        if (ob) |ov| {
            @memcpy(ov.buffer.contents()[ov.offset + op ..][0..rr.parts.out_signs.len], rr.parts.out_signs);
            op += rr.parts.out_signs.len;
        }
    }
    const sg: ?fx.View = if (r0.sign_in) |sn| try loadSign(st, device, file, signs, sn) else null;
    const mx: fx.Matrix = .{ .code = code0, .n = @intCast(total_n), .k = @intCast(k), .w = wb, .srow = sb, .osign = ob, .unit = unit0, .rot_in = @intCast(r0.rot_in), .rot_out = rot_out0 };
    const desc = try fx.descriptor(mx);
    const tb = try st.allocView(device, std.mem.asBytes(&desc));
    return .{ .n = mx.n, .k = mx.k, .rot_in = mx.rot_in, .signs = sg, .table = tb, .pipes = try st.pipesFor(device, mx.k, mx.rot_in, mx.code.maskBit()) };
}

fn loadProj(st: *State, device: mtl.Device, file: *const core_fitq.File, signs: *std.StringHashMapUnmanaged(fx.View), comptime fmt: []const u8, args: anytype, n: usize, k: usize, out_dense: *?Dense) !wts.Dense {
    var buf: [256]u8 = undefined;
    const r = file.record(try std.fmt.bufPrint(&buf, fmt, args)) orelse return error.UnexpectedLlamaTensor;
    if (r.rank != 2 or r.shape[0] != n or r.shape[1] != k) return error.UnexpectedLlamaTensor;
    if (r.kind == .exact) {
        if (r.dtype != .bf16) return error.UnexpectedLlamaTensor;
        out_dense.* = null;
        const v = try st.allocView(device, r.parts.data);
        return .{ .buf = v.buffer, .off = v.offset, .n = n, .k = k };
    }
    const code = try parseCode(r);
    const wb = try st.allocView(device, if (r.kind == .plain8) r.parts.u8 else r.parts.streams);
    const sb = try st.allocView(device, r.parts.s_row);
    const ob: ?fx.View = if (r.rot_out > 1) try st.allocView(device, r.parts.out_signs) else null;
    const sg: ?fx.View = if (r.sign_in) |sn| try loadSign(st, device, file, signs, sn) else null;
    const mx: fx.Matrix = .{ .code = code, .n = @intCast(n), .k = @intCast(k), .w = wb, .srow = sb, .osign = ob, .unit = if (r.kind == .@"packed") r.unit else 1.0, .rot_in = @intCast(r.rot_in), .rot_out = @intCast(@max(r.rot_out, 1)) };
    const desc = try fx.descriptor(mx);
    const tb = try st.allocView(device, std.mem.asBytes(&desc));
    out_dense.* = .{ .n = mx.n, .k = mx.k, .rot_in = mx.rot_in, .rot_out = mx.rot_out, .code = mx.code, .w = wb, .srow = sb, .unit = mx.unit, .signs = sg, .table = tb, .pipes = try st.pipesFor(device, mx.k, mx.rot_in, mx.code.maskBit()) };
    return .{ .buf = undefined, .off = 0, .n = n, .k = k };
}

/// Allocate an empty FITQ Metal state for a standalone DFlash2 drafter (`finishDrafter` allocates scratch).
pub fn initDrafter(gpa: std.mem.Allocator, device: mtl.Device, total_arena: usize) !*State {
    const st = try gpa.create(State);
    errdefer gpa.destroy(st);
    const mpp = device.tensorUnits();
    st.* = .{ .gpa = gpa, .opts = .{ .mpp = mpp, .right_kn = true, .fill = if (mpp) 3 else 0 }, .arena_rem = total_arena };
    return st;
}

/// Upload an exact BF16 tensor from a FITQ drafter file into the drafter's Metal weight arena.
pub fn loadDrafterExact(st: *State, device: mtl.Device, file: *const core_fitq.File, name: []const u8, shape: []const usize) !ck.Tensor {
    const r = file.record(name) orelse return error.MissingDFlash2Tensor;
    if (r.kind != .exact or r.dtype != .bf16 or r.rank != shape.len) return error.UnexpectedDFlash2Tensor;
    for (shape, 0..) |dim, i| if (r.shape[i] != dim) return error.UnexpectedDFlash2Tensor;
    const v = try st.allocView(device, r.parts.data);
    return .{ .buffer = v.buffer, .offset = v.offset, .dtype = .bf16, .rank = r.rank, .shape = r.shape, .bytes = r.parts.data.len };
}

/// Upload one drafter linear projection (FITQ plain8/t2..t6 or exact BF16) into the drafter's Metal arena.
pub fn loadDrafterLinear(st: *State, device: mtl.Device, file: *const core_fitq.File, signs: *std.StringHashMapUnmanaged(fx.View), name: []const u8, n: usize, k: usize) !struct { bf16: wts.Dense, coded: ?Dense } {
    var out_d: ?Dense = null;
    const bf = try loadProj(st, device, file, signs, "{s}", .{name}, n, k, &out_d);
    return .{ .bf16 = bf, .coded = out_d };
}

/// Finalize a drafter FITQ state's shared scratch and pre-built single-expert decode plans.
pub fn finishDrafter(st: *State, device: mtl.Device, max_k: u32) !void {
    const pitch = fx.rowPitch(max_k);
    const cap_r: usize = if (st.opts.mpp) prompt_batch else dense_chunk;
    const lens = [_]usize{ cap_r * 4, cap_r * 12, 16, cap_r * 4, cap_r * 4, dense_chunk * plan_stride, cap_r * pitch, cap_r * 4, cap_r * 4, dense_chunk * pitch, dense_chunk * 4, dense_chunk * 4 };
    var end: usize = 0;
    for (lens, &st.off) |len, *o| {
        o.* = end;
        end = std.mem.alignForward(usize, end + len, 256);
    }
    st.scratch = try device.buffer(end, mtl.ResourceOptions.shared);
    @memset(st.scratch.contents()[0..end], 0);
    const pbase = st.scratch.contents()[st.off[@intFromEnum(DensePart.plans)]..];
    for (1..dense_chunk + 1) |nr| {
        const ints = std.mem.bytesAsSlice(i32, pbase[(nr - 1) * plan_stride ..][0..plan_stride]);
        ints[0] = 0;
        ints[1] = 0;
        ints[2] = @intCast(nr);
        ints[4] = 1;
        ints[5] = @intCast(nr);
        for (0..dense_chunk) |j| {
            ints[8 + j] = @intCast(j);
            ints[24 + j] = @intCast(j);
        }
    }
}

/// Load a FITQ 1.0 Llama folder into contiguous 2 GiB Metal arenas and pipelines.
pub fn load(gpa: std.mem.Allocator, io: std.Io, device: mtl.Device, dir: []const u8, c: *const cfg.Config) !struct { weights: wts.Weights, state: *State } {
    var file = try core_fitq.File.open(gpa, io, dir, .{});
    defer file.close(io);
    var total_arena: usize = 0;
    for (file.records()) |rec| {
        for (rec.refs) |pr| total_arena += std.mem.alignForward(usize, @max(@as(usize, @intCast(pr.nbytes)), 256), 256);
        total_arena += 256;
    }
    const st = try gpa.create(State);
    errdefer gpa.destroy(st);
    const mpp = device.tensorUnits();
    st.* = .{ .gpa = gpa, .opts = .{ .mpp = mpp, .right_kn = true, .fill = if (mpp) 3 else 0 }, .arena_rem = total_arena };
    errdefer {
        if (st.split) |b| b.deinit();
        if (st.reduce) |p| p.deinit();
        if (st.embed_i8) |p| p.deinit();
        var it = st.dense_pipes.valueIterator();
        while (it.next()) |p| {
            if (p.*.pgemm2) |x| x.deinit();
            if (p.*.rot) |x| x.deinit();
            if (p.*.plan_sorted) |x| x.deinit();
            p.*.gemm.deinit();
            p.*.rot_in.deinit();
            p.*.plan.deinit();
            p.*.lib.deinit();
            gpa.destroy(p.*);
        }
        st.dense_pipes.deinit(gpa);
        gpa.free(st.layers);
        for (st.buffers.items) |b| b.deinit();
        st.buffers.deinit(gpa);
    }
    var signs: std.StringHashMapUnmanaged(fx.View) = .empty;
    defer signs.deinit(gpa);
    const h = c.hidden;
    const qw = c.queryWidth();
    const kvw = c.kvWidth();
    const m = c.intermediate;
    var w: wts.Weights = .{ .embed = undefined, .head = undefined, .norm = undefined, .layers = try gpa.alloc(wts.Layer, c.layers) };
    errdefer gpa.free(w.layers);
    st.layers = try gpa.alloc(LayerFitq, c.layers);
    @memset(st.layers, .{});
    const emb = file.record("model.embed_tokens.weight") orelse return error.UnexpectedLlamaTensor;
    if (emb.rank != 2 or emb.shape[0] != c.vocab or emb.shape[1] != h) return error.UnexpectedLlamaTensor;
    if (emb.kind == .int8row) {
        st.embed_u8 = try st.allocView(device, emb.parts.u8);
        st.embed_scale = try st.allocView(device, emb.parts.scale);
        const lib = try mtl.Library.fromSource(device, embed_i8_src, mtl.CompileOptions.mlx());
        defer lib.deinit();
        st.embed_i8 = try mtl.Pipeline.init(device, lib, "ll_embed_i8", false);
    } else if (emb.kind == .exact and emb.dtype == .bf16) {
        const ev = try st.allocView(device, emb.parts.data);
        w.embed = .{ .buf = ev.buffer, .off = ev.offset, .n = c.vocab, .k = h };
    } else return error.UnexpectedLlamaTensor;
    w.norm = try loadNorm(st, device, &file, "model.norm.weight", .{}, h);
    w.head = try loadProj(st, device, &file, &signs, "lm_head.weight", .{}, c.vocab, h, &st.head);
    var nb: [3][128]u8 = undefined;
    for (w.layers, st.layers, 0..) |*ly, *fl, i| {
        ly.input_norm = try loadNorm(st, device, &file, "model.layers.{d}.input_layernorm.weight", .{i}, h);
        ly.post_norm = try loadNorm(st, device, &file, "model.layers.{d}.post_attention_layernorm.weight", .{i}, h);
        const rq = file.record(try std.fmt.bufPrint(&nb[0], "model.layers.{d}.self_attn.q_proj.weight", .{i})) orelse return error.UnexpectedLlamaTensor;
        const rk = file.record(try std.fmt.bufPrint(&nb[1], "model.layers.{d}.self_attn.k_proj.weight", .{i})) orelse return error.UnexpectedLlamaTensor;
        const rv = file.record(try std.fmt.bufPrint(&nb[2], "model.layers.{d}.self_attn.v_proj.weight", .{i})) orelse return error.UnexpectedLlamaTensor;
        fl.qkv = if (rq.shape[0] == qw and rk.shape[0] == kvw and rv.shape[0] == kvw) try tryFuseRecords(st, device, &file, &signs, &.{ rq, rk, rv }, h) else null;
        ly.attn = .{
            .q = if (fl.qkv != null) .{ .buf = undefined, .off = 0, .n = qw, .k = h } else try loadProj(st, device, &file, &signs, "model.layers.{d}.self_attn.q_proj.weight", .{i}, qw, h, &fl.q),
            .k = if (fl.qkv != null) .{ .buf = undefined, .off = 0, .n = kvw, .k = h } else try loadProj(st, device, &file, &signs, "model.layers.{d}.self_attn.k_proj.weight", .{i}, kvw, h, &fl.k),
            .v = if (fl.qkv != null) .{ .buf = undefined, .off = 0, .n = kvw, .k = h } else try loadProj(st, device, &file, &signs, "model.layers.{d}.self_attn.v_proj.weight", .{i}, kvw, h, &fl.v),
            .o = try loadProj(st, device, &file, &signs, "model.layers.{d}.self_attn.o_proj.weight", .{i}, h, qw, &fl.o),
        };
        const rg = file.record(try std.fmt.bufPrint(&nb[0], "model.layers.{d}.mlp.gate_proj.weight", .{i})) orelse return error.UnexpectedLlamaTensor;
        const ru = file.record(try std.fmt.bufPrint(&nb[1], "model.layers.{d}.mlp.up_proj.weight", .{i})) orelse return error.UnexpectedLlamaTensor;
        fl.gate_up = if (rg.shape[0] == m and ru.shape[0] == m) try tryFuseRecords(st, device, &file, &signs, &.{ rg, ru }, h) else null;
        ly.mlp = .{
            .gate = if (fl.gate_up != null) .{ .buf = undefined, .off = 0, .n = m, .k = h } else try loadProj(st, device, &file, &signs, "model.layers.{d}.mlp.gate_proj.weight", .{i}, m, h, &fl.gate),
            .up = if (fl.gate_up != null) .{ .buf = undefined, .off = 0, .n = m, .k = h } else try loadProj(st, device, &file, &signs, "model.layers.{d}.mlp.up_proj.weight", .{i}, m, h, &fl.up),
            .down = try loadProj(st, device, &file, &signs, "model.layers.{d}.mlp.down_proj.weight", .{i}, h, m, &fl.down),
        };
    }
    const max_k: u32 = @intCast(@max(h, @max(qw, m)));
    const pitch = fx.rowPitch(max_k);
    const cap_r: usize = if (mpp) prompt_batch else dense_chunk;
    const lens = [_]usize{ cap_r * 4, cap_r * 12, 16, cap_r * 4, cap_r * 4, dense_chunk * plan_stride, cap_r * pitch, cap_r * 4, cap_r * 4, dense_chunk * pitch, dense_chunk * 4, dense_chunk * 4 };
    var end: usize = 0;
    for (lens, &st.off) |len, *o| {
        o.* = end;
        end = std.mem.alignForward(usize, end + len, 256);
    }
    st.scratch = try device.buffer(end, mtl.ResourceOptions.shared);
    @memset(st.scratch.contents()[0..end], 0);
    const pbase = st.scratch.contents()[st.off[@intFromEnum(DensePart.plans)]..];
    for (1..dense_chunk + 1) |nr| {
        const ints = std.mem.bytesAsSlice(i32, pbase[(nr - 1) * plan_stride ..][0..plan_stride]);
        ints[0] = 0;
        ints[1] = 0;
        ints[2] = @intCast(nr);
        ints[4] = 1;
        ints[5] = @intCast(nr);
        for (0..dense_chunk) |j| {
            ints[8 + j] = @intCast(j);
            ints[24 + j] = @intCast(j);
        }
    }
    return .{ .weights = w, .state = st };
}
