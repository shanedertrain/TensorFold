//! Metal FITQ 1.0 drafter loader and dense dispatcher (`plain8`/`t6`/`t5`/`t4`) for Inkling-2-Mini DFlash2.
const std = @import("std");
const mtl = @import("metal");
const core_fitq = @import("core").fitq;
const ck = @import("../../../core/checkpoint_metal.zig");
const fx = @import("../../../core/fitq_experts_metal.zig");
const fitq_w = @import("fitq_weights.zig");
const Ref = @import("inkling2_metal_ref").Ref;

const Record = core_fitq.Record;
const DenseKey = struct { k: u32, rot_in: u32, code_mask: u32 };
const DensePart = enum { picks0, items, head, sorted, pos, plans, xq, amax, xsum, tq, tamax, tsum };

const dense_chunk: u32 = 16;
const prompt_chunk: u32 = 64;
const max_rows: usize = 256;
const max_k: u32 = 9216;
const plan_stride: usize = 256;

/// Resident Metal state for a FITQ 1.0 Inkling-2-Mini DFlash2 drafter (`plain8`/`t6`/`t5`/`t4`).
pub const State = struct {
    gpa: std.mem.Allocator,
    opts: fx.Options,
    cores: u32 = 0,
    reduce: ?mtl.Pipeline = null,
    split: ?mtl.Buffer = null,
    buffers: std.ArrayList(mtl.Buffer) = .empty,
    bytes: u64 = 0,
    dense_pipes: std.AutoHashMapUnmanaged(DenseKey, *fitq_w.DensePipes) = .empty,
    dense_scratch: mtl.Buffer = undefined,
    dense_off: [@typeInfo(DensePart).@"enum".field_names.len]usize = undefined,
    code_name: []const u8 = "plain8",

    pub fn deinit(st: *State) void {
        if (st.split) |b| b.deinit();
        if (st.reduce) |p| p.deinit();
        st.dense_scratch.deinit();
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
        for (st.buffers.items) |b| b.deinit();
        st.buffers.deinit(st.gpa);
        st.gpa.destroy(st);
    }

    pub fn residentBytes(st: *const State) u64 {
        return st.bytes + st.dense_scratch.length() + (if (st.split) |b| b.length() else 0);
    }

    pub fn useBuffers(st: *const State, e: mtl.ComputeEncoder) void {
        for (st.buffers.items) |b| e.useResource(b, mtl.ResourceUsage.read);
    }

    fn allocView(st: *State, device: mtl.Device, bytes: []const u8) !fx.View {
        const b = try device.buffer(@max(bytes.len, 256), mtl.ResourceOptions.shared);
        errdefer b.deinit();
        if (bytes.len > 0) @memcpy(b.contents()[0..bytes.len], bytes);
        try st.buffers.append(st.gpa, b);
        st.bytes += b.length();
        return .{ .buffer = b, .offset = 0 };
    }

    fn pipesFor(st: *State, device: mtl.Device, k: u32, rot_in: u32, mask: u32) !*const fitq_w.DensePipes {
        const key: DenseKey = .{ .k = k, .rot_in = rot_in, .code_mask = mask };
        if (st.dense_pipes.get(key)) |p| return p;
        var o = st.opts;
        o.code_mask = mask;
        const text = try fx.libraryText(st.gpa, o, fx.valuesPerThread(k), rot_in);
        defer st.gpa.free(text);
        const lib = try mtl.Library.fromSource(device, text, mtl.CompileOptions.mlx());
        errdefer lib.deinit();
        const p = try st.gpa.create(fitq_w.DensePipes);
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
        var fit: u32 = @intCast(@min(@as(usize, fx.dense_ksplit_max), b.length() / row_bytes));
        if (units >= 16 and st.cores > 0) fit = @min(fit, @max((fx.resident_per_core * st.cores + units - 1) / units, 1));
        return if (fit <= 1) 1 else fx.ksplitOfMax(units, kt, st.cores, 0, fit);
    }

    fn at(st: *const State, p: DensePart) u64 {
        return st.dense_scratch.gpuAddress() + st.dense_off[@intFromEnum(p)];
    }
};

/// Returns true when `dir` holds `model.fitq` rather than `model.safetensors`; refuses both at once.
pub fn isFitqDir(io: std.Io, dir: []const u8) !bool {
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

fn parseCode(r: *const Record) !fx.Code {
    return switch (r.kind) {
        .plain8 => .plain8,
        .@"packed" => blk: {
            const c = std.meta.stringToEnum(fx.Code, @tagName(r.code orelse return error.DrafterCodeUnexpected)) orelse return error.DrafterCodeUnexpected;
            switch (c) {
                .t6, .t5, .t4 => break :blk c,
                else => return error.DrafterCodeUnexpected,
            }
        },
        else => error.DrafterCodeUnexpected,
    };
}

/// Validate a FITQ drafter file's header (non-partial, drafter role records).
pub fn checkFile(f: *const core_fitq.File) !void {
    if (f.partial != null) return error.DrafterFitqPartial;
    for (f.records()) |r| {
        if (r.kind == .signs or std.mem.eql(u8, r.role, "drafter")) continue;
        return error.DrafterRoleUnexpected;
    }
}

pub fn initState(gpa: std.mem.Allocator, device: mtl.Device) !*State {
    const st = try gpa.create(State);
    errdefer gpa.destroy(st);
    const mpp = device.tensorUnits();
    st.* = .{ .gpa = gpa, .opts = .{ .mpp = mpp, .right_kn = true, .fill = if (mpp) 3 else 0 } };
    const pitch = fx.rowPitch(max_k);
    const cap_r: usize = if (mpp) max_rows else dense_chunk;
    const lens = [_]usize{ cap_r * 4, cap_r * 12, 16, cap_r * 4, cap_r * 4, dense_chunk * plan_stride, cap_r * pitch, cap_r * 4, cap_r * 4, dense_chunk * pitch, dense_chunk * 4, dense_chunk * 4 };
    var end: usize = 0;
    for (lens, &st.dense_off) |len, *o| {
        o.* = end;
        end = std.mem.alignForward(usize, end + len, 256);
    }
    st.dense_scratch = try device.buffer(end, mtl.ResourceOptions.shared);
    @memset(st.dense_scratch.contents()[0..end], 0);
    const pbase = st.dense_scratch.contents()[st.dense_off[@intFromEnum(DensePart.plans)]..];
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
    return st;
}

pub fn exactTensor(st: *State, device: mtl.Device, file: *const core_fitq.File, name: []const u8, dims: []const usize) !ck.Tensor {
    const r = try file.index.lookup(name, null) orelse return error.DFlash2MissingTensor;
    if (r.kind != .exact or r.dtype != .bf16 or r.rank != dims.len) return error.DFlash2TensorShape;
    for (dims, 0..) |d, i| if (r.shape[i] != d) return error.DFlash2TensorShape;
    const v = try st.allocView(device, r.parts.data);
    var shape: [5]usize = @splat(1);
    for (dims, 0..) |d, i| shape[i] = d;
    return .{ .buffer = v.buffer, .offset = v.offset, .dtype = .bf16, .rank = @intCast(dims.len), .shape = shape, .bytes = r.parts.data.len };
}

pub fn loadDense(st: *State, device: mtl.Device, file: *const core_fitq.File, signs: *std.StringHashMapUnmanaged(fx.View), name: []const u8, n: usize, k: usize) !fitq_w.Dense {
    const r = try file.index.lookup(name, null) orelse return error.DFlash2MissingTensor;
    if (r.rank != 2 or r.shape[0] != n or r.shape[1] != k) return error.DFlash2TensorShape;
    const code = try parseCode(r);
    if (std.mem.eql(u8, st.code_name, "plain8") and code != .plain8) st.code_name = @tagName(code);
    const wb = try st.allocView(device, if (r.kind == .plain8) r.parts.u8 else r.parts.streams);
    const sb = try st.allocView(device, r.parts.s_row);
    const ob: ?fx.View = if (r.rot_out > 1) try st.allocView(device, r.parts.out_signs) else null;
    const sg: ?fx.View = if (r.sign_in) |sn| blk: {
        if (signs.get(sn)) |v| break :blk v;
        const sr = try file.index.lookup(sn, null) orelse return error.DFlash2MissingTensor;
        if (sr.kind != .signs) return error.DFlash2TensorShape;
        const v = try st.allocView(device, sr.parts.bits);
        try signs.put(st.gpa, sn, v);
        break :blk v;
    } else null;
    const m: fx.Matrix = .{ .code = code, .n = @intCast(n), .k = @intCast(k), .w = wb, .srow = sb, .osign = ob, .unit = if (r.kind == .@"packed") r.unit else 1.0, .rot_in = @intCast(r.rot_in), .rot_out = @intCast(@max(r.rot_out, 1)) };
    const desc = try fx.descriptor(m);
    const tb = try st.allocView(device, std.mem.asBytes(&desc));
    return .{ .n = m.n, .k = m.k, .rot_in = m.rot_in, .signs = sg, .table = tb, .pipes = try st.pipesFor(device, m.k, m.rot_in, m.code.maskBit()) };
}

/// Dispatch one FITQ drafter dense projection on a Metal serial compute encoder.
pub fn dense(st: *const State, e: mtl.ComputeEncoder, d: fitq_w.Dense, input: Ref, out: Ref, rows: usize) void {
    const pitch: i32 = @intCast(fx.rowPitch(d.k));
    const nblk: u32 = (d.n + 127) / 128;
    const use_pg = rows > dense_chunk and d.pipes.pgemm2 != null;
    const step_rows: usize = if (use_pg) max_rows else dense_chunk;
    var base: usize = 0;
    while (base < rows) {
        const take: u32 = @intCast(@min(rows - base, step_rows));
        e.useResource(st.dense_scratch, mtl.ResourceUsage.read | mtl.ResourceUsage.write);
        e.useResource(d.table.buffer, mtl.ResourceUsage.read);
        e.useResource(input.buf, mtl.ResourceUsage.read);
        e.useResource(out.buf, mtl.ResourceUsage.write);
        if (d.signs) |sg| e.useResource(sg.buffer, mtl.ResourceUsage.read);
        if (use_pg) {
            const ps: fx.PlanSorted = .{ .off = st.at(.picks0), .experts = 1, .pairs = @intCast(take), .items = st.at(.items), .head = st.at(.head), .sorted = st.at(.sorted), .picks = st.at(.pos), .tile = prompt_chunk };
            e.setPipeline(d.pipes.plan_sorted.?);
            e.setValue(ps, 0);
            e.dispatchGroups(mtl.Size.of(1, 1, 1), mtl.Size.of(fx.plan_threads, 1, 1));
            const ra: fx.RotArgs = .{ .in = input.buf.gpuAddress() + input.off + base * d.k * 2, .ldi = @intCast(d.k), .d = @intCast(d.k), .sg = if (d.signs) |v| v.buffer.gpuAddress() + v.offset else 0, .q = st.at(.xq), .ldq = pitch, .xamax = st.at(.amax), .xsum = st.at(.xsum) };
            e.setPipeline(d.pipes.rot.?);
            e.setValue(ra, 0);
            e.dispatchGroups(mtl.Size.of(take, 1, 1), mtl.Size.of(fx.producerThreads(d.k), 1, 1));
            e.barrier();
            const items: u32 = (take + prompt_chunk - 1) / prompt_chunk;
            const plan: fx.PlanArgs = .{ .picks = st.at(.pos), .rows = @intCast(take), .topk = 1, .experts = 1, .items = st.at(.items), .head = st.at(.head), .sorted = st.at(.sorted), .pos = st.at(.pos) };
            const side: fx.Side = .{ .w = d.table.buffer.gpuAddress() + d.table.offset, .n = @intCast(d.n), .kt = @intCast(d.k / 64), .xq = st.at(.xq), .ldx = pitch, .xamax = st.at(.amax), .xsum = st.at(.xsum), .out = out.buf.gpuAddress() + out.off + base * d.n * 2, .ldo = @intCast(d.n), .out_by_pair = 0, .acc = 0, .stage = fx.stage_dense };
            e.setPipeline(d.pipes.pgemm2.?);
            e.setValue(plan, 0);
            e.setValue(side, 1);
            e.dispatchGroups(mtl.Size.of(nblk * items, 1, 1), mtl.Size.of(fx.gemm_threads, 1, 1));
        } else {
            const pbase = st.at(.plans) + @as(u64, take - 1) * plan_stride;
            const plan: fx.PlanArgs = .{ .picks = st.at(.picks0), .rows = @intCast(take), .topk = 1, .experts = 1, .items = pbase, .head = pbase + 16, .sorted = pbase + 32, .pos = pbase + 96 };
            if (d.pipes.rot) |rot_p| {
                const ra: fx.RotArgs = .{ .in = input.buf.gpuAddress() + input.off + base * d.k * 2, .ldi = @intCast(d.k), .d = @intCast(d.k), .sg = if (d.signs) |v| v.buffer.gpuAddress() + v.offset else 0, .q = st.at(.xq), .ldq = pitch, .xamax = st.at(.amax), .xsum = st.at(.xsum) };
                e.setPipeline(rot_p);
                e.setValue(ra, 0);
                e.dispatchGroups(mtl.Size.of(take, 1, 1), mtl.Size.of(fx.producerThreads(d.k), 1, 1));
            } else {
                const ri: fx.RotIn = .{ .x = input.buf.gpuAddress() + input.off + base * d.k * 2, .ldi = @intCast(d.k), .d = @intCast(d.k), .sg = if (d.signs) |v| v.buffer.gpuAddress() + v.offset else 0, .xq_tok = st.at(.tq), .amax_tok = st.at(.tamax), .sum_tok = st.at(.tsum), .xq = st.at(.xq), .ldq = pitch, .plan = 0, .xamax = st.at(.amax), .xsum = st.at(.xsum) };
                e.setPipeline(d.pipes.rot_in);
                e.setValue(plan, 0);
                e.setValue(ri, 1);
                e.dispatchGroups(mtl.Size.of(take, 1, 1), mtl.Size.of(fx.producerThreads(d.k), 1, 1));
            }
            e.barrier();
            const nks = st.splitOf(nblk, d.k / 64, take, d.n);
            if (nks > 1) e.useResource(st.split.?, mtl.ResourceUsage.read | mtl.ResourceUsage.write);
            const side: fx.Side = .{ .w = d.table.buffer.gpuAddress() + d.table.offset, .n = @intCast(d.n), .kt = @intCast(d.k / 64), .xq = st.at(.xq), .ldx = pitch, .xamax = st.at(.amax), .xsum = st.at(.xsum), .out = out.buf.gpuAddress() + out.off + base * d.n * 2, .ldo = @intCast(d.n), .out_by_pair = 1, .acc = 0, .stage = fx.stage_dense, .part = if (nks > 1) st.split.?.gpuAddress() else 0, .ksplit = @intCast(nks) };
            e.setPipeline(d.pipes.gemm);
            e.setValue(plan, 0);
            e.setValue(side, 1);
            e.dispatchGroups(mtl.Size.of(nblk * nks, 1, 1), mtl.Size.of(fx.gemm_threads, 1, 1));
            if (nks > 1) {
                e.barrier();
                const chunks: u32 = (@min(take, 16) + 3) / 4;
                e.setPipeline(st.reduce.?);
                e.setValue(plan, 0);
                e.setValue(side, 1);
                e.dispatchGroups(mtl.Size.of(nblk * chunks, 1, 1), mtl.Size.of(fx.gemm_threads, 1, 1));
            }
        }
        base += take;
        if (base < rows) e.barrier();
    }
}
