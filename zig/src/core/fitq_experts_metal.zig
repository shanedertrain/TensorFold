//! FITQ routed experts on Metal (zig/kernels/metal/fitq/fitq_experts.metal, fitq_moe.h): a layer's five launches
const std = @import("std");
const mtl = @import("metal");
// the engine's kernel text module (zig/kernels/metal/sources.zig): every engine build and the device check have it
const kernel_sources = @import("kernel_sources");
const sources = kernel_sources.fitq;

pub const View = struct { buffer: mtl.Buffer, offset: usize = 0 };

/// A record's FITQ 1.0 code type as the Metal kernels number it (fitq_moe.h).
pub const Code = enum(i32) {
    t2 = 0,
    t2p5 = 1,
    t3 = 2,
    t3p5 = 3,
    t4 = 4,
    t5 = 5,
    t6 = 6,
    plain8 = 7,

    /// The code's centre times 256 (SPEC 6.1; plain8 128).
    pub fn centre256(c: Code) i32 {
        return switch (c) {
            .t2, .t2p5, .t3 => 32347,
            .t3p5 => 5376,
            .t4 => 7296,
            .t5 => 29312,
            .t6 => 28800,
            .plain8 => 32768,
        };
    }

    /// Single-bit mask for `FQ_CODE_MASK`.
    pub fn maskBit(c: Code) u32 {
        return @as(u32, 1) << @intCast(@intFromEnum(c));
    }

    /// Bytes of an n x k matrix in file order (packed streams or plain8 u8).
    pub fn bytes(c: Code, n: usize, k: usize) usize {
        const words: usize = switch (c) {
            .t2 => 16,
            .t2p5 => 20,
            .t3 => 24,
            .t3p5 => 28,
            .t4 => 32,
            .t5 => 40,
            .t6 => 48,
            .plain8 => 64,
        };
        return n / 16 * (k / 16) * words * 4;
    }
};

/// One expert matrix as the loader placed it: file-order weights, fp16 row scales, output signs (rot_out > 1).
pub const Matrix = struct {
    code: Code,
    n: u32,
    k: u32,
    w: View,
    srow: View,
    osign: ?View = null,
    /// the record's unit (1 for plain8)
    unit: f64,
    /// the values' centre x 256 when it is not `code`'s own: rows of another code decoded to bytes and read as
    centre256: ?i32 = null,
    rot_in: u32,
    rot_out: u32,
};

/// The epilogue's scale: unit / (127 sqrt(rot_in) sqrt(rot_out)) in double, rounded once (the CUDA engine's value).
pub fn scale(unit: f64, rot_in: u32, rot_out: u32) f32 {
    const d = 127.0 * @sqrt(@as(f64, @floatFromInt(rot_in))) * @sqrt(@as(f64, @floatFromInt(rot_out)));
    return @floatCast(unit / d);
}

/// fitq_moe.h FqMoeW (40 bytes, GPU addresses).
pub const MoeW = extern struct { w: u64, srow: u64, osign: u64, g: f32, c: f32, bo: i32, code: i32 };
/// fitq_moe.h FqMoeSide. part / ksplit: the K split (ksplitOf), 0 / 1 none.
pub const Side = extern struct { w: u64, n: i32, kt: i32, xq: u64, ldx: i32, xamax: u64, xsum: u64, out: u64, ldo: i32, out_by_pair: i32, acc: u64, int_rows: i32 = int_rows_default, stage: i32 = -1, part: u64 = 0, ksplit: i32 = 1 };
/// Without matrix units (M1-M4): items of at most this many token rows run the integer unit, larger ones the float
pub const int_rows_default: i32 = 1;
/// Side.stage for dense matrices (fitq_moe.h FqMoeUnit stage 3): on M1-M4 the tensor-op unit from 8 rows, measured
pub const stage_dense: i32 = 3;
/// The K split of the 1-16 row calls (M5's matrix units): wave-aligned, K-balanced work splitting (fitq_metal_split).
const split = @import("fitq_metal_split.zig");
pub const units_per_core = split.units_per_core;
pub const resident_per_core = split.resident_per_core;
pub const ksplit_max = split.ksplit_max;
pub const dense_ksplit_max = split.dense_ksplit_max;
pub const cores_fallback = split.cores_fallback;
pub const defaultGroups = split.defaultGroups;
pub const ksplitOfMax = split.ksplitOfMax;
pub const ksplitOf = split.ksplitOf;

/// The GPU's cores (Device.gpuCores), else `cores_fallback`.
pub fn gpuCores(device: mtl.Device) u32 {
    return device.gpuCores() orelse cores_fallback;
}
/// fitq_moe.h FqMoePlan.
pub const PlanArgs = extern struct { picks: u64, rows: i32, topk: i32, experts: i32, items: u64, head: u64, sorted: u64, pos: u64, order: u64 = 0 };
/// fitq_moe.h FqMoeRotIn.
pub const RotIn = extern struct { x: u64, ldi: i32, d: i32, sg: u64, xq_tok: u64, amax_tok: u64, sum_tok: u64, xq: u64, ldq: i32, plan: i32, xamax: u64, xsum: u64 };
/// fitq_moe.h FqMoeActRot.
pub const ActRot = extern struct { h: u64, ldh: i32, i: i32, act: u64, lda: i32, signs: u64, sstride: i32, xq: u64, ldq: i32, xamax: u64, xsum: u64 };
/// fitq_moe.h FqMoePlanSorted.
pub const PlanSorted = extern struct { off: u64, experts: i32, pairs: i32, items: u64, head: u64, sorted: u64, picks: u64, tile: i32 = 0, order: u64 = 0 };
/// Slots an item of a sorted plan holds: on M5 (matrix units) fitq_moe.h FQ_I8_TOK, 64 (fq_unit_i8_wide decodes a
pub fn itemRows(o: Options) i32 {
    return if (o.mpp) 64 else 32;
}
/// fitq_experts.metal FqRotArgs.
pub const RotArgs = extern struct { in: u64, ldi: i32, d: i32, sg: u64, q: u64, ldq: i32, xamax: u64, xsum: u64 };

/// fitq_moe.h fq_moe_abi's numbers for these structs: sizes and the offsets after each padding gap.
pub const abi = [12]u32{ @sizeOf(MoeW), @offsetOf(MoeW, "g"), @sizeOf(Side), @offsetOf(Side, "xamax"), @offsetOf(Side, "acc"), @sizeOf(PlanArgs), @offsetOf(PlanArgs, "items"), @sizeOf(RotIn), @offsetOf(RotIn, "xamax"), @sizeOf(ActRot), @offsetOf(ActRot, "xq"), @offsetOf(Side, "ksplit") };

comptime {
    // the MSL structs' layout (scalars at their size, pointers at 8); the CPU emulation and the GPU report theirs
    std.debug.assert(std.mem.eql(u32, &abi, &.{ 40, 24, 96, 32, 64, 64, 24, 80, 64, 80, 48, 88 }));
}

fn address(v: View) u64 {
    return v.buffer.gpuAddress() + v.offset;
}

pub const Error = error{ FitqShape, FitqCode };

/// An expert's table entry; every expert of a kind must share n, k and rot_in (the layer's input groups).
pub fn descriptor(m: Matrix) Error!MoeW {
    if (m.n % 16 != 0 or m.k % 64 != 0 or m.rot_out == 0 or m.rot_out > 128 or m.n % m.rot_out != 0) return error.FitqShape;
    if (!std.math.isPowerOfTwo(m.rot_out) or (m.rot_out > 1) != (m.osign != null)) return error.FitqShape;
    if (m.w.offset % 4 != 0 or m.srow.offset % 8 != 0) return error.FitqShape;
    return .{
        .w = address(m.w),
        .srow = address(m.srow),
        .osign = if (m.osign) |o| address(o) else 0,
        .g = scale(m.unit, m.rot_in, m.rot_out),
        .c = @as(f32, @floatFromInt(m.centre256 orelse m.code.centre256())) / 256.0,
        .bo = @intCast(m.rot_out),
        .code = @intFromEnum(m.code),
    };
}

/// A layer's item order (Tables.order): the expert ids grouped by (gate_up code, down code), ids ascending within a
pub fn codeOrder(gu: []align(1) const MoeW, dn: []align(1) const MoeW, out: []i32) bool {
    const n = gu.len;
    std.debug.assert(dn.len == n and out.len == n);
    var mixed = false;
    for (out, 0..) |*o, e| {
        o.* = @intCast(e);
        mixed = mixed or gu[e].code != gu[0].code or dn[e].code != dn[0].code;
    }
    if (!mixed) return false;
    const Ctx = struct {
        gu: []align(1) const MoeW,
        dn: []align(1) const MoeW,
        fn less(c: @This(), a: i32, b: i32) bool {
            const ga = c.gu[@intCast(a)].code;
            const gb = c.gu[@intCast(b)].code;
            if (ga != gb) return ga < gb;
            const da = c.dn[@intCast(a)].code;
            const db = c.dn[@intCast(b)].code;
            if (da != db) return da < db;
            return a < b;
        }
    };
    std.sort.pdq(i32, out, Ctx{ .gu = gu, .dn = dn }, Ctx.less);
    return true;
}

/// Values a producer thread holds for d values: the least power of two >= 8 with at most 1024 threads.
pub fn valuesPerThread(d: u32) u32 {
    var e: u32 = 8;
    while ((d + e - 1) / e > 1024) e *= 2;
    return e;
}

pub fn producerThreads(d: u32) u32 {
    const e = valuesPerThread(d);
    return (d + 32 * e - 1) / (32 * e) * 32;
}

/// A layer's geometry: experts, hidden size H (gate_up's K, down's N), width I, the two input blocks.
pub const Geometry = struct { experts: u32, dims: u32, width: u32, gu_rot_in: u32, dn_rot_in: u32 };

pub const plan_threads = 256;
pub const gemm_threads = 128;

/// `mpp`: the int8 matrix-unit path (Device.tensorUnits: M5 and later); `right_kn`: how the right operand's
pub const Options = struct { mpp: bool, right_kn: bool = true, fill: u3 = 0, simt_rows: u5 = 0, pgemm_part: u7 = 32, pgemm_fill: u3 = 4, code_mask: u32 = 0xFF };

/// The text of one library: defines, then the headers in their order and the entry points. Without matrix units the
pub fn libraryText(a: std.mem.Allocator, o: Options, rot_e: u32, rot_bs: u32) ![]u8 {
    const head = try std.fmt.allocPrint(a, "#define FQ_MPP {d}\n#define FQ_RIGHT_KN {d}\n#define FQ_FILL {d}\n#define FQ_SIMT_ROWS {d}\n#define FQ_PGEMM_PART {d}\n#define FQ_PGEMM_FILL {d}\n#define FQ_CODE_MASK 0x{x}u\n#define FQ_ROT_E {d}\n#define FQ_ROT_BS {d}\n", .{ @intFromBool(o.mpp), @intFromBool(o.right_kn), o.fill, o.simt_rows, o.pgemm_part, o.pgemm_fill, o.code_mask, rot_e, rot_bs });
    defer a.free(head);
    const frags: []const u8 = if (o.mpp) "" else "#define TF_SIMD_FRAGS 1\n" ++ kernel_sources.nax ++ "\n";
    return std.mem.concat(a, u8, &.{ head, frags, sources.simt, "\n", sources.decode, "\n", sources.rows, "\n", sources.num, "\n", sources.rot, "\n", sources.epi, "\n", sources.moe, "\n", sources.experts_metal });
}

pub const Pipelines = struct {
    libs: [2]mtl.Library,
    plan: mtl.Pipeline,
    plan_sorted: mtl.Pipeline,
    rot_in: mtl.Pipeline,
    rot: mtl.Pipeline,
    gemm: mtl.Pipeline,
    act_rot: mtl.Pipeline,
    rot_act: mtl.Pipeline,
    abi: mtl.Pipeline,
    gemm_act: mtl.Pipeline,
    /// the prompt gemms (fitq_moe_pgemm: B1, the probe's form; fitq_moe_pgemm2: B2, MLX's NAX form): one threadgroup
    pgemm: ?mtl.Pipeline,
    pgemm2: ?mtl.Pipeline,
    /// the K split's sum and epilogue (fitq_moe_reduce); null without matrix units
    reduce: ?mtl.Pipeline,
    geo: Geometry,
    /// persistent gemm threadgroups (the GPU's cores x resident groups; the caller measures it)
    groups: u32,
    /// the GPU's cores (gpuCores, read at load): the K split's target
    cores: u32,
    /// itemRows of the options the libraries were built with
    item_rows: i32,

    /// Two libraries (gate_up's producer block, down's); `mpp` on GPUs with tensor units (Device.tensorUnits).
    pub fn load(a: std.mem.Allocator, device: mtl.Device, geo: Geometry, o: Options, groups: u32) !Pipelines {
        var p: Pipelines = undefined;
        p.geo = geo;
        p.groups = groups;
        p.cores = gpuCores(device);
        p.item_rows = itemRows(o);
        const gu_text = try libraryText(a, o, valuesPerThread(geo.dims), geo.gu_rot_in);
        defer a.free(gu_text);
        const dn_text = try libraryText(a, o, valuesPerThread(geo.width), geo.dn_rot_in);
        defer a.free(dn_text);
        p.libs[0] = try mtl.Library.fromSource(device, gu_text, mtl.CompileOptions.mlx());
        errdefer p.libs[0].deinit();
        p.libs[1] = try mtl.Library.fromSource(device, dn_text, mtl.CompileOptions.mlx());
        errdefer p.libs[1].deinit();
        p.plan = try mtl.Pipeline.init(device, p.libs[0], "fitq_moe_plan", false);
        p.plan_sorted = try mtl.Pipeline.init(device, p.libs[0], "fitq_moe_plan_sorted", false);
        p.rot_in = try mtl.Pipeline.init(device, p.libs[0], "fitq_moe_rot_in", false);
        p.rot = try mtl.Pipeline.init(device, p.libs[0], "fitq_rot", false);
        p.gemm = try mtl.Pipeline.init(device, p.libs[0], "fitq_moe_gemm", false);
        p.act_rot = try mtl.Pipeline.init(device, p.libs[1], "fitq_moe_act_rot", false);
        p.rot_act = try mtl.Pipeline.init(device, p.libs[1], "fitq_moe_rot_act", false);
        p.abi = try mtl.Pipeline.init(device, p.libs[0], "fitq_moe_abi", false);
        p.gemm_act = try mtl.Pipeline.init(device, p.libs[1], "fitq_moe_gemm_act", false);
        p.pgemm = if (o.mpp) try mtl.Pipeline.init(device, p.libs[0], "fitq_moe_pgemm", false) else null;
        p.pgemm2 = if (o.mpp) try mtl.Pipeline.init(device, p.libs[0], "fitq_moe_pgemm2", false) else null;
        p.reduce = if (o.mpp) try mtl.Pipeline.init(device, p.libs[0], "fitq_moe_reduce", false) else null;
        return p;
    }

    pub fn deinit(p: *Pipelines) void {
        for ([_]mtl.Pipeline{ p.plan, p.plan_sorted, p.rot_in, p.rot, p.gemm, p.act_rot, p.rot_act, p.abi, p.gemm_act }) |x| x.deinit();
        if (p.pgemm) |x| x.deinit();
        if (p.pgemm2) |x| x.deinit();
        if (p.reduce) |x| x.deinit();
        for (p.libs) |l| l.deinit();
    }
};

/// A layer's tables: MoeW [experts] for gate_up then down, and down's input signs stacked [experts][sstride] words.
pub const Tables = struct {
    w: View,
    dn_signs: ?View,
    sstride: u32,
    gu_signs: ?View,
    /// a mixed-code layer's expert ids grouped by (gate_up code, down code), i32 [experts] (codeOrder): the plan
    order: ?View = null,
};

/// Scratch of one call of up to `cap` rows (offsets in one buffer, 256-byte aligned).
pub const Work = struct {
    buf: mtl.Buffer,
    off: [16]usize,
    cap: u32,
    topk: u32,
    /// the K split's int32 sums (Side.part) for up to ksplit_max splits of min(cap, 16) rows (addSplit); null: no
    split: ?mtl.Buffer = null,

    pub const Part = enum(u4) { items, head, sorted, pos, xq_tok, am_tok, sum_tok, xq_gu, am_gu, sum_gu, h, act, xq_dn, am_dn, sum_dn, picks };

    pub fn init(device: mtl.Device, geo: Geometry, cap: u32, topk: u32) !Work {
        const p: usize = @as(usize, cap) * topk;
        const lh = rowPitch(geo.dims);
        const li = rowPitch(geo.width);
        const lens = [16]usize{ p * 12, 16, p * 4, p * 4, cap * lh, cap * 4, cap * 4, p * lh, p * 4, p * 4, p * 2 * geo.width * 2, p * geo.width * 2, p * li, p * 4, p * 4, p * 4 };
        var w: Work = .{ .buf = undefined, .off = undefined, .cap = cap, .topk = topk };
        var pos: usize = 0;
        for (lens, 0..) |len, i| {
            w.off[i] = pos;
            pos = std.mem.alignForward(usize, pos + len, 256);
        }
        w.buf = try device.buffer(pos, mtl.ResourceOptions.shared);
        return w;
    }

    /// The K split's part (matrix units; encode splits only with it): ksplit_max x min(cap, 16) rows x topk pairs x
    pub fn addSplit(w: *Work, device: mtl.Device, geo: Geometry) !void {
        const n128 = @max((2 * geo.width + 127) / 128, (geo.dims + 127) / 128) * 128;
        w.split = try device.buffer(ksplit_max * @as(usize, @min(w.cap, 16)) * w.topk * n128 * 4, mtl.ResourceOptions.shared);
    }

    pub fn deinit(w: *Work) void {
        w.buf.deinit();
        if (w.split) |b| b.deinit();
    }

    pub fn at(w: *const Work, p: Part) u64 {
        return w.buf.gpuAddress() + w.off[@intFromEnum(p)];
    }

    /// The first n values of a part, read on the host (shared storage) after the command buffer completed.
    pub fn slice(w: *const Work, comptime T: type, p: Part, n: usize) []T {
        const base: [*]T = @ptrCast(@alignCast(w.buf.contents() + w.off[@intFromEnum(p)]));
        return base[0..n];
    }
};

pub fn rowPitch(k: u32) usize {
    return (@as(usize, k) + 63) / 64 * 64;
}

/// One call: token rows x (bf16 [rows][ldx]), picks [rows][topk] (i32 expert ids), out bf16 [rows topk][ldo]
pub const Call = struct { x: View, ldx: u32, rows: u32, topk: u32, picks: View, out: View, ldo: u32, acc_gu: ?View = null, acc_dn: ?View = null, merged: bool = false, int_rows: i32 = int_rows_default, stage: i32 = -1, launches: u8 = 5, ksplit: u32 = 0, barriers: bool = false };

/// The K splits encode gives gate_up and down (1: none): ksplitOf over the call's units, its items counted as
pub fn callSplits(p: *const Pipelines, w: *const Work, c: Call) Error![2]u32 {
    if (c.ksplit > ksplit_max) return error.FitqShape;
    if (p.reduce == null or w.split == null) return if (c.ksplit > 1) error.FitqShape else .{ 1, 1 };
    const g = p.geo;
    const items = @min(c.rows * c.topk, g.experts);
    const gu = if (c.merged) 1 else ksplitOf(items * ((2 * g.width + 127) / 128), g.dims / 64, p.cores, c.ksplit);
    return .{ gu, ksplitOf(items * ((g.dims + 127) / 128), g.width / 64, p.cores, c.ksplit) };
}

/// A matrix kind's gemm (direct TGs on M5 matrix units, persistent on M1-M4), then its K-split reduce.
fn encodeGemmSplit(p: *const Pipelines, e: mtl.ComputeEncoder, plan: PlanArgs, s: Side, units: u32, barriers: bool) void {
    const ks: u32 = @intCast(@max(s.ksplit, 1));
    const g_gemm = if (p.reduce != null and units > 0) units * ks else p.groups;
    const rows_c: u32 = @intCast(@min(@max(plan.rows, 1), 16));
    const chunks: u32 = (rows_c + 3) / 4;
    const g_red = if (p.reduce != null and units > 0) units * chunks else p.groups;
    e.setPipeline(p.gemm);
    e.setValue(plan, 0);
    e.setValue(s, 1);
    e.dispatchGroups(mtl.Size.of(g_gemm, 1, 1), mtl.Size.of(gemm_threads, 1, 1));
    if (s.ksplit <= 1) return;
    if (barriers) e.barrier();
    e.setPipeline(p.reduce.?);
    e.setValue(plan, 0);
    e.setValue(s, 1);
    e.dispatchGroups(mtl.Size.of(g_red, 1, 1), mtl.Size.of(gemm_threads, 1, 1));
}

/// The layer's five launches on a serial encoder. Every buffer reached through a GPU address (weights, tables
pub fn encode(p: *const Pipelines, e: mtl.ComputeEncoder, t: Tables, w: *const Work, c: Call) Error!void {
    const g = p.geo;
    if (c.rows == 0) return;
    if (c.rows > 16 or c.rows > w.cap or c.topk != w.topk or c.ldx < g.dims or c.ldo < g.dims or c.ldo % 4 != 0) return error.FitqShape;
    const ks = try callSplits(p, w, c);
    const lh: i32 = @intCast(rowPitch(g.dims));
    const li: i32 = @intCast(rowPitch(g.width));
    const plan: PlanArgs = .{ .picks = address(c.picks), .rows = @intCast(c.rows), .topk = @intCast(c.topk), .experts = @intCast(g.experts), .items = w.at(.items), .head = w.at(.head), .sorted = w.at(.sorted), .pos = w.at(.pos), .order = if (t.order) |v| address(v) else 0 };
    e.useResource(w.buf, mtl.ResourceUsage.read | mtl.ResourceUsage.write);
    e.useResource(c.x.buffer, mtl.ResourceUsage.read);
    e.useResource(c.picks.buffer, mtl.ResourceUsage.read);
    e.useResource(c.out.buffer, mtl.ResourceUsage.write);
    e.useResource(t.w.buffer, mtl.ResourceUsage.read);
    if (t.dn_signs) |v| e.useResource(v.buffer, mtl.ResourceUsage.read);
    if (t.gu_signs) |v| e.useResource(v.buffer, mtl.ResourceUsage.read);
    if (t.order) |v| e.useResource(v.buffer, mtl.ResourceUsage.read);
    for ([_]?View{ c.acc_gu, c.acc_dn }) |v| if (v) |b| e.useResource(b.buffer, mtl.ResourceUsage.write);
    if (ks[0] > 1 or ks[1] > 1) e.useResource(w.split.?, mtl.ResourceUsage.read | mtl.ResourceUsage.write);
    const part = [2]u64{ if (ks[0] > 1) w.split.?.gpuAddress() else 0, if (ks[1] > 1) w.split.?.gpuAddress() else 0 };

    const inline_plan = c.merged or (c.launches >= 2 and p.reduce != null);
    if (!inline_plan) {
        e.setPipeline(p.plan);
        e.setValue(plan, 0);
        e.dispatchGroups(mtl.Size.of(1, 1, 1), mtl.Size.of(plan_threads, 1, 1));
        if (c.barriers) e.barrier();
    }
    if (c.launches < 2) return;

    const ri: RotIn = .{ .x = address(c.x), .ldi = @intCast(c.ldx), .d = @intCast(g.dims), .sg = if (t.gu_signs) |v| address(v) else 0, .xq_tok = w.at(.xq_tok), .amax_tok = w.at(.am_tok), .sum_tok = w.at(.sum_tok), .xq = w.at(.xq_gu), .ldq = lh, .plan = @intFromBool(inline_plan), .xamax = w.at(.am_gu), .xsum = w.at(.sum_gu) };
    e.setPipeline(p.rot_in);
    e.setValue(plan, 0);
    e.setValue(ri, 1);
    e.dispatchGroups(mtl.Size.of(c.rows, 1, 1), mtl.Size.of(producerThreads(g.dims), 1, 1));
    if (c.launches < 3) return;
    if (c.barriers) e.barrier();

    const items_bound = @min(c.rows * c.topk, g.experts);
    const gu_units = items_bound * ((2 * g.width + 127) / 128);
    const dn_units = items_bound * ((g.dims + 127) / 128);
    const msz = @sizeOf(MoeW);
    const gu: Side = .{ .w = address(t.w), .n = @intCast(2 * g.width), .kt = @intCast(g.dims / 64), .xq = w.at(.xq_gu), .ldx = lh, .xamax = w.at(.am_gu), .xsum = w.at(.sum_gu), .out = w.at(.h), .ldo = @intCast(2 * g.width), .out_by_pair = 0, .acc = if (c.acc_gu) |v| address(v) else 0, .int_rows = c.int_rows, .stage = c.stage, .part = part[0], .ksplit = @intCast(ks[0]) };
    const ar: ActRot = .{ .h = w.at(.h), .ldh = @intCast(2 * g.width), .i = @intCast(g.width), .act = w.at(.act), .lda = @intCast(g.width), .signs = if (t.dn_signs) |v| address(v) else 0, .sstride = @intCast(t.sstride), .xq = w.at(.xq_dn), .ldq = li, .xamax = w.at(.am_dn), .xsum = w.at(.sum_dn) };
    if (c.merged) {
        if (producerThreads(g.width) > gemm_threads) return error.FitqShape;
        e.setPipeline(p.gemm_act);
        e.setValue(plan, 0);
        e.setValue(gu, 1);
        e.setValue(ar, 2);
        e.dispatchGroups(mtl.Size.of(p.groups, 1, 1), mtl.Size.of(gemm_threads, 1, 1));
    } else {
        encodeGemmSplit(p, e, plan, gu, gu_units, c.barriers);
        if (c.launches < 4) return;
        if (c.barriers) e.barrier();
        e.setPipeline(p.act_rot);
        e.setValue(plan, 0);
        e.setValue(ar, 1);
        e.dispatchGroups(mtl.Size.of(c.rows * c.topk, 1, 1), mtl.Size.of(producerThreads(g.width), 1, 1));
    }
    if (c.launches < 5) return;
    if (c.barriers) e.barrier();

    const dn: Side = .{ .w = address(t.w) + g.experts * msz, .n = @intCast(g.dims), .kt = @intCast(g.width / 64), .xq = w.at(.xq_dn), .ldx = li, .xamax = w.at(.am_dn), .xsum = w.at(.sum_dn), .out = address(c.out), .ldo = @intCast(c.ldo), .out_by_pair = 1, .acc = if (c.acc_dn) |v| address(v) else 0, .int_rows = c.int_rows, .stage = c.stage, .part = part[1], .ksplit = @intCast(ks[1]) };
    encodeGemmSplit(p, e, plan, dn, dn_units, c.barriers);
}

/// Which gemm a prompt chunk's sorted plans run (FITQ_PROMPT_TILE 0 / 1 / 2; every one gives the same bits): the
pub const PromptGemm = enum(u2) {
    persistent,
    tile,
    tile2,

    /// The prompt gemm's pipeline of `pipes` (anything with pgemm / pgemm2), or null for the persistent gemm.
    pub fn pipe(f: PromptGemm, pipes: anytype) ?mtl.Pipeline {
        return switch (f) {
            .persistent => null,
            .tile => pipes.pgemm,
            .tile2 => pipes.pgemm2,
        };
    }
};

/// A prompt chunk's routed pairs, already sorted by expert by its own routing: x bf16 [pairs][ldx] the pairs' input
pub const SortedCall = struct { x: View, ldx: u32, off: View, pairs: u32, out: View, ldo: u32, int_rows: i32 = int_rows_default, stage: i32 = -1, gemm: PromptGemm = .tile, experts: ?u32 = null, barriers: bool = false };

/// The prompt gemm's items for `pairs` slots over `experts` in items of `t` rows: exact for one expert, else an
pub fn itemBound(pairs: u32, experts: u32, t: u32) u32 {
    if (experts == 1) return (pairs + t - 1) / t;
    return @min(pairs, pairs / t + @min(experts, pairs));
}

/// One gemm launch of a sorted plan (`items` its item count or an upper bound) over the matrix kind `s`: a prompt
pub fn encodeGemm(p: *const Pipelines, e: mtl.ComputeEncoder, plan: PlanArgs, s: Side, items: u32, form: PromptGemm) void {
    const pg = form.pipe(p);
    e.setPipeline(pg orelse p.gemm);
    e.setValue(plan, 0);
    e.setValue(s, 1);
    const groups = if (pg != null) @as(u32, @intCast(s.n + 127)) / 128 * items else p.groups;
    e.dispatchGroups(mtl.Size.of(groups, 1, 1), mtl.Size.of(gemm_threads, 1, 1));
}

/// The layer's routed experts over sorted pairs on a serial encoder: the plan from the offsets, the gate_up producer
pub fn encodeSorted(p: *const Pipelines, e: mtl.ComputeEncoder, t: Tables, w: *const Work, c: SortedCall) Error!void {
    const g = p.geo;
    if (c.pairs == 0) return;
    if (c.pairs > @as(usize, w.cap) * w.topk or c.ldx < g.dims or c.ldo < g.dims or c.ldo % 4 != 0) return error.FitqShape;
    const lh: i32 = @intCast(rowPitch(g.dims));
    const li: i32 = @intCast(rowPitch(g.width));
    e.useResource(w.buf, mtl.ResourceUsage.read | mtl.ResourceUsage.write);
    e.useResource(c.x.buffer, mtl.ResourceUsage.read);
    e.useResource(c.off.buffer, mtl.ResourceUsage.read);
    e.useResource(c.out.buffer, mtl.ResourceUsage.write);
    e.useResource(t.w.buffer, mtl.ResourceUsage.read);
    if (t.dn_signs) |v| e.useResource(v.buffer, mtl.ResourceUsage.read);
    if (t.gu_signs) |v| e.useResource(v.buffer, mtl.ResourceUsage.read);
    if (t.order) |v| e.useResource(v.buffer, mtl.ResourceUsage.read);

    const ne = c.experts orelse g.experts;
    const ps: PlanSorted = .{ .off = address(c.off), .experts = @intCast(ne), .pairs = @intCast(c.pairs), .items = w.at(.items), .head = w.at(.head), .sorted = w.at(.sorted), .picks = w.at(.picks), .tile = p.item_rows, .order = if (t.order) |v| address(v) else 0 };
    e.setPipeline(p.plan_sorted);
    e.setValue(ps, 0);
    e.dispatchGroups(mtl.Size.of(1, 1, 1), mtl.Size.of(plan_threads, 1, 1));
    // the plan the gemm and SiLU launches read: items, head, the identity order and each slot's expert
    const plan: PlanArgs = .{ .picks = w.at(.picks), .rows = @intCast(c.pairs), .topk = 1, .experts = @intCast(ne), .items = w.at(.items), .head = w.at(.head), .sorted = w.at(.sorted), .pos = w.at(.pos) };

    const ra: RotArgs = .{ .in = address(c.x), .ldi = @intCast(c.ldx), .d = @intCast(g.dims), .sg = if (t.gu_signs) |v| address(v) else 0, .q = w.at(.xq_gu), .ldq = lh, .xamax = w.at(.am_gu), .xsum = w.at(.sum_gu) };
    e.setPipeline(p.rot);
    e.setValue(ra, 0);
    e.dispatchGroups(mtl.Size.of(c.pairs, 1, 1), mtl.Size.of(producerThreads(g.dims), 1, 1));
    if (c.barriers) e.barrier();

    const msz = @sizeOf(MoeW);
    const gu: Side = .{ .w = address(t.w), .n = @intCast(2 * g.width), .kt = @intCast(g.dims / 64), .xq = w.at(.xq_gu), .ldx = lh, .xamax = w.at(.am_gu), .xsum = w.at(.sum_gu), .out = w.at(.h), .ldo = @intCast(2 * g.width), .out_by_pair = 0, .acc = 0, .int_rows = c.int_rows, .stage = c.stage };
    const items = itemBound(c.pairs, ne, @intCast(p.item_rows));
    encodeGemm(p, e, plan, gu, items, c.gemm);
    if (c.barriers) e.barrier();
    const ar: ActRot = .{ .h = w.at(.h), .ldh = @intCast(2 * g.width), .i = @intCast(g.width), .act = w.at(.act), .lda = @intCast(g.width), .signs = if (t.dn_signs) |v| address(v) else 0, .sstride = @intCast(t.sstride), .xq = w.at(.xq_dn), .ldq = li, .xamax = w.at(.am_dn), .xsum = w.at(.sum_dn) };
    e.setPipeline(p.act_rot);
    e.setValue(plan, 0);
    e.setValue(ar, 1);
    e.dispatchGroups(mtl.Size.of(c.pairs, 1, 1), mtl.Size.of(producerThreads(g.width), 1, 1));
    if (c.barriers) e.barrier();
    const dn: Side = .{ .w = address(t.w) + g.experts * msz, .n = @intCast(g.dims), .kt = @intCast(g.width / 64), .xq = w.at(.xq_dn), .ldx = li, .xamax = w.at(.am_dn), .xsum = w.at(.sum_dn), .out = address(c.out), .ldo = @intCast(c.ldo), .out_by_pair = 0, .acc = 0, .int_rows = c.int_rows, .stage = c.stage };
    encodeGemm(p, e, plan, dn, items, c.gemm);
}

test "FITQ Metal experts: scale and centre are the CUDA engine's, producer threads fit a threadgroup" {
    try std.testing.expectEqual(@as(f32, @floatCast(0.5 / (127.0 * @sqrt(512.0) * @sqrt(128.0)))), scale(0.5, 512, 128));
    try std.testing.expectEqual(@as(u32, 320), producerThreads(2560));
    try std.testing.expectEqual(@as(u32, 96), producerThreads(640));
    try std.testing.expectEqual(@as(u32, 16), valuesPerThread(10240));
    try std.testing.expectEqual(@as(u32, 640), producerThreads(10240));
    try std.testing.expectEqual(@as(usize, 1280 / 16 * (2560 / 16) * 16 * 4), Code.t2.bytes(1280, 2560));
}

test "FITQ Metal experts: codeOrder groups a mixed layer's experts by code pair, none for a uniform layer" {
    var gu: [6]MoeW = undefined;
    var dn: [6]MoeW = undefined;
    for (&gu, &dn) |*g, *d| {
        g.* = std.mem.zeroes(MoeW);
        d.* = std.mem.zeroes(MoeW);
        g.code = @intFromEnum(Code.t4);
        d.code = @intFromEnum(Code.t4);
    }
    var out: [6]i32 = undefined;
    try std.testing.expect(!codeOrder(&gu, &dn, &out));
    for ([_]usize{ 1, 3, 5 }) |e| gu[e].code = @intFromEnum(Code.t2p5);
    dn[2].code = @intFromEnum(Code.plain8);
    try std.testing.expect(codeOrder(&gu, &dn, &out));
    // (t2p5 gu = 1, t4 dn = 4) 1, 3, 5; (t4 gu = 4, t4 dn = 4) 0, 4; (t4 gu = 4, plain8 dn = 7) 2
    try std.testing.expectEqualSlices(i32, &.{ 1, 3, 5, 0, 4, 2 }, &out);
}
