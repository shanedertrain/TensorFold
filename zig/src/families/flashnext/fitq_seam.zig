//! FITQ 1.0 seams in the Flash Next Metal graph: lanes, hyper-connections, experts, embed, and n-gram lookup.
const std = @import("std");
const mtl = @import("metal");
const ks = @import("kernel_sources");
const fx = @import("../../core/fitq_experts_metal.zig");
const replay = @import("replay.zig");
const ple_table = @import("fitq_ple_table.zig");

const Run = replay.Run;
const Buf = replay.Buf;
pub const View = fx.View;

pub const Table = ple_table.Table;
pub const Side = ple_table.Side;
pub const StageJob = ple_table.StageJob;
pub const stageRows = ple_table.stageRows;
pub const ngramRow = ple_table.ngramRow;
pub const STAGE_WORKERS = ple_table.STAGE_WORKERS;
pub const STAGE_WORKERS_DEFAULT = ple_table.STAGE_WORKERS_DEFAULT;
pub const STAGE_MIN_DEFAULT = ple_table.STAGE_MIN_DEFAULT;
const NGRAM_HEADS = ple_table.NGRAM_HEADS;
const NGRAM_ROW_MAX = ple_table.NGRAM_ROW_MAX;

pub const MAXR = 16;
pub const D = 2560;
pub const S = 4;
pub const W = S * D;
pub const LOW = 320;
pub const TOPK = 10;
pub const EXPERTS = 512;
pub const WIDTH = 640;

fn view(b: Buf) View {
    return .{ .buffer = b.b, .offset = b.off };
}

fn address(v: View) u64 {
    return v.buffer.gpuAddress() + v.offset;
}

/// Coded matrix run as a one-expert grouped call on MacExperts' 8-bit route.
pub const Dense = struct {
    n: u32,
    k: u32,
    rot_in: u32,
    signs: ?View,
    table: View,
    w_buf: mtl.Buffer,
    pipes: *const DensePipes,
};

/// Exact BF16 [n, k] member on the bf16 row projection.
pub const Exact = struct { w: View, n: u32, k: u32 };

pub const Member = struct {
    col: u32,
    what: union(enum) { dense: Dense, exact: Exact },
};

/// Fused output projection stitched from one or more dense/exact members.
pub const Lane = struct { n: u32, k: u32, members: []const Member };

/// Hyper-connection: norm scale (f32 [W]), down [LOW (+ S inject)] and up [W, LOW].
pub const Hc = struct { nw: Buf, down: Lane, up: Lane };

/// Routed experts (MacExperts tables and pipelines) plus shared expert lanes (or fused as expert #512 on M5).
pub const Experts = struct {
    pipes: *const fx.Pipelines,
    tables: fx.Tables,
    shared_gu: Lane,
    shared_down: Lane,
    shared_buf: ?mtl.Buffer = null,
    fused_shared: bool = false,
};

/// Embedding parts: int8row (u8 + fp16 scale) or exact BF16 [vocab][D].
pub const Embed = struct { values: View, scale: View, kind: EmbedKind = .i8 };
pub const EmbedKind = enum { i8, bf16 };
pub const embed_kernels = [2][:0]const u8{ "fitq_embed_i8", "fitq_embed_bf16" };
pub const embed_s4_kernels = [2][:0]const u8{ "fitq_embed_i8_s4", "fitq_embed_bf16_s4" };
pub const ple_kernels = [1][:0]const u8{"fitq_ple_rows8"};
/// Target residual-stream embed kernels (4 tiled copies of each token row: OUT [R][4][D]).
pub const embed_s4_source =
    \\
    \\[[kernel]] void fitq_embed_i8_s4(const device uint* IDS [[buffer(0)]], const device uchar* U8 [[buffer(1)]],
    \\    const device half* SC [[buffer(2)]], device bfloat* OUT [[buffer(3)]], uint2 g [[thread_position_in_grid]]) {
    \\  const size_t row = size_t(IDS[g.y]); const bfloat v = bfloat(float(SC[row]) * (float(U8[row * FQS_D + g.x]) - 128.0f));
    \\  for (int s = 0; s < FQS_S; s++) OUT[(size_t(g.y) * FQS_S + s) * FQS_D + g.x] = v; }
    \\[[kernel]] void fitq_embed_bf16_s4(const device uint* IDS [[buffer(0)]], const device bfloat* W [[buffer(1)]],
    \\    const device half* UNUSED [[buffer(2)]], device bfloat* OUT [[buffer(3)]], uint2 g [[thread_position_in_grid]]) {
    \\  const bfloat v = W[size_t(IDS[g.y]) * FQS_D + g.x];
    \\  for (int s = 0; s < FQS_S; s++) OUT[(size_t(g.y) * FQS_S + s) * FQS_D + g.x] = v; }
;
/// Embedding record kind supported on Mac: int8row or exact BF16 [vocab][D].
pub fn embedKind(r: anytype) error{FitqUnexpectedRecord}!EmbedKind {
    return switch (r.kind) {
        .int8row => if (r.rank == 2 and r.shape[1] == D) .i8 else error.FitqUnexpectedRecord,
        .exact => if ((r.dtype orelse return error.FitqUnexpectedRecord) == .bf16 and r.rank == 2 and r.shape[1] == D) .bf16 else error.FitqUnexpectedRecord,
        else => error.FitqUnexpectedRecord,
    };
}
const DenseKey = struct { k: u32, rot_in: u32, code_mask: u32 };

/// Pipelines for dense coded matrices (pgemm/pgemm2/hc_* null without matrix units).
pub const DensePipes = struct {
    plan: mtl.Pipeline,
    rot_in: mtl.Pipeline,
    gemm: mtl.Pipeline,
    plan_sorted: mtl.Pipeline,
    rot: mtl.Pipeline,
    pgemm: ?mtl.Pipeline,
    pgemm2: ?mtl.Pipeline,
    hc_norm_rot: ?mtl.Pipeline = null,
    hc_red_act_rot: ?mtl.Pipeline = null,
};

/// Prompt-chunk scratch for coded matrices (`laneMany`) and n-gram row staging.
pub const Many = struct {
    buf: mtl.Buffer,
    off: [@typeInfo(ManyPart).@"enum".field_names.len]usize,
    rows: u32,
    xq_bytes: usize,
    stage_rows: u32,
    groups: u32,
    planned: u32 = 0,

    pub const ManyPart = enum { zero, items, head, sorted, picks, pos, xq, amax, xsum, stage };

    pub fn lens(rows: usize, xq_bytes: usize, stage_rows: usize) [@typeInfo(ManyPart).@"enum".field_names.len]usize {
        return .{ 16, rows * 12, 16, rows * 4, rows * 4, rows * 4, xq_bytes, rows * 4, rows * 4, stage_rows * NGRAM_HEADS * NGRAM_ROW_MAX };
    }

    pub fn init(r: *Run, rows: u32, xq_bytes: usize, stage_rows: u32, groups: u32) !Many {
        var w: Many = .{ .buf = undefined, .off = undefined, .rows = rows, .xq_bytes = xq_bytes, .stage_rows = stage_rows, .groups = groups };
        var end: usize = 0;
        for (lens(rows, xq_bytes, stage_rows), &w.off) |len, *o| {
            o.* = end;
            end = std.mem.alignForward(usize, end + len, 256);
        }
        w.buf = try r.buffer(end);
        @memset(w.buf.contents()[0..16], 0);
        return w;
    }

    pub fn bytes(w: *const Many) usize {
        return w.buf.length();
    }

    fn at(w: *const Many, p: ManyPart) u64 {
        return w.buf.gpuAddress() + w.off[@intFromEnum(p)];
    }
};

const Part = enum { picks0, plans, xq, amax, xsum, tq, tamax, tsum, xn, ylow, act, yup, gu, sact, picks11, stage };
const plan_stride: usize = 256; // per-rows static 1-expert dense plan: items[3], head[2], sorted[16], pos[16]

pub const Seam = struct {
    device: mtl.Device,
    opts: fx.Options,
    gemm: fx.PromptGemm = .tile,
    route: mtl.Pipeline,
    reduce: ?mtl.Pipeline = null,
    hc_up_red_mix: ?mtl.Pipeline = null,
    cores: u32 = 0,
    ksplit: u32 = 0,
    split: ?mtl.Buffer = null,
    hc_norm: mtl.Pipeline,
    hc_act: mtl.Pipeline,
    hc_mix: mtl.Pipeline,
    embed_k: [2]mtl.Pipeline,
    embed_s4_k: [2]mtl.Pipeline,
    ple_rows: mtl.Pipeline,
    swiglu: mtl.Pipeline,
    mv: [5]mtl.Pipeline,
    mv_many: mtl.Pipeline,
    dense: std.AutoHashMapUnmanaged(DenseKey, *DensePipes) = .empty,
    scratch: mtl.Buffer,
    off: [@typeInfo(Part).@"enum".field_names.len]usize,

    /// Compile glue and bf16 row-projection libraries for this Metal GPU.
    pub fn init(r: *Run, right_kn: bool) !*Seam {
        const s = try r.arena.create(Seam);
        const glue_text = try std.mem.concat(r.arena, u8, &.{ ks.fitq.seam, embed_s4_source });
        const glue = try r.ownResource(try mtl.Library.fromSource(r.device, glue_text, mtl.CompileOptions.mlx()));
        const mv_text = try std.mem.concat(r.arena, u8, &.{ ks.core_bf16_matvec, "\nTF_BF16_MATVECS(fq_bf16)\nTF_BF16_MATVEC_MANY(fq_bf16_matvec_many, 16)\n" });
        const mv = try r.ownResource(try mtl.Library.fromSource(r.device, mv_text, mtl.CompileOptions.mlx()));
        s.* = .{
            .device = r.device,
            .opts = .{ .mpp = r.device.tensorUnits(), .right_kn = right_kn },
            .route = try r.ownResource(try mtl.Pipeline.init(r.device, glue, "fitq_route", false)),
            .hc_norm = try r.ownResource(try mtl.Pipeline.init(r.device, glue, "fitq_hc_norm", false)),
            .hc_act = try r.ownResource(try mtl.Pipeline.init(r.device, glue, "fitq_hc_act", false)),
            .hc_mix = try r.ownResource(try mtl.Pipeline.init(r.device, glue, "fitq_hc_mix", false)),
            .embed_k = undefined,
            .embed_s4_k = undefined,
            .ple_rows = try r.ownResource(try mtl.Pipeline.init(r.device, glue, ple_kernels[0], false)),
            .swiglu = try r.ownResource(try mtl.Pipeline.init(r.device, glue, "fitq_swiglu", false)),
            .mv = undefined,
            .mv_many = try r.ownResource(try mtl.Pipeline.init(r.device, mv, "fq_bf16_matvec_many", false)),
            .scratch = undefined,
            .off = undefined,
        };
        for ([_][]const u8{ "fq_bf16_matvec_1", "fq_bf16_matvec_2", "fq_bf16_matvec_4", "fq_bf16_matvec_8", "fq_bf16_matvec_16" }, &s.mv) |name, *p|
            p.* = try r.ownResource(try mtl.Pipeline.init(r.device, mv, name, false));
        for (embed_kernels, &s.embed_k) |name, *p| p.* = try r.ownResource(try mtl.Pipeline.init(r.device, glue, name, false));
        for (embed_s4_kernels, &s.embed_s4_k) |name, *p| p.* = try r.ownResource(try mtl.Pipeline.init(r.device, glue, name, false));
        const pitch = fx.rowPitch(W);
        const lens = [_]usize{
            MAXR * 4, MAXR * plan_stride,
            MAXR * pitch, MAXR * 4, MAXR * 4,
            MAXR * pitch, MAXR * 4, MAXR * 4,
            MAXR * W * 2, MAXR * (LOW + S) * 2, MAXR * LOW * 2, MAXR * W * 2,
            MAXR * 2 * WIDTH * 2, MAXR * WIDTH * 2,
            MAXR * (TOPK + 1) * 4, MAXR * NGRAM_HEADS * NGRAM_ROW_MAX,
        };
        var end: usize = 0;
        for (lens, &s.off) |len, *o| {
            o.* = end;
            end = std.mem.alignForward(usize, end + len, 256);
        }
        s.scratch = try r.buffer(end);
        @memset(s.scratch.contents()[0..end], 0);
        // Pre-populate static 1-expert dense plans for rows = 1..MAXR (no fitq_moe_plan launch on dense decode).
        const pbase = s.scratch.contents()[s.off[@intFromEnum(Part.plans)]..];
        for (1..MAXR + 1) |nr| {
            const slot = pbase[(nr - 1) * plan_stride ..][0..plan_stride];
            const ints = std.mem.bytesAsSlice(i32, slot);
            ints[0] = 0; // items[0] = expert 0
            ints[1] = 0; // items[1] = first 0
            ints[2] = @intCast(nr); // items[2] = nt
            ints[4] = 1; // head[0] = 1 item
            ints[5] = @intCast(nr); // head[1] = nr pairs
            for (0..MAXR) |j| {
                ints[8 + j] = @intCast(j); // sorted[j] = j
                ints[24 + j] = @intCast(j); // pos[j] = j
            }
        }
        return s;
    }

    fn part(s: *const Seam, p: Part) Buf {
        return .{ .b = s.scratch, .off = s.off[@intFromEnum(p)] };
    }

    fn at(s: *const Seam, p: Part) u64 {
        return s.scratch.gpuAddress() + s.off[@intFromEnum(p)];
    }

    /// Producer and gemm pipelines for (k, rot_in, code_mask), compiled once and cached.
    pub fn densePipes(s: *Seam, r: *Run, k: u32, rot_in: u32, code_mask: u32) !*const DensePipes {
        const key: DenseKey = .{ .k = k, .rot_in = rot_in, .code_mask = code_mask };
        if (s.dense.get(key)) |p| return p;
        var opts = s.opts;
        opts.code_mask = code_mask;
        const text = try fx.libraryText(r.arena, opts, fx.valuesPerThread(k), rot_in);
        const lib = try r.ownResource(try mtl.Library.fromSource(r.device, text, mtl.CompileOptions.mlx()));
        const p = try r.arena.create(DensePipes);
        p.* = .{
            .plan = try r.ownResource(try mtl.Pipeline.init(r.device, lib, "fitq_moe_plan", false)),
            .rot_in = try r.ownResource(try mtl.Pipeline.init(r.device, lib, "fitq_moe_rot_in", false)),
            .gemm = try r.ownResource(try mtl.Pipeline.init(r.device, lib, "fitq_moe_gemm", false)),
            .plan_sorted = try r.ownResource(try mtl.Pipeline.init(r.device, lib, "fitq_moe_plan_sorted", false)),
            .rot = try r.ownResource(try mtl.Pipeline.init(r.device, lib, "fitq_rot", false)),
            .pgemm = if (s.opts.mpp) try r.ownResource(try mtl.Pipeline.init(r.device, lib, "fitq_moe_pgemm", false)) else null,
            .pgemm2 = if (s.opts.mpp) try r.ownResource(try mtl.Pipeline.init(r.device, lib, "fitq_moe_pgemm2", false)) else null,
            .hc_norm_rot = if (s.opts.mpp and k == W) try r.ownResource(try mtl.Pipeline.init(r.device, lib, "fitq_hc_norm_rot", false)) else null,
            .hc_red_act_rot = if (s.opts.mpp and k == LOW) try r.ownResource(try mtl.Pipeline.init(r.device, lib, "fitq_hc_reduce_act_rot", false)) else null,
        };
        try s.dense.put(r.arena, key, p);
        if (s.opts.mpp and s.reduce == null) {
            s.reduce = try r.ownResource(try mtl.Pipeline.init(r.device, lib, "fitq_moe_reduce", false));
            s.hc_up_red_mix = try r.ownResource(try mtl.Pipeline.init(r.device, lib, "fitq_hc_up_reduce_mix", false));
            s.cores = fx.gpuCores(r.device);
            s.split = try r.buffer(MAXR * 2 * fx.units_per_core * @as(usize, s.cores) * 128 * 4);
        }
        return p;
    }

    /// One-entry descriptor table and cached pipelines for a coded matrix.
    pub fn denseOf(s: *Seam, r: *Run, m: fx.Matrix, signs: ?View) !Dense {
        const desc = try fx.descriptor(m);
        const b = try r.buffer(@sizeOf(fx.MoeW));
        @memcpy(b.contents()[0..@sizeOf(fx.MoeW)], std.mem.asBytes(&desc));
        return .{ .n = m.n, .k = m.k, .rot_in = m.rot_in, .signs = signs, .table = .{ .buffer = b }, .w_buf = m.w.buffer, .pipes = try s.densePipes(r, m.k, m.rot_in, m.code.maskBit()) };
    }

    fn step(r: *Run) void {
        if (!r.serial) r.enc.barrier();
    }

    /// Wave-aligned K-split bounded by s.split capacity.
    fn splitOf(s: *const Seam, units: u32, kt: u32, rows: u32, n: u32) u32 {
        const b = s.split orelse return 1;
        const row_bytes = @as(usize, rows) * ((@as(usize, n) + 127) / 128 * 128) * 4;
        if (row_bytes == 0) return 1;
        const fit: u32 = @intCast(@min(@as(usize, fx.dense_ksplit_max), b.length() / row_bytes));
        if (fit <= 1) return 1;
        return fx.ksplitOfMax(units, kt, s.cores, s.ksplit, fit);
    }

    /// Coded projection y[rows][ldy] columns col..col+n over x[rows][k]; reuses rotated input when `produced`.
    fn denseRows(s: *const Seam, r: *Run, d: Dense, x: Buf, rows: u32, y: Buf, ldy: u32, col: u32, produced: bool) void {
        const e = r.enc;
        const pitch: i32 = @intCast(fx.rowPitch(d.k));
        const pbase = s.at(.plans) + @as(u64, rows - 1) * plan_stride;
        const plan: fx.PlanArgs = .{ .picks = s.at(.picks0), .rows = @intCast(rows), .topk = 1, .experts = 1, .items = pbase, .head = pbase + 16, .sorted = pbase + 32, .pos = pbase + 96 };
        e.useResource(s.scratch, mtl.ResourceUsage.read | mtl.ResourceUsage.write);
        e.useResource(d.table.buffer, mtl.ResourceUsage.read);
        e.useResource(d.w_buf, mtl.ResourceUsage.read);
        if (d.signs) |sg| e.useResource(sg.buffer, mtl.ResourceUsage.read);
        e.useResource(x.b, mtl.ResourceUsage.read);
        e.useResource(y.b, mtl.ResourceUsage.write);
        if (!produced) {
            const ra: fx.RotArgs = .{ .in = x.b.gpuAddress() + x.off, .ldi = @intCast(d.k), .d = @intCast(d.k), .sg = if (d.signs) |v| address(v) else 0, .q = s.at(.xq), .ldq = pitch, .xamax = s.at(.amax), .xsum = s.at(.xsum) };
            e.setPipeline(d.pipes.rot);
            e.setValue(ra, 0);
            e.dispatchGroups(mtl.Size.of(rows, 1, 1), mtl.Size.of(fx.producerThreads(d.k), 1, 1));
            step(r);
        }
        const nblk: u32 = (d.n + 127) / 128;
        const nks = s.splitOf(nblk, d.k / 64, rows, d.n);
        if (nks > 1) e.useResource(s.split.?, mtl.ResourceUsage.read | mtl.ResourceUsage.write);
        const side: fx.Side = .{ .w = address(d.table), .n = @intCast(d.n), .kt = @intCast(d.k / 64), .xq = s.at(.xq), .ldx = pitch, .xamax = s.at(.amax), .xsum = s.at(.xsum), .out = y.b.gpuAddress() + y.off + @as(u64, col) * 2, .ldo = @intCast(ldy), .out_by_pair = 1, .acc = 0, .stage = fx.stage_dense, .part = if (nks > 1) s.split.?.gpuAddress() else 0, .ksplit = @intCast(nks) };
        e.setPipeline(d.pipes.gemm);
        e.setValue(plan, 0);
        e.setValue(side, 1);
        e.dispatchGroups(mtl.Size.of(nblk * nks, 1, 1), mtl.Size.of(fx.gemm_threads, 1, 1));
        step(r);
        if (nks <= 1) return;
        const chunks: u32 = (@min(@max(rows, 1), 16) + 3) / 4;
        e.setPipeline(s.reduce.?);
        e.setValue(plan, 0);
        e.setValue(side, 1);
        e.dispatchGroups(mtl.Size.of(nblk * chunks, 1, 1), mtl.Size.of(fx.gemm_threads, 1, 1));
        step(r);
    }

    const MvArgs = extern struct { rows: u32, n: u32, k: u32, ldy: u32 };

    fn exactRows(s: *const Seam, r: *Run, m: Exact, x: Buf, rows: u32, y: Buf, ldy: u32, col: u32) void {
        const e = r.enc;
        const which: usize = if (rows <= 1) 0 else if (rows <= 2) 1 else if (rows <= 4) 2 else if (rows <= 8) 3 else 4;
        const a: MvArgs = .{ .rows = rows, .n = m.n, .k = m.k, .ldy = ldy };
        e.setPipeline(s.mv[which]);
        e.setBuffer(x.b, x.off, 0);
        e.setBuffer(m.w.buffer, m.w.offset, 1);
        e.setValue(a, 2);
        e.setBuffer(y.b, y.off + @as(usize, col) * 2, 3);
        e.dispatchGroups(mtl.Size.of((m.n + 7) / 8, 1, 1), mtl.Size.of(256, 1, 1));
        step(r);
    }

    pub fn laneTo(s: *const Seam, r: *Run, l: *const Lane, x: Buf, rows: usize, y: Buf, ldy: u32) void {
        const n: u32 = @intCast(rows);
        var last: ?Dense = null;
        for (l.members) |m| switch (m.what) {
            .dense => |d| {
                s.denseRows(r, d, x, n, y, ldy, m.col, if (last) |p| sameProducer(p, d) else false);
                last = d;
            },
            .exact => |ex| s.exactRows(r, ex, x, n, y, ldy, m.col),
        };
    }

    pub fn lane(s: *const Seam, r: *Run, l: *const Lane, x: Buf, rows: usize, y: Buf) void {
        s.laneTo(r, l, x, rows, y, l.n);
    }

    /// Prompt-chunk coded projection reusing the cached one-expert plan and producer output when eligible.
    fn denseMany(s: *const Seam, r: *Run, d: Dense, w: *Many, x: Buf, rows: u32, y: Buf, ldy: u32, col: u32, produced: bool) void {
        const e = r.enc;
        const pitch: i32 = @intCast(fx.rowPitch(d.k));
        e.useResource(w.buf, mtl.ResourceUsage.read | mtl.ResourceUsage.write);
        e.useResource(d.table.buffer, mtl.ResourceUsage.read);
        e.useResource(d.w_buf, mtl.ResourceUsage.read);
        if (d.signs) |sg| e.useResource(sg.buffer, mtl.ResourceUsage.read);
        e.useResource(x.b, mtl.ResourceUsage.read);
        e.useResource(y.b, mtl.ResourceUsage.write);
        if (w.planned != rows) {
            const ps: fx.PlanSorted = .{ .off = w.at(.zero), .experts = 1, .pairs = @intCast(rows), .items = w.at(.items), .head = w.at(.head), .sorted = w.at(.sorted), .picks = w.at(.picks), .tile = fx.itemRows(s.opts) };
            e.setPipeline(d.pipes.plan_sorted);
            e.setValue(ps, 0);
            e.dispatchGroups(mtl.Size.of(1, 1, 1), mtl.Size.of(fx.plan_threads, 1, 1));
            step(r);
            w.planned = rows;
        }
        const plan: fx.PlanArgs = .{ .picks = w.at(.picks), .rows = @intCast(rows), .topk = 1, .experts = 1, .items = w.at(.items), .head = w.at(.head), .sorted = w.at(.sorted), .pos = w.at(.pos) };
        if (!produced) {
            const ra: fx.RotArgs = .{ .in = x.b.gpuAddress() + x.off, .ldi = @intCast(d.k), .d = @intCast(d.k), .sg = if (d.signs) |v| address(v) else 0, .q = w.at(.xq), .ldq = pitch, .xamax = w.at(.amax), .xsum = w.at(.xsum) };
            e.setPipeline(d.pipes.rot);
            e.setValue(ra, 0);
            e.dispatchGroups(mtl.Size.of(rows, 1, 1), mtl.Size.of(fx.producerThreads(d.k), 1, 1));
            step(r);
        }
        const side: fx.Side = .{ .w = address(d.table), .n = @intCast(d.n), .kt = @intCast(d.k / 64), .xq = w.at(.xq), .ldx = pitch, .xamax = w.at(.amax), .xsum = w.at(.xsum), .out = y.b.gpuAddress() + y.off + @as(u64, col) * 2, .ldo = @intCast(ldy), .out_by_pair = 0, .acc = 0, .stage = fx.stage_dense };
        const pg = s.gemm.pipe(d.pipes);
        e.setPipeline(pg orelse d.pipes.gemm);
        e.setValue(plan, 0);
        e.setValue(side, 1);
        const items = fx.itemBound(rows, 1, @intCast(fx.itemRows(s.opts)));
        e.dispatchGroups(mtl.Size.of(if (pg != null) (d.n + 127) / 128 * items else w.groups, 1, 1), mtl.Size.of(fx.gemm_threads, 1, 1));
        step(r);
    }

    fn exactMany(s: *const Seam, r: *Run, m: Exact, x: Buf, rows: u32, y: Buf, ldy: u32, col: u32) void {
        const e = r.enc;
        const a: MvArgs = .{ .rows = rows, .n = m.n, .k = m.k, .ldy = ldy };
        e.setPipeline(s.mv_many);
        e.setBuffer(x.b, x.off, 0);
        e.setBuffer(m.w.buffer, m.w.offset, 1);
        e.setValue(a, 2);
        e.setBuffer(y.b, y.off + @as(usize, col) * 2, 3);
        e.dispatchGroups(mtl.Size.of((m.n + 7) / 8, (rows + MAXR - 1) / MAXR, 1), mtl.Size.of(256, 1, 1));
        step(r);
    }

    pub fn laneMany(s: *const Seam, r: *Run, l: *const Lane, w: *Many, x: Buf, rows: usize, y: Buf, ldy: u32) error{FitqPromptRows}!void {
        if (rows > w.rows or rows * fx.rowPitch(l.k) > w.xq_bytes) return error.FitqPromptRows;
        const n: u32 = @intCast(rows);
        var last: ?Dense = null;
        for (l.members) |m| switch (m.what) {
            .dense => |d| {
                s.denseMany(r, d, w, x, n, y, ldy, m.col, if (last) |p| sameProducer(p, d) else false);
                last = d;
            },
            .exact => |ex| s.exactMany(r, ex, x, n, y, ldy, m.col),
        };
    }

    fn sameProducer(a: Dense, b: Dense) bool {
        if (a.pipes != b.pipes or a.k != b.k or a.rot_in != b.rot_in) return false;
        const sa = a.signs orelse return b.signs == null;
        const sb = b.signs orelse return false;
        return sa.buffer.gpuAddress() + sa.offset == sb.buffer.gpuAddress() + sb.offset;
    }

    pub fn swigluRows(s: *const Seam, r: *Run, gu: Buf, act: Buf, rows: usize) void {
        s.grid2(r, s.swiglu, &.{ gu, act }, .{ 1, WIDTH }, WIDTH, rows);
    }

    fn grid2(s: *const Seam, r: *Run, pipe: mtl.Pipeline, bufs: []const Buf, int: ?[2]i32, x: usize, y: usize) void {
        _ = s;
        r.enc.setPipeline(pipe);
        var j: usize = 0;
        for (bufs) |b| {
            if (int) |c| if (j == c[0]) {
                j += 1;
            };
            r.enc.setBuffer(b.b, b.off, j);
            j += 1;
        }
        if (int) |c| r.enc.setBytes(std.mem.asBytes(&c[1]), @intCast(c[0]));
        r.enc.dispatchThreads(mtl.Size.of(x, y, 1), mtl.Size.of(@min(x, 256), 1, 1));
        step(r);
    }

    const HcNormRotArgs = extern struct { hn: u64, ssp: u64, nw: u64, eps: u64, xn: u64, inj_w: u64, inj: u64, sg: u64, q: u64, xamax: u64, xsum: u64, ldq: i32, _pad: i32 = 0 };
    const HcRedActRotArgs = extern struct { down_w: u64, part: u64, d_amax: u64, d_xsum: u64, up_sg: u64, q: u64, u_amax: u64, u_xsum: u64, rows: i32, ksplit: i32, ldq: i32, _pad: i32 = 0 };
    const HcUpRedMixArgs = extern struct { up_w: u64, part: u64, u_amax: u64, u_xsum: u64, xn: u64, mixed: u64, rows: i32, ksplit: i32 };

    fn hcFused(s: *const Seam, r: *Run, h: *const Hc, hn: Buf, ssp: Buf, eps: Buf, rows: u32, mixed: Buf, inj: Buf) bool {
        if (!s.opts.mpp or s.split == null or s.hc_up_red_mix == null) return false;
        if (h.down.members.len == 0 or h.down.members.len > 2 or h.up.members.len != 1) return false;
        const d_dn = switch (h.down.members[0].what) { .dense => |d| d, .exact => return false };
        const d_up = switch (h.up.members[0].what) { .dense => |d| d, .exact => return false };
        if (d_dn.n != LOW or d_dn.k != W or d_up.n != W or d_up.k != LOW) return false;
        const p_nr = d_dn.pipes.hc_norm_rot orelse return false;
        const p_rar = d_up.pipes.hc_red_act_rot orelse return false;
        var inj_ex: ?Exact = null;
        if (h.down.members.len == 2) {
            inj_ex = switch (h.down.members[1].what) { .exact => |ex| if (ex.n == S and ex.k == W) ex else return false, .dense => return false };
        }
        const nblk_dn: u32 = (LOW + 127) / 128;
        const nblk_up: u32 = (W + 127) / 128;
        const nks_dn = s.splitOf(nblk_dn, W / 64, rows, LOW);
        const nks_up = s.splitOf(nblk_up, LOW / 64, rows, W);
        if (nks_dn <= 1 or nks_up <= 1) return false;

        const e = r.enc;
        const split = s.split.?;
        e.useResource(s.scratch, mtl.ResourceUsage.read | mtl.ResourceUsage.write);
        e.useResource(split, mtl.ResourceUsage.read | mtl.ResourceUsage.write);
        e.useResource(hn.b, mtl.ResourceUsage.read);
        e.useResource(ssp.b, mtl.ResourceUsage.read);
        e.useResource(h.nw.b, mtl.ResourceUsage.read);
        e.useResource(eps.b, mtl.ResourceUsage.read);
        e.useResource(d_dn.table.buffer, mtl.ResourceUsage.read);
        e.useResource(d_dn.w_buf, mtl.ResourceUsage.read);
        e.useResource(d_up.table.buffer, mtl.ResourceUsage.read);
        e.useResource(d_up.w_buf, mtl.ResourceUsage.read);
        e.useResource(mixed.b, mtl.ResourceUsage.write);
        if (inj_ex) |ex| {
            e.useResource(ex.w.buffer, mtl.ResourceUsage.read);
            e.useResource(inj.b, mtl.ResourceUsage.write);
        }
        const pbase = s.at(.plans) + @as(u64, rows - 1) * plan_stride;
        const plan: fx.PlanArgs = .{ .picks = s.at(.picks0), .rows = @intCast(rows), .topk = 1, .experts = 1, .items = pbase, .head = pbase + 16, .sorted = pbase + 32, .pos = pbase + 96 };
        const pitch_w: i32 = @intCast(fx.rowPitch(W));
        const pitch_low: i32 = @intCast(fx.rowPitch(LOW));
        // 1. Fused norm + optional 4x10240 inject dot + h.down input rotation
        const nr: HcNormRotArgs = .{ .hn = hn.b.gpuAddress() + hn.off, .ssp = ssp.b.gpuAddress() + ssp.off, .nw = h.nw.b.gpuAddress() + h.nw.off, .eps = eps.b.gpuAddress() + eps.off, .xn = s.at(.xn), .inj_w = if (inj_ex) |ex| address(ex.w) else 0, .inj = if (inj_ex != null) inj.b.gpuAddress() + inj.off else 0, .sg = if (d_dn.signs) |v| address(v) else 0, .q = s.at(.xq), .xamax = s.at(.amax), .xsum = s.at(.xsum), .ldq = pitch_w };
        e.setPipeline(p_nr);
        e.setValue(nr, 0);
        e.dispatchGroups(mtl.Size.of(rows, 1, 1), mtl.Size.of(fx.producerThreads(W), 1, 1));
        step(r);
        // 2. h.down K-split GEMM
        const dn_side: fx.Side = .{ .w = address(d_dn.table), .n = LOW, .kt = W / 64, .xq = s.at(.xq), .ldx = pitch_w, .xamax = s.at(.amax), .xsum = s.at(.xsum), .out = s.at(.ylow), .ldo = LOW, .out_by_pair = 1, .acc = 0, .stage = fx.stage_dense, .part = split.gpuAddress(), .ksplit = @intCast(nks_dn) };
        e.setPipeline(d_dn.pipes.gemm);
        e.setValue(plan, 0);
        e.setValue(dn_side, 1);
        e.dispatchGroups(mtl.Size.of(nblk_dn * nks_dn, 1, 1), mtl.Size.of(fx.gemm_threads, 1, 1));
        step(r);
        // 3. Fused h.down reduce + hc_act + h.up input rotation
        const rar: HcRedActRotArgs = .{ .down_w = address(d_dn.table), .part = split.gpuAddress(), .d_amax = s.at(.amax), .d_xsum = s.at(.xsum), .up_sg = if (d_up.signs) |v| address(v) else 0, .q = s.at(.tq), .u_amax = s.at(.tamax), .u_xsum = s.at(.tsum), .rows = @intCast(rows), .ksplit = @intCast(nks_dn), .ldq = pitch_low };
        e.setPipeline(p_rar);
        e.setValue(rar, 0);
        e.dispatchGroups(mtl.Size.of(rows, 1, 1), mtl.Size.of(128, 1, 1));
        step(r);
        // 4. h.up K-split GEMM
        const up_side: fx.Side = .{ .w = address(d_up.table), .n = W, .kt = LOW / 64, .xq = s.at(.tq), .ldx = pitch_low, .xamax = s.at(.tamax), .xsum = s.at(.tsum), .out = s.at(.yup), .ldo = W, .out_by_pair = 1, .acc = 0, .stage = fx.stage_dense, .part = split.gpuAddress(), .ksplit = @intCast(nks_up) };
        e.setPipeline(d_up.pipes.gemm);
        e.setValue(plan, 0);
        e.setValue(up_side, 1);
        e.dispatchGroups(mtl.Size.of(nblk_up * nks_up, 1, 1), mtl.Size.of(fx.gemm_threads, 1, 1));
        step(r);
        // 5. Fused h.up reduce + hc_mix -> mixed[rows][D]
        const urm: HcUpRedMixArgs = .{ .up_w = address(d_up.table), .part = split.gpuAddress(), .u_amax = s.at(.tamax), .u_xsum = s.at(.tsum), .xn = s.at(.xn), .mixed = mixed.b.gpuAddress() + mixed.off, .rows = @intCast(rows), .ksplit = @intCast(nks_up) };
        e.setPipeline(s.hc_up_red_mix.?);
        e.setValue(urm, 0);
        e.dispatchGroups(mtl.Size.of(20 * rows, 1, 1), mtl.Size.of(128, 1, 1));
        step(r);
        return true;
    }

    /// Hyper-connection: norm, down (+ optional inject), act, up, and mix.
    pub fn hc(s: *const Seam, r: *Run, h: *const Hc, hn: Buf, ssp: Buf, eps: Buf, rows: usize, mixed: Buf, inj: Buf) void {
        if (s.hcFused(r, h, hn, ssp, eps, @intCast(rows), mixed, inj)) return;
        const xn = s.part(.xn);
        s.grid2(r, s.hc_norm, &.{ hn, ssp, h.nw, eps, xn }, null, W, rows);
        s.laneTo(r, &h.down, xn, rows, s.part(.ylow), h.down.n);
        s.grid2(r, s.hc_act, &.{ s.part(.ylow), s.part(.act), inj }, .{ 1, @intCast(h.down.n) }, h.down.n, rows);
        s.laneTo(r, &h.up, s.part(.act), rows, s.part(.yup), W);
        s.grid2(r, s.hc_mix, &.{ s.part(.yup), xn, mixed }, null, D, rows);
    }

    /// Routed experts (slots 0..9) plus shared expert (slot 10; fused as expert #512 on M5 when eligible).
    pub fn experts(s: *const Seam, r: *Run, x: *const Experts, work: *const fx.Work, mixed: Buf, lg: Buf, rows_buf: Buf, pick: Buf, wts: Buf, rows: usize, y: Buf) !void {
        const picks11 = s.part(.picks11);
        const shared_id: i32 = if (x.fused_shared) EXPERTS else -1;
        r.enc.setPipeline(s.route);
        for ([_]Buf{ lg, rows_buf, pick, picks11, wts }, 0..) |b, j| r.enc.setBuffer(b.b, b.off, j);
        r.enc.setValue(shared_id, 5);
        r.enc.dispatchGroups(mtl.Size.of(1, 1, 1), mtl.Size.of(32 * MAXR, 1, 1));
        step(r);
        if (x.shared_buf) |sb| r.enc.useResource(sb, mtl.ResourceUsage.read);
        try fx.encode(x.pipes, r.enc, x.tables, work, .{ .x = view(mixed), .ldx = D, .rows = @intCast(rows), .topk = TOPK + 1, .picks = view(picks11), .out = view(y), .ldo = D, .ksplit = if (work.split != null) s.ksplit else 0, .barriers = !r.serial });
        step(r);
        if (x.fused_shared) return;
        s.laneTo(r, &x.shared_gu, mixed, rows, s.part(.gu), 2 * WIDTH);
        s.grid2(r, s.swiglu, &.{ s.part(.gu), s.part(.sact) }, .{ 1, WIDTH }, WIDTH, rows);
        s.laneTo(r, &x.shared_down, s.part(.sact), rows, y.at(TOPK * D * 2), (TOPK + 1) * D);
    }

    /// int8row or exact BF16 embedding gather: one stream [rows][D] (DFlash2/MTP) or 4 streams [rows][4][D] (target).
    pub fn embed(s: *const Seam, r: *Run, e: Embed, ids: Buf, rows: usize, out: Buf) void {
        s.embedWith(r, s.embed_k[@intFromEnum(e.kind)], e, ids, rows, out);
    }
    pub fn embedStreams(s: *const Seam, r: *Run, e: Embed, ids: Buf, rows: usize, out: Buf) void {
        s.embedWith(r, s.embed_s4_k[@intFromEnum(e.kind)], e, ids, rows, out);
    }
    fn embedWith(s: *const Seam, r: *Run, k: mtl.Pipeline, e: Embed, ids: Buf, rows: usize, out: Buf) void {
        r.enc.useResource(e.values.buffer, mtl.ResourceUsage.read);
        r.enc.useResource(e.scale.buffer, mtl.ResourceUsage.read);
        s.grid2(r, k, &.{ ids, .{ .b = e.values.buffer, .off = e.values.offset }, .{ .b = e.scale.buffer, .off = e.scale.offset }, out }, null, D, rows);
    }

    pub fn ple(s: *const Seam, r: *Run, t: *const Table, ids: []const u32, rows: usize, out: Buf) !void {
        const into = s.part(.stage);
        try stageRows(t, ids, rows, into.b.contents()[into.off..][0 .. rows * NGRAM_HEADS * t.rowBytes()]);
        s.pleWiden(r, t, into, rows, out);
    }

    pub fn pleMany(s: *const Seam, r: *Run, t: *const Table, w: *const Many, job: *StageJob, ids: []const u32, rows: usize, out: Buf) !void {
        if (rows > w.stage_rows) return error.FitqPromptRows;
        const into: Buf = .{ .b = w.buf, .off = w.off[@intFromEnum(Many.ManyPart.stage)] };
        try job.start(t, ids, rows, into.b.contents()[into.off..][0 .. rows * NGRAM_HEADS * t.rowBytes()]);
        s.pleWiden(r, t, into, rows, out);
    }

    pub fn pleWiden(s: *const Seam, r: *Run, _: *const Table, into: Buf, rows: usize, out: Buf) void {
        r.enc.setPipeline(s.ple_rows);
        r.enc.setBuffer(into.b, into.off, 0);
        r.enc.setBuffer(out.b, out.off, 1);
        r.enc.dispatchThreads(mtl.Size.of(160, NGRAM_HEADS, rows), mtl.Size.of(160, 1, 1));
        step(r);
    }
};
