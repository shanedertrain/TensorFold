//! FITQ 1.0 CUDA loader, host admission, and dispatch for Inkling-2-Mini.
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const config = @import("config.zig");
const ops = @import("ops.zig");
const modelopt = @import("modelopt.zig");
const experts_mod = @import("experts.zig");

const fq = cuda.fitq;
const fd = cuda.fitq_dense;
const Record = core.fitq.Record;

/// A dense projection: either exact BF16 device pointer or repacked FITQ 1.0 matrix.
pub const Dense = union(enum) {
    exact: u64,
    coded: struct { m: fq.Matrix, isign: u64 },
};

/// Embedding storage: exact BF16 or FITQ int8row (u8 + fp16 per-row scale).
pub const Embed = union(enum) {
    exact: u64,
    int8row: struct { u8_ptr: u64, scale_ptr: u64 },
};

/// FITQ 1.0 coded weights of one physical Inkling-2-Mini decoder layer.
pub const Layer = struct {
    wq: Dense,
    wk: Dense,
    wv: Dense,
    wr: Dense,
    wo: Dense,
    gate: Dense,
    wr_full: bool = false,
    experts: fq.moe.Owned,
};

pub const Weights = struct {
    gpa: std.mem.Allocator,
    embed: Embed,
    unembed: Dense,
    layers: []Layer = &.{},
    arena: ?cuda.DeviceBuffer = null,
    prefill: ?@import("loop_fitq_prefill.zig").Cache = null,
    bytes: usize = 0,

    pub fn deinit(w: *Weights) void {
        if (w.prefill) |*pf| pf.deinit();
        for (w.layers) |*l| l.experts.free();
        w.gpa.free(w.layers);
        if (w.arena) |*a| a.free();
        w.* = undefined;
    }

    /// Return the unpacked row-major u8 prefill expert layer when cached and beneficial for `rows`, else null.
    pub fn prefillLayer(w: *const Weights, li: usize, rows: usize, p5_opt: bool) ?fq.moe.Layer {
        if (!p5_opt) return null;
        if (w.prefill) |*pf| return pf.layerFor(li, rows);
        return null;
    }
};

pub const Kernels = struct {
    fitq: fq.Kernels,
    experts: fq.moe.Experts,
    router_mod: cuda.Module,
    router: cuda.grouped.Router,

    pub fn load(d: *const cuda.Driver) !Kernels {
        var fitq_k = try fq.Kernels.load(d);
        errdefer fitq_k.unload();
        var ex_k = try fq.moe.Experts.load(d);
        errdefer ex_k.unload();
        var rmod = try cuda.Module.load(d, cuda.kernels.experts);
        errdefer rmod.unload();
        return .{ .fitq = fitq_k, .experts = ex_k, .router_mod = rmod, .router = try cuda.grouped.Router.resolve(rmod) };
    }

    pub fn unload(k: *Kernels) void {
        k.router_mod.unload();
        k.experts.unload();
        k.fitq.unload();
        k.* = undefined;
    }
};

/// Fixed device output buffers owned by loop_engine.Scratch and bound into fitq_dense.Kit tables.
pub const DenseOuts = struct {
    q_raw: u64,
    k_raw: u64,
    v_raw: u64,
    rel_raw: u64,
    gate: u64,
    attn_out: u64,
};

/// Planned fitq_dense.Kit table indices for one physical Inkling-2-Mini decoder layer.
pub const LayerTables = struct {
    attn_same: ?usize = null, // [wq, wk, wv, gate, wr] when u_q == u_k == u_v
    attn_qrg: ?usize = null, // [wq, gate, wr] when u_q != u_k
    attn_k: ?usize = null,
    attn_v: ?usize = null,
    attn_multi: ?fq.multi.Group = null, // [wq,gate,wr] + [wk,wv] via 1 rot_multi_256_8 + 2 dec
    same_single_sign: bool = false,
    wo: ?usize = null,
};

pub const AttnFed = enum { none, same, multi };

pub const Scratch = struct {
    gpa: std.mem.Allocator,
    dense: fd.Kit,
    multi: fq.multi.Scratch,
    layer_tables: []LayerTables,
    unembed_tbl: ?usize,
    moe_work: fq.moe.Work,
    plan_buf: cuda.DeviceBuffer,
    plan: cuda.grouped.Plan,
    picks_pad: u64,
    wts_pad: u64,
    seg_prefix: u64,
    inv_pos: u64,
    moe_y: u64,
    logits_bf16: u64,
    rel_full: u64 = 0,
    wr_full_w: u32 = 0,
    wr_col0: u32 = 0,
    prompt_rows: u32,
    topk: u32,

    fn addCoded(call: *fd.Call, w: Dense, out: u64, ldo: u32) !void {
        switch (w) {
            .exact => {},
            .coded => |cd| try call.add(.{ .m = cd.m, .isign = cd.isign }, out, ldo),
        }
    }

    fn pushCall(gpa: std.mem.Allocator, calls: *std.ArrayList(fd.Call), call: fd.Call) !?usize {
        if (call.n == 0) return null;
        const idx = calls.items.len;
        try calls.append(gpa, call);
        return idx;
    }

    pub fn init(gpa: std.mem.Allocator, d: *const cuda.Driver, fk: *const fq.Kernels, w: *const Weights, c: *const config.Text, outs: DenseOuts, prompt_rows: u32, window_rows: u32) !Scratch {
        return initTp(gpa, d, fk, w, c, outs, prompt_rows, window_rows, .{});
    }

    pub fn initTp(gpa: std.mem.Allocator, d: *const cuda.Driver, fk: *const fq.Kernels, w: *const Weights, c: *const config.Text, outs: DenseOuts, prompt_rows: u32, window_rows: u32, tp: config.Tp) !Scratch {
        const h: u32 = c.hidden;
        const slots: u32 = c.topk + 1;
        const pairs: usize = @as(usize, prompt_rows) * slots;
        const nblk = (pairs + 1023) / 1024;
        const n_exp: u32 = if (w.layers.len > 0) w.layers[0].experts.layer.experts else c.experts;
        const max_items = cuda.grouped.maxItems(pairs, n_exp + 1, fq.moe.tile);
        var moe_work = try fq.moe.Work.init(d, prompt_rows, slots, n_exp, c.expert_inter, h);
        errdefer moe_work.free();

        var off: usize = 0;
        const take = struct {
            fn f(p: *usize, n: usize) usize {
                const at = std.mem.alignForward(usize, p.*, 256);
                p.* = at + n;
                return at;
            }
        }.f;
        const o_mem = take(&off, pairs * 4);
        const o_it = take(&off, max_items * 12);
        const o_cnt = take(&off, 16);
        const o_rank = take(&off, pairs * 4);
        const o_hist = take(&off, (nblk + 1) * (n_exp + 1) * 4);
        const o_pk = take(&off, pairs * 4);
        const o_wt = take(&off, pairs * 4);
        const o_sp = take(&off, max_items * 4);
        const o_ip = take(&off, pairs * 4);
        const o_my = take(&off, pairs * h * 4);
        const o_lb = take(&off, @as(usize, window_rows) * c.vocab * 2);
        var any_wr_full = false;
        for (w.layers) |l| if (l.wr_full) { any_wr_full = true; break; };
        const wr_full_w: u32 = @max(c.local.q, c.global.q) * tp.world * c.d_rel;
        const wr_col0: u32 = @max(c.local.q, c.global.q) * tp.rank * c.d_rel;
        const o_rf = if (any_wr_full) take(&off, @as(usize, prompt_rows) * wr_full_w * 2) else 0;
        var plan_buf = try cuda.DeviceBuffer.alloc(d, @max(off, 256));
        errdefer plan_buf.free();
        const base = plan_buf.ptr;
        const logits_bf16 = base + o_lb;
        const rel_full: u64 = if (any_wr_full) base + o_rf else 0;

        const layer_tables = try gpa.alloc(LayerTables, w.layers.len);
        errdefer gpa.free(layer_tables);
        var calls: std.ArrayList(fd.Call) = .empty;
        defer calls.deinit(gpa);
        for (w.layers, 0..) |l, li| {
            const hd = c.heads(@intCast(li));
            const q_w: u32 = hd.q * hd.dim;
            const kv_w: u32 = hd.kv * hd.dim;
            const rel_w: u32 = if (l.wr_full) hd.q * tp.world * c.d_rel else hd.q * c.d_rel;
            const rel_out: u64 = if (l.wr_full) rel_full else outs.rel_raw;
            // Order [wq, wk, wv, gate, wr] so 5-way same-sign groups pack 64 blocks in span 0 + narrow wr(3) in span 1.
            var same: fd.Call = .{};
            try addCoded(&same, l.wq, outs.q_raw, q_w);
            try addCoded(&same, l.wk, outs.k_raw, kv_w);
            try addCoded(&same, l.wv, outs.v_raw, kv_w);
            try addCoded(&same, l.gate, outs.gate, q_w);
            try addCoded(&same, l.wr, rel_out, rel_w);
            var qrg: fd.Call = .{};
            try addCoded(&qrg, l.wq, outs.q_raw, q_w);
            try addCoded(&qrg, l.gate, outs.gate, q_w);
            try addCoded(&qrg, l.wr, rel_out, rel_w);
            var ck: fd.Call = .{};
            try addCoded(&ck, l.wk, outs.k_raw, kv_w);
            var cv: fd.Call = .{};
            try addCoded(&cv, l.wv, outs.v_raw, kv_w);
            var cwo: fd.Call = .{};
            try addCoded(&cwo, l.wo, outs.attn_out, h);
            layer_tables[li] = .{
                .attn_same = try pushCall(gpa, &calls, same),
                .attn_qrg = try pushCall(gpa, &calls, qrg),
                .attn_k = try pushCall(gpa, &calls, ck),
                .attn_v = try pushCall(gpa, &calls, cv),
                .wo = try pushCall(gpa, &calls, cwo),
            };
        }
        var c_unembed: fd.Call = .{ .max_rows = window_rows };
        try addCoded(&c_unembed, w.unembed, logits_bf16, c.vocab);
        const unembed_tbl = try pushCall(gpa, &calls, c_unembed);

        var dense = try fd.Kit.init(gpa, d, fk, prompt_rows, calls.items);
        errdefer dense.deinit();
        for (layer_tables) |*lt| if (lt.attn_same) |idx| {
            const t = dense.at(idx);
            var prod: usize = 0;
            for (t.l[0..t.count]) |l| if (l.produce) { prod += 1; };
            lt.same_single_sign = prod == 1;
        };
        var n_multi: usize = 0;
        var m_acc: usize = 0;
        var m_cnt: usize = 0;
        for (w.layers, 0..) |l, li| {
            const hd = c.heads(@intCast(li));
            if (multiEligible(l, h)) {
                n_multi += 1;
                const qw: u32 = hd.q * hd.dim;
                const kvw: u32 = hd.kv * hd.dim;
                const rw: u32 = if (l.wr_full) hd.q * tp.world * c.d_rel else hd.q * c.d_rel;
                m_acc = @max(m_acc, fd.aligned(fq.accBytes(qw)) * 2 + fd.aligned(fq.accBytes(rw)) + fd.aligned(fq.accBytes(kvw)) * 2);
                m_cnt = @max(m_cnt, fd.aligned(fq.countBytes(qw)) * 2 + fd.aligned(fq.countBytes(rw)) + fd.aligned(fq.countBytes(kvw)) * 2);
            }
        }
        var multi = try fq.multi.Scratch.init(d, prompt_rows, h, m_acc, m_cnt, n_multi);
        errdefer multi.deinit();
        for (w.layers, 0..) |l, li| {
            if (!multiEligible(l, h)) continue;
            const hd = c.heads(@intCast(li));
            const qw: u32 = hd.q * hd.dim;
            const kvw: u32 = hd.kv * hd.dim;
            const rw: u32 = if (l.wr_full) hd.q * tp.world * c.d_rel else hd.q * c.d_rel;
            const rel_out: u64 = if (l.wr_full) rel_full else outs.rel_raw;
            layer_tables[li].attn_multi = try multi.planInkCore(
                fk,
                .{ l.wq.coded.isign, l.gate.coded.isign, l.wk.coded.isign, l.wv.coded.isign },
                .{ l.wq.coded.m, l.gate.coded.m, l.wr.coded.m },
                .{ outs.q_raw, outs.gate, rel_out },
                .{ qw, qw, rw },
                .{ l.wk.coded.m, l.wv.coded.m },
                .{ outs.k_raw, outs.v_raw },
                .{ kvw, kvw },
            );
        }
        return .{ .gpa = gpa, .dense = dense, .multi = multi, .layer_tables = layer_tables, .unembed_tbl = unembed_tbl, .moe_work = moe_work, .plan_buf = plan_buf, .plan = .{ .members = base + o_mem, .items = base + o_it, .counts = base + o_cnt, .rank = base + o_rank, .hist = base + o_hist }, .picks_pad = base + o_pk, .wts_pad = base + o_wt, .seg_prefix = base + o_sp, .inv_pos = base + o_ip, .moe_y = base + o_my, .logits_bf16 = logits_bf16, .rel_full = rel_full, .wr_full_w = wr_full_w, .wr_col0 = wr_col0, .prompt_rows = prompt_rows, .topk = c.topk };
    }

    fn multiEligible(l: Layer, h: u32) bool {
        const ms = [5]Dense{ l.wq, l.gate, l.wr, l.wk, l.wv };
        for (ms) |dm| switch (dm) {
            .exact => return false,
            .coded => |cd| if (cd.m.code != .plain8 or cd.m.rot_in != 256 or cd.m.k != h) return false,
        };
        return l.gate.coded.isign == l.wr.coded.isign;
    }

    pub fn deinit(sc: *Scratch) void {
        sc.multi.deinit();
        sc.dense.deinit();
        sc.gpa.free(sc.layer_tables);
        sc.plan_buf.free();
        sc.moe_work.free();
        sc.* = undefined;
    }
};

fn admitCodedRecord(index: core.fitq.Index, r: *const Record, n: usize, k: usize) !fq.Code {
    if ((r.kind != .@"packed" and r.kind != .plain8) or r.rank != 2 or r.shape[0] != n or r.shape[1] != k)
        return error.UnexpectedTensor;
    const code: fq.Code = switch (r.kind) {
        .plain8 => .plain8,
        else => fq.Code.parse(@tagName(r.code orelse return error.UnexpectedTensor)) orelse return error.UnexpectedTensor,
    };
    _ = try fq.layout(code, @intCast(n), @intCast(k));
    if (!std.math.isPowerOfTwo(r.rot_in) or r.rot_in > fq.host.max_rot_in or k % r.rot_in != 0) return error.UnexpectedTensor;
    if (!std.math.isPowerOfTwo(r.rot_out) or r.rot_out > fq.host.max_rot_out or n % r.rot_out != 0) return error.UnexpectedTensor;
    if (r.sign_in) |sn| {
        if (r.rot_in == 1) return error.UnexpectedTensor;
        const sr = try index.lookup(sn, null) orelse return error.MissingTensor;
        if (sr.kind != .signs or sr.n != k or sr.block != r.rot_in) return error.UnexpectedTensor;
    } else if (r.rot_in > 1) return error.UnexpectedTensor;
    return code;
}

fn admitMatrixOrExact(index: core.fitq.Index, name: []const u8, n: usize, k: usize) !void {
    const r = try index.lookup(name, null) orelse return error.MissingTensor;
    if (r.kind == .exact) {
        if (r.dtype != .bf16 or r.rank != 2 or r.shape[0] != n or r.shape[1] != k) return error.UnexpectedTensor;
        return;
    }
    _ = try admitCodedRecord(index, r, n, k);
}

/// Pure host-side FITQ 1.0 schema admission for Inkling-2-Mini (no GPU required).
pub fn admit(index: core.fitq.Index, c: *const config.Config) !void {
    const t = c.text;
    const h: usize = t.hidden;
    const emb = try index.lookup("model.llm.embed.weight", null) orelse return error.MissingTensor;
    switch (emb.kind) {
        .int8row => if (emb.rank != 2 or emb.shape[0] != t.vocab or emb.shape[1] != h) return error.UnexpectedTensor,
        .exact => if (emb.dtype != .bf16 or emb.rank != 2 or emb.shape[0] != t.vocab or emb.shape[1] != h) return error.UnexpectedTensor,
        else => return error.UnexpectedTensor,
    }
    try admitMatrixOrExact(index, "model.llm.unembed.weight", t.vocab, h);
    var buf: [160]u8 = undefined;
    for (0..t.layers) |li| {
        const i: u32 = @intCast(li);
        const hd = t.heads(i);
        const q: usize = @as(usize, hd.q) * hd.dim;
        const kv: usize = @as(usize, hd.kv) * hd.dim;
        try admitMatrixOrExact(index, try std.fmt.bufPrint(&buf, "model.llm.layers.{d}.attn.wq_du.weight", .{i}), q, h);
        try admitMatrixOrExact(index, try std.fmt.bufPrint(&buf, "model.llm.layers.{d}.attn.wk_dv.weight", .{i}), kv, h);
        try admitMatrixOrExact(index, try std.fmt.bufPrint(&buf, "model.llm.layers.{d}.attn.wv_dv.weight", .{i}), kv, h);
        try admitMatrixOrExact(index, try std.fmt.bufPrint(&buf, "model.llm.layers.{d}.attn.wr_du.weight", .{i}), @as(usize, hd.q) * t.d_rel, h);
        try admitMatrixOrExact(index, try std.fmt.bufPrint(&buf, "model.llm.layers.{d}.attn.wo_ud.weight", .{i}), h, q);
        try admitMatrixOrExact(index, try std.fmt.bufPrint(&buf, "model.llm.layers.{d}.attn.gate_attn.weight", .{i}), q, h);
        var gu_rot: usize = 0;
        var dn_rot: usize = 0;
        var gu_sign: ?[]const u8 = null;
        for (0..t.experts) |e| {
            const gu = try index.lookup(try std.fmt.bufPrint(&buf, "model.llm.layers.{d}.mlp.experts.{d}.gate_up", .{ i, e }), null) orelse return error.MissingTensor;
            _ = try admitCodedRecord(index, gu, 2 * @as(usize, t.expert_inter), h);
            const dn = try index.lookup(try std.fmt.bufPrint(&buf, "model.llm.layers.{d}.mlp.experts.{d}.down", .{ i, e }), null) orelse return error.MissingTensor;
            _ = try admitCodedRecord(index, dn, h, t.expert_inter);
            if (e == 0) {
                gu_rot = gu.rot_in;
                dn_rot = dn.rot_in;
                gu_sign = gu.sign_in;
            } else {
                if (gu.rot_in != gu_rot or dn.rot_in != dn_rot) return error.UnexpectedTensor;
                const same_s = if (gu_sign) |a| (if (gu.sign_in) |b| std.mem.eql(u8, a, b) else false) else gu.sign_in == null;
                if (!same_s) return error.UnexpectedTensor;
            }
        }
    }
}

/// Upload and repack all FITQ 1.0 coded projections, embedding, unembed, and routed experts into one GPU arena.
pub const load = @import("loop_fitq_load.zig").load;
pub const loadWithHeadroom = @import("loop_fitq_load.zig").loadWithHeadroom;
pub const loadWithHeadroomTp = @import("loop_fitq_load.zig").loadWithHeadroomTp;

fn runExact(glue: *const ops.Kernels, s: cuda.Stream, w: Dense, x: u64, out: u64, rows: usize, n: usize, k: usize) !void {
    switch (w) {
        .exact => |ptr| return ops.rowdot(glue, s, x, ptr, out, rows, n, k, true, false),
        .coded => {},
    }
}

/// Project BF16 `attn_heads[rows][q_w]` through a FITQ coded or exact `wo` matrix into BF16 `attn_out[rows][h]`.
pub fn forwardWo(fk: *const fq.Kernels, glue: *const ops.Kernels, s: cuda.Stream, sc: *const Scratch, layer_idx: usize, wo: Dense, x: u64, out: u64, rows: usize, h: usize, q_w: usize, p4_opt: bool) !void {
    if (p4_opt and try @import("loop_fitq_fuse.zig").runWoP4(s, fk, sc, layer_idx, x, @intCast(rows))) return;
    if (sc.layer_tables[layer_idx].wo) |idx| {
        try sc.dense.run(s, fk, sc.dense.at(idx), x, @intCast(rows));
    } else try runExact(glue, s, wo, x, out, rows, h, q_w);
}

const ActCtx = struct { mk: *const modelopt.Kernels, caps: experts_mod.Caps, fast: bool };

fn moeOptOn() bool {
    return true;
}

fn runClampedAct(ctx_ptr: *const anyopaque, s: cuda.Stream, gu: u64, out: u64, rows: u32, width: u32) anyerror!void {
    const c: *const ActCtx = @ptrCast(@alignCast(ctx_ptr));
    if (c.fast) return c.mk.actSplitFast(s, gu, out, rows, width, c.caps);
    return c.mk.actSplit(s, gu, out, rows, width, c.caps);
}

/// True when MLP RMSNorm/Mix can fuse the FITQ rot_256_8 MoE input producer (writes both BF16 normalized + INT8 xin).
pub fn canFuseMlpRot(layer: fq.moe.Layer, h: usize) bool {
    return moeOptOn() and layer.gu.rot_in == 256 and h <= 5 * 512 and h % 256 == 0 and (h / 256) * 32 <= 512;
}

/// MoE INT8 input descriptors for fused MLP norm/mix + rot_256_8 producer.
pub fn moeInRows(layer: fq.moe.Layer, sc: *const Scratch) fq.host.Rows {
    return fq.moe.inRows(layer, &sc.moe_work);
}

/// Run routed FITQ 1.0 experts with softcapped SwiGLU and ascending-expert combine (optional fused mlp_conv).
pub fn runExperts(fk: *const Kernels, mk: *const modelopt.Kernels, s: cuda.Stream, sc: *const Scratch, layer: fq.moe.Layer, prefill_u8: ?fq.moe.Layer, caps: experts_mod.Caps, x: u64, pick: u64, weights: u64, rows: usize, out: u64, xin_ready: bool, padded: bool, fuse_conv: ?@import("loop_fitq_fuse.zig").CombineConv, p4_opt: bool) !void {
    const topk: usize = sc.topk;
    const slots: usize = topk + 1;
    const opt = moeOptOn();
    if (!padded) try mk.padSlots(s, pick, weights, sc.picks_pad, sc.wts_pad, rows, topk, layer.experts);
    const fuse = @import("loop_fitq_fuse.zig");
    const p5_opt = p4_opt and @import("loop_engine.zig").p5OptOn();
    const act_ctx: ActCtx = .{ .mk = mk, .caps = caps, .fast = opt };
    const ar_ctx: fuse.ActRotCtx = .{ .fk = &mk.fitq_fuse, .gc = caps.gate, .uc = caps.up, .p5_opt = p5_opt, .rot_in = layer.dn.rot_in };
    const act_rot_ok = p4_opt and opt and ((layer.dn.rot_in == 128 and layer.width == 1152) or ((layer.dn.rot_in == 64 or layer.dn.rot_in == 128 or layer.dn.rot_in == 256) and layer.width == 2304));
    const act_rot: ?fq.moe.ActRot = if (act_rot_ok) .{ .ctx = &ar_ctx, .f = fuse.actRotCb } else null;
    if (prefill_u8) |pf| if (p5_opt and mk.fitq_fuse.pre8_u8_ok and pf.dims % 64 == 0 and pf.width % 64 == 0) {
        const t = fq.moe.prompt_tile;
        const nseg: u32 = @intCast(cuda.grouped.maxItems(rows * slots, pf.experts + 1, t));
        try fk.router.route(s, sc.picks_pad, rows * slots, pf.experts + 1, t, sc.plan);
        const xin = fq.moe.inRows(pf, &sc.moe_work);
        if (!xin_ready) try fk.fitq.produce(s, x, pf.dims, pf.dims, pf.gu.rot_in, pf.gu.signs, 0, 0, xin, @intCast(rows), 0);
        const xdn: fq.host.Rows = .{ .xq = sc.moe_work.at(.xdn), .ldx = fq.host.rowPitch(pf.width), .amax = sc.moe_work.at(.amax_dn), .sum = sc.moe_work.at(.sum_dn) };
        const p: fq.moe.PlanArgs = .{ .items = sc.plan.items, .counts = sc.plan.counts, .members = sc.plan.members, .nitems = @intCast(nseg), .slots = @intCast(slots), .experts = @intCast(pf.experts), .tok = sc.moe_work.at(.tok), .sidx = sc.moe_work.at(.sidx) };
        var gu = fq.moe.side(pf.gu, xin, sc.moe_work.at(.hgu), 2 * pf.width, &sc.moe_work, .segs_gu);
        gu.acc = sc.moe_work.at(.ks_acc);
        gu.cnt = sc.moe_work.at(.ks_cnt);
        const dn = fq.moe.side(pf.dn, xdn, sc.moe_work.at(.hdn), pf.dims, &sc.moe_work, .segs_dn);
        try fuse.runMoeTableW3(&mk.fitq_fuse, s, p, gu, dn, sc.seg_prefix, sc.inv_pos);
        try fuse.runPre8U8P5(&mk.fitq_fuse, s, sc.moe_work.at(.segs_gu), nseg, nseg * (fq.host.rows128(pf.gu.n) / 128));
        const call: fq.moe.Call = .{ .x = x, .ldx = pf.dims, .rows = @intCast(rows), .topk = @intCast(topk), .picks = sc.picks_pad, .plan = sc.plan, .y = sc.moe_y, .ldy = pf.dims, .act = .{ .ctx = &act_ctx, .f = runClampedAct }, .act_rot = act_rot, .xin_ready = true, .softcap = if (opt) .{ caps.gate, caps.up } else null };
        try fk.experts.runAct(&fk.fitq, s, pf, &sc.moe_work, call, xdn);
        try fuse.runPre8U8P5(&mk.fitq_fuse, s, sc.moe_work.at(.segs_dn), nseg, nseg * (fq.host.rows128(pf.dn.n) / 128));
        if (fuse_conv == null and opt and pf.dims <= 2304 and pf.dims % 8 == 0) {
            return fuse.runGatherCombineW3(&mk.fitq_fuse, s, sc.picks_pad, sc.wts_pad, sc.inv_pos, sc.moe_work.at(.hdn), pf.dims, out, rows, pf.dims, slots, pf.experts);
        }
        try fk.experts.scatter(s, sc.moe_work.at(.hdn), pf.dims, pf.dims, sc.plan.members, sc.picks_pad, pf.experts, sc.moe_y, pf.dims, @intCast(rows * topk));
        if (fuse_conv) |cc| return fuse.runCombineConvF32(&mk.fitq_fuse, s, sc.picks_pad, sc.wts_pad, sc.moe_y, cc, rows, pf.dims, slots, pf.experts, p5_opt);
        if (opt) return mk.combineSlotsF32Fast(s, sc.picks_pad, sc.wts_pad, sc.moe_y, out, rows, pf.dims, slots, pf.experts);
        return mk.combineSlotsF32(s, sc.picks_pad, sc.wts_pad, sc.moe_y, out, rows, pf.dims, slots, pf.experts);
    };
    const t = fq.moe.capTileForSmem(fq.moe.tileFor(layer, rows, slots), fk.fitq.smem_optin);
    if (!(opt and fq.moe.plansItself(layer, rows, slots))) {
        try fk.router.route(s, sc.picks_pad, rows * slots, layer.experts + 1, t, sc.plan);
    }
    try fk.experts.run(&fk.fitq, s, layer, &sc.moe_work, .{ .x = x, .ldx = layer.dims, .rows = @intCast(rows), .topk = @intCast(topk), .picks = sc.picks_pad, .plan = sc.plan, .y = sc.moe_y, .ldy = layer.dims, .act = .{ .ctx = &act_ctx, .f = runClampedAct }, .act_rot = act_rot, .xin_ready = xin_ready, .softcap = if (opt) .{ caps.gate, caps.up } else null });
    if (fuse_conv) |cc| return fuse.runCombineConvF32(&mk.fitq_fuse, s, sc.picks_pad, sc.wts_pad, sc.moe_y, cc, rows, layer.dims, slots, layer.experts, p5_opt);
    if (opt) return mk.combineSlotsF32Fast(s, sc.picks_pad, sc.wts_pad, sc.moe_y, out, rows, layer.dims, slots, layer.experts);
    try mk.combineSlotsF32(s, sc.picks_pad, sc.wts_pad, sc.moe_y, out, rows, layer.dims, slots, layer.experts);
}

/// Embed `ids[rows]` through FITQ int8row or exact table and embed_norm into BF16 `out[rows][h]`.
pub fn forwardEmbed(fk: *const fq.Kernels, glue: *const ops.Kernels, s: cuda.Stream, emb: Embed, ids: u64, embed_norm: u64, tmp: u64, out: u64, rows: usize, h: usize, eps: f32) !void {
    switch (emb) {
        .exact => |ptr| return ops.embed(glue, s, ids, rows, ptr, embed_norm, out, h, eps),
        .int8row => |ir| {
            try fk.expandRows(s, ir.u8_ptr, ir.scale_ptr, ids, tmp, @intCast(h), @intCast(rows));
            var a: ops.MixArgs = .{ .partial = tmp, .query = 0, .out = out, .n_blocks = 0, .partial_bf16 = 1, .nq = 1, .rows = @intCast(rows), .c = @intCast(h), .eps = eps };
            a.norm = .{ embed_norm, embed_norm, embed_norm };
            return ops.mix(glue, s, a);
        },
    }
}

/// Project Q, K, V, rel, gate for one FITQ layer via pre-planned fitq_dense tables (sink stays exact BF16).
pub fn forwardAttnIn(fk: *const fq.Kernels, glue: *const ops.Kernels, s: cuda.Stream, sc: *const Scratch, layer_idx: usize, l: *const Layer, u_q: u64, u_k: u64, u_v: u64, q_raw: u64, k_raw: u64, v_raw: u64, rel_raw: u64, gate_out: u64, rows: usize, h: usize, q_w: usize, kv_w: usize, rel_w: usize, p3_opt: bool, p4_opt: bool, fed: AttnFed, sink_w: u64, sink_out: u64, sink_j: usize) !bool {
    const lt = sc.layer_tables[layer_idx];
    const r: u32 = @intCast(rows);
    const fuse = @import("loop_fitq_fuse.zig");
    if (fed == .same) {
        try fuse.runSameFed(s, fk, sc, layer_idx, r, p4_opt);
    } else if (fed == .multi) {
        try fuse.runMultiFed(s, fk, &lt.attn_multi.?, sc.dense.once, r, p4_opt);
    } else if (u_q == u_k and u_q == u_v) {
        if (p3_opt and fd.optOn() and !lt.same_single_sign and lt.attn_multi != null) {
            try sc.multi.run(s, fk, &lt.attn_multi.?, .{ u_q, u_q, u_q, u_q }, sc.dense.once, r);
        } else if (lt.attn_same) |idx| try sc.dense.run(s, fk, sc.dense.at(idx), u_q, r);
    } else if (fd.optOn() and lt.attn_multi != null) {
        try sc.multi.run(s, fk, &lt.attn_multi.?, .{ u_q, u_q, u_k, u_v }, sc.dense.once, r);
    } else {
        if (lt.attn_qrg) |idx| try sc.dense.run(s, fk, sc.dense.at(idx), u_q, r);
        if (lt.attn_k) |idx| try sc.dense.run(s, fk, sc.dense.at(idx), u_k, r);
        if (lt.attn_v) |idx| try sc.dense.run(s, fk, sc.dense.at(idx), u_v, r);
    }
    try runExact(glue, s, l.wq, u_q, q_raw, rows, q_w, h);
    var sink_done = false;
    if (p4_opt and rows <= 16 and h == 4608 and !l.wr_full and sink_w != 0 and sink_j > 0 and l.wk == .exact and l.wv == .exact and l.wr == .exact) {
        const wk = l.wk.exact;
        const wv = l.wv.exact;
        const wr = l.wr.exact;
        if ((u_q | u_k | u_v | wk | wv | wr | sink_w) % 16 == 0) {
            try ops.rowdotQuadV576(glue, s, u_k, wk, k_raw, kv_w, u_v, wv, v_raw, kv_w, u_q, wr, rel_raw, rel_w, u_q, sink_w, sink_out, sink_j, rows, h);
            sink_done = true;
        }
    }
    if (!sink_done) {
        try runExact(glue, s, l.wk, u_k, k_raw, rows, kv_w, h);
        try runExact(glue, s, l.wv, u_v, v_raw, rows, kv_w, h);
        if (l.wr_full) {
            try runExact(glue, s, l.wr, u_q, sc.rel_full, rows, sc.wr_full_w, h);
            try ops.sliceColsBf16(glue, s, sc.rel_full, rel_raw, rows, sc.wr_full_w, rel_w, sc.wr_col0);
        } else {
            try runExact(glue, s, l.wr, u_q, rel_raw, rows, rel_w, h);
        }
    }
    try runExact(glue, s, l.gate, u_q, gate_out, rows, q_w, h);
    return sink_done;
}

/// Unembed BF16 `hidden[heads][h]` through FITQ coded or exact head into FP32 `logits[heads][unpadded]` before softcap.
pub fn forwardUnembed(fk: *const fq.Kernels, glue: *const ops.Kernels, lm: *const @import("loop_math_cuda.zig").Kernels, s: cuda.Stream, sc: *const Scratch, unembed: Dense, hidden: u64, logits: u64, heads: usize, vocab: usize, unpadded: usize, h: usize) !void {
    switch (unembed) {
        .exact => |ptr| {
            try ops.rowdot(glue, s, hidden, ptr, logits, heads, unpadded, h, false, false);
            return @import("loop_math_cuda.zig").roundBf16(lm, s, logits, logits, heads * unpadded);
        },
        .coded => {
            try sc.dense.run(s, fk, sc.dense.at(sc.unembed_tbl.?), hidden, @intCast(heads));
            return @import("loop_math_cuda.zig").bf16ToF32Rows(lm, s, sc.logits_bf16, logits, heads, unpadded, vocab);
        },
    }
}

test {
    _ = @import("loop_fitq_test.zig");
    _ = @import("loop_fitq_fuse.zig");
    _ = @import("loop_fitq_prefill.zig");
}
