//! Llama as a cuda_dense recipe: Nanbeige4.3-33B and qualified Llama checkpoints in FITQ 1.0 or BF16.
const std = @import("std");
const cuda = @import("cuda");
const dense = @import("cuda_dense");
const cfg = @import("config.zig");
const wts = @import("cuda_weights.zig");
const kern = @import("cuda_kernels.zig");

const Recipe = @This();
const P = *const dense.Pass(Recipe);

pub const name = "Llama";
pub const model_type = "llama";
pub const formats: []const []const u8 = &.{ "fitq", "bf16" };
pub const default_context: i64 = 131072;

pub const Weights = wts.Weights;
pub const Kernels = kern.Kernels;
pub const Drafter = @import("cuda_dflash2.zig").Drafter;

/// The dense engine geometry of an admitted Llama config.
pub fn geometryOf(c: cfg.Config) dense.Geometry {
    return .{
        .hidden = c.hidden,
        .layers = c.layers,
        .heads = c.heads,
        .kv_heads = c.kv_heads,
        .head_dim = cfg.head_dim,
        .vocab = c.vocab,
        .eps = c.eps,
        .context = c.context,
        .acc = c.qkvWidth(),
        .wide = 2 * c.intermediate,
        .mid = c.intermediate,
        .theta = c.theta,
    };
}

pub fn geometry(a: std.mem.Allocator, io: std.Io, dir: []const u8) !dense.Geometry {
    return geometryOf(try cfg.Config.read(a, io, dir));
}

pub fn load(gpa: std.mem.Allocator, io: std.Io, d: *const cuda.Driver, s: cuda.Stream, dir: []const u8) !Weights {
    return wts.load(gpa, io, d, s, dir);
}

pub fn weightBytes(a: std.mem.Allocator, io: std.Io, dir: []const u8) !u64 {
    return wts.weightBytes(a, io, dir);
}

fn fuseOn() bool {
    return @import("sys").environment.read(bool, "TF_FITQ_LLAMA_FUSE", true) catch true;
}

/// Run a pre-produced launch, promoting 512..1023-row prefill chunks to promptOnce when wave count drops.
fn runFedOrOnce(p: P, kit: *const cuda.fitq_dense.Kit, launch: *const cuda.fitq_dense.Launch, outs: []const u64, rows: u32) !void {
    const can_once = p.own.fitq.promptFits() or (cuda.fitq_dense.p4On() and p.own.fitq.promptCompactFits());
    if (rows >= 512 and rows < cuda.fitq_dense.once_rows and can_once and launch.blocks >= 56) {
        if (kit.once) |tab| if (cuda.fitq.host.onceBytes(launch.blocks, launch.k_most) <= tab.len) {
            var segs: [cuda.fitq.host.seg_tab]cuda.fitq.Seg = undefined;
            const base = kit.tabs.items[launch.tab][0..launch.nseg];
            for (base, 0..) |sg, i| {
                segs[i] = sg;
                segs[i].out = outs[launch.member_idx[i]];
            }
            try cuda.copy_source.enqueue(kit.d, launch.segs_dev, std.mem.sliceAsBytes(segs[0..launch.nseg]), p.s);
            return p.own.fitq.promptOnce(p.s, launch.code, launch.segs_dev, launch.nseg, launch.blocks, rows, tab.ptr, launch.k_most);
        };
    }
    try kit.runFed(p.s, &p.own.fitq, launch, outs, null, rows);
}

fn projectDense(p: P, d: wts.Dense, tab: ?usize, x: u64, out: u64, rows: usize) !void {
    switch (d) {
        .exact => |w| {
            if (p.k.lane.partBytes(rows, w) > p.m.part_bytes) return error.LanePartTooSmall;
            try p.k.lane.matmul(p.s, x, w.k, rows, w, out, p.m.s.part);
        },
        .coded => {
            const kit = if (p.w.fitq_kit) |*k| k else return error.MissingFitqScratch;
            const idx = tab orelse return error.MissingFitqScratch;
            const t = kit.at(idx);
            const r32: u32 = @intCast(rows);
            if (fuseOn() and cuda.fitq_dense.optOn() and r32 >= 512 and r32 < cuda.fitq_dense.once_rows and t.count == 1 and t.l[0].produce) {
                const l = &t.l[0];
                try p.own.fitq.produce(p.s, x, l.k, l.k, l.rot_in, l.isign, 0, 0, kit.x, r32, kit.rot_spread);
                return runFedOrOnce(p, kit, l, &.{out}, r32);
            }
            try kit.runInto(p.s, &p.own.fitq, t, x, &.{out}, null, r32);
        },
    }
}

fn runWave(p: P, wp: wts.WavePlan, outs: []const u64, rows: u32) !void {
    var segs: [cuda.fitq.host.seg_tab]cuda.fitq.Seg = undefined;
    for (0..wp.nseg) |i| {
        segs[i] = wp.segs[i];
        segs[i].out = outs[wp.member_idx[i]];
    }
    const use_u4v = if (cuda.fitq_dense.p4On())
        wp.code.fq10() and rows <= 4
    else
        ((wp.code == .t4 or wp.code == .t3p5) and rows <= 8) or (wp.code.fq10() and rows <= 4);
    if (wp.has_vsum and use_u4v) {
        if (wp.code == .t3p5 and rows > 4 and wp.nseg == 1 and segs[0].n128 == 7168 and segs[0].nks == 5) {
            _ = cuda.fitq.plan(segs[0..1], p.own.fitq.sms, 6);
        }
        return p.own.fitq.decode4(p.s, wp.code, segs[0..wp.nseg], rows, wp.vs[0..wp.nseg]);
    }
    try p.own.fitq.decode(p.s, wp.code, segs[0..wp.nseg], rows);
}

/// Try fused exact-rounding RMSNorm + RHT(1024, E=32) + launch (wave-matched on decode); returns true if run.
fn tryNormProject(p: P, r: ?u64, ln: u64, tab: ?usize, wave: ?wts.WavePlan, outs: []const u64) !bool {
    if (!fuseOn() or !cuda.fitq_dense.optOn()) return false;
    const kit = if (p.w.fitq_kit) |*k| k else return false;
    const t = kit.at(tab orelse return false);
    const d: u32 = @intCast(p.g.hidden);
    if (d > 8192 or d % 1024 != 0) return false;
    const launch = t.fedLaunch(d, 1024) orelse return false;
    const x = p.m.s;
    const rows: u32 = @intCast(p.rows);
    try p.own.normRot1024(p.s, x.h, r orelse 0, ln, p.g.eps, d, launch.isign, kit.x, rows);
    if (wave) |wp| if (rows <= wp.max_rows) {
        try runWave(p, wp, outs, rows);
        return true;
    };
    try runFedOrOnce(p, kit, &launch, outs, rows);
    return true;
}

/// Try wave-matched decode + spread RHT(1024) producer for o_proj; returns true if run.
fn tryOProject(p: P, in: u64, out: u64, tab: ?usize, wave: ?wts.WavePlan) !bool {
    if (!fuseOn() or !cuda.fitq_dense.optOn()) return false;
    const rows: u32 = @intCast(p.rows);
    const wp = wave orelse return false;
    if (rows > wp.max_rows or p.w.spread_scr == 0) return false;
    const kit = if (p.w.fitq_kit) |*k| k else return false;
    const t = kit.at(tab orelse return false);
    const d: u32 = @intCast(p.g.qWidth());
    if (d % 1024 != 0 or d / 1024 > 32) return false;
    const launch = t.fedLaunch(d, 1024) orelse return false;
    try p.own.rotSpread1024(p.s, in, d, launch.isign, kit.x, rows, p.w.spread_scr);
    try runWave(p, wp, &.{out}, rows);
    return true;
}

/// Try fused exact-rounding SwiGLU + RHT(512) + down_proj (wave-matched on decode); returns true if run.
fn trySwigluDown(p: P, gate: u64, up: u64, tab: ?usize, wave: ?wts.WavePlan) !bool {
    if (!fuseOn() or !cuda.fitq_dense.optOn()) return false;
    const kit = if (p.w.fitq_kit) |*k| k else return false;
    const t = kit.at(tab orelse return false);
    const d: u32 = @intCast(p.g.mid);
    if (d > 32768 or d % 512 != 0) return false;
    const launch = t.fedLaunch(d, 512) orelse return false;
    const x = p.m.s;
    const rows: u32 = @intCast(p.rows);
    try p.own.swigluRot512(p.s, gate, up, d, launch.isign, kit.x, rows, p.w.spread_scr);
    if (wave) |wp| if (rows <= wp.max_rows) {
        try runWave(p, wp, &.{x.r}, rows);
        return true;
    };
    try runFedOrOnce(p, kit, &launch, &.{x.r}, rows);
    return true;
}

pub fn embed(p: P) !void {
    switch (p.w.embed) {
        .exact => |ptr| try p.k.embed.bf16(p.s, p.m.s.ids, ptr, p.m.s.h, p.rows, p.g.hidden),
        .int8row => |ir| try p.k.embed.int8RowCopies(p.s, p.m.s.ids, ir.u8_ptr, ir.scale_ptr, p.m.s.h, p.rows, p.g.hidden, 1),
    }
}

/// One Llama layer: RMS, Q/K/V projections, RoPE, paged GQA attention, O, RMS, SwiGLU MLP.
pub fn layer(p: P, i: usize) !void {
    const x = p.m.s;
    const l = p.w.layers[i];
    const qw = p.g.qWidth();
    const kvw = p.g.kvWidth();
    const mid = p.g.mid;
    const q_raw = x.wide;
    const k_raw = q_raw + p.rows * qw * 2;
    const v_raw = k_raw + p.rows * kvw * 2;
    if (!try tryNormProject(p, if (i == 0) null else x.r, l.ln1, l.qkv_tab, l.qkv_wave, &.{ q_raw, k_raw, v_raw })) {
        try p.norm(if (i == 0) null else x.r, l.ln1);
        if (l.qkv_tab) |idx| {
            const kit = if (p.w.fitq_kit) |*k| k else return error.MissingFitqScratch;
            try kit.runInto(p.s, &p.own.fitq, kit.at(idx), x.x, &.{ q_raw, k_raw, v_raw }, null, @intCast(p.rows));
        } else {
            try projectDense(p, l.q, l.q_tab, x.x, q_raw, p.rows);
            try projectDense(p, l.k, l.k_tab, x.x, k_raw, p.rows);
            try projectDense(p, l.v, l.v_tab, x.x, v_raw, p.rows);
        }
    }
    if (i > 0) try p.tapLayer(i - 1, x.h);
    const dim: i64 = @intCast(p.g.head_dim);
    const src: cuda.qk_rows.Src = .{ .q = q_raw, .q_ld = @intCast(qw), .q_hs = dim, .k = k_raw, .k_ld = @intCast(kvw), .k_hs = dim, .v = v_raw, .v_ld = @intCast(kvw), .v_hs = dim };
    const hs: cuda.qk_rows.Heads = .{ .h = p.g.heads, .hk = p.g.kv_heads, .dim = p.g.head_dim };
    try p.own.qk.rowsFrom(p.s, src, hs, .{ .inv = p.m.inv, .rot = p.g.head_dim }, x.pos, null, .{ .q = x.q, .k = x.kv, .v = x.kv + kvw * 2, .kv_ld = 2 * kvw, .kv_hs = p.g.head_dim }, p.rows);
    try p.attend(i, x.q, x.kv, x.y);
    if (!try tryOProject(p, x.y, x.r, l.o_tab, l.o_wave)) try projectDense(p, l.o, l.o_tab, x.y, x.r, p.rows);
    const gate = x.wide;
    const up = gate + p.rows * mid * 2;
    if (!try tryNormProject(p, x.r, l.ln2, l.gu_tab, l.gu_wave, &.{ gate, up })) {
        try p.norm(x.r, l.ln2);
        if (l.gu_tab) |idx| {
            const kit = if (p.w.fitq_kit) |*k| k else return error.MissingFitqScratch;
            try kit.runInto(p.s, &p.own.fitq, kit.at(idx), x.x, &.{ gate, up }, null, @intCast(p.rows));
        } else {
            try projectDense(p, l.gate, l.gate_tab, x.x, gate, p.rows);
            try projectDense(p, l.up, l.up_tab, x.x, up, p.rows);
        }
    }
    if (!try trySwigluDown(p, gate, up, l.down_tab, l.down_wave)) {
        try p.own.act.swiglu(p.s, gate, mid, up, mid, x.y, null, p.rows, mid);
        try projectDense(p, l.down, l.down_tab, x.y, x.r, p.rows);
    }
}

pub fn final(p: P) !void {
    try p.norm(p.m.s.r, p.w.norm);
    try p.tapLayer(p.g.layers - 1, p.m.s.h);
}

pub fn head(w: *const Weights) cuda.qmmf.Weight {
    return switch (w.head) {
        .exact => |exact| exact,
        .coded => cuda.modelopt.bf16Weight(0, w.config.vocab, w.config.hidden),
    };
}

pub fn projectHead(p: P, head0: usize, heads: usize) !void {
    try projectDense(p, p.w.head, p.w.head_tab, p.m.s.x + head0 * p.g.hidden * 2, p.m.s.logits, heads);
}

pub fn explain(err: anyerror) ?[]const u8 {
    return switch (err) {
        error.UnqualifiedLlamaCheckpoint => "this llama checkpoint's geometry is not a qualified Nanbeige/Llama release",
        error.UnsupportedLlamaPrecision => "Llama on CUDA serves FITQ 1.0 (model.fitq) or BF16 safetensors checkpoints",
        error.UnexpectedLlamaTensor => "this Llama checkpoint's tensors do not match the expected FITQ 1.0 or BF16 layout",
        else => null,
    };
}
