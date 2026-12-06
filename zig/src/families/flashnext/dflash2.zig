//! incoai's DFlash2 drafter for Flash Next on Metal: its weights, scratch, the target's taps and its context ring.
const std = @import("std");
const mtl = @import("metal");
const ks = @import("kernel_sources");
const st = @import("../../core/safetensors.zig");
const fz = @import("replay.zig");
const cfg = @import("dflash2_config.zig");
const q4 = @import("dflash2_q4.zig");
pub const Config = cfg.Config;
pub const encode = @import("dflash2_encode.zig");
const Buf = fz.Buf;
const Run = fz.Run;
const D = fz.D;
const MAXR = fz.MAXR;
const VOCAB = fz.VOCAB;

/// Rows a block drafts over: the pending token and seven mask rows.
pub const BLOCK = 8;
/// Key and value ring rows a layer holds: a window of context and the block, whole 128-row blocks.
pub const RING = 2176;
/// The prompt's last rows whose taps a reply's first block can read (a window less its own row).
pub const PRE = 2048;
/// Rows one projection takes at once (the prompt's taps go through in runs of these).
pub const CHUNK = 32;
/// Chunks of 2048 logits a row's first top-k pass reads.
pub const CHUNKS = (VOCAB + 2047) / 2048;

comptime {
    std.debug.assert(D == (Config{}).hidden and VOCAB == (Config{}).vocab and BLOCK == (Config{}).block);
    std.debug.assert(RING >= (Config{}).window + BLOCK and CHUNKS * 16 <= 2048);
}

/// A projection's weights: bf16 [n][k], or 4-bit codes [n][k / 8] with a bf16 scale and bias every 64 inputs.
pub const Linear = struct { w: Buf, s: Buf = undefined, b: Buf = undefined, n: u32, k: u32, q4: bool = false };
pub const Conv = struct { proj: Linear, base: Buf };
pub const Layer = struct {
    in_norm: Buf,
    post_norm: Buf,
    q: Linear,
    k: Linear,
    v: Linear,
    o: Linear,
    q_norm: Buf,
    k_norm: Buf,
    gate: Linear,
    up: Linear,
    down: Linear,
    attn_conv: Conv,
    mlp_conv: Conv,
    keys: Buf, // the context ring: [RING][kv heads][128] bf16, a position at its slot position % RING
    vals: Buf,
};

pub const Kernel = enum { tap, linear8, linear32, linear8f, q4_8, q4_32, norm, conv, qk, attn, swiglu, ids, topk, walk };

/// Where the target's passes write the drafter's taps: a decode window's rows, or a prompt's last rows from `lo`.
pub const Taps = struct {
    pipe: mtl.Pipeline,
    win: Buf, // [MAXR][taps x D]: the window's rows in order
    pre: Buf, // [PRE][taps x D]: prompt position lo + i at row i
    lo: usize = 0,

    const Args = extern struct { rows: u32, width: u32, slot: u32, taps: u32, cap: u32, shift: i32 };

    /// At the start of target layer `i`: the streams `h` after layer i - 1 when the drafter reads it. `pos`: a
    pub fn at(t: *const Taps, r: *Run, h: Buf, rows: usize, i: usize, pos: ?usize) void {
        if (i == 0 or rows == 0) return;
        const slot = std.mem.indexOfScalar(u32, &cfg.taps, @intCast(i - 1)) orelse return;
        var a: Args = .{ .rows = @intCast(rows), .width = D, .slot = @intCast(slot), .taps = cfg.taps.len, .cap = MAXR, .shift = 0 };
        var out = t.win;
        if (pos) |p| {
            if (p + rows <= t.lo or p >= t.lo + PRE) return;
            a.cap = PRE;
            a.shift = @intCast(@as(i64, @intCast(p)) - @as(i64, @intCast(t.lo)));
            out = t.pre;
        }
        r.enc.setPipeline(t.pipe);
        r.enc.setBuffer(h.b, h.off, 0);
        r.enc.setValue(a, 1);
        r.enc.setBuffer(out.b, out.off, 2);
        r.enc.dispatchThreads(mtl.Size.of(D, rows, 1), mtl.Size.of(256, 1, 1));
        if (!r.serial) r.enc.barrier();
    }
};

/// The drafter's scratch; block rows unless noted.
pub const Scratch = struct {
    ids: Buf,
    h: [2]Buf, // the residual, two buffers a layer's two sublayers alternate
    xn: Buf,
    xc: Buf,
    dyn: Buf,
    q: Buf,
    qr: Buf,
    kr: Buf, // CHUNK rows: an absorb's keys too
    vr: Buf,
    attn: Buf,
    ob: Buf,
    g: Buf,
    u: Buf,
    act: Buf,
    fin: Buf, // the mask rows normed: the head's and the selector's input
    logits: Buf,
    proj: Buf,
    tv: Buf,
    ti: Buf,
    uv: Buf,
    ui: Buf,
    fcx: Buf, // CHUNK rows: an absorb's fused taps, then normed
    hn: Buf,
};

pub const Drafter = struct {
    gpa: std.mem.Allocator,
    r: *Run,
    c: Config,
    pipes: [@typeInfo(Kernel).@"enum".field_names.len]mtl.Pipeline,
    fc: Linear,
    hidden_norm: Buf,
    norm: Buf,
    hproj: Linear,
    pred: Buf,
    succ: Buf,
    layers: [5]Layer,
    s: Scratch,
    taps: Taps,
    begin: u32 = 0, // the first position this reply's context holds
    bytes: usize = 0, // device bytes the drafter holds

    pub fn pipe(d: *const Drafter, k: Kernel) mtl.Pipeline {
        return d.pipes[@backingInt(k)];
    }

    /// The drafter in `dir` (config.json, model.safetensors) on the target's device; `bits` 0 keeps its bf16
    pub fn load(gpa: std.mem.Allocator, io: std.Io, r: *Run, dir: []const u8, bits: u8) !*Drafter {
        if (bits != 0 and bits != 4) return error.FlashNextDFlash2Bits;
        const c = try readConfig(gpa, io, dir);
        const path = try std.fs.path.join(gpa, &.{ dir, "model.safetensors" });
        defer gpa.free(path);
        var file = try st.File.open(gpa, io, path);
        defer file.closeCopied(io);
        const d = try gpa.create(Drafter);
        errdefer gpa.destroy(d);
        d.* = .{ .gpa = gpa, .r = r, .c = c, .pipes = undefined, .fc = undefined, .hidden_norm = undefined, .norm = undefined, .hproj = undefined, .pred = undefined, .succ = undefined, .layers = undefined, .s = undefined, .taps = undefined };
        const held0 = r.device.allocated();
        var w: Weights = .{ .r = r, .f = &file, .q4 = bits == 4 };
        const h: usize = c.hidden;
        const dyn: usize = 4 * (h / c.group);
        d.fc = try w.linear("fc.weight", h, c.tapWidth());
        d.hidden_norm = try w.vector("hidden_norm.weight", &.{h});
        d.norm = try w.vector("norm.weight", &.{h});
        w.q4 = false; // the selector's projection and codebooks as published
        d.hproj = try w.linear("candidate_selector.hidden_projection.weight", c.rank, h);
        d.pred = try w.vector("candidate_selector.predecessor_codebook", &.{ c.vocab, c.rank });
        d.succ = try w.vector("candidate_selector.successor_codebook", &.{ c.vocab, c.rank });
        w.q4 = bits == 4;
        const qw: usize = c.heads * c.head_dim;
        const kvw: usize = c.kv_heads * c.head_dim;
        for (&d.layers, 0..) |*l, i| {
            var nb: [96]u8 = undefined;
            const n = struct {
                fn of(out: []u8, layer: usize, suffix: []const u8) ![]const u8 {
                    return std.fmt.bufPrint(out, "layers.{d}.{s}", .{ layer, suffix });
                }
            }.of;
            l.* = .{
                .in_norm = try w.vector(try n(&nb, i, "input_layernorm.weight"), &.{h}),
                .post_norm = try w.vector(try n(&nb, i, "post_attention_layernorm.weight"), &.{h}),
                .q = try w.linear(try n(&nb, i, "self_attn.q_proj.weight"), qw, h),
                .k = try w.linear(try n(&nb, i, "self_attn.k_proj.weight"), kvw, h),
                .v = try w.linear(try n(&nb, i, "self_attn.v_proj.weight"), kvw, h),
                .o = try w.linear(try n(&nb, i, "self_attn.o_proj.weight"), h, qw),
                .q_norm = try w.vector(try n(&nb, i, "self_attn.q_norm.weight"), &.{c.head_dim}),
                .k_norm = try w.vector(try n(&nb, i, "self_attn.k_norm.weight"), &.{c.head_dim}),
                .gate = try w.linear(try n(&nb, i, "mlp.gate_proj.weight"), c.intermediate, h),
                .up = try w.linear(try n(&nb, i, "mlp.up_proj.weight"), c.intermediate, h),
                .down = try w.linear(try n(&nb, i, "mlp.down_proj.weight"), h, c.intermediate),
                .attn_conv = .{ .proj = try w.linear(try n(&nb, i, "attention_conv.kernel_projection.weight"), dyn, h), .base = try w.vector(try n(&nb, i, "attention_conv.base_kernel"), &.{ 2, 2, h }) },
                .mlp_conv = .{ .proj = try w.linear(try n(&nb, i, "mlp_conv.kernel_projection.weight"), dyn, h), .base = try w.vector(try n(&nb, i, "mlp_conv.base_kernel"), &.{ 2, 2, h }) },
                .keys = try buf(r, RING * kvw * 2),
                .vals = try buf(r, RING * kvw * 2),
            };
        }
        if (w.seen != file.names.count()) return error.FlashNextDFlash2Tensors; // a tensor this port does not read
        const lib = try r.ownResource(try mtl.Library.fromSource(r.device, ks.flashnext_dflash2, mtl.CompileOptions.mlx()));
        inline for (@typeInfo(Kernel).@"enum".field_names, 0..) |name, i| d.pipes[i] = try r.ownResource(try mtl.Pipeline.init(r.device, lib, "df_" ++ name, false));
        const ffn: usize = c.intermediate;
        const tw: usize = c.tapWidth();
        d.s = .{
            .ids = try buf(r, BLOCK * 4),
            .h = .{ try buf(r, BLOCK * h * 2), try buf(r, BLOCK * h * 2) },
            .xn = try buf(r, BLOCK * h * 2),
            .xc = try buf(r, BLOCK * h * 2),
            .dyn = try buf(r, BLOCK * dyn * 2),
            .q = try buf(r, BLOCK * qw * 2),
            .qr = try buf(r, BLOCK * qw * 2),
            .kr = try buf(r, CHUNK * kvw * 2),
            .vr = try buf(r, CHUNK * kvw * 2),
            .attn = try buf(r, BLOCK * qw * 2),
            .ob = try buf(r, BLOCK * h * 2),
            .g = try buf(r, BLOCK * ffn * 2),
            .u = try buf(r, BLOCK * ffn * 2),
            .act = try buf(r, BLOCK * ffn * 2),
            .fin = try buf(r, BLOCK * h * 2),
            .logits = try buf(r, BLOCK * VOCAB * 2),
            .proj = try buf(r, BLOCK * c.rank * 4), // fp32
            .tv = try buf(r, BLOCK * CHUNKS * c.topk * 4),
            .ti = try buf(r, BLOCK * CHUNKS * c.topk * 4),
            .uv = try buf(r, BLOCK * c.topk * 4),
            .ui = try buf(r, BLOCK * c.topk * 4),
            .fcx = try buf(r, CHUNK * h * 2),
            .hn = try buf(r, CHUNK * h * 2),
        };
        d.taps = .{ .pipe = d.pipe(.tap), .win = try buf(r, MAXR * tw * 2), .pre = try buf(r, PRE * tw * 2) };
        d.bytes = r.device.allocated() - held0;
        std.log.info("flash next: DFlash2 drafter from {s} ({s}, {d} MiB on the device)", .{ dir, if (bits == 4) "4-bit projections" else "bf16", d.bytes >> 20 });
        return d;
    }

    /// The struct alone: its buffers and pipelines belong to the target's Run, which frees them.
    pub fn deinit(d: *Drafter) void {
        d.gpa.destroy(d);
    }

    /// A reply's prompt from `from` to `end`: its passes keep the taps of the rows the first block can read.
    pub fn promptBegin(d: *Drafter, from: usize, end: usize) void {
        d.taps.lo = @max(from, end -| (d.c.window - 1));
    }
};

/// --drafter's directory and --drafter-bits (0: its bf16 weights, 4: its projections quantized at load).
pub const Open = struct { dir: []const u8, bits: u8 };

/// The drafter in `o` loaded onto `eng`'s device for its replies' rounds; `why` names a refusal or load failure.
pub fn attach(gpa: std.mem.Allocator, io: std.Io, eng: *@import("engine.zig").Engine, o: Open, a: std.mem.Allocator, why: *[]const u8) !void {
    if (eng.r.tp != null) {
        why.* = "--drafter drafts on one Mac: serve Flash Next without --speed-up, or without --drafter";
        return error.DrafterOnPair;
    }
    eng.df = Drafter.load(gpa, io, eng.r, o.dir, o.bits) catch |err| {
        why.* = try std.fmt.allocPrint(a, "the DFlash2 drafter in {s} cannot load for Flash Next ({s})", .{ o.dir, @errorName(err) });
        return err;
    };
}

fn buf(r: *Run, n: usize) !Buf {
    return .{ .b = try r.buffer(n) };
}

fn readConfig(gpa: std.mem.Allocator, io: std.Io, dir: []const u8) !Config {
    const path = try std.fs.path.join(gpa, &.{ dir, "config.json" });
    defer gpa.free(path);
    const text = try std.Io.Dir.cwd().readFileAlloc(io, path, gpa, .limited(1 << 20));
    defer gpa.free(text);
    return cfg.parse(gpa, text);
}

/// The checkpoint's tensors copied (or quantized) into device buffers the target's Run holds.
const Weights = struct {
    r: *Run,
    f: *const st.File,
    q4: bool,
    seen: usize = 0,

    fn get(w: *Weights, name: []const u8, shape: []const usize) !st.Tensor {
        const t = w.f.get(name) orelse {
            std.log.err("flash next DFlash2: no tensor {s}", .{name});
            return error.FlashNextDFlash2Tensors;
        };
        if (!t.is(.bf16, shape)) {
            std.log.err("flash next DFlash2: {s} is not bf16 {any}", .{ name, shape });
            return error.FlashNextDFlash2Tensors;
        }
        w.seen += 1;
        return t;
    }

    fn vector(w: *Weights, name: []const u8, shape: []const usize) !Buf {
        const t = try w.get(name, shape);
        const b = try buf(w.r, t.bytes.len);
        @memcpy(b.b.contents()[0..t.bytes.len], t.bytes);
        return b;
    }

    fn linear(w: *Weights, name: []const u8, n: usize, k: usize) !Linear {
        if (!w.q4) {
            const b = try w.vector(name, &.{ n, k });
            return .{ .w = b, .n = @intCast(n), .k = @intCast(k) };
        }
        const t = try w.get(name, &.{ n, k });
        if (k % 64 != 0) return error.FlashNextDFlash2Tensors;
        const groups = k / 64;
        const l: Linear = .{ .w = try buf(w.r, n * k / 2), .s = try buf(w.r, n * groups * 2), .b = try buf(w.r, n * groups * 2), .n = @intCast(n), .k = @intCast(k), .q4 = true };
        const src: []align(1) const u16 = std.mem.bytesAsSlice(u16, t.bytes);
        q4.quantize(src, n, k, l.w.b.slice(u32, n * k / 8), l.s.b.slice(u16, n * groups), l.b.b.slice(u16, n * groups));
        return l;
    }
};
