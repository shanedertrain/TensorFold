//! CUDA FITQ 1.0 drafter loader (plain8/t6/t5/t4) for Inkling-2 DSpark (Mini & Small).
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const dspark = @import("dspark.zig");
const dfw = @import("dflash2_weights.zig");

const fq = cuda.fitq;
const fd = fq.dense;
const DeviceBuffer = cuda.DeviceBuffer;
const FitqLin = dfw.FitqLin;

pub fn isFitqDir(io: std.Io, dir: []const u8) !bool {
    return core.fitq.present(io, dir);
}

fn allowedCode(r: *const core.fitq.Record) !fq.Code {
    return switch (r.kind) {
        .plain8 => .plain8,
        .@"packed" => blk: {
            const c = fq.Code.parse(@tagName(r.code orelse return error.DrafterCodeUnexpected)) orelse return error.DrafterCodeUnexpected;
            switch (c) {
                .t6, .t5, .t4 => break :blk c,
                else => return error.DrafterCodeUnexpected,
            }
        },
        else => error.DrafterCodeUnexpected,
    };
}

const Uploader = struct {
    gpa: std.mem.Allocator,
    d: *const cuda.Driver,
    s: cuda.Stream,
    fk: *const fq.Kernels,
    f: *const core.fitq.File,
    buffers: *std.ArrayList(DeviceBuffer),
    stage: ?DeviceBuffer = null,
    ones: ?DeviceBuffer = null,
    signs: std.StringHashMapUnmanaged(u64) = .empty,
    code_seen: ?fq.Code = null,

    fn deinit(u: *Uploader) void {
        if (u.ones) |*b| b.free();
        if (u.stage) |*b| b.free();
        u.signs.deinit(u.gpa);
    }

    fn allocBuf(u: *Uploader, len: usize) !u64 {
        var b = try DeviceBuffer.alloc(u.d, @max(len, 256));
        errdefer b.free();
        try u.buffers.append(u.gpa, b);
        return b.ptr;
    }

    fn uploadBytes(u: *Uploader, bytes: []const u8) !u64 {
        var b = try DeviceBuffer.alloc(u.d, @max(bytes.len, 256));
        errdefer b.free();
        if (bytes.len > 0) try b.upload(0, bytes);
        try u.buffers.append(u.gpa, b);
        return b.ptr;
    }

    fn tensorBytes(u: *Uploader, name: []const u8, dims: []const usize) ![]const u8 {
        const r = try u.f.index.lookup(name, null) orelse {
            std.log.err("inkling2 dspark fitq: missing tensor {s}", .{name});
            return error.DrafterTensorMissing;
        };
        const t = r.tensor() orelse return error.DSparkTensorShape;
        if (t.dtype != .bf16 or r.rank != dims.len) return error.DSparkTensorShape;
        for (dims, 0..) |n, i| if (r.shape[i] != n) return error.DSparkTensorShape;
        return t.bytes;
    }

    fn raw(u: *Uploader, name: []const u8, dims: []const usize) !u64 {
        return u.uploadBytes(try u.tensorBytes(name, dims));
    }

    fn tensorBytesF32(u: *Uploader, name: []const u8, dims: []const usize) ![]const u8 {
        const r = try u.f.index.lookup(name, null) orelse {
            std.log.err("inkling2 dspark fitq: missing f32 tensor {s}", .{name});
            return error.DrafterTensorMissing;
        };
        const t = r.tensor() orelse return error.DSparkTensorShape;
        if (t.dtype != .f32 or r.rank != dims.len) return error.DSparkTensorShape;
        for (dims, 0..) |n, i| if (r.shape[i] != n) return error.DSparkTensorShape;
        return t.bytes;
    }

    fn packBf16Mat(u: *Uploader, name: []const u8, n: usize, k: usize) !cuda.qmmf.Weight {
        const bytes = try u.tensorBytes(name, &.{ n, k });
        const src = try u.gpa.alloc(u16, n * k);
        defer u.gpa.free(src);
        @memcpy(std.mem.sliceAsBytes(src), bytes);
        const dest = try u.gpa.alloc(u16, cuda.modelopt.padded(n) * k);
        defer u.gpa.free(dest);
        cuda.qmmf.packBf16(dest, src, n, k);
        return cuda.modelopt.bf16Weight(try u.uploadBytes(std.mem.sliceAsBytes(dest)), n, k);
    }

    fn packBf16Joined2(u: *Uploader, name_a: []const u8, na: usize, name_b: []const u8, nb: usize, k: usize) !cuda.qmmf.Weight {
        const ba = try u.tensorBytes(name_a, &.{ na, k });
        const bb = try u.tensorBytes(name_b, &.{ nb, k });
        const n = na + nb;
        const src = try u.gpa.alloc(u16, n * k);
        defer u.gpa.free(src);
        @memcpy(std.mem.sliceAsBytes(src[0 .. na * k]), ba);
        @memcpy(std.mem.sliceAsBytes(src[na * k ..][0 .. nb * k]), bb);
        const dest = try u.gpa.alloc(u16, cuda.modelopt.padded(n) * k);
        defer u.gpa.free(dest);
        cuda.qmmf.packBf16(dest, src, n, k);
        return cuda.modelopt.bf16Weight(try u.uploadBytes(std.mem.sliceAsBytes(dest)), n, k);
    }

    fn uploadSign(u: *Uploader, name: []const u8, k: usize, rot_in: usize) !u64 {
        if (u.signs.get(name)) |ptr| return ptr;
        const sr = try u.f.index.lookup(name, null) orelse return error.DrafterTensorMissing;
        if (sr.kind != .signs or sr.n != k or sr.block != rot_in) return error.DSparkTensorShape;
        const ptr = try u.uploadBytes(sr.parts.bits);
        try u.signs.put(u.gpa, name, ptr);
        return ptr;
    }

    fn matrix(u: *Uploader, name: []const u8, n: usize, k: usize) !fd.Mat {
        const r = try u.f.index.lookup(name, null) orelse {
            std.log.err("inkling2 dspark fitq: missing matrix {s}", .{name});
            return error.DrafterTensorMissing;
        };
        if (r.rank != 2 or r.shape[0] != n or r.shape[1] != k) return error.DSparkTensorShape;
        const code = try allowedCode(r);
        if (!std.math.isPowerOfTwo(r.rot_in) or r.rot_in > fq.host.max_rot_in or k % r.rot_in != 0) return error.DSparkTensorShape;
        if (!std.math.isPowerOfTwo(r.rot_out) or r.rot_out > fq.host.max_rot_out or n % r.rot_out != 0) return error.DSparkTensorShape;
        if (u.code_seen == null) u.code_seen = code;
        const src = if (r.kind == .plain8) r.parts.u8 else r.parts.streams;
        const need = try fq.layout(code, @intCast(n), @intCast(k));
        if (u.stage == null or u.stage.?.len < src.len) {
            if (u.stage) |*old| old.free();
            u.stage = try DeviceBuffer.alloc(u.d, @max(src.len, 256));
        }
        try u.stage.?.upload(0, src);
        const w_ptr = try u.allocBuf(need);
        try u.fk.repack(u.s, code, u.stage.?.ptr, @intCast(n), @intCast(k), w_ptr);
        try u.s.synchronize();
        const srow_ptr = try u.uploadBytes(r.parts.s_row);
        const osign_ptr: u64 = if (r.rot_out > 1) try u.uploadBytes(r.parts.out_signs) else 0;
        const isign_ptr: u64 = if (r.sign_in) |sn| try u.uploadSign(sn, k, r.rot_in) else blk: {
            if (r.rot_in > 1) return error.DSparkTensorShape;
            break :blk 0;
        };
        var m: fq.Matrix = .{
            .code = code,
            .n = @intCast(n),
            .k = @intCast(k),
            .w = w_ptr,
            .srow = srow_ptr,
            .osign = osign_ptr,
            .unit = if (r.kind == .@"packed") r.unit else 1.0,
            .rot_in = @intCast(r.rot_in),
            .rot_out = @intCast(r.rot_out),
        };
        if (code.hasVsum()) {
            const pitch = fq.rowPitch(@intCast(k));
            if (u.ones == null or u.ones.?.len < pitch) {
                if (u.ones) |*old| old.free();
                u.ones = try DeviceBuffer.alloc(u.d, @max(pitch, 256));
                try u.ones.?.fill8(1, u.s.handle);
            }
            const vsum_ptr = try u.allocBuf(fq.host.rows128(@intCast(n)) * 4);
            try fd.rowSumsInto(u.s, u.fk, u.ones.?.ptr, m, vsum_ptr);
            try u.s.synchronize();
            m.vsum = vsum_ptr;
        }
        return .{ .m = m, .isign = isign_ptr };
    }
};

fn singleLin(mat: fd.Mat, n: usize) dspark.Linear {
    var fl: FitqLin = .{};
    fl.add(mat, 0, @intCast(n));
    return .{ .fitq = fl };
}

pub fn loadFitq(
    gpa: std.mem.Allocator,
    io: std.Io,
    d: *const cuda.Driver,
    s: cuda.Stream,
    fk: *const fq.Kernels,
    g: dspark.Geometry,
    dir: []const u8,
    target: ?core.fitq.Target,
) !dspark.Weights {
    var f = try core.fitq.File.open(gpa, io, dir, .{ .records = .home });
    defer f.close(io);
    if (f.partial != null) return error.DrafterFitqPartial;
    if (target) |want| {
        var why: core.fitq.Why = .{};
        core.fitq.pairDrafter(&f, want, &why) catch |err| {
            const msg = why.text();
            // NVFP4 vs MXFP8 source checkpoints differ only in quantization_config (hence config_sha256)
            // while sharing identical model_type and architecture; allow generic drafters if not weights-pinned.
            const has_pin = if (f.root.get("meta")) |m| if (m.get("drafter")) |dr| if (dr.get("target")) |t| t.get("weights_sha256") != null else false else false else false;
            if (err == error.DrafterTargetMismatch and !has_pin and std.mem.startsWith(u8, msg, "meta.drafter.target.config_sha256:")) {
                std.log.warn("inkling2 dspark fitq: {s}: {s} (same model_type, unpinned generic drafter — validating by tensor geometry)", .{ dir, msg });
            } else {
                std.log.err("inkling2 dspark fitq: {s} does not pair with served target: {s}", .{ dir, msg });
                return err;
            }
        };
    }

    var w: dspark.Weights = undefined;
    w.g = g;
    w.is_fitq = true;
    w.code_name = "plain8";
    w.unembed = null;
    w.draft_unembed = null;
    w.photon = null;
    w.hot_vocab = 0;
    w.hot_vocab_len = 0;
    w.buffers = .empty;
    errdefer w.deinit(gpa);

    var u: Uploader = .{ .gpa = gpa, .d = d, .s = s, .fk = fk, .f = &f, .buffers = &w.buffers };
    defer u.deinit();

    const fusions = g.layers + 1;
    const dflare = try gpa.alloc(u16, fusions * g.hidden);
    defer gpa.free(dflare);

    var b: [128]u8 = undefined;
    const nm = struct {
        fn at(buf: []u8, layer: usize, suf: []const u8) ![]const u8 {
            return std.fmt.bufPrint(buf, "layers.{d}.{s}", .{ layer, suf });
        }
    }.at;

    for (0..g.layers) |i| {
        const qm = try u.matrix(try nm(&b, i, "self_attn.q_proj.weight"), g.query, g.hidden);
        const km = try u.matrix(try nm(&b, i, "self_attn.k_proj.weight"), g.kv, g.hidden);
        const vm = try u.matrix(try nm(&b, i, "self_attn.v_proj.weight"), g.kv, g.hidden);
        var qkv: FitqLin = .{};
        const qkv_w: u32 = @intCast(g.query + 2 * g.kv);
        qkv.add(qm, 0, qkv_w);
        qkv.add(km, @intCast(g.query), qkv_w);
        qkv.add(vm, @intCast(g.query + g.kv), qkv_w);

        const kcm = try u.matrix(try nm(&b, i, "self_attn.k_proj_ctx.weight"), g.kv, g.hidden);
        const vcm = try u.matrix(try nm(&b, i, "self_attn.v_proj_ctx.weight"), g.kv, g.hidden);
        var ctx_kv: FitqLin = .{};
        const ckv_w: u32 = @intCast(2 * g.kv);
        ctx_kv.add(kcm, 0, ckv_w);
        ctx_kv.add(vcm, @intCast(g.kv), ckv_w);

        const om = try u.matrix(try nm(&b, i, "self_attn.o_proj.weight"), g.hidden, g.query);

        const gm = try u.matrix(try nm(&b, i, "mlp.gate_proj.weight"), g.inter, g.hidden);
        const um = try u.matrix(try nm(&b, i, "mlp.up_proj.weight"), g.inter, g.hidden);
        var gu: FitqLin = .{};
        const gu_w: u32 = @intCast(2 * g.inter);
        gu.add(gm, 0, gu_w);
        gu.add(um, @intCast(g.inter), gu_w);

        const dm = try u.matrix(try nm(&b, i, "mlp.down_proj.weight"), g.hidden, g.inter);

        w.proj[i] = .{
            .qkv = .{ .fitq = qkv },
            .ctx_kv = .{ .fitq = ctx_kv },
            .o = singleLin(om, g.hidden),
            .gu = .{ .fitq = gu },
            .down = singleLin(dm, g.hidden),
        };
        w.norms[i] = .{
            .input = try u.raw(try nm(&b, i, "input_layernorm.weight"), &.{g.hidden}),
            .post = try u.raw(try nm(&b, i, "post_attention_layernorm.weight"), &.{g.hidden}),
            .q = try u.raw(try nm(&b, i, "self_attn.q_norm.weight"), &.{128}),
            .k = try u.raw(try nm(&b, i, "self_attn.k_norm.weight"), &.{128}),
            .k_ctx = try u.raw(try nm(&b, i, "self_attn.k_norm_ctx.weight"), &.{128}),
        };
        @memcpy(std.mem.sliceAsBytes(dflare[i * g.hidden ..][0..g.hidden]), try u.tensorBytes(try nm(&b, i, "dflare_norm.weight"), &.{g.hidden}));
    }
    @memcpy(std.mem.sliceAsBytes(dflare[g.layers * g.hidden ..][0..g.hidden]), try u.tensorBytes("markov_head.dflare_norm.weight", &.{g.hidden}));
    w.dflare = try u.uploadBytes(std.mem.sliceAsBytes(dflare));

    const fuse_bytes = try u.tensorBytes("fuse_weight", &.{ fusions, g.taps_n });
    const fuse_src: [*]align(1) const u16 = @ptrCast(fuse_bytes.ptr);
    const alpha = try gpa.alloc(f32, fusions * g.taps_n);
    defer gpa.free(alpha);
    for (0..fusions) |fi| {
        var peak: f32 = -std.math.inf(f32);
        for (0..g.taps_n) |j| {
            const v: f32 = @bitCast(@as(u32, fuse_src[fi * g.taps_n + j]) << 16);
            peak = @max(peak, v);
            alpha[fi * g.taps_n + j] = v;
        }
        var sum: f32 = 0;
        for (0..g.taps_n) |j| {
            alpha[fi * g.taps_n + j] = @exp(alpha[fi * g.taps_n + j] - peak);
            sum += alpha[fi * g.taps_n + j];
        }
        for (0..g.taps_n) |j| alpha[fi * g.taps_n + j] /= sum;
    }
    w.alpha = try u.uploadBytes(std.mem.sliceAsBytes(alpha));
    w.mask = try u.raw("mask_embed", &.{g.hidden});
    w.norm = try u.raw("norm.weight", &.{g.hidden});
    w.hidden_w = try u.raw("markov_head.hidden_out.weight", &.{ g.hidden, dspark.rank });
    w.hidden_b = try u.raw("markov_head.hidden_out.bias", &.{g.hidden});
    w.markov = try u.raw("markov_head.markov_w1.weight", &.{ dspark.markov_vocab, dspark.rank });
    w.rnn = try u.raw("markov_head.rnn_proj.weight", &.{ 3 * dspark.rank, 2 * g.hidden + 2 * dspark.rank });
    w.rnn_b = try u.raw("markov_head.rnn_proj.bias", &.{3 * dspark.rank});
    if (try f.index.lookup("draft_unembed.weight", null)) |ur| {
        if (ur.rank == 2 and ur.shape[1] == g.hidden) {
            const um = try u.matrix("draft_unembed.weight", ur.shape[0], g.hidden);
            var du: FitqLin = .{};
            du.add(um, 0, @intCast(ur.shape[0]));
            w.draft_unembed = du;
            if (try f.index.lookup("hot_vocab", null)) |hr| {
                const ht = hr.tensor() orelse return error.DSparkTensorShape;
                if (ht.dtype != .u32 or hr.rank != 1 or hr.shape[0] != ur.shape[0]) return error.DSparkTensorShape;
                w.hot_vocab = try u.uploadBytes(ht.bytes);
                w.hot_vocab_len = hr.shape[0];
            }
        }
    }
    const photon_env_off = if (std.c.getenv("TF_INKLING2_DSPARK_PHOTON")) |raw| std.mem.eql(u8, std.mem.span(raw), "0") else false;
    if (!photon_env_off) {
        for (0..g.layers) |li| {
            if (g.local[li]) continue;
            var pb: [96]u8 = undefined;
            const probe = try std.fmt.bufPrint(&pb, "layers.{d}.photon.pool_gate", .{li});
            if (try f.index.lookup(probe, null) != null) {
                var nb1: [96]u8 = undefined;
                var nb2: [96]u8 = undefined;
                const pnm = struct {
                    fn f_(buf: []u8, layer: usize, suf: []const u8) ![]const u8 {
                        return std.fmt.bufPrint(buf, "layers.{d}.photon.{s}", .{ layer, suf });
                    }
                }.f_;
                w.photon = .{
                    .layer = li,
                    .pool_gate = try u.raw(try pnm(&nb1, li, "pool_gate"), &.{ dspark.photon_c, g.hidden }),
                    .pool_bias = try u.uploadBytes(try u.tensorBytesF32(try pnm(&nb1, li, "pool_bias"), &.{dspark.photon_c})),
                    .pool_norm = try u.raw(try pnm(&nb1, li, "pool_norm"), &.{g.hidden}),
                    .pool_down = try u.packBf16Mat(try pnm(&nb1, li, "pool_down"), dspark.photon_pool_rank, g.hidden),
                    .pool_up = try u.packBf16Mat(try pnm(&nb1, li, "pool_up"), g.hidden, dspark.photon_pool_rank),
                    .conv_w = try u.raw(try pnm(&nb1, li, "conv_w"), &.{ dspark.photon_r, g.hidden }),
                    .ctx_kv_coarse = try u.packBf16Joined2(
                        try pnm(&nb1, li, "k_proj_coarse"), g.kv,
                        try pnm(&nb2, li, "v_proj_coarse"), g.kv,
                        g.hidden,
                    ),
                    .k_norm_coarse = try u.raw(try pnm(&nb1, li, "k_norm_coarse"), &.{128}),
                    .beta_coarse = try u.uploadBytes(try u.tensorBytesF32(try pnm(&nb1, li, "beta_coarse"), &.{g.q_heads})),
                };
                break;
            }
        }
    }
    if (u.code_seen) |c| w.code_name = c.name();
    return w;
}
