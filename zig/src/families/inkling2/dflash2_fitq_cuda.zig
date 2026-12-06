//! CUDA FITQ 1.0 drafter loader (plain8/t6/t5/t4) for Inkling-2 DFlash2.
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const dfw = @import("dflash2_weights.zig");

const fq = cuda.fitq;
const fd = fq.dense;
const DeviceBuffer = cuda.DeviceBuffer;
const FitqLin = dfw.FitqLin;

/// Returns true when `dir` holds `model.fitq` rather than `model.safetensors`; refuses both at once.
pub fn isFitqDir(io: std.Io, dir: []const u8) !bool {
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
    if (coded and plain) {
        std.log.err("inkling2 dflash2: {s} holds both model.fitq and model.safetensors", .{dir});
        return error.DrafterFolderAmbiguous;
    }
    return coded;
}

fn metaText(node: anytype, path: []const []const u8) ?[]const u8 {
    var n = node;
    for (path) |key| n = n.get(key) orelse return null;
    return n.string();
}

fn checkFitqMeta(f: *const core.fitq.File, dir: []const u8, target: ?core.fitq.Target) !void {
    if (f.partial != null) {
        std.log.err("inkling2 dflash2: {s}'s model.fitq is partial, not a drafter", .{dir});
        return error.DrafterFitqPartial;
    }
    if (target) |want| {
        var why: core.fitq.Why = .{};
        core.fitq.pairDrafter(f, want, &why) catch |err| {
            std.log.err("inkling2 dflash2: {s} does not pair with served target: {s}", .{ dir, why.text() });
            return err;
        };
    }
    const meta = f.root.get("meta").?;
    const layers = metaText(meta, &.{ "names", "layers" }) orelse "(none)";
    if (!std.mem.eql(u8, layers, "layers.")) {
        std.log.err("inkling2 dflash2: {s}'s meta.names.layers is {s}, not layers.", .{ dir, layers });
        return error.DrafterNamesUnexpected;
    }
    for (f.records()) |r| {
        if (r.kind == .signs or std.mem.eql(u8, r.role, "drafter")) continue;
        std.log.err("inkling2 dflash2: {s}'s {s} has role {s}, not drafter", .{ dir, r.name, r.role });
        return error.DrafterRoleUnexpected;
    }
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

    fn raw(u: *Uploader, name: []const u8, dims: []const usize) !u64 {
        const r = try u.f.index.lookup(name, null) orelse return error.DrafterTensorMissing;
        const t = r.tensor() orelse return error.DFlash2TensorShape;
        if (t.dtype != .bf16 or r.rank != dims.len) return error.DFlash2TensorShape;
        for (dims, 0..) |n, i| if (r.shape[i] != n) return error.DFlash2TensorShape;
        return u.uploadBytes(t.bytes);
    }

    fn uploadSign(u: *Uploader, name: []const u8, k: usize, rot_in: usize) !u64 {
        if (u.signs.get(name)) |ptr| return ptr;
        const sr = try u.f.index.lookup(name, null) orelse return error.DrafterTensorMissing;
        if (sr.kind != .signs or sr.n != k or sr.block != rot_in) return error.DFlash2TensorShape;
        const ptr = try u.uploadBytes(sr.parts.bits);
        try u.signs.put(u.gpa, name, ptr);
        return ptr;
    }

    fn matrix(u: *Uploader, name: []const u8, n: usize, k: usize) !fd.Mat {
        const r = try u.f.index.lookup(name, null) orelse return error.DrafterTensorMissing;
        if (r.rank != 2 or r.shape[0] != n or r.shape[1] != k) return error.DFlash2TensorShape;
        const code = try allowedCode(r);
        if (!std.math.isPowerOfTwo(r.rot_in) or r.rot_in > fq.host.max_rot_in or k % r.rot_in != 0) return error.DFlash2TensorShape;
        if (!std.math.isPowerOfTwo(r.rot_out) or r.rot_out > fq.host.max_rot_out or n % r.rot_out != 0) return error.DFlash2TensorShape;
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
            if (r.rot_in > 1) return error.DFlash2TensorShape;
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

fn singleLin(mat: fd.Mat, n: usize) dfw.Linear {
    var fl: FitqLin = .{};
    fl.add(mat, 0, @intCast(n));
    return .{ .fitq = fl };
}

/// Load a FITQ 1.0 Inkling-2-Mini DFlash2 drafter (`plain8`/`t6`/`t5`/`t4`).
pub fn loadFitq(
    gpa: std.mem.Allocator,
    io: std.Io,
    d: *const cuda.Driver,
    s: cuda.Stream,
    fk: *const fq.Kernels,
    dir: []const u8,
    config: dfw.Config,
    target: ?core.fitq.Target,
) !dfw.Weights {
    var f = try core.fitq.File.open(gpa, io, dir, .{ .records = .home });
    defer f.close(io);
    try checkFitqMeta(&f, dir, target);

    var w: dfw.Weights = undefined;
    w.config = config;
    w.is_fitq = true;
    w.code_name = "plain8";
    w.buffers = .empty;
    errdefer w.deinit(gpa);

    var u: Uploader = .{ .gpa = gpa, .d = d, .s = s, .fk = fk, .f = &f, .buffers = &w.buffers };
    defer u.deinit();

    w.fc = singleLin(try u.matrix("fc.weight", dfw.hidden, dfw.taps_n * dfw.hidden), dfw.hidden);
    w.hidden_norm = try u.raw("hidden_norm.weight", &.{dfw.hidden});
    w.norm = try u.raw("norm.weight", &.{dfw.hidden});
    w.hidden_proj = singleLin(try u.matrix("candidate_selector.hidden_projection.weight", dfw.rank, dfw.hidden), dfw.rank);
    w.pred_cb = try u.raw("candidate_selector.predecessor_codebook", &.{ dfw.padded_vocab, dfw.rank });
    w.succ_cb = try u.raw("candidate_selector.successor_codebook", &.{ dfw.padded_vocab, dfw.rank });

    var b: [128]u8 = undefined;
    const nm = struct {
        fn at(buf: []u8, layer: usize, suf: []const u8) ![]const u8 {
            return std.fmt.bufPrint(buf, "layers.{d}.{s}", .{ layer, suf });
        }
    }.at;
    for (0..dfw.layers_n) |i| {
        const qm = try u.matrix(try nm(&b, i, "self_attn.q_proj.weight"), dfw.query_width, dfw.hidden);
        const km = try u.matrix(try nm(&b, i, "self_attn.k_proj.weight"), dfw.kv_width, dfw.hidden);
        const vm = try u.matrix(try nm(&b, i, "self_attn.v_proj.weight"), dfw.kv_width, dfw.hidden);
        var ctx_kv: FitqLin = .{};
        ctx_kv.add(km, 0, 2 * dfw.kv_width);
        ctx_kv.add(vm, dfw.kv_width, 2 * dfw.kv_width);
        var qkv: FitqLin = .{};
        const qkv_w: u32 = dfw.query_width + 2 * dfw.kv_width;
        qkv.add(qm, 0, qkv_w);
        qkv.add(km, dfw.query_width, qkv_w);
        qkv.add(vm, dfw.query_width + dfw.kv_width, qkv_w);
        const gm = try u.matrix(try nm(&b, i, "mlp.gate_proj.weight"), dfw.intermediate, dfw.hidden);
        const um = try u.matrix(try nm(&b, i, "mlp.up_proj.weight"), dfw.intermediate, dfw.hidden);
        var gu: FitqLin = .{};
        gu.add(gm, 0, 2 * dfw.intermediate);
        gu.add(um, dfw.intermediate, 2 * dfw.intermediate);
        w.layers[i] = .{
            .in_norm = try u.raw(try nm(&b, i, "input_layernorm.weight"), &.{dfw.hidden}),
            .post_norm = try u.raw(try nm(&b, i, "post_attention_layernorm.weight"), &.{dfw.hidden}),
            .q_norm = try u.raw(try nm(&b, i, "self_attn.q_norm.weight"), &.{dfw.head_dim}),
            .k_norm = try u.raw(try nm(&b, i, "self_attn.k_norm.weight"), &.{dfw.head_dim}),
            .ctx_kv = .{ .fitq = ctx_kv },
            .qkv = .{ .fitq = qkv },
            .o = singleLin(try u.matrix(try nm(&b, i, "self_attn.o_proj.weight"), dfw.hidden, dfw.query_width), dfw.hidden),
            .gu = .{ .fitq = gu },
            .down = singleLin(try u.matrix(try nm(&b, i, "mlp.down_proj.weight"), dfw.hidden, dfw.intermediate), dfw.hidden),
            .attn_conv_base = try u.raw(try nm(&b, i, "attention_conv.base_kernel"), &.{ 2, 2, dfw.hidden }),
            .attn_conv_proj = singleLin(try u.matrix(try nm(&b, i, "attention_conv.kernel_projection.weight"), dfw.dyn_width, dfw.hidden), dfw.dyn_width),
            .mlp_conv_base = try u.raw(try nm(&b, i, "mlp_conv.base_kernel"), &.{ 2, 2, dfw.hidden }),
            .mlp_conv_proj = singleLin(try u.matrix(try nm(&b, i, "mlp_conv.kernel_projection.weight"), dfw.dyn_width, dfw.hidden), dfw.dyn_width),
        };
    }
    if (u.code_seen) |c| w.code_name = c.name();
    return w;
}
