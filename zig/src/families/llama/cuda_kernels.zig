//! Llama CUDA recipe kernels: shared QK RoPE rows, SwiGLU activations, FITQ 1.0 A8, and exact fused producers.
const cuda = @import("cuda");

pub const Kernels = struct {
    qk: cuda.qk_rows.QkRows,
    act: cuda.act_rows.ActRows,
    fitq: cuda.fitq.Kernels,
    fuse_mod: cuda.Module,
    norm_rot_1024: cuda.Function,
    swiglu_rot_512: cuda.Function,
    swiglu_rot_spread_512: cuda.Function,
    rot_spread_1024: cuda.Function,

    pub fn load(ctx: *const cuda.Context) !Kernels {
        if (!cuda.kernels.available) return error.BuiltWithoutKernels;
        var qk = try cuda.qk_rows.QkRows.load(ctx.d);
        errdefer qk.unload();
        var act = try cuda.act_rows.ActRows.load(ctx.d);
        errdefer act.unload();
        var fitq = try cuda.fitq.Kernels.load(ctx.d);
        errdefer fitq.unload();
        var fuse_mod = try cuda.Module.load(ctx.d, cuda.kernels.llama_fitq_fuse);
        errdefer fuse_mod.unload();
        const norm_rot_1024 = try fuse_mod.function("tf_llama_norm_rot_1024_32");
        const swiglu_rot_512 = try fuse_mod.function("tf_llama_swiglu_rot_512_32");
        const swiglu_rot_spread_512 = try fuse_mod.function("tf_llama_swiglu_rot_spread_512_8");
        const rot_spread_1024 = try fuse_mod.function("tf_llama_rot_spread_1024_8");
        return .{ .qk = qk, .act = act, .fitq = fitq, .fuse_mod = fuse_mod, .norm_rot_1024 = norm_rot_1024, .swiglu_rot_512 = swiglu_rot_512, .swiglu_rot_spread_512 = swiglu_rot_spread_512, .rot_spread_1024 = rot_spread_1024 };
    }

    pub fn deinit(k: *Kernels) void {
        k.fuse_mod.unload();
        k.fitq.unload();
        k.act.unload();
        k.qk.unload();
    }

    /// Fused add-residual + RMSNorm (tail<MLX>) + RHT(1024, E=32) + int8 quantize directly into `x`.
    pub fn normRot1024(k: *const Kernels, s: cuda.Stream, h: u64, r: u64, w: u64, eps: f32, d: u32, isign: u64, x: cuda.fitq.host.Rows, rows: u32) !void {
        var a: cuda.Args = .{};
        a.add(h);
        a.add(r);
        a.add(w);
        a.add(eps);
        a.add(@as(c_int, @intCast(d)));
        a.add(isign);
        a.add(x.xq);
        a.add(@as(c_int, @intCast(x.ldx)));
        a.add(x.amax);
        a.add(x.sum);
        try cuda.launch.launch(k.norm_rot_1024, .{ .grid = .{ .x = rows }, .block = .{ .x = 256 } }, s, &a);
    }

    /// Fused exact-rounding SwiGLU + RHT(512) + int8 quantize: spread over nb CTAs on decode, E=32 on prefill.
    pub fn swigluRot512(k: *const Kernels, s: cuda.Stream, gate: u64, up: u64, d: u32, isign: u64, x: cuda.fitq.host.Rows, rows: u32, spread_scr: u64) !void {
        const nb = d / 512;
        if (spread_scr != 0 and rows <= cuda.fitq.host.decode_rows and nb <= 64 and rows * nb <= k.fitq.sms * 12) {
            var a: cuda.Args = .{};
            a.add(gate);
            a.add(up);
            a.add(@as(c_int, @intCast(nb)));
            a.add(isign);
            a.add(x.xq);
            a.add(@as(c_int, @intCast(x.ldx)));
            a.add(x.amax);
            a.add(x.sum);
            a.add(spread_scr);
            try cuda.launch.launch(k.swiglu_rot_spread_512, .{ .grid = .{ .x = rows * nb }, .block = .{ .x = 64 } }, s, &a);
            return;
        }
        const nt = ((d / 32) + 31) & ~@as(u32, 31);
        var a: cuda.Args = .{};
        a.add(gate);
        a.add(up);
        a.add(@as(c_int, @intCast(d)));
        a.add(isign);
        a.add(x.xq);
        a.add(@as(c_int, @intCast(x.ldx)));
        a.add(x.amax);
        a.add(x.sum);
        try cuda.launch.launch(k.swiglu_rot_512, .{ .grid = .{ .x = rows }, .block = .{ .x = nt } }, s, &a);
    }

    /// Multi-CTA spread RHT(1024, E=8) producer for decode rows <= 16 (e.g. o_proj D=7168 -> 7 CTAs/row).
    pub fn rotSpread1024(k: *const Kernels, s: cuda.Stream, in: u64, d: u32, isign: u64, x: cuda.fitq.host.Rows, rows: u32, spread_scr: u64) !void {
        const nb = d / 1024;
        var a: cuda.Args = .{};
        a.add(in);
        a.add(@as(c_int, @intCast(d)));
        a.add(@as(c_int, @intCast(nb)));
        a.add(isign);
        a.add(x.xq);
        a.add(@as(c_int, @intCast(x.ldx)));
        a.add(x.amax);
        a.add(x.sum);
        a.add(spread_scr);
        try cuda.launch.launch(k.rot_spread_1024, .{ .grid = .{ .x = rows * nb }, .block = .{ .x = 128 } }, s, &a);
    }
};
