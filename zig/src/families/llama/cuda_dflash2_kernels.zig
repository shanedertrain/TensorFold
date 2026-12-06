//! CUDA kernel loader and launch wrappers for Llama DFlash2 (zig/kernels/cuda/llama_dflash2.cu).
const cuda = @import("cuda");

const Blob = struct {
    pub const bytes align(16) = @embedFile("fatbin_llama_dflash2").*;
};

pub const fatbin: []const u8 = if (cuda.kernels.available) &Blob.bytes else &.{};
pub const topk_chunk_cols: usize = 4096;
pub const topk_width: usize = 32;

fn u(x: usize) u32 {
    return @intCast(x);
}

fn ci(x: usize) c_int {
    return @intCast(x);
}

pub const Kernels = struct {
    mod: cuda.Module,
    rms_fn: cuda.Function,
    conv_fn: cuda.Function,
    ctx_kv_fn: cuda.Function,
    block_qkv_fn: cuda.Function,
    attn_part_fn: cuda.Function,
    attn_merge_fn: cuda.Function,
    swiglu_fn: cuda.Function,
    topk32_part_fn: cuda.Function,
    topk32_merge_fn: cuda.Function,
    walk32_fn: cuda.Function,

    pub fn load(d: *const cuda.Driver) !Kernels {
        if (!cuda.kernels.available) return error.BuiltWithoutKernels;
        var mod = try cuda.Module.load(d, fatbin);
        errdefer mod.unload();
        return .{
            .mod = mod,
            .rms_fn = try mod.function("ll_df2_rms"),
            .conv_fn = try mod.function("ll_df2_conv"),
            .ctx_kv_fn = try mod.function("ll_df2_ctx_kv"),
            .block_qkv_fn = try mod.function("ll_df2_block_qkv"),
            .attn_part_fn = try mod.function("ll_df2_attn_part"),
            .attn_merge_fn = try mod.function("ll_df2_attn_merge"),
            .swiglu_fn = try mod.function("ll_df2_swiglu"),
            .topk32_part_fn = try mod.function("ll_df2_topk32_part"),
            .topk32_merge_fn = try mod.function("ll_df2_topk32_merge"),
            .walk32_fn = try mod.function("ll_df2_walk32"),
        };
    }

    pub fn deinit(k: *Kernels) void {
        k.mod.unload();
    }

    fn run(f: cuda.Function, s: cuda.Stream, gx: usize, gy: usize, threads: usize, a: *cuda.Args) !void {
        try cuda.launch.launch(f, .{ .grid = .{ .x = u(gx), .y = u(gy), .z = 1 }, .block = .{ .x = u(threads), .y = 1, .z = 1 } }, s, a);
    }

    pub fn rms(k: *const Kernels, s: cuda.Stream, h: u64, r: u64, w: u64, out: u64, rows: usize, d: usize, eps: f32) !void {
        var a: cuda.Args = .{};
        inline for (.{ h, r, w, out }) |p| a.add(p);
        a.add(ci(d));
        a.add(eps);
        try run(k.rms_fn, s, rows, 1, 256, &a);
    }

    pub fn conv(k: *const Kernels, s: cuda.Stream, x: u64, dyn: u64, base: u64, out: u64, rows: usize, block: usize, d: usize, gs: usize, side: usize, add: bool) !void {
        var a: cuda.Args = .{};
        inline for (.{ x, dyn, base, out }) |p| a.add(p);
        a.add(ci(block));
        a.add(ci(d));
        a.add(ci(gs));
        a.add(ci(side));
        a.add(@as(c_int, @intFromBool(add)));
        try run(k.conv_fn, s, rows, (d + 1023) / 1024, 256, &a);
    }

    pub fn ctxKv(k: *const Kernels, s: cuda.Stream, k_raw: u64, v_raw: u64, kn: u64, inv: u64, kc: u64, vc: u64, rows: usize, p0: usize, kv_heads: usize, cap: usize, win: usize, eps: f32) !void {
        var a: cuda.Args = .{};
        inline for (.{ k_raw, v_raw, kn, inv, kc, vc }) |p| a.add(p);
        a.add(ci(p0));
        a.add(ci(kv_heads));
        a.add(ci(cap));
        a.add(ci(win));
        a.add(eps);
        try run(k.ctx_kv_fn, s, rows, kv_heads, 64, &a);
    }

    pub fn blockQkv(k: *const Kernels, s: cuda.Stream, q_raw: u64, k_raw: u64, v_raw: u64, qn: u64, kn: u64, inv: u64, pos: u64, q_out: u64, kb_out: u64, vb_out: u64, rows: usize, q_heads: usize, kv_heads: usize, eps: f32) !void {
        var a: cuda.Args = .{};
        inline for (.{ q_raw, k_raw, v_raw, qn, kn, inv, pos, q_out, kb_out, vb_out }) |p| a.add(p);
        a.add(ci(q_heads));
        a.add(ci(kv_heads));
        a.add(eps);
        try run(k.block_qkv_fn, s, rows, q_heads + kv_heads, 64, &a);
    }

    pub fn attn(k: *const Kernels, s: cuda.Stream, q: u64, kb: u64, vb: u64, k_ptrs: u64, v_ptrs: u64, ctx_lens: u64, streams: usize, block: usize, q_heads: usize, kv_heads: usize, z: usize, win: usize, scale: f32, out: u64, po: u64, pm: u64, pl: u64) !void {
        var a: cuda.Args = .{};
        inline for (.{ q, kb, vb, k_ptrs, v_ptrs, ctx_lens }) |p| a.add(p);
        a.add(ci(block));
        a.add(ci(q_heads));
        a.add(ci(kv_heads));
        a.add(ci(z));
        a.add(ci(win));
        a.add(scale);
        inline for (.{ out, po, pm, pl }) |p| a.add(p);
        try run(k.attn_part_fn, s, streams * z, kv_heads, block * 32, &a);
        if (z > 1) {
            var m: cuda.Args = .{};
            inline for (.{ po, pm, pl }) |p| m.add(p);
            m.add(ci(q_heads));
            m.add(ci(z));
            m.add(out);
            try run(k.attn_merge_fn, s, streams * block, q_heads, 32, &m);
        }
    }

    pub fn swiglu(k: *const Kernels, s: cuda.Stream, gate: u64, up: u64, out: u64, n: usize) !void {
        var a: cuda.Args = .{};
        inline for (.{ gate, up, out }) |p| a.add(p);
        a.add(@as(i64, @intCast(n)));
        try run(k.swiglu_fn, s, @min((n + 255) / 256, 4096), 1, 256, &a);
    }

    pub fn topk32(k: *const Kernels, s: cuda.Stream, logits: u64, rows: usize, vocab: usize, hot_to_full: u64, pv: u64, pi: u64, out_v: u64, out_i: u64) !void {
        const chunks = (vocab + topk_chunk_cols - 1) / topk_chunk_cols;
        var a: cuda.Args = .{};
        a.add(logits);
        a.add(ci(vocab));
        a.add(hot_to_full);
        a.add(pv);
        a.add(pi);
        try run(k.topk32_part_fn, s, rows, chunks, 256, &a);
        var m: cuda.Args = .{};
        inline for (.{ pv, pi }) |p| m.add(p);
        m.add(ci(chunks));
        inline for (.{ out_v, out_i }) |p| m.add(p);
        try run(k.topk32_merge_fn, s, rows, 1, 256, &m);
    }

    pub fn walk32(k: *const Kernels, s: cuda.Stream, top_v: u64, top_i: u64, hid: u64, pred_cb: u64, succ_cb: u64, anchors: u64, out: u64, streams: usize, slots: usize, rank: usize, top_k: usize, vocab: usize, out_mult: f32) !void {
        var a: cuda.Args = .{};
        inline for (.{ top_v, top_i, hid, pred_cb, succ_cb, anchors, out }) |p| a.add(p);
        a.add(ci(slots));
        a.add(ci(rank));
        a.add(ci(top_k));
        a.add(ci(vocab));
        a.add(out_mult);
        try run(k.walk32_fn, s, streams, 1, 128, &a);
    }
};
