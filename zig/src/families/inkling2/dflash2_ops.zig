//! CUDA kernel module and typed launchers for Inkling 2 Mini DFlash 2 (inkling2/dflash2.cu).
const std = @import("std");
const cuda = @import("cuda");

pub const q_heads: usize = 32;
pub const kv_heads: usize = 8;
pub const head_dim: usize = 128;
pub const chunk_size: usize = 128;
pub const part_stride: usize = 132;
pub const top_k: usize = 16;
pub const topk_parts: usize = 32;

/// Per-stream attention descriptor matching ink2_df2::StreamDesc in dflash2.cu.
pub const StreamDesc = extern struct {
    k_ring: [5]u64,
    v_ring: [5]u64,
    anchor: u32,
    from: u32,
    lo: u32,
    retained: u32,
};

pub const Kernels = struct {
    mod: cuda.Module,
    mini_tap: cuda.Function,
    widen_bf16: cuda.Function,
    widen_norm_p5: cuda.Function,
    conv1_norm_p5: cuda.Function,
    norm: cuda.Function,
    norm16: cuda.Function,
    conv: cuda.Function,
    ctx_kv: cuda.Function,
    ctx_kv_indirect: cuda.Function,
    block_qkv: cuda.Function,
    attend: cuda.Function,
    attend_fast: cuda.Function,
    attend_p5: cuda.Function,
    attend_merge: cuda.Function,
    silu_mul_gu: cuda.Function,
    take_draft: cuda.Function,
    topk16: cuda.Function,
    topk16_part: cuda.Function,
    topk16_merge: cuda.Function,
    walk: cuda.Function,
    walk_p5: cuda.Function,

    pub fn load(d: *const cuda.Driver) !Kernels {
        if (!cuda.kernels.available) return error.BuiltWithoutKernels;
        var mod = try cuda.Module.load(d, cuda.kernels.inkling2_dflash2);
        errdefer mod.unload();
        return .{
            .mod = mod,
            .mini_tap = try mod.function("tf_ink2_df2_mini_tap"),
            .widen_bf16 = try mod.function("tf_ink2_df2_widen_bf16"),
            .widen_norm_p5 = try mod.function("tf_ink2_df2_widen_norm_p5"),
            .conv1_norm_p5 = try mod.function("tf_ink2_df2_conv1_norm_p5"),
            .norm = try mod.function("tf_ink2_df2_norm"),
            .norm16 = try mod.function("tf_ink2_df2_norm16"),
            .conv = try mod.function("tf_ink2_df2_conv"),
            .ctx_kv = try mod.function("tf_ink2_df2_ctx_kv"),
            .ctx_kv_indirect = try mod.function("tf_ink2_df2_ctx_kv_indirect"),
            .block_qkv = try mod.function("tf_ink2_df2_block_qkv"),
            .attend = try mod.function("tf_ink2_df2_attend"),
            .attend_fast = try mod.function("tf_ink2_df2_attend_fast"),
            .attend_p5 = try mod.function("tf_ink2_df2_attend_p5"),
            .attend_merge = try mod.function("tf_ink2_df2_attend_merge"),
            .silu_mul_gu = try mod.function("tf_ink2_df2_silu_mul_gu"),
            .take_draft = try mod.function("tf_ink2_df2_take_draft"),
            .topk16 = try mod.function("tf_ink2_df2_topk16"),
            .topk16_part = try mod.function("tf_ink2_df2_topk16_part"),
            .topk16_merge = try mod.function("tf_ink2_df2_topk16_merge"),
            .walk = try mod.function("tf_ink2_df2_walk"),
            .walk_p5 = try mod.function("tf_ink2_df2_walk_p5"),
        };
    }

    pub fn unload(k: *Kernels) void {
        k.mod.unload();
        k.* = undefined;
    }
};

fn ci(v: anytype) i32 {
    return @intCast(v);
}

fn go(f: cuda.Function, s: cuda.Stream, grid: cuda.Dim3, threads: u32, a: *cuda.Args) !void {
    try cuda.launch.launch(f, .{ .grid = grid, .block = .{ .x = threads } }, s, a);
}

pub fn miniTap(k: *const Kernels, s: cuda.Stream, src: u64, dst: u64, rows: usize, channel: usize, h: usize) !void {
    var a: cuda.Args = .{};
    a.add(src);
    a.add(dst);
    a.add(ci(rows));
    a.add(ci(channel));
    a.add(ci(h));
    try go(k.mini_tap, s, .{ .x = @intCast(rows) }, 256, &a);
}

pub fn widenBf16(k: *const Kernels, s: cuda.Stream, src: u64, dst: u64, count: usize) !void {
    var a: cuda.Args = .{};
    a.add(src);
    a.add(dst);
    a.add(ci(count));
    try go(k.widen_bf16, s, .{ .x = @intCast((count + 255) / 256) }, 256, &a);
}

pub fn widenNormP5(k: *const Kernels, s: cuda.Stream, src: u64, r: u64, w: u64, out: u64, rows: usize, width: usize, eps: f32) !void {
    var a: cuda.Args = .{};
    for ([_]u64{ src, r, w, out }) |v| a.add(v);
    a.add(ci(rows));
    a.add(ci(width));
    a.add(eps);
    try go(k.widen_norm_p5, s, .{ .x = @intCast(rows) }, 256, &a);
}

pub fn conv1NormP5(k: *const Kernels, s: cuda.Stream, x: u64, dyn: u64, base: u64, r: u64, w: u64, out: u64, rows: usize, width: usize, block: usize, groups: usize, eps: f32) !void {
    var a: cuda.Args = .{};
    for ([_]u64{ x, dyn, base, r, w, out }) |v| a.add(v);
    for ([_]i32{ ci(rows), ci(width), ci(block), ci(groups) }) |v| a.add(v);
    a.add(eps);
    try go(k.conv1_norm_p5, s, .{ .x = @intCast(rows) }, 256, &a);
}

pub fn norm(k: *const Kernels, s: cuda.Stream, r: u64, x: u64, w: u64, out: u64, rows: usize, width: usize, eps: f32, add: bool) !void {
    var a: cuda.Args = .{};
    a.add(r);
    a.add(x);
    a.add(w);
    a.add(out);
    a.add(ci(rows));
    a.add(ci(width));
    a.add(eps);
    a.add(@as(i32, @intFromBool(add)));
    try go(k.norm, s, .{ .x = @intCast(rows) }, 256, &a);
}

pub fn norm16(k: *const Kernels, s: cuda.Stream, x: u64, w: u64, out: u64, rows: usize, width: usize, eps: f32) !void {
    var a: cuda.Args = .{};
    a.add(x);
    a.add(w);
    a.add(out);
    a.add(ci(rows));
    a.add(ci(width));
    a.add(eps);
    try go(k.norm16, s, .{ .x = @intCast(rows) }, 256, &a);
}

pub fn conv(k: *const Kernels, s: cuda.Stream, x: u64, dyn: u64, base: u64, y: u64, rows: usize, width: usize, block: usize, groups: usize, side: u32) !void {
    var a: cuda.Args = .{};
    a.add(x);
    a.add(dyn);
    a.add(base);
    a.add(y);
    a.add(ci(rows));
    a.add(ci(width));
    a.add(ci(block));
    a.add(ci(groups));
    a.add(ci(side));
    try go(k.conv, s, .{ .x = @intCast((width + 255) / 256), .y = @intCast(rows) }, 256, &a);
}

pub fn ctxKv(k: *const Kernels, s: cuda.Stream, kv_raw: u64, kw: u64, k_ring: u64, v_ring: u64, rows: usize, pos0: u32, ring: u32, eps: f32, theta: f32) !void {
    var a: cuda.Args = .{};
    a.add(kv_raw);
    a.add(kw);
    a.add(k_ring);
    a.add(v_ring);
    a.add(ci(rows));
    a.add(pos0);
    a.add(ring);
    a.add(eps);
    a.add(theta);
    try go(k.ctx_kv, s, .{ .x = kv_heads, .y = @intCast(rows) }, 32, &a);
}

pub fn ctxKvIndirect(k: *const Kernels, s: cuda.Stream, kv_raw: u64, kw: u64, desc: u64, layer: usize, rows: usize, ring: u32, eps: f32, theta: f32) !void {
    var a: cuda.Args = .{};
    a.add(kv_raw);
    a.add(kw);
    a.add(desc);
    a.add(ci(layer));
    a.add(ci(rows));
    a.add(ring);
    a.add(eps);
    a.add(theta);
    try go(k.ctx_kv_indirect, s, .{ .x = kv_heads, .y = @intCast(rows) }, 32, &a);
}

pub fn blockQkv(k: *const Kernels, s: cuda.Stream, qkv_raw: u64, qw: u64, kw: u64, pos0_arr: u64, q: u64, kb: u64, vb: u64, rows: usize, block: usize, eps: f32, theta: f32) !void {
    var a: cuda.Args = .{};
    a.add(qkv_raw);
    a.add(qw);
    a.add(kw);
    a.add(pos0_arr);
    a.add(q);
    a.add(kb);
    a.add(vb);
    a.add(ci(rows));
    a.add(ci(block));
    a.add(eps);
    a.add(theta);
    try go(k.block_qkv, s, .{ .x = q_heads + kv_heads, .y = @intCast(rows) }, 32, &a);
}

pub fn attend(k: *const Kernels, s: cuda.Stream, q: u64, kb: u64, vb: u64, streams: u64, part: u64, out: u64, layer: usize, rows: usize, block: usize, window: u32, ring: u32, part_chunks: usize, scale: f32) !void {
    return attendOpt(k, s, q, kb, vb, streams, part, out, layer, rows, block, window, ring, part_chunks, scale, false);
}

pub fn attendOpt(k: *const Kernels, s: cuda.Stream, q: u64, kb: u64, vb: u64, streams: u64, part: u64, out: u64, layer: usize, rows: usize, block: usize, window: u32, ring: u32, part_chunks: usize, scale: f32, fast: bool) !void {
    var a: cuda.Args = .{};
    a.add(q);
    a.add(kb);
    a.add(vb);
    a.add(streams);
    a.add(part);
    a.add(ci(layer));
    a.add(ci(rows));
    a.add(ci(block));
    a.add(window);
    a.add(ring);
    a.add(ci(part_chunks));
    a.add(scale);
    if (fast and block <= 8 and rows % block == 0) {
        try go(k.attend_fast, s, .{ .x = kv_heads, .y = @intCast(rows / block), .z = @intCast(part_chunks) }, 256, &a);
    } else {
        try go(k.attend, s, .{ .x = kv_heads, .y = @intCast(rows), .z = @intCast(part_chunks) }, 32, &a);
    }
    var m: cuda.Args = .{};
    m.add(part);
    m.add(streams);
    m.add(out);
    m.add(ci(rows));
    m.add(ci(block));
    m.add(ci(part_chunks));
    try go(k.attend_merge, s, .{ .x = q_heads, .y = @intCast(rows) }, 32, &m);
}

pub fn siluMulGu(k: *const Kernels, s: cuda.Stream, gu: u64, out: u64, rows: usize, inter: usize) !void {
    var a: cuda.Args = .{};
    a.add(gu);
    a.add(out);
    a.add(ci(rows));
    a.add(ci(inter));
    const total = rows * inter;
    try go(k.silu_mul_gu, s, .{ .x = @intCast((total + 255) / 256) }, 256, &a);
}

pub fn takeDraft(k: *const Kernels, s: cuda.Stream, x: u64, out: u64, streams: usize, block: usize, slots: usize, width: usize) !void {
    var a: cuda.Args = .{};
    a.add(x);
    a.add(out);
    a.add(ci(streams));
    a.add(ci(block));
    a.add(ci(slots));
    a.add(ci(width));
    try go(k.take_draft, s, .{ .x = @intCast(streams * slots) }, 256, &a);
}

pub fn topk16(k: *const Kernels, s: cuda.Stream, logits: u64, vals_out: u64, ids_out: u64, hot_to_full: u64, rows: usize, vocab: usize, top: usize, stride: usize) !void {
    var a: cuda.Args = .{};
    a.add(logits);
    a.add(vals_out);
    a.add(ids_out);
    a.add(hot_to_full);
    a.add(ci(rows));
    a.add(ci(vocab));
    a.add(ci(top));
    a.add(ci(stride));
    try go(k.topk16, s, .{ .x = @intCast(rows) }, 256, &a);
}

pub fn topk16Opt(k: *const Kernels, s: cuda.Stream, logits: u64, part_vals: u64, part_ids: u64, vals_out: u64, ids_out: u64, hot_to_full: u64, rows: usize, vocab: usize, top: usize, stride: usize, fast: bool) !void {
    if (!fast or vocab < topk_parts * 256) {
        return topk16(k, s, logits, vals_out, ids_out, hot_to_full, rows, vocab, top, stride);
    }
    var p: cuda.Args = .{};
    p.add(logits);
    p.add(part_vals);
    p.add(part_ids);
    p.add(ci(rows));
    p.add(ci(vocab));
    p.add(ci(top));
    p.add(ci(stride));
    p.add(ci(topk_parts));
    try go(k.topk16_part, s, .{ .x = @intCast(topk_parts), .y = @intCast(rows) }, 256, &p);
    var m: cuda.Args = .{};
    m.add(part_vals);
    m.add(part_ids);
    m.add(vals_out);
    m.add(ids_out);
    m.add(hot_to_full);
    m.add(ci(rows));
    m.add(ci(vocab));
    m.add(ci(top));
    m.add(ci(topk_parts));
    try go(k.topk16_merge, s, .{ .x = @intCast(rows) }, 256, &m);
}

pub fn maxDraftK(default_depth: usize) usize {
    return default_depth;
}

pub fn attendP5(k: *const Kernels, s: cuda.Stream, q: u64, kb: u64, vb: u64, streams: u64, part: u64, out: u64, layer: usize, rows: usize, block: usize, window: u32, ring: u32, part_chunks: usize, scale: f32) !void {
    if (block > 8 or rows % block != 0) return attendOpt(k, s, q, kb, vb, streams, part, out, layer, rows, block, window, ring, part_chunks, scale, true);
    var a: cuda.Args = .{};
    a.add(q);
    a.add(kb);
    a.add(vb);
    a.add(streams);
    a.add(part);
    a.add(if (part_chunks == 1) out else @as(u64, 0));
    a.add(ci(layer));
    a.add(ci(rows));
    a.add(ci(block));
    a.add(window);
    a.add(ring);
    a.add(ci(part_chunks));
    a.add(scale);
    try go(k.attend_p5, s, .{ .x = kv_heads, .y = @intCast(rows / block), .z = @intCast(part_chunks) }, 64, &a);
    if (part_chunks > 1) {
        var m: cuda.Args = .{};
        m.add(part);
        m.add(streams);
        m.add(out);
        m.add(ci(rows));
        m.add(ci(block));
        m.add(ci(part_chunks));
        try go(k.attend_merge, s, .{ .x = q_heads, .y = @intCast(rows) }, 32, &m);
    }
}

pub fn walkP5(k: *const Kernels, s: cuda.Stream, vals: u64, ids: u64, hid: u64, pred: u64, succ: u64, seq: u64, streams: usize, block: usize, slots: usize, rank: usize, top: usize, vocab: u32, softcap: f32) !void {
    if (rank > 256 or (rank % 32) != 0) return walk(k, s, vals, ids, hid, pred, succ, seq, streams, block, slots, rank, top, vocab, softcap);
    var a: cuda.Args = .{};
    a.add(vals);
    a.add(ids);
    a.add(hid);
    a.add(pred);
    a.add(succ);
    a.add(seq);
    a.add(ci(streams));
    a.add(ci(block));
    a.add(ci(slots));
    a.add(ci(rank));
    a.add(ci(top));
    a.add(vocab);
    a.add(softcap);
    try go(k.walk_p5, s, .{ .x = @intCast(streams) }, 256, &a);
}

pub fn walk(k: *const Kernels, s: cuda.Stream, vals: u64, ids: u64, hid: u64, pred: u64, succ: u64, seq: u64, streams: usize, block: usize, slots: usize, rank: usize, top: usize, vocab: u32, softcap: f32) !void {
    var a: cuda.Args = .{};
    a.add(vals);
    a.add(ids);
    a.add(hid);
    a.add(pred);
    a.add(succ);
    a.add(seq);
    a.add(ci(streams));
    a.add(ci(block));
    a.add(ci(slots));
    a.add(ci(rank));
    a.add(ci(top));
    a.add(vocab);
    a.add(softcap);
    try go(k.walk, s, .{ .x = @intCast(streams) }, 256, &a);
}

test "DFlash2 CUDA StreamDesc ABI matches dflash2.cu" {
    try std.testing.expectEqual(@as(usize, 96), @sizeOf(StreamDesc));
    try std.testing.expectEqual(@as(usize, 0), @offsetOf(StreamDesc, "k_ring"));
    try std.testing.expectEqual(@as(usize, 40), @offsetOf(StreamDesc, "v_ring"));
    try std.testing.expectEqual(@as(usize, 80), @offsetOf(StreamDesc, "anchor"));
    try std.testing.expectEqual(@as(usize, 84), @offsetOf(StreamDesc, "from"));
    try std.testing.expectEqual(@as(usize, 88), @offsetOf(StreamDesc, "lo"));
    try std.testing.expectEqual(@as(usize, 92), @offsetOf(StreamDesc, "retained"));
}
