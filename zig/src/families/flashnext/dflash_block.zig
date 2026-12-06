//! DFlash2's device passes: the context ingest (taps through fc into the rings) and the block (embed to candidates).
const std = @import("std");
const cuda = @import("cuda");
const wt = @import("cuda_prompt_wt.zig");
const batch = @import("cuda_batch.zig");
const window_graph = @import("cuda_window_graph.zig");
const mm = @import("dflash_mm.zig");
const df = @import("dflash.zig");
const Drafter = df.Drafter;
const D = df.D;

fn go(f: cuda.Function, grid: cuda.Dim3, threads: u32, s: cuda.Stream, a: *cuda.Args) !void {
    try cuda.launch.launch(f, .{ .grid = grid, .block = .{ .x = threads } }, s, a);
}

fn cols(n: usize) u32 {
    return @intCast((n + 1023) / 1024);
}

pub fn copy(s: cuda.Stream, dst: u64, src: u64, bytes: usize) !void {
    try s.d.check(s.d.api.cuMemcpyDtoDAsync_v2(dst, src, bytes, s.handle), "cuMemcpyDtoDAsync");
}

/// Host bytes onto the device in stream order: the host table must stay unchanged until the stream reaches it.
pub fn upload(s: cuda.Stream, dst: u64, bytes: []const u8) !void {
    try s.d.check(s.d.api.cuMemcpyHtoDAsync_v2(dst, bytes.ptr, bytes.len, s.handle), "cuMemcpyHtoDAsync");
}

/// After the pass: the stream idle, `src` read into `dst`.
pub fn download(s: cuda.Stream, dst: []u8, src: u64) !void {
    try s.synchronize();
    try cuda.memory.download(s.d, src, dst);
}

/// Queue an asynchronous device-to-host copy into pinned host memory `dst` on `s`.
pub fn downloadAsync(s: cuda.Stream, dst: []u8, src: u64) !void {
    try s.d.check(s.d.api.cuMemcpyDtoHAsync_v2(dst.ptr, src, dst.len, s.handle), "cuMemcpyDtoHAsync");
}

/// x [m][k] (`ldx` apart) by `w` into out [m][n]: bf16 rows, fp32 when `wide`. bf16 tiles on glm_mm (mk.tip under
fn lin(dr: *const Drafter, s: cuda.Stream, x: u64, ldx: usize, w: df.Lin, out: u64, m: usize, wide: bool) !void {
    switch (w) {
        .bf16 => |t| try mm.matmul(&dr.mk, s, x, ldx, t, out, dr.part, m, wide),
        .fitq => |f| {
            // the kit's producer reads rows k apart: every call here passes its rows contiguous (fc's taps: 5 D apart)
            if (ldx != f.k) return error.BadShape;
            if (m == 0) return;
            const kit = dr.kit.?;
            const y = if (wide) kit.ybf else out;
            try kit.run(s, try kit.table(f.ms[0].m.w, y), x, m);
            if (wide) try kit.widen(s, y, out, m * f.n);
        },
    }
}

/// Qwen3's RMSNorm of `rows` rows of D (`ldx` apart) into out, with each 32 outputs' sum into xs when given.
fn rmsnorm(dr: *const Drafter, s: cuda.Stream, x: u64, ldx: usize, w: u64, out: u64, xs: u64, rows: usize) !void {
    try launchRmsnorm(dr.k.rmsnorm, s, x, ldx, w, out, xs, rows);
}

/// Output RMSNorm before lm_head: compacts out slot-0 anchor rows (and trims to `p_rows` when `< BLOCK - 1`).
fn rmsnormOut(dr: *const Drafter, s: cuda.Stream, x: u64, ldx: usize, w: u64, out: u64, xs: u64, rows: usize, p_rows: usize) !void {
    if (!dr.head64) return launchRmsnorm(dr.k.rmsnorm, s, x, ldx, w, out, xs, rows);
    if (p_rows == df.BLOCK - 1) return launchRmsnorm(dr.k.rmsnorm_pred, s, x, ldx, w, out, xs, rows);
    var a: cuda.Args = .{};
    a.add(x);
    a.add(@as(c_longlong, @intCast(ldx)));
    a.add(w);
    a.add(out);
    a.add(xs);
    a.add(df.EPS);
    a.add(@as(i32, @intCast(p_rows)));
    try go(dr.k.rmsnorm_pred_k, .{ .x = @intCast(rows) }, 256, s, &a);
}

fn launchRmsnorm(f: cuda.Function, s: cuda.Stream, x: u64, ldx: usize, w: u64, out: u64, xs: u64, rows: usize) !void {
    var a: cuda.Args = .{};
    a.add(x);
    a.add(@as(c_longlong, @intCast(ldx)));
    a.add(w);
    a.add(out);
    a.add(xs);
    a.add(df.EPS);
    try go(f, .{ .x = @intCast(rows) }, 256, s, &a);
}

fn top16Part(dr: *const Drafter, st: cuda.Stream, logits: u64, n_cols: usize, offset: usize, row0: usize, rows: usize, chunks: usize) !void {
    const off_elems = row0 * chunks * df.TOPK;
    var a: cuda.Args = .{};
    a.add(logits);
    a.add(@as(i32, @intCast(n_cols)));
    a.add(@as(i32, @intCast(offset)));
    a.add(dr.pv + off_elems * 4);
    a.add(dr.pi + off_elems * 4);
    try go(dr.k.top16_part, .{ .x = @intCast(rows), .y = @intCast(chunks) }, 256, st, &a);
}

/// CUDA-graphed `ingestPass` keyed by `(n, kit_gen)` (falls back cleanly to eager on capture error).
pub fn ingestPassCached(dr: *Drafter, s: cuda.Stream, n: usize) !void {
    if (dr.graph_off or !window_graph.enabled() or n > 64) {
        return ingestPass(dr, s, n);
    }
    const kit_gen: u64 = if (dr.kit) |k| k.gen else 0;
    if (dr.ingest_graphs_gen != kit_gen) {
        dr.ingest_graphs.clear();
        dr.ingest_graphs_gen = kit_gen;
    }
    const key: df.IngestGraphKey = .{ .n = @intCast(n), .kit_gen = kit_gen };
    if (dr.ingest_graphs.lookup(key)) |exec| return exec.launchOn(s);
    var graph = recordIngest(dr, s, n) catch {
        return ingestPass(dr, s, n);
    };
    defer graph.deinit();
    var exec = graph.instantiate() catch {
        return ingestPass(dr, s, n);
    };
    exec.upload(s) catch {
        exec.deinit();
        return ingestPass(dr, s, n);
    };
    dr.ingest_graphs.put(key, exec);
    return exec.launchOn(s);
}

fn recordIngest(dr: *Drafter, s: cuda.Stream, n: usize) !cuda.graph.Graph {
    try cuda.graph.beginCapture(s, .thread_local);
    ingestPass(dr, s, n) catch |err| {
        if (cuda.graph.endCapture(s)) |g| {
            var discarded = g;
            discarded.deinit();
        } else |_| {}
        return err;
    };
    return cuda.graph.endCapture(s);
}

/// `n` context rows (cin, cpos, crings uploaded) through fc, the hidden norm and each layer's k, v into the rings.
pub fn ingestPass(dr: *Drafter, s: cuda.Stream, n: usize) !void {
    try lin(dr, s, dr.cin, 5 * D, dr.fc, dr.c1, n, false);
    try rmsnorm(dr, s, dr.c1, D, dr.hnorm, dr.ctx, 0, n);
    for (dr.layers, 0..) |l, li| {
        const done = if (dr.p5) |p5| try p5.tryIngestKv(dr, s, li, n) else false;
        if (!done) try lin(dr, s, dr.ctx, D, l.kv, dr.ckv, n, false);
        var a: cuda.Args = .{};
        a.add(dr.ckv);
        a.add(l.kn);
        a.add(dr.cpos);
        a.add(dr.crings);
        a.add(@as(i32, @intCast(li)));
        a.add(df.EPS);
        a.add(df.THETA);
        try go(dr.k.ctx_kv, .{ .x = @intCast(n), .y = 8 }, 64, s, &a);
    }
}

fn conv(dr: *const Drafter, s: cuda.Stream, z: u64, which: i32, base: u64, out: u64, add: bool, m: usize) !void {
    var a: cuda.Args = .{};
    a.add(z);
    a.add(dr.dyn);
    a.add(which);
    a.add(base);
    a.add(out);
    a.add(@as(i32, @intFromBool(add)));
    try go(dr.k.conv, .{ .x = @intCast(m), .y = cols(D) }, 256, s, &a);
}

/// Keys at most a block row of the pass sees: its ring window (from its start, at most WIN) and the block's.
fn mostKeys(dr: *const Drafter, off: usize, S: usize) usize {
    var most: i64 = 0;
    for (dr.h_starts[off..][0..S], dr.h_froms[off..][0..S]) |start, from| most = @max(most, @min(@max(start - @max(from, 0), 0), df.WIN - 1));
    return @as(usize, @intCast(most)) + df.BLOCK;
}

/// Measured (tf-cuda-test dflash-attn, lab card 3): the fused launch wins at one stream and at 300 keys; past ~500 keys
const fused_keys = 512;

/// Kernel selection for block attention, baked into `df.BlockGraphKey`:
pub fn attnMode(tip: bool, mma: bool, S: usize, keys: usize) u8 {
    if (mma and keys > fused_keys) return 3;
    if (!tip and (S <= 2 or keys <= fused_keys)) return 0;
    return if (tip) 2 else 1;
}

/// The block's attention for layer `li` into dr.att. Same bytes as the tip: df_attn_fused (the chunks' partials and
fn attention(dr: *const Drafter, st: cuda.Stream, li: usize, S: usize, mode: u8) !void {
    var a: cuda.Args = .{};
    for ([_]u64{ dr.q, dr.kb, dr.vb, dr.rings, dr.starts, dr.froms }) |p| a.add(p);
    a.add(@as(i32, @intCast(li)));
    a.add(df.SCALE);
    if (mode == 0) {
        a.add(dr.att);
        return go(dr.k.attn_fused, .{ .x = @intCast(S), .y = 8, .z = df.BLOCK }, 512, st, &a);
    }
    for ([_]u64{ dr.pm, dr.pl, dr.pacc }) |p| a.add(p);
    if (mode == 3) {
        try go(dr.k.attn_mma, .{ .x = @intCast(S), .y = 8, .z = df.CH }, 128, st, &a);
    } else {
        try go(dr.k.attn_part, .{ .x = @intCast(S), .y = 8, .z = df.CH }, 256, st, &a);
    }
    var b: cuda.Args = .{};
    for ([_]u64{ dr.pm, dr.pl, dr.pacc, dr.att }) |p| b.add(p);
    try go(dr.k.attn_merge, .{ .x = @intCast(S * df.BLOCK), .y = df.QH }, df.HD, st, &b);
}

/// The block pass for `S` streams (tables uploaded for `sp`): the target's embedding, 5 layers (data-parallel on `sp.co
pub fn pass(dr: *Drafter, comptime Tri: type, e: anytype, tri: Tri, S: usize, p_rows: usize, sp: df.Split) !void {
    const M = S * df.BLOCK;
    const my_s = sp.count;
    const keys = mostKeys(dr, sp.off, my_s);
    const mode = attnMode(dr.tip, dr.mma, my_s, keys);
    const st = e.stream.*;
    const sc = try e.reserve(M);
    if (dr.graph_off or !window_graph.enabled()) {
        return passBody(dr, Tri, e, tri, sc, S, p_rows, sp, mode);
    }
    const e_gen: u64 = if (e.fitq) |k| k.gen else 0;
    const dr_gen: u64 = if (dr.kit) |k| k.gen else 0;
    const kit_gen: u64 = e_gen ^ (dr_gen *% 0x9e3779b97f4a7c15);
    const fitq_head: u64 = if (e.fitq) |k| k.head else 0;
    if (dr.block_graphs_gen != kit_gen) {
        dr.block_graphs.clear();
        dr.block_graphs_gen = kit_gen;
    }
    const P: usize = if (dr.head64) p_rows else df.BLOCK;
    const key: df.BlockGraphKey = .{
        .s = @intCast(S),
        .p = @intCast(p_rows),
        .attn_mode = mode,
        .dp = sp.dp,
        .gather_mixed = sp.dp and sc.cap >= 2 * sp.half * P,
        .sc_h = sc.h,
        .sc_mixed = sc.mixed,
        .sc_xsm = sc.xsm,
        .kit_gen = kit_gen,
        .fitq_head = fitq_head,
    };
    if (dr.block_graphs.lookup(key)) |exec| return exec.launchOn(st);
    var graph = recordPass(dr, Tri, e, tri, sc, S, p_rows, sp, mode, st) catch |err| {
        std.log.warn("dflash2 block graph off: capture failed ({s}), eager from here", .{@errorName(err)});
        dr.graph_off = true;
        return passBody(dr, Tri, e, tri, sc, S, p_rows, sp, mode);
    };
    defer graph.deinit();
    var exec = graph.instantiate() catch |err| {
        std.log.warn("dflash2 block graph off: instantiate failed ({s}), eager from here", .{@errorName(err)});
        dr.graph_off = true;
        return passBody(dr, Tri, e, tri, sc, S, p_rows, sp, mode);
    };
    exec.upload(st) catch |err| {
        exec.deinit();
        std.log.warn("dflash2 block graph off: upload failed ({s}), eager from here", .{@errorName(err)});
        dr.graph_off = true;
        return passBody(dr, Tri, e, tri, sc, S, p_rows, sp, mode);
    };
    dr.block_graphs.put(key, exec);
    return exec.launchOn(st);
}

fn recordPass(dr: *Drafter, comptime Tri: type, e: anytype, tri: Tri, sc: anytype, S: usize, p_rows: usize, sp: df.Split, mode: u8, st: cuda.Stream) !cuda.graph.Graph {
    try cuda.graph.beginCapture(st, .thread_local);
    passBody(dr, Tri, e, tri, sc, S, p_rows, sp, mode) catch |err| {
        if (cuda.graph.endCapture(st)) |g| {
            var discarded = g;
            discarded.deinit();
        } else |_| {}
        return err;
    };
    return cuda.graph.endCapture(st);
}

fn passBody(dr: *Drafter, comptime Tri: type, e: anytype, tri: Tri, sc: anytype, S: usize, p_rows: usize, sp: df.Split, mode: u8) !void {
    const my_s = sp.count;
    const my_m = my_s * df.BLOCK;
    const st = e.stream.*;
    // the target's embedding: written into every stream of the scratch's rows, stream 0 taken
    try tri.embedRows(e.table.view(), dr.ids, sc.h, D, wt.streams, my_m);
    {
        var a: cuda.Args = .{};
        a.add(sc.h);
        a.add(dr.x);
        try go(dr.k.stream0, .{ .x = @intCast(my_m), .y = cols(D) }, 256, st, &a);
    }
    const p5_st = if (cuda.fitq.p5.on()) dr.p5 else null;
    for (dr.layers, 0..) |l, li| {
        const lp = if (p5_st) |p5| p5.layers[li] else null;
        // attention, wrapped in the attention conv
        if (p5_st) |p5| {
            if (li == 0) {
                if (lp.?.a_proj_fed) |fl| {
                    try p5.rmsnormRot512(st, dr.x, l.in_norm, dr.y, fl.isign, dr.kit.?.x, my_m);
                    try dr.kit.?.runFed(st, fl, my_m);
                } else {
                    try rmsnorm(dr, st, dr.x, D, l.in_norm, dr.y, 0, my_m);
                    try lin(dr, st, dr.y, D, l.a_proj, dr.dyn, my_m, false);
                }
            } else {
                const prev = dr.layers[li - 1];
                if (lp.?.a_proj_fed) |fl| {
                    try p5.convRmsnormRot512(st, dr.a, dr.dyn, 1, prev.m_base + 2 * D * 2, dr.x, l.in_norm, dr.y, fl.isign, dr.kit.?.x, my_m);
                    try dr.kit.?.runFed(st, fl, my_m);
                } else {
                    try p5.convRmsnorm(st, dr.a, dr.dyn, 1, prev.m_base + 2 * D * 2, dr.x, l.in_norm, dr.y, my_m);
                    try lin(dr, st, dr.y, D, l.a_proj, dr.dyn, my_m, false);
                }
            }
            if (lp.?.qkv_ok and my_m <= 8) {
                try p5.convRot512Multi(st, dr.y, dr.dyn, 0, l.a_base, 0, &lp.?.qkv_signs, my_m);
                if (my_m <= 4) try dr.kit.?.k.decode4(st, .t6, &lp.?.qkv_segs, @intCast(my_m), &lp.?.qkv_vs) else try dr.kit.?.k.decode(st, .t6, &lp.?.qkv_segs, @intCast(my_m));
            } else {
                try conv(dr, st, dr.y, 0, l.a_base, dr.y2, false, my_m);
                try lin(dr, st, dr.y2, D, l.qkv, dr.qkv, my_m, false);
            }
        } else {
            try rmsnorm(dr, st, dr.x, D, l.in_norm, dr.y, 0, my_m);
            try lin(dr, st, dr.y, D, l.a_proj, dr.dyn, my_m, false);
            try conv(dr, st, dr.y, 0, l.a_base, dr.y2, false, my_m);
            try lin(dr, st, dr.y2, D, l.qkv, dr.qkv, my_m, false);
        }
        {
            var a: cuda.Args = .{};
            a.add(dr.qkv);
            a.add(@as(i32, @intCast(df.QKV)));
            a.add(l.qn);
            a.add(l.kn);
            a.add(dr.bpos);
            a.add(df.EPS);
            a.add(df.THETA);
            a.add(dr.q);
            a.add(dr.kb);
            a.add(dr.vb);
            try go(dr.k.block_qkv, .{ .x = @intCast(my_m), .y = df.QH + 8 }, 64, st, &a);
        }
        try attention(dr, st, li, my_s, mode);
        try lin(dr, st, dr.att, df.QW, l.o, dr.a, my_m, false);
        // the MLP, wrapped in the MLP conv
        if (p5_st) |p5| {
            if (lp.?.m_proj_fed) |fl| {
                try p5.convRmsnormRot512(st, dr.a, dr.dyn, 1, l.a_base + 2 * D * 2, dr.x, l.post_norm, dr.y, fl.isign, dr.kit.?.x, my_m);
                try dr.kit.?.runFed(st, fl, my_m);
            } else {
                try p5.convRmsnorm(st, dr.a, dr.dyn, 1, l.a_base + 2 * D * 2, dr.x, l.post_norm, dr.y, my_m);
                try lin(dr, st, dr.y, D, l.m_proj, dr.dyn, my_m, false);
            }
            if (lp.?.gu_ok and my_m <= 8) {
                try p5.convRot512Multi(st, dr.y, dr.dyn, 0, l.m_base, 0, &lp.?.gu_signs, my_m);
                if (my_m <= 4) try dr.kit.?.k.decode4(st, .t6, &lp.?.gu_segs, @intCast(my_m), &lp.?.gu_vs) else try dr.kit.?.k.decode(st, .t6, &lp.?.gu_segs, @intCast(my_m));
            } else {
                try conv(dr, st, dr.y, 0, l.m_base, dr.y2, false, my_m);
                try lin(dr, st, dr.y2, D, l.gu, dr.gu, my_m, false);
            }
            if (lp.?.down_fed) |fl| {
                try p5.swigluRot512(st, dr.gu, fl.isign, dr.kit.?.x, my_m);
                try dr.kit.?.runFed(st, fl, my_m);
            } else {
                var a: cuda.Args = .{};
                a.add(dr.gu);
                a.add(dr.act);
                a.add(@as(i32, @intCast(df.FF)));
                try go(dr.k.swiglu, .{ .x = @intCast(my_m), .y = cols(df.FF) }, 256, st, &a);
                try lin(dr, st, dr.act, df.FF, l.down, dr.a, my_m, false);
            }
            if (li + 1 == dr.layers.len) try conv(dr, st, dr.a, 1, l.m_base + 2 * D * 2, dr.x, true, my_m);
        } else {
            try conv(dr, st, dr.a, 1, l.a_base + 2 * D * 2, dr.x, true, my_m);
            try rmsnorm(dr, st, dr.x, D, l.post_norm, dr.y, 0, my_m);
            try lin(dr, st, dr.y, D, l.m_proj, dr.dyn, my_m, false);
            try conv(dr, st, dr.y, 0, l.m_base, dr.y2, false, my_m);
            try lin(dr, st, dr.y2, D, l.gu, dr.gu, my_m, false);
            {
                var a: cuda.Args = .{};
                a.add(dr.gu);
                a.add(dr.act);
                a.add(@as(i32, @intCast(df.FF)));
                try go(dr.k.swiglu, .{ .x = @intCast(my_m), .y = cols(df.FF) }, 256, st, &a);
            }
            try lin(dr, st, dr.act, df.FF, l.down, dr.a, my_m, false);
            try conv(dr, st, dr.a, 1, l.m_base + 2 * D * 2, dr.x, true, my_m);
        }
    }
    // every prediction row normed into the scratch's head input (and its 32-group sums), through the target's own head;
    const P: usize = if (dr.head64) p_rows else df.BLOCK;
    const M_head = S * P;
    const my_m_head = my_s * P;
    if (sp.dp) {
        const half_m = sp.half * P;
        const n_gather = half_m * D * 2;
        const x = dr.exchange.?;
        if (sc.cap >= 2 * half_m) {
            const mine = sc.mixed + dr.rank * n_gather;
            try rmsnormOut(dr, st, dr.x, D, dr.norm, mine, 0, my_m_head, p_rows);
            try x.gather(x.ctx, mine, sc.mixed, n_gather, st.handle);
        } else {
            // odd S with scratch capped below 2 * half_m: gather in dr.y (always MAX_M rows) then copy M_head rows to s
            const mine = dr.y + dr.rank * n_gather;
            try rmsnormOut(dr, st, dr.x, D, dr.norm, mine, 0, my_m_head, p_rows);
            try x.gather(x.ctx, mine, dr.y, n_gather, st.handle);
            try copy(st, sc.mixed, dr.y, M_head * D * 2);
        }
    } else {
        try rmsnormOut(dr, st, dr.x, D, dr.norm, sc.mixed, sc.xsm, M_head, p_rows);
    }
    var p: batch.Pass(Tri) = .{ .gpa = e.gpa, .io = e.io, .stream = st, .tri = tri, .k = &e.batch_k, .s = sc, .m = e.model(), .seq = undefined, .hooks = .{ .logits = .none } };
    const n_cols = if (dr.world == 1) df.VOCAB else p.headCols();
    const chunks = (n_cols + 4095) / 4096;
    const best = if (dr.world == 1) dr.gtk else dr.xg.?.ptr + dr.rank * M_head * df.CW * 4;
    const b0 = (M_head + 1) / 2;
    if (dr.head64 and !dr.tip and p.k.fitq != null and p.m.head.fitq != null and M_head > 64 and b0 <= p.k.fitq.?.head_rows) {
        if (dr.world > 1) if (p.m.tp2) |t| if (t.rank != dr.rank) return error.BadRank;
        const kit = p.k.fitq.?;
        const f = p.m.head.fitq.?;
        const tab = try kit.table(f.first(), kit.head);
        const b1 = M_head - b0;
        try kit.run(st, tab, sc.mixed, b0);
        try top16Part(dr, st, kit.head, n_cols, dr.rank * n_cols, 0, b0, chunks);
        try kit.run(st, tab, sc.mixed + b0 * D * 2, b1);
        try top16Part(dr, st, kit.head, n_cols, dr.rank * n_cols, b0, b1, chunks);
    } else {
        const h = try head(dr, &p, M_head); // this rank's vocabulary columns (all of them on one card)
        try top16Part(dr, st, h.at, h.cols, dr.rank * h.cols, 0, M_head, chunks);
    }
    {
        var b: cuda.Args = .{};
        b.add(dr.pv);
        b.add(dr.pi);
        b.add(@as(i32, @intCast(chunks)));
        b.add(best);
        try go(dr.k.top16_merge, .{ .x = @intCast(M_head) }, 256, st, &b);
    }
    if (dr.world > 1) {
        const x = dr.exchange.?;
        try x.gather(x.ctx, best, dr.xg.?.ptr, M_head * df.CW * 4, st.handle);
    }
    // Only rank 0 runs select() and reads dr.g; skip the selector projection on peer ranks.
    if (dr.rank == 0) try lin(dr, st, sc.mixed, D, dr.hproj, dr.g, M_head, true);
}

/// The target's head over the pass's `M` normed rows (the scratch's mixed): this rank's vocabulary columns (`cols`; all
fn head(dr: *const Drafter, p: anytype, M: usize) !Head {
    if (dr.world > 1) if (p.m.tp2) |t| if (t.rank != dr.rank) return error.BadRank;
    const n = if (dr.world == 1) df.VOCAB else p.headCols();
    if (!dr.tip) if (p.k.fitq) |kit| if (p.m.head.fitq) |f| if (M <= kit.head_rows) {
        try kit.run(p.stream, try kit.table(f.first(), kit.head), p.s.mixed, M);
        return .{ .at = kit.head, .cols = n };
    };
    if (dr.world == 1) try p.projectHead(dr.logits, M) else try p.projectHeadLocal(dr.logits, M);
    return .{ .at = dr.logits, .cols = n };
}

const Head = struct { at: u64, cols: usize };

comptime {
    std.debug.assert((df.VOCAB + 4095) / 4096 <= 64); // df_top16_merge's shared rows: 64 chunks' 16 at most
    std.debug.assert(df.VOCAB / 2 == 124160 and df.VOCAB % 2 == 0); // --tp 2's vocabulary halves (TENSORSPLIT_FN §3.2)
}
