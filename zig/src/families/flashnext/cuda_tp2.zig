//! Flash-Next on two cards split by heads (TP2, FITQ files): the pass's exchanges over the direct-write mailbox.
const std = @import("std");
const cuda = @import("cuda");
const tp = @import("tp");
const wt = @import("cuda_prompt_wt.zig");
const moe = @import("cuda_batch_moe.zig");
const Layer = @import("cuda_prompt_load.zig").Layer;
const plan = @import("cuda_shared_plan.zig");

const dims = wt.dims;
const slots = wt.slots;
const vocab = wt.vocab;
const out_sk = wt.out_sk;

/// TF_FLASHNEXT_TP2_EXACT=1: the verification mode. Every expert slot crosses in fp32 (each slot is one card's: its
pub fn exactOn() bool {
    // the startup check refused every malformed value already, so a plain default stands here
    return @import("sys").environment.read(bool, "TF_FLASHNEXT_TP2_EXACT", false) catch false;
}

/// TF_FLASHNEXT_TP2_SUM_F32 (default 1): serving's expert sums cross in fp32 (10 KiB a row); 0: in bf16 (5 KiB), each
pub fn sumF32On() bool {
    return true;
}

/// TF_FLASHNEXT_TP2_SUM_Q16 (default 1): 1 sends per-256-col block-scaled int16 (15-bit mantissa, 5.28 KiB/row =
pub fn sumQ16On() bool {
    // the startup check refused every malformed value already, so a plain default stands here
    return @import("sys").environment.read(bool, "TF_FLASHNEXT_TP2_SUM_Q16", true) catch true;
}

/// Lossless warp BF16-EP32 packer (100% bit-exact BF16) on decode/verify.
pub fn bf16PackOn() bool {
    return true;
}

/// A row's best token on one card for the cross-card pick (fn_round_argmax_part); tp.mailbox.Mailbox.pick's pair.
pub const Pair = extern struct { v: f32, id: u32 };

comptime {
    std.debug.assert(@sizeOf(Pair) == 8);
}

/// A rank's half of the two-card split: the exchange, its rank and modes, the head's pick and top-k kernels.
pub const Tp2 = struct {
    x: *tp.mailbox.Mailbox,
    rank: usize,
    exact: bool,
    sum_f32: bool,
    sum_q16: bool,
    bf16_pack: bool,
    module: cuda.Module,
    part: cuda.Function,
    topk_fn: cuda.Function,

    /// The rank's TP2 state over `x` (opened on the rank session's link; this owns it from here).
    pub fn create(gpa: std.mem.Allocator, d: *const cuda.Driver, x: *tp.mailbox.Mailbox, rank: usize) !*Tp2 {
        if (rank > 1) return error.BadRank;
        const t = try gpa.create(Tp2);
        errdefer gpa.destroy(t);
        var module = try cuda.Module.load(d, cuda.kernels.flashnext_mtp);
        errdefer module.unload();
        t.* = .{
            .x = x,
            .rank = rank,
            .exact = exactOn(),
            .sum_f32 = sumF32On(),
            .sum_q16 = sumQ16On(),
            .bf16_pack = bf16PackOn(),
            .module = module,
            .part = try module.function("fn_round_argmax_part"),
            .topk_fn = try module.function("fn_row_topk"),
        };
        const sum_desc: []const u8 = if (t.exact) "slot by slot in fp32 (verification: one card's bits)" else if (t.sum_q16) "in q16 (15-bit block-scaled)" else if (t.sum_f32) "in fp32" else if (t.bf16_pack) "in bf16 (ep32 packed >=8r)" else "in bf16";
        std.log.info("flashnext: two cards split by heads, rank {d}, inboxes in {s} memory, expert sums {s}, bf16_pack={s}, shared expert {t}{s}", .{ rank, if (x.isDirect()) "card" else "host", sum_desc, if (t.bf16_pack) "ep32" else "off", plan.current(), if (t.exact and plan.requested() == .width) " (width asked: columns in verification mode)" else "" });
        return t;
    }

    /// After the engine's stream has drained: the exchange closed, the module unloaded.
    pub fn destroy(t: *Tp2, gpa: std.mem.Allocator) void {
        @import("cuda_tp2_xchg.zig").close(gpa, t.x);
        t.module.unload();
        gpa.destroy(t);
    }

    /// At a host-visible boundary after the stream's sync: a peer that failed or timed out is an error here.
    pub fn check(t: *Tp2) !void {
        try t.x.check();
    }
};

/// A prompt chunk's two halves' exchange stream (cuda_tp2_halves.zig): each half's input ready on the pass's stream
pub const Side = struct {
    stream: cuda.Stream,
    fork: [2]cuda.Event,
    done: [2]cuda.Event,

    pub fn init(d: *const cuda.Driver) !Side {
        var stream = if (@import("dflash.zig").overlapOptOn())
            try cuda.Stream.initPriority(d, .highest)
        else
            try cuda.Stream.init(d, true);
        errdefer stream.deinit();
        var f0 = try cuda.Event.init(d, false);
        errdefer f0.deinit();
        var f1 = try cuda.Event.init(d, false);
        errdefer f1.deinit();
        var d0 = try cuda.Event.init(d, false);
        errdefer d0.deinit();
        return .{ .stream = stream, .fork = .{ f0, f1 }, .done = .{ d0, try cuda.Event.init(d, false) } };
    }

    pub fn deinit(x: *Side) void {
        for (&x.fork) |*e| e.deinit();
        for (&x.done) |*e| e.deinit();
        x.stream.deinit();
    }
};

/// A half's place on the side stream: its event pair.
pub const Ov = struct {
    side: *Side,
    slot: u1,

    /// The side stream after what `main` has queued so far.
    fn fork(o: Ov, main: cuda.Stream) !cuda.Stream {
        try o.side.fork[o.slot].record(main);
        try o.side.stream.wait(o.side.fork[o.slot]);
        return o.side.stream;
    }

    fn done(o: Ov) !void {
        try o.side.done[o.slot].record(o.side.stream);
    }

    /// `main` after the half's last exchange.
    fn join(o: Ov, main: cuda.Stream) !void {
        try main.wait(o.side.done[o.slot]);
    }
};

/// The mixer's out projection on two cards: each card's gated rows `x` [n][3072] (its heads) gathered into the whole
pub fn out(pass: anytype, t: *Tp2, x: u64, lw: *const Layer) !usize {
    const s = pass.s;
    const n = pass.rows;
    const width = lw.heads.valueDim();
    if (lw.out.fitq == null or !lw.heads.eql(.half) or 2 * width != wt.out_k or n == 0 or n > s.cap) return error.UnexpectedTensor;
    if (pass.ov) |o| {
        const st = (try o.fork(pass.stream)).handle;
        try t.x.gatherRows(s.rank_input, x, n, width * 2, st);
        try o.done();
        pass.deferred = lw;
        return 0;
    }
    if (t.bf16_pack and n >= 8 and n <= 128 and t.x.canGatherRowsEp32(n, width * 2)) {
        try t.x.gatherRowsEp32(s.rank_input, x, n, width * 2, pass.stream.handle);
    } else {
        try t.x.gatherRows(s.rank_input, x, n, width * 2, pass.stream.handle);
    }
    return project(pass, lw);
}

/// A half's out projection once its gathered input has landed.
pub fn finishOut(pass: anytype, lw: *const Layer) !usize {
    const o = pass.ov orelse return error.UnexpectedTensor;
    try o.join(pass.stream);
    return project(pass, lw);
}

fn project(pass: anytype, lw: *const Layer) !usize {
    const s = pass.s;
    // a FITQ out projection makes its own 8-bit rows from the whole gathered input: no gate sums
    if (pass.out_bf16) return pass.lane(s.rank_input, s.dummy, lw.out, pass.k.fitq.?.ybf, s.dummy, pass.rows, 1);
    return pass.lane(s.rank_input, s.dummy, lw.out, s.dummy, s.part, pass.rows, out_sk);
}

/// The value y's slots start from on two cards: -0.0, so that a slot the other card writes sums to that card's value
pub const y_fill: u32 = 0x8000_0000;

/// y [pairs][dims] fp32 set to -0.0 before the routed experts: the rows `rows` covers.
pub fn clearY(pass: anytype, rows: usize) !void {
    const d = pass.stream.d;
    try d.check(d.api.cuMemsetD32Async(pass.s.y, y_fill, rows * slots * dims, pass.stream.handle), "cuMemsetD32Async");
}

/// Masking parameters for `fn_moe_sum_masked` when `clearY` was skipped on serving TP2.
pub const MaskedSum = struct {
    picks_ep: u64,
    skip: i32,
    has_shared: bool,
    shared_bf16: u64,
};

/// After both cards' experts and shared halves are in y: the exchange that leaves the layer's MoE output pending.
pub fn expertSum(pass: anytype, t: *Tp2, n: usize, masked: ?MaskedSum) !void {
    const s = pass.s;
    if (!t.exact) {
        const wire: tp.mailbox.Mailbox.WireMode = if (t.sum_q16) .q16 else if (t.sum_f32) .f32 else if (t.bf16_pack and n >= 8) .bf16_ep32 else .bf16;
        if (pass.ov == null) if (masked) |ms| {
            if (comptime @hasField(@TypeOf(pass.*), "moe_fuse_wb")) {
                if (pass.moe_fuse_wb and t.x.canSumMoeWb(n, dims, wt.streams)) {
                    try t.x.sumMoeWb(s.y, s.wts, ms.picks_ep, ms.shared_bf16, s.moe_f32, s.h, s.pss, s.inj, n, dims, wt.streams, slots, ms.skip, ms.has_shared, wire, pass.stream.handle);
                    pass.pss_ready = true;
                    pass.moe_fuse_wb = false;
                    return;
                }
            }
            if (wire == .f32 and t.x.canSumMoeMasked(n, dims)) {
                try t.x.sumMoeMasked(s.y, s.wts, ms.picks_ep, ms.shared_bf16, s.moe_f32, n, dims, slots, ms.skip, ms.has_shared, pass.stream.handle);
                pass.pending_f32 = true;
                return;
            }
            if (wire != .f32 and t.x.canSumMoeWb(n, dims, wt.streams)) {
                try t.x.sumMoeWb(s.y, s.wts, ms.picks_ep, ms.shared_bf16, s.moe_f32, 0, 0, 0, n, dims, wt.streams, slots, ms.skip, ms.has_shared, wire, pass.stream.handle);
                pass.pending_f32 = true;
                return;
            }
        };
        if (pass.ov != null and t.sum_q16) if (masked) |ms| if (t.x.canPackMoeQ16(n, dims)) {
            try t.x.packMoeQ16(s.y, s.wts, ms.picks_ep, ms.shared_bf16, s.rank_result, n, dims, slots, ms.skip, ms.has_shared, pass.stream.handle);
            pass.pending_f32 = true;
            const o = pass.ov.?;
            const st = try o.fork(pass.stream);
            try t.x.sumQ16Packed(s.rank_result, s.moe_f32, n * dims, st.handle);
            try o.done();
            pass.side_sum = true;
            return;
        };
        if (masked) |ms| {
            try moe.sumSlotsMasked(pass, 0, n, ms.picks_ep, ms.skip, ms.has_shared, ms.shared_bf16);
        } else {
            try moe.sumSlots(pass, 0, n);
        }
        // rank_result [cap][dims] fp32 holds the bf16 rows: each card's sum rounded once, the two added in fp32
        if (!t.sum_f32 and !t.sum_q16) try pass.sumSlices(s.moe_f32, s.rank_result, true, n * dims, 1);
        pass.pending_f32 = true;
    }
    const st = if (pass.ov) |o| try o.fork(pass.stream) else pass.stream;
    if (t.exact) {
        try t.x.sum(s.y, s.y, n * slots * dims, .f32, st.handle);
    } else if (t.sum_q16) {
        try t.x.sumQ16(s.moe_f32, s.moe_f32, s.rank_result, n * dims, st.handle);
    } else if (t.sum_f32) {
        try t.x.sum(s.moe_f32, s.moe_f32, n * dims, .f32, st.handle);
    } else {
        const kit = pass.k.fitq orelse return error.UnsupportedQuantization;
        try t.x.sum(s.rank_result, s.rank_result, n * dims, .bf16, st.handle);
        try kit.widen(st, s.rank_result, s.moe_f32, n * dims);
    }
    if (pass.ov) |o| {
        try o.done();
        pass.side_sum = true;
    }
}

/// Before a half's write-back reads its MoE output: the side stream's sum joined (no-op elsewhere).
pub fn settle(pass: anytype) !void {
    if (!pass.side_sum) return;
    pass.side_sum = false;
    try pass.ov.?.join(pass.stream);
}

/// The split output layer's block of `b` rows in the kit's head rows (this card's `half` vocabulary columns, pitch
pub fn headBlock(pass: anytype, t: *Tp2, rows: u64, half: usize, b: usize, dst: u64, pairs: u64) !void {
    if (2 * half != vocab) return error.UnexpectedTensor;
    if (pairs == 0) return t.x.gatherRows(dst, rows, b, half * 2, pass.stream.handle);
    var a: cuda.Args = .{};
    a.add(rows);
    a.add(@as(c_int, @intCast(half)));
    a.add(@as(c_longlong, @intCast(half)));
    a.add(@as(c_uint, @intCast(t.rank * half)));
    a.add(@as(c_int, @intFromBool(t.rank == 0)));
    a.add(pairs);
    try cuda.launch.launch(t.part, .{ .grid = .{ .x = @intCast(b) }, .block = .{ .x = 1024 } }, pass.stream, &a);
}

/// The `n` rows' pairs (headBlock's) to each row's best over the whole vocabulary on both cards: one card's
pub fn pick(pass: anytype, t: *Tp2, pairs: u64, n: usize) !void {
    try t.x.pick(pairs, n, pass.stream.handle);
}

/// Largest `top_k` handled by the cross-card sampled verify head (DF-1b): each card extracts local top-k from its
pub const topk_max: usize = 256;

/// Per-rank slab layout for `rows` rows × `k` top-k candidates (`vals` u16 then `cols` i32, both 16-byte aligned).
pub const TopkLayout = struct { v_bytes: usize, c_bytes: usize, slab: usize };

pub fn topkLayout(rows: usize, k: usize) TopkLayout {
    const v_bytes = std.mem.alignForward(usize, rows * k * 2, 16);
    const c_bytes = std.mem.alignForward(usize, rows * k * 4, 16);
    return .{ .v_bytes = v_bytes, .c_bytes = c_bytes, .slab = v_bytes + c_bytes };
}

/// Extract this rank's local top-`k` over block `[r0, r0 + b)` of `kit.head` (`[b, half]` bf16) into this rank's slab.
pub fn headTopkBlock(pass: anytype, t: *Tp2, rows_ptr: u64, half: usize, b: usize, r0: usize, total: usize, k: usize, buf: u64) !void {
    if (2 * half != vocab or k == 0 or k > topk_max) return error.UnexpectedTensor;
    const lay = topkLayout(total, k);
    const mine = buf + t.rank * lay.slab;
    var a: cuda.Args = .{};
    a.add(rows_ptr);
    a.add(@as(c_int, @intCast(half)));
    a.add(@as(c_longlong, @intCast(half)));
    a.add(@as(c_int, @intCast(k)));
    a.add(mine + r0 * k * 2);
    a.add(mine + lay.v_bytes + r0 * k * 4);
    try cuda.launch.launch(t.topk_fn, .{ .grid = .{ .x = @intCast(b) }, .block = .{ .x = 1024 } }, pass.stream, &a);
}

/// Gather both ranks' `[total][k]` top-k slabs in place into `buf` (`[2][slab]`).
pub fn gatherTopk(pass: anytype, t: *Tp2, total: usize, k: usize, buf: u64) !void {
    const lay = topkLayout(total, k);
    try t.x.allGatherBytes(buf + t.rank * lay.slab, buf, lay.slab, pass.stream.handle);
}

/// BF16 total order matching `fn_row_topk`'s `order_key`: larger value -> larger key, `-0.0` equals `+0.0`.
pub fn orderKey(u: u16) u16 {
    const x: u16 = if (u == 0x8000) 0 else u;
    return if ((x & 0x8000) != 0) ~x else (x | 0x8000);
}

pub const TopkCand = struct {
    ok: u16,
    val: u16,
    col: i32,
    pub fn better(_: void, a: TopkCand, b: TopkCand) bool {
        return a.ok > b.ok or (a.ok == b.ok and a.col < b.col);
    }
};

/// Merge rank 0's and rank 1's local top-`k_in` candidates into the global top-`k_out` (`orderKey` desc, global col asc
pub fn mergeTopkRow(k_in: usize, k_out: usize, half: usize, r0_v: []const u16, r0_c: []const i32, r1_v: []const u16, r1_c: []const i32, out_v: []u16, out_c: []i32) !void {
    if (k_in == 0 or k_out == 0 or k_out > k_in or k_in > topk_max) return error.ProposalScoreShape;
    if (r0_v.len < k_in or r0_c.len < k_in or r1_v.len < k_in or r1_c.len < k_in or out_v.len < k_out or out_c.len < k_out) return error.ProposalScoreShape;
    if (r0_c[0] < 0 or r1_c[0] < 0) return error.ProposalNonfinite;
    var buf: [2 * topk_max]TopkCand = undefined;
    const h: i32 = @intCast(half);
    for (0..k_in) |i| {
        const c0 = r0_c[i];
        if (c0 < 0 or c0 >= h) return error.ProposalNonfinite;
        const v0 = r0_v[i];
        buf[i] = .{ .ok = orderKey(v0), .val = v0, .col = c0 };
        const c1 = r1_c[i];
        if (c1 < 0 or c1 >= h) return error.ProposalNonfinite;
        const v1 = r1_v[i];
        buf[k_in + i] = .{ .ok = orderKey(v1), .val = v1, .col = c1 + h };
    }
    std.mem.sort(TopkCand, buf[0 .. 2 * k_in], {}, TopkCand.better);
    for (0..k_out) |i| {
        out_v[i] = buf[i].val;
        out_c[i] = buf[i].col;
    }
}

/// Merge one row from the gathered `[2][slab]` top-k host buffer and draw its token under `sm` (greedy or sampled
pub fn drawMergedRow(gpa: std.mem.Allocator, raw: []const u8, total: usize, row: usize, k_in: usize, half: usize, position: u64, sm: ?@import("lanes").Sampling) !u32 {
    const lay = topkLayout(total, k_in);
    const s0 = raw[0..lay.slab];
    const s1 = raw[lay.slab..][0..lay.slab];
    const r0_v = @as([]const u16, @alignCast(std.mem.bytesAsSlice(u16, s0[row * k_in * 2 ..][0 .. k_in * 2])));
    const r0_c = @as([]const i32, @alignCast(std.mem.bytesAsSlice(i32, s0[lay.v_bytes + row * k_in * 4 ..][0 .. k_in * 4])));
    const r1_v = @as([]const u16, @alignCast(std.mem.bytesAsSlice(u16, s1[row * k_in * 2 ..][0 .. k_in * 2])));
    const r1_c = @as([]const i32, @alignCast(std.mem.bytesAsSlice(i32, s1[lay.v_bytes + row * k_in * 4 ..][0 .. k_in * 4])));
    const mtp = @import("cuda_mtp.zig");
    if (!mtp.isSampled(sm)) {
        var mv: [1]u16 = undefined;
        var mc: [1]i32 = undefined;
        try mergeTopkRow(k_in, 1, half, r0_v, r0_c, r1_v, r1_c, &mv, &mc);
        if (!std.math.isFinite(mtp.promote(mv[0]))) return error.ProposalNonfinite;
        return @intCast(mc[0]);
    }
    const s = sm.?;
    const k_out: usize = s.top_k;
    var mv: [topk_max]u16 = undefined;
    var mc: [topk_max]i32 = undefined;
    try mergeTopkRow(k_in, k_out, half, r0_v, r0_c, r1_v, r1_c, mv[0..k_out], mc[0..k_out]);
    var vals: [topk_max]f64 = undefined;
    var keys: [topk_max]u64 = undefined;
    for (0..k_out) |i| {
        vals[i] = mtp.promote(mv[i]);
        if (!std.math.isFinite(vals[i])) return error.ProposalNonfinite;
        keys[i] = @intCast(mc[i]);
    }
    return @intCast(try @import("lanes").sampling.choose(gpa, vals[0..k_out], keys[0..k_out], position, s));
}


test {
    _ = @import("cuda_tp2_test.zig");
}
