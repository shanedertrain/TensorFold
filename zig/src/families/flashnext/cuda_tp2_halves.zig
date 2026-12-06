//! Two cards split by heads: a prompt chunk as two half-chunks, each layer's exchanges of one half on a side stream
const std = @import("std");
const cuda = @import("cuda");
const batch = @import("cuda_batch.zig");
const tp2 = @import("cuda_tp2.zig");
const wt = @import("cuda_prompt_wt.zig");
const wg = @import("cuda_window_graph.zig");
const hg = @import("cuda_tp2_halves_graph.zig");

const taps_row = @import("dflash_taps.zig").row_bytes;

/// Rows from which a prompt forward runs as halves (below it the exchanges are small and nothing hides them).
pub const from_rows: usize = 128;

/// On by default when the copy engines carry the exchanges (TF_FLASHNEXT_TP2_HALVES=0 runs whole chunks, =1 halves with
pub fn on(e: anytype) bool {
    // the startup check refused every malformed value already, so a plain default stands here. Unset: halves run when t
    const env = @import("sys").environment;
    const off = env.read(bool, "TF_FLASHNEXT_TP2_HALVES", false) catch false;
    const on_ = env.read(bool, "TF_FLASHNEXT_TP2_HALVES", true) catch true;
    if (off == on_) return on_;
    return if (e.tp2) |t| t.x.copyEngine() else false;
}

/// Whether a prompt forward of `rows` rows of `seq` with `hooks` runs as halves: two cards, at least from_rows rows,
pub fn fits(e: anytype, seq: anytype, rows: usize, hooks: batch.Hooks) bool {
    if (hooks.halves) |given| return given;
    if (e.tp2 == null or !on(e) or rows < from_rows or seq.media != null) return false;
    if (hooks.logits == .all or hooks.keep != null or hooks.streams != 0 or hooks.moe_add != null) return false;
    for (hooks.marks) |m| if (m.base != 0) return false;
    return e.pockets.mask() == 0;
}

/// Engine.forward's prompt rows as halves (fits() first): chunks of up to twice the halves' rows, each split in two.
pub fn forward(e: anytype, comptime Tri: type, tri: Tri, seq: anytype, ids: []const u32, hooks: batch.Hooks) !void {
    try e.joinRollback();
    // the halves' exchanges overlap the other half's compute: the copy engines carry the big ones (never alone)
    if (e.tp2) |t| t.x.setCopyEngineScope(true);
    defer if (e.tp2) |t| t.x.setCopyEngineScope(false);
    const chunk_max = @min(ids.len, e.chunk);
    // Align half splits to multiples of 32 so 32-row chunked DeltaNet (TF_FLASHNEXT_GDN_CHUNK=1) keeps identical
    const h = @min(chunk_max, ((chunk_max + 1) / 2) + 31);
    const sc = try e.reserveHalves(h);
    const scores = try e.reserveScores(seq.cap, h);
    const side = try e.halvesSide();
    var p: [2]batch.Pass(Tri) = undefined;
    for (&p, sc, 0..) |*x, s, i| x.* = .{
        .gpa = e.gpa,
        .io = e.io,
        .stream = e.stream.*,
        .tri = tri,
        .k = &e.batch_k,
        .s = s,
        .m = if (seq.untaught) e.shipped() else e.model(),
        .seq = seq.view(scores),
        .hooks = hooks,
        .ov = .{ .side = side, .slot = @intCast(i) },
    };
    var at: usize = 0;
    while (at < ids.len) {
        const n = @min(chunk_max, ids.len - at);
        const last = at + n == ids.len;
        e.ngram.warmAhead(ids, at + n, @min(ids.len, at + n + chunk_max));
        const lh: ?[]u8 = if (last and hooks.logits != .none and hooks.host_logits) seq.logits else null;
        p[0].hooks.logits = .none;
        p[1].hooks.logits = if (last) hooks.logits else .none;
        // DFlash2's prompt taps: row i of the forward goes to tap row i (row-independent bits), so each half writes its
        const na = if (n >= 128) (n / 2) & ~@as(usize, 31) else (n + 1) / 2;
        const run_halves = n >= from_rows;
        if (hooks.taps) |t| {
            p[0].hooks.taps = .{ .f = t.f, .out = t.out + at * taps_row };
            p[1].hooks.taps = .{ .f = t.f, .out = t.out + (at + if (!run_halves) 0 else na) * taps_row };
        }
        if (!run_halves) {
            // a short tail: one pass, its exchanges on its own stream
            var one = p[1];
            one.ov = null;
            try one.chunk(ids[at..][0..n], seq.fed + at, lh);
        } else try chunk(e, Tri, &p, seq, ids[at..][0..n], seq.fed + at, na, lh);
        at += n;
    }
    if (hooks.logits == .none) try e.complete();
    seq.fed += ids.len;
}

fn hasMarks(h: batch.Hooks) bool {
    for (h.marks) |m| if (m.at != 0 or m.base != 0) return true;
    return false;
}

fn canGraph(e: anytype, h0: batch.Hooks, h1: batch.Hooks) bool {
    return @import("dflash.zig").overlapOptOn() and wg.enabled() and e.graphable() and !hasMarks(h0) and !hasMarks(h1);
}

fn canSparsePosInv(p: anytype) bool {
    return p.pos0 >= wt.dense_keys and (p.pos0 & 31) == 0;
}

fn makeKey(e: anytype, is_pair: bool, a: anytype, b: anytype, sa: anytype, sb: anytype, scores: u64, side: *tp2.Side) hg.Key {
    return .{
        .is_pair = is_pair,
        .na = @intCast(a.rows),
        .nb = @intCast(b.rows),
        .pos0_a = if (a.hooks.sparse_pos_inv) hg.sparse_pos_tag else @intCast(a.pos0),
        .pos0_b = if (b.hooks.sparse_pos_inv) hg.sparse_pos_tag else @intCast(b.pos0),
        .cap_a = @intCast(sa.cap),
        .cap_b = @intCast(sb.cap),
        .pieces_a = wg.pieces(sa),
        .pieces_b = wg.pieces(sb),
        .sc_a_h = a.s.h,
        .sc_b_h = b.s.h,
        .sc_cap = @intCast(a.s.cap),
        .scores = scores,
        .model_a = @intFromPtr(a.m.layers.ptr) | @as(u64, @intFromBool(sa.untaught)),
        .model_b = @intFromPtr(b.m.layers.ptr) | @as(u64, @intFromBool(sb.untaught)),
        .fitq_gen = if (e.fitq) |k| k.gen else 0,
        .logits_a = @intFromEnum(a.hooks.logits),
        .logits_b = @intFromEnum(b.hooks.logits),
        .taps_a_out = if (a.hooks.taps) |t| t.out else 0,
        .taps_a_skip = if (a.hooks.taps) |t| @intCast(t.skip) else 0,
        .taps_b_out = if (b.hooks.taps) |t| t.out else 0,
        .taps_b_skip = if (b.hooks.taps) |t| @intCast(t.skip) else 0,
        .side_stream = @intFromPtr(side.stream.handle),
    };
}

fn Body(comptime Tri: type) type {
    return struct {
        a: *batch.Pass(Tri),
        b: *batch.Pass(Tri),
        ids_a: []const u32,
        ids_b: []const u32,
        pub fn run(self: @This()) !void {
            try self.a.halfLaunch();
            try self.b.halfLaunch();
            const rep = self.a.m.layers.len > 0 and self.a.m.layers[0].heads.eql(.full);
            for (self.a.m.layers, 0..) |*lw, layer| {
                if (rep) {
                    if (layer == wt.ple_layer) try self.a.halfPle(lw, self.ids_a);
                    try self.a.mixerPart(lw, layer, .{});
                    try self.a.restPart(lw, layer, .{});
                    if (layer == wt.ple_layer) try self.b.halfPle(lw, self.ids_b);
                    try self.b.mixerPart(lw, layer, .{});
                    try self.b.restPart(lw, layer, .{});
                } else {
                    if (layer == wt.ple_layer) try self.a.halfPle(lw, self.ids_a);
                    try self.a.mixerPart(lw, layer, .{});
                    if (layer == wt.ple_layer) try self.b.halfPle(lw, self.ids_b);
                    try self.b.mixerPart(lw, layer, .{});
                    try self.a.restPart(lw, layer, .{});
                    try self.b.restPart(lw, layer, .{});
                }
            }
            // Drain both halves' side-stream exchanges before either head launches a main-stream gatherRows.
            try tp2.settle(self.a);
            try tp2.settle(self.b);
            try self.a.head(null);
            try self.b.head(null);
        }
    };
}

/// One chunk's rows at pos0 as the halves [0, na) and [na, n): per layer the first's mixer, the second's, then each
fn chunk(e: anytype, comptime Tri: type, p: *[2]batch.Pass(Tri), seq: anytype, ids: []const u32, pos0: usize, na: usize, logits_host: ?[]u8) !void {
    const a = &p[0];
    const b = &p[1];
    const half = [2][]const u32{ ids[0..na], ids[na..] };
    try a.halfStage(half[0], pos0);
    try b.halfStage(half[1], pos0 + na);
    const body: Body(Tri) = .{ .a = a, .b = b, .ids_a = half[0], .ids_b = half[1] };
    if (canGraph(e, a.hooks, b.hooks)) {
        a.hooks.sparse_pos_inv = canSparsePosInv(a);
        b.hooks.sparse_pos_inv = canSparsePosInv(b);
        defer {
            a.hooks.sparse_pos_inv = false;
            b.hooks.sparse_pos_inv = false;
        }
        const key = makeKey(e, false, a, b, seq, seq, a.seq.scores, a.ov.?.side);
        try e.graphs.halves.run(e.stream.*, key, body);
    } else try body.run();
    if (logits_host) |lh| {
        try e.complete();
        try cuda.memory.download(e.stream.d, b.s.logits, std.mem.sliceAsBytes(lh)[0 .. wt.vocab * 2]);
    }
}

/// Whether two prompt chunks `n0` and `n1` can run as an interleaved TP2 pair.
pub fn fitsPair(e: anytype, s0: anytype, n0: usize, s1: anytype, n1: usize) bool {
    if (e.tp2 == null or !on(e) or n0 < from_rows or n1 < from_rows) return false;
    if (s0.media != null or s1.media != null or e.pockets.mask() != 0) return false;
    return s0.fed + n0 <= s0.cap and s1.fed + n1 <= s1.cap;
}

/// Two streams' prompt chunks interleaved as TP2 halves: half 0 runs `s0`, half 1 runs `s1`, copy engine overlapped.
pub fn forwardPair(
    e: anytype,
    comptime Tri: type,
    tri: Tri,
    s0: anytype,
    ids0: []const u32,
    h0: batch.Hooks,
    s1: anytype,
    ids1: []const u32,
    h1: batch.Hooks,
) !void {
    if (e.tp2 == null or ids0.len == 0 or ids1.len == 0) return error.UnexpectedTensor;
    if (s0.fed + ids0.len > s0.cap or s1.fed + ids1.len > s1.cap or s0.media != null or s1.media != null) return error.UnexpectedTensor;
    try e.joinRollback();
    if (e.tp2) |t| t.x.setCopyEngineScope(true);
    defer if (e.tp2) |t| t.x.setCopyEngineScope(false);
    const max_n = @max(ids0.len, ids1.len);
    const sc = try e.reserveHalves(max_n);
    const scores = try e.reserveScores(@max(s0.cap, s1.cap), max_n);
    const side = try e.halvesSide();
    var p: [2]batch.Pass(Tri) = .{
        .{
            .gpa = e.gpa,
            .io = e.io,
            .stream = e.stream.*,
            .tri = tri,
            .k = &e.batch_k,
            .s = sc[0],
            .m = if (s0.untaught) e.shipped() else e.model(),
            .seq = s0.view(scores),
            .hooks = h0,
            .ov = .{ .side = side, .slot = 0 },
        },
        .{
            .gpa = e.gpa,
            .io = e.io,
            .stream = e.stream.*,
            .tri = tri,
            .k = &e.batch_k,
            .s = sc[1],
            .m = if (s1.untaught) e.shipped() else e.model(),
            .seq = s1.view(scores),
            .hooks = h1,
            .ov = .{ .side = side, .slot = 1 },
        },
    };
    const a = &p[0];
    const b = &p[1];
    try a.halfStage(ids0, s0.fed);
    try b.halfStage(ids1, s1.fed);
    const body: Body(Tri) = .{ .a = a, .b = b, .ids_a = ids0, .ids_b = ids1 };
    if (canGraph(e, h0, h1)) {
        a.hooks.sparse_pos_inv = canSparsePosInv(a);
        b.hooks.sparse_pos_inv = canSparsePosInv(b);
        defer {
            a.hooks.sparse_pos_inv = false;
            b.hooks.sparse_pos_inv = false;
        }
        const key = makeKey(e, true, a, b, s0, s1, scores, side);
        try e.graphs.halves.run(e.stream.*, key, body);
    } else try body.run();
    try e.complete();
    if (h0.logits == .last and h0.host_logits) try cuda.memory.download(e.stream.d, sc[0].logits, std.mem.sliceAsBytes(s0.logits)[0 .. wt.vocab * 2]);
    if (h1.logits == .last and h1.host_logits) try cuda.memory.download(e.stream.d, sc[1].logits, std.mem.sliceAsBytes(s1.logits)[0 .. wt.vocab * 2]);
    s0.fed += ids0.len;
    s1.fed += ids1.len;
}

test "TP2 halves sparse_pos_inv requires pos0 >= dense_keys and 32-alignment" {
    const t = std.testing;
    const Stub = struct { pos0: usize };
    try t.expect(!canSparsePosInv(Stub{ .pos0 = 0 }));
    try t.expect(!canSparsePosInv(Stub{ .pos0 = wt.dense_keys - 1 }));
    try t.expect(!canSparsePosInv(Stub{ .pos0 = wt.dense_keys })); // 2051 is not 32-aligned
    try t.expect(!canSparsePosInv(Stub{ .pos0 = 2048 })); // < 2051 (dense_keys)
    try t.expect(canSparsePosInv(Stub{ .pos0 = 2080 })); // >= 2051 and 32-aligned
    try t.expect(canSparsePosInv(Stub{ .pos0 = 3072 }));
    try t.expect(canSparsePosInv(Stub{ .pos0 = 4096 }));
    try t.expect(!canSparsePosInv(Stub{ .pos0 = 4097 }));
}

test {
    _ = hg;
}
