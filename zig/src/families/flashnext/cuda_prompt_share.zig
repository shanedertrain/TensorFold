//! Several streams' prompt chunks in one batched pass (Engine.sharedPrompt): every layer's experts see all their rows
const std = @import("std");
const cuda = @import("cuda");
const prompt = @import("cuda_prompt.zig");
const batch = prompt.batch;
const pocket = @import("cuda_pocket.zig");
const vocab = @import("cuda_prompt_wt.zig").vocab;
const Engine = prompt.Engine;
const Seq = prompt.Seq;

/// One stream's chunk of its prompt: rows `ids` after the `seq.fed` it holds; `last`: they end its prompt, so the
pub const Part = struct { seq: *Seq, ids: []const u32, last: bool };

/// Streams a shared pass takes at most: its last rows' scores sit in the caller's `out` buffer, one row each.
pub const max_parts = 16;

/// Whether the engine's pass runs `parts` as one: one GPU, text only, each chunk within its cache, all within the
pub fn fits(e: *const Engine, parts: []const Part) bool {
    if (parts.len == 0 or parts.len > max_parts or e.collective != null) return false;
    var total: usize = 0;
    for (parts) |w| {
        if (w.ids.len == 0 or w.seq.fed + w.ids.len > w.seq.cap or w.seq.media != null) return false;
        total += w.ids.len;
    }
    return total <= e.chunk;
}

/// `parts`' chunks in one pass over the engine's weights: DFlash2's `taps` (if any) get every row's taps in the parts'
pub fn run(e: *Engine, comptime Tri: type, tri: Tri, parts: []const Part, taps: ?@import("dflash_taps.zig").Taps, out: u64) !void {
    return runRank(e, Tri, tri, parts, taps, out, true);
}

/// `run` with optional host logits download (`host_logits = false` on TP2 follower rank).
pub fn runRank(e: *Engine, comptime Tri: type, tri: Tri, parts: []const Part, taps: ?@import("dflash_taps.zig").Taps, out: u64, host_logits: bool) !void {
    if (!fits(e, parts)) return error.UnexpectedTensor;
    try e.joinRollback();
    var total: usize = 0;
    var cap: usize = 0;
    var ending: usize = 0;
    for (parts) |w| {
        total += w.ids.len;
        cap = @max(cap, w.seq.cap);
        ending += @intFromBool(w.last);
    }
    const lanes = try e.gpa.alloc(batch.Lane, parts.len);
    defer e.gpa.free(lanes);
    const ids = try e.gpa.alloc(u32, total);
    defer e.gpa.free(ids);
    // an untaught stream's rows read no pocket, as in a round
    const untaught = try e.gpa.alloc(bool, total);
    defer e.gpa.free(untaught);
    const scales = try e.gpa.alloc(f32, total);
    defer e.gpa.free(scales);
    const s = try e.reserve(total);
    const scores = try e.reserveScores(cap, s.cap);
    var at: usize = 0;
    for (parts, lanes) |w, *l| {
        l.* = .{ .seq = w.seq.view(scores), .pos = w.seq.fed, .rows = w.ids.len, .last = w.last };
        @memcpy(ids[at..][0..w.ids.len], w.ids);
        @memset(untaught[at..][0..w.ids.len], w.seq.untaught);
        at += w.ids.len;
    }
    const reads = pocket.reads(untaught, scales);
    defer e.taught_rows = 0;
    if (reads == .some and e.pockets.mask() != 0) e.taught_rows = try e.pockets.rowScales(e.driver, e.stream, scales);
    var p: batch.Pass(Tri) = .{
        .gpa = e.gpa,
        .io = e.io,
        .stream = e.stream.*,
        .tri = tri,
        .k = &e.batch_k,
        .s = s,
        .m = if (reads == .none) e.shipped() else e.model(),
        .seq = lanes[0].seq,
        .lanes = lanes,
        .prompt_lanes = true,
        .hooks = .{ .logits = if (ending > 0) .lasts else .none, .logits_out = out, .taps = taps, .prompt = true },
    };
    try p.chunk(ids, 0, null);
    try e.complete();
    // each ending stream's last row into its host scores, as a lone pass leaves them
    const d = e.stream.d;
    var row: usize = 0;
    for (parts) |w| {
        if (w.last) {
            if (host_logits) try cuda.memory.download(d, out + row * vocab * 2, std.mem.sliceAsBytes(w.seq.logits)[0 .. vocab * 2]);
            row += 1;
        }
        w.seq.fed += w.ids.len;
    }
}
