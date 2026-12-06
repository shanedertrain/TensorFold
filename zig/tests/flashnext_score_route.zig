//! The Flash-Next score tool's forwards: lanes' prompt chunks, shared record forwards, the GPU top-k, one-row checks.
const std = @import("std");
const cuda = @import("cuda");
const flash = @import("flashnext");
const wire = @import("qwen35_score_wire.zig");
const topk = @import("qwen35_score_topk.zig");
const plan = @import("flashnext_score_plan.zig");

const prompt = flash.prompt;
const Tri = flash.Tri;
const vocab = prompt.vocabulary;

/// A cache's host logits (the last row a forward left) as bf16.
fn hostRow(seq: *const prompt.Seq) []const u16 {
    return @alignCast(std.mem.bytesAsSlice(u16, seq.logits[0 .. vocab * 2]));
}

pub const Scorer = struct {
    gpa: std.mem.Allocator,
    e: *prompt.Engine,
    tri: Tri,
    context: usize,
    seqs: []prompt.Seq,
    module: cuda.Module,
    draws: cuda.sample.Draws,
    /// Device: a record forward's rows (bf16), the top-k's slice candidates, its ids and logits.
    out: cuda.DeviceBuffer,
    parts: cuda.DeviceBuffer,
    ids: cuda.DeviceBuffer,
    vals: cuda.DeviceBuffer,
    host_rows: []u16,
    host_ids: []u32,
    host_vals: []f32,
    rows: wire.Rows,
    /// Positions fed in the newest run.
    fed: usize = 0,

    pub fn init(gpa: std.mem.Allocator, driver: *const cuda.Driver, e: *prompt.Engine, tri: Tri, lanes: usize, context: usize) !Scorer {
        if (!cuda.kernels.available) return error.NoKernelImages;
        if (plan.budget > e.chunk) return error.ChunkBelowScoreBudget;
        var module = try cuda.Module.load(driver, cuda.kernels.sample);
        errdefer module.unload();
        const draws = try cuda.sample.Draws.resolve(module);
        if (draws.topk_rows_fn == null) return error.TopkRowsUnsupported;
        const seqs = try gpa.alloc(prompt.Seq, lanes);
        errdefer gpa.free(seqs);
        var made: usize = 0;
        errdefer for (seqs[0..made]) |*q| q.deinit(gpa);
        while (made < lanes) : (made += 1) seqs[made] = try e.newSeq(context);
        var out = try cuda.DeviceBuffer.alloc(driver, plan.budget * vocab * 2);
        errdefer out.free();
        var parts = try cuda.DeviceBuffer.alloc(driver, cuda.sample.Draws.topkPartsBytes(vocab, topk.max_k, plan.budget));
        errdefer parts.free();
        var ids = try cuda.DeviceBuffer.alloc(driver, plan.budget * topk.max_k * 4);
        errdefer ids.free();
        var vals = try cuda.DeviceBuffer.alloc(driver, plan.budget * topk.max_k * 4);
        errdefer vals.free();
        const host_rows = try gpa.alloc(u16, plan.budget * vocab);
        errdefer gpa.free(host_rows);
        const host_ids = try gpa.alloc(u32, plan.budget * topk.max_k);
        errdefer gpa.free(host_ids);
        const host_vals = try gpa.alloc(f32, plan.budget * topk.max_k);
        errdefer gpa.free(host_vals);
        return .{ .gpa = gpa, .e = e, .tri = tri, .context = context, .seqs = seqs, .module = module, .draws = draws, .out = out, .parts = parts, .ids = ids, .vals = vals, .host_rows = host_rows, .host_ids = host_ids, .host_vals = host_vals, .rows = try wire.Rows.init(gpa) };
    }

    pub fn deinit(s: *Scorer) void {
        s.rows.deinit(s.gpa);
        s.gpa.free(s.host_vals);
        s.gpa.free(s.host_ids);
        s.gpa.free(s.host_rows);
        s.vals.free();
        s.ids.free();
        s.parts.free();
        s.out.free();
        for (s.seqs) |*q| q.deinit(s.gpa);
        s.gpa.free(s.seqs);
        s.module.unload();
    }

    /// Prompt chunks over `ids` on a cache, its last row left in the cache's host logits.
    fn chunks(s: *Scorer, seq: *prompt.Seq, ids: []const u32) !void {
        try s.e.forward(Tri, s.tri, seq, ids, .{ .logits = .last, .prompt = true });
        s.fed += ids.len;
    }

    /// The request's replies in request order (`a` holds them); `kept`: digests and top-k checks into `tally`.
    pub fn request(s: *Scorer, a: std.mem.Allocator, items: []const wire.Item, kept: ?[]plan.Kept, tally: *plan.Tally) ![]wire.Out {
        s.fed = 0;
        const outs = try a.alloc(wire.Out, items.len);
        for (items, outs, 0..) |it, *o, i| {
            var n: usize = 0;
            for (it.spans) |sp| n += sp[1] - sp[0];
            o.* = try wire.Out.init(a, n, if (it.want.len > 0) it.want[0].len else 0, it.topk);
            if (kept) |kp| kp[i] = .{ .rows = try a.alloc(plan.Digest, n) };
        }
        var top_ids: [topk.max_k]u32 = undefined;
        var top_vals: [topk.max_k]f32 = undefined;
        const lanes = try a.alloc(?plan.Lane, s.seqs.len);
        @memset(lanes, null);
        var p: plan.Plan = .{ .items = items, .lanes = lanes };
        var left: [plan.lanes_max]usize = undefined;
        var take: [plan.lanes_max]usize = undefined;
        var wins: [plan.lanes_max]prompt.Engine.Window = undefined;
        while (try p.fill(a)) {
            for (lanes, s.seqs) |*slot, *seq| {
                const l = &(slot.* orelse continue);
                if (l.fresh) try s.e.clearSeq(seq, s.context);
                l.fresh = false;
                while (l.chunk()) |sg| {
                    try s.chunks(seq, items[l.item].ids[sg.start..sg.end]);
                    if (sg.start == 0) if (kept) |kp| {
                        kp[l.item].chunk = .{ .d = plan.digest(hostRow(seq)), .argmax = s.rows.stats(hostRow(seq)).argmax };
                    };
                    l.passed(sg.end - sg.start);
                }
            }
            const total = p.shares(left[0..lanes.len], take[0..lanes.len]);
            if (total == 0) return error.ScorePlanStalled;
            var n: usize = 0;
            for (lanes, s.seqs, take[0..lanes.len]) |slot, *seq, t| if (t > 0) {
                const l = slot.?;
                wins[n] = .{ .seq = seq, .ids = items[l.item].ids[l.at..][0..t] };
                n += 1;
            };
            try s.e.windows(Tri, s.tri, wins[0..n], s.out.ptr, null);
            const k = p.topkAsked(take[0..lanes.len]);
            if (k > 0) {
                try s.draws.topkIds(s.e.stream.*, s.out.ptr, vocab, k, s.parts.ptr, s.ids.ptr, s.vals.ptr, total);
                try s.e.stream.synchronize();
                try s.ids.download(0, std.mem.sliceAsBytes(s.host_ids[0 .. total * k]));
                try s.vals.download(0, std.mem.sliceAsBytes(s.host_vals[0 .. total * k]));
            }
            try s.out.download(0, std.mem.sliceAsBytes(s.host_rows[0 .. total * vocab]));
            const f: plan.Forward = .{ .rows = s.host_rows[0 .. total * vocab], .vocab = vocab, .ids = s.host_ids[0 .. total * k], .vals = s.host_vals[0 .. total * k], .k = k };
            var r0: usize = 0;
            for (lanes, take[0..lanes.len]) |*slot, t| if (t > 0) {
                const l = &slot.*.?;
                const check: ?plan.Check = if (kept) |kp| .{ .kept = &kp[l.item], .tally = tally, .ids = &top_ids, .vals = &top_vals } else null;
                plan.put(l, &outs[l.item], items[l.item].want, f, r0, t, &s.rows, check);
                r0 += t;
            };
            s.fed += total;
        }
        return outs;
    }

    /// The item again alone on the first lane, one-row steps; each scored row's digest and argmax against the batch.
    pub fn stepCheck(s: *Scorer, a: std.mem.Allocator, it: wire.Item, out: wire.Out, kept: plan.Kept, t: *plan.Tally) !void {
        const seq = &s.seqs[0];
        const sorted = try wire.slots(a, it.spans);
        if (sorted.len == 0) return;
        try s.e.clearSeq(seq, s.context);
        var next: usize = 0;
        for (try wire.plan(a, sorted, plan.window)) |sg| {
            if (!sg.record) {
                try s.chunks(seq, it.ids[sg.start..sg.end]);
                continue;
            }
            for (sg.start..sg.end) |pos| {
                try s.e.forward(Tri, s.tri, seq, it.ids[pos..][0..1], .{});
                while (next < sorted.len and sorted[next].pos == pos) : (next += 1) {
                    const at = sorted[next].at;
                    t.rows += 1;
                    t.equal += @intFromBool(std.mem.eql(u8, &plan.digest(hostRow(seq)), &kept.rows[at]));
                    t.argmax += @intFromBool(s.rows.stats(hostRow(seq)).argmax == out.argmax[at]);
                }
            }
        }
        const first: usize = sorted[0].pos;
        const c = kept.chunk orelse return;
        // the prefix's last prompt-chunk row against one step at its position after chunks over the rows before it
        try s.e.clearSeq(seq, s.context);
        if (first > 1) try s.chunks(seq, it.ids[0 .. first - 1]);
        try s.e.forward(Tri, s.tri, seq, it.ids[first - 1 ..][0..1], .{});
        t.chunk_rows += 1;
        t.chunk_equal += @intFromBool(std.mem.eql(u8, &plan.digest(hostRow(seq)), &c.d));
        t.chunk_top += @intFromBool(s.rows.stats(hostRow(seq)).argmax == c.argmax);
    }
};
