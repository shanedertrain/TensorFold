//! CUDA GPU proof for Llama (Nanbeige4.3-33B) + DFlash2: FITQ drafter, CUDA graphs, variable-K.
const std = @import("std");
const cuda = @import("cuda");
const lanes = @import("lanes");
const llama = @import("llama_cuda");

const be = lanes.backend;
const Stream = lanes.Stream;

fn genPlain(gpa: std.mem.Allocator, b: be.Backend, prompt: []const u32, max_new: usize, out: []u32) !void {
    var s = try Stream.init(gpa, .{ .id = "plain", .prompt = prompt, .max_new = @intCast(max_new), .drafts = false });
    defer s.deinit(gpa);
    try b.prefill(&s);
    defer b.release(&s);
    var pos: u64 = prompt.len;
    var h = try b.first(&s, pos);
    out[0] = try b.read(h);
    for (1..max_new) |step| {
        pos += 1;
        h = try b.queue(&s, .{ .value = out[step - 1] }, pos);
        out[step] = try b.read(h);
    }
}

const SpecStats = struct { rounds: usize = 0, offered: usize = 0, accepted: usize = 0, rollbacks: usize = 0 };

fn genSpec(gpa: std.mem.Allocator, b: be.Backend, prompt: []const u32, max_new: usize, max_depth: usize, out: []u32, force_bad_at: ?usize, skip_rollback: bool) !SpecStats {
    var s = try Stream.init(gpa, .{ .id = "spec", .prompt = prompt, .max_new = @intCast(max_new), .drafts = true });
    defer s.deinit(gpa);
    try b.prefill(&s);
    defer b.release(&s);
    var stats: SpecStats = .{};
    var pos: u64 = prompt.len;
    const h0 = try b.first(&s, pos);
    var pending = try b.read(h0);
    out[0] = pending;
    var emitted: usize = 1;
    var depth: u32 = @intCast(@min(max_depth, max_new - emitted));
    if (depth > 0) try b.draft(&.{.{ .stream = &s, .rows = null, .first = .{ .value = pending }, .start = pos, .position = pos + 1, .depth = depth, .follow = &.{} }});

    var sampled: [16]u32 = undefined;
    var drafts_out: [16]u32 = undefined;
    var positions: [16]u64 = undefined;
    var path_buf: [16]u32 = undefined;
    var corrupted: [16]u32 = undefined;
    while (emitted < max_new) {
        stats.rounds += 1;
        const rows: usize = 1 + @as(usize, depth);
        for (0..rows) |r| positions[r] = pos + r + 1;
        var win: be.Window = .{ .stream = &s, .pending = pending, .held = depth, .tokens = &.{}, .parents = null, .positions = positions[0..rows] };
        if (force_bad_at) |bad_round| if (stats.rounds == bad_round and depth >= 3) {
            try b.vtable.held.?(b.ptr, &s, corrupted[0..depth]);
            corrupted[1] ^= 1;
            win.held = 0;
            win.tokens = corrupted[0..depth];
        };
        var verified = [_]be.Verified{.{ .sampled = sampled[0..rows], .drafts = drafts_out[0..depth] }};
        try b.verify(&.{win}, &verified);
        stats.offered += depth;
        var kept: usize = 1;
        while (kept < rows and sampled[kept - 1] == drafts_out[kept - 1]) kept += 1;
        stats.accepted += kept - 1;
        if (kept < rows) stats.rollbacks += 1;
        for (0..kept) |i| path_buf[i] = @intCast(i);
        if (!skip_rollback) try b.keep(&.{win}, &.{path_buf[0..kept]});
        const emit_n = @min(kept, max_new - emitted);
        for (0..emit_n) |i| {
            out[emitted] = sampled[i];
            emitted += 1;
        }
        const start_pos = pos;
        pos += kept;
        pending = sampled[kept - 1];
        if (emitted >= max_new) break;
        depth = @intCast(@min(max_depth, max_new - emitted));
        try b.draft(&.{.{ .stream = &s, .rows = path_buf[0..kept], .follow = sampled[0..kept], .start = start_pos, .position = pos + 1, .depth = depth }});
    }
    return stats;
}

const BenchRes = struct { min_ms: f64, med_ms: f64, mean_ms: f64 };

fn benchDrafter(dr: *llama.dflash2.Drafter, io: std.Io, ctx_len: usize, depth: u32, n_streams: usize, rounds: usize) !BenchRes {
    const cap = @max(ctx_len + 64, 64);
    var streams: [8]Stream = undefined;
    var opened_n: usize = 0;
    defer for (0..opened_n) |i| {
        dr.drafter().release(&streams[i]);
        streams[i].deinit(dr.gpa);
    };
    for (0..n_streams) |i| {
        streams[i] = try Stream.init(dr.gpa, .{ .id = "bench", .prompt = &.{ 1, 2, 3, 4 }, .max_new = @intCast(cap), .drafts = true });
        try dr.drafter().open(&streams[i]);
        opened_n += 1;
    }
    if (ctx_len > 0) {
        const tap_rb = dr.c.tap_count * dr.c.hidden * 2;
        const chunk = @min(ctx_len, 256);
        var tap_buf = try cuda.DeviceBuffer.alloc(dr.d, chunk * tap_rb);
        defer tap_buf.free();
        try tap_buf.fill8(0, dr.s.handle);
        for (0..n_streams) |si| {
            var pos: usize = 0;
            while (pos < ctx_len) {
                const n = @min(chunk, ctx_len - pos);
                try dr.drafter().absorb(&.{.{
                    .stream = &streams[si],
                    .features = .{ .buffer = tap_buf.ptr, .offset = 0, .rows = @intCast(n), .row_bytes = @intCast(tap_rb), .space = .device, .dtype = .bf16 },
                    .start = pos,
                    .follow = &.{},
                }});
                pos += n;
            }
        }
    }
    try dr.s.synchronize();
    var holds: [8]lanes.drafter.Hold = undefined;
    for (0..6) |w| {
        for (0..n_streams) |si| holds[si] = .{ .stream = &streams[si], .pending = @intCast(42 + w + si), .position = ctx_len + 1, .depth = depth };
        try dr.drafter().hold(holds[0..n_streams]);
    }
    var samples: [64]f64 = undefined;
    const n_r = @min(rounds, samples.len);
    var sum: f64 = 0;
    for (0..n_r) |i| {
        for (0..n_streams) |si| holds[si] = .{ .stream = &streams[si], .pending = @intCast(100 + i + si), .position = ctx_len + 1, .depth = depth };
        const t0 = std.Io.Clock.awake.now(io);
        try dr.drafter().hold(holds[0..n_streams]);
        const ms = @as(f64, @floatFromInt(t0.durationTo(std.Io.Clock.awake.now(io)).toNanoseconds())) / 1e6;
        samples[i] = ms;
        sum += ms;
    }
    std.mem.sort(f64, samples[0..n_r], {}, std.sort.asc(f64));
    return .{ .min_ms = samples[0], .med_ms = samples[n_r / 2], .mean_ms = sum / @as(f64, @floatFromInt(n_r)) };
}

pub fn main(init: std.process.Init) !void {
    const gpa = init.gpa;
    const io = init.io;
    const args = try init.minimal.args.toSlice(init.arena.allocator());
    if (args.len < 3) {
        std.debug.print("usage: {s} <model_dir> <drafter_dir> [--context <N>] [--sanitize]\n", .{args[0]});
        return error.InvalidArgs;
    }
    const model_dir = args[1];
    const drafter_dir = args[2];
    var context_len: usize = 4096;
    var sanitize = false;
    var ai: usize = 3;
    while (ai < args.len) : (ai += 1) {
        if (std.mem.eql(u8, args[ai], "--sanitize")) {
            sanitize = true;
        } else if (std.mem.eql(u8, args[ai], "--context") and ai + 1 < args.len) {
            ai += 1;
            context_len = try std.fmt.parseInt(usize, args[ai], 10);
        } else return error.InvalidArgs;
    }

    var driver = try cuda.Driver.open();
    defer driver.close();
    var ctx = try cuda.Context.init(&driver, 0);
    defer ctx.deinit();

    const loaded = try llama.native.open(gpa, io, &ctx, model_dir, null, .{ .context = context_len, .drafts = true, .lanes = 2 });
    defer loaded.deinit(loaded.ctx);
    const kv_pages: usize = @max((context_len / 512) * 2, 4);
    try llama.native.attach(loaded.ctx, 1, kv_pages);

    const dr_ptr = try llama.dflash2.Drafter.init(gpa, io, loaded.target, drafter_dir);
    defer dr_ptr.deinit();
    std.debug.print("LOAD_OK: DFlash2 loaded ({d} layers, w={d:.2} MiB, coded={d}, head_vocab={d}, warm_block_ms={d:.3})\n", .{
        dr_ptr.c.layers, @as(f64, @floatFromInt(dr_ptr.w.total_bytes)) / (1024.0 * 1024.0), dr_ptr.w.coded_count, dr_ptr.headVocab(), dr_ptr.block_ms,
    });

    var drafted = try lanes.drafted.Drafted.init(gpa, loaded.backend, dr_ptr.drafter());
    defer drafted.deinit();
    const spec_be = drafted.backend();

    const n_prompts: usize = if (sanitize) 2 else 16;
    const max_new: usize = if (sanitize) 16 else 32;
    const depths = [_]usize{ 7, 4, 2, 7 };
    var plain_out: [64]u32 = undefined;
    var spec_out: [64]u32 = undefined;
    var matched_prompts: usize = 0;
    var total_tokens: usize = 0;
    var total_rounds: usize = 0;
    var total_offered: usize = 0;
    var total_accepted: usize = 0;
    var total_rollbacks: usize = 0;

    for (0..n_prompts) |pidx| {
        const plen: usize = 12 + (pidx * 5) % 40;
        const md: usize = if (sanitize and pidx == 1) 3 else depths[pidx % depths.len];
        var prompt: [64]u32 = undefined;
        prompt[0] = 166100;
        for (1..plen) |j| prompt[j] = @intCast(100 + ((pidx * 997 + j * 131) % 50000));
        try genPlain(gpa, loaded.backend, prompt[0..plen], max_new, plain_out[0..max_new]);
        const st = try genSpec(gpa, spec_be, prompt[0..plen], max_new, md, spec_out[0..max_new], null, false);
        for (0..max_new) |t| {
            if (plain_out[t] != spec_out[t]) {
                std.debug.print("FAIL prompt {d} (depth={d}) tok {d}: plain={d} spec={d}\n", .{ pidx, md, t, plain_out[t], spec_out[t] });
                return error.GreedyMismatch;
            }
        }
        matched_prompts += 1;
        total_tokens += max_new;
        total_rounds += st.rounds;
        total_offered += st.offered;
        total_accepted += st.accepted;
        total_rollbacks += st.rollbacks;
    }
    const mean_acc = @as(f64, @floatFromInt(total_accepted)) / @as(f64, @floatFromInt(@max(total_rounds, 1)));
    std.debug.print("GREEDY_EXACT_OK: {d}/{d} prompts, {d}/{d} tokens bit-identical (rounds={d}, offered={d}, accepted={d}, mean_acc={d:.2}, rollbacks={d}, graphs={d}c/{d}r)\n", .{
        matched_prompts, n_prompts, total_tokens, total_tokens, total_rounds, total_offered, total_accepted, mean_acc, total_rollbacks, dr_ptr.graphs.captures, dr_ptr.graphs.replays,
    });

    // Partial-accept KV rollback proof + planted red control (skipped rollback must diverge).
    var ctrl_prompt: [24]u32 = undefined;
    ctrl_prompt[0] = 166100;
    for (1..ctrl_prompt.len) |j| ctrl_prompt[j] = @intCast(500 + j * 73);
    try genPlain(gpa, loaded.backend, &ctrl_prompt, max_new, plain_out[0..max_new]);
    const rb_st = try genSpec(gpa, spec_be, &ctrl_prompt, max_new, 7, spec_out[0..max_new], 1, false);
    if (rb_st.rollbacks == 0) return error.ExpectedRollback;
    for (0..max_new) |t| {
        if (plain_out[t] != spec_out[t]) {
            std.debug.print("FAIL rollback test tok {d}: plain={d} spec={d}\n", .{ t, plain_out[t], spec_out[t] });
            return error.RollbackMismatch;
        }
    }
    var bad_out: [64]u32 = undefined;
    const red_ok = blk: {
        _ = genSpec(gpa, spec_be, &ctrl_prompt, max_new, 7, bad_out[0..max_new], 1, true) catch break :blk true;
        break :blk !std.mem.eql(u32, plain_out[0..max_new], bad_out[0..max_new]);
    };
    if (!red_ok) {
        std.debug.print("FAIL planted control: skipped rollback was NOT detected!\n", .{});
        return error.ControlDidNotTrip;
    }
    std.debug.print("ROLLBACK_PROOF_OK: forced partial-accept matched {d}/{d} tokens, planted control RED\n", .{ max_new, max_new });

    if (!sanitize) {
        const ctxs = if (context_len >= 2048) &[_]usize{ 0, 512, 2048 } else &[_]usize{ 0, 512 };
        for (ctxs) |cl| {
            for ([_]u32{ 7, 4, 2 }) |dep| {
                const b = try benchDrafter(dr_ptr, io, cl, dep, 1, 24);
                std.debug.print("LATENCY S=1 ctx={d} depth={d}: min={d:.3} ms, median={d:.3} ms, mean={d:.3} ms ({d:.3} ms/draft)\n", .{
                    cl, dep, b.min_ms, b.med_ms, b.mean_ms, b.med_ms / @as(f64, @floatFromInt(dep)),
                });
            }
        }
        if (context_len >= 2048) {
            for ([_]usize{ 4, 8 }) |ns| {
                const b = try benchDrafter(dr_ptr, io, 512, 4, ns, 16);
                std.debug.print("LATENCY S={d} ctx=512 depth=4: min={d:.3} ms, median={d:.3} ms, mean={d:.3} ms\n", .{
                    ns, b.min_ms, b.med_ms, b.mean_ms,
                });
            }
        }
        std.debug.print("GRAPHS_TOTAL: captures={d} replays={d} broken={}\n", .{
            dr_ptr.graphs.captures, dr_ptr.graphs.replays, dr_ptr.graphs.broken,
        });
    }
    std.debug.print("ALL_PROOFS_PASS\n", .{});
}
