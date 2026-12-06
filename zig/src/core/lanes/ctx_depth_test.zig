//! Context-bucketed (concurrency x ctx_bucket) pricing tests for shared and lone draft depth rules.
const std = @import("std");
const t = std.testing;
const a = t.allocator;
const ctx = @import("ctx_bucket.zig");
const depth = @import("depth.zig");
const prices = @import("shared_price.zig");
const Table = @import("table.zig").Table;
const Stream = @import("stream.zig").Stream;
const Engine = @import("engine.zig").Engine;
const Config = @import("config.zig").Config;
const win = @import("windows.zig");
const fake = @import("fake.zig");
const be = @import("backend.zig");

fn noCopy(_: *anyopaque, _: *const depth.Who) bool {
    return false;
}

test "ctx bucket: deterministic mapping across regimes and identical across independent ranks" {
    try t.expectEqual(@as(u8, 0), ctx.of(0));
    try t.expectEqual(@as(u8, 0), ctx.of(100));
    try t.expectEqual(@as(u8, 0), ctx.of(1023));
    try t.expectEqual(@as(u8, 0), ctx.of(2047));
    try t.expectEqual(@as(u8, 1), ctx.of(2048));
    try t.expectEqual(@as(u8, 1), ctx.of(8191));
    try t.expectEqual(@as(u8, 2), ctx.of(8192));
    try t.expectEqual(@as(u8, 2), ctx.of(16384));
    try t.expectEqual(@as(u8, 3), ctx.of(32768));
    try t.expectEqual(@as(u8, 4), ctx.of(131072));
    try t.expect(ctx.of(100) != ctx.of(16384));

    const positions = [_]u64{ 100, 16384, 32768, 131072 };
    var rank0: [4]Stream = undefined;
    var rank1: [4]Stream = undefined;
    var made0: usize = 0;
    var made1: usize = 0;
    defer for (rank0[0..made0]) |*s| s.deinit(a);
    defer for (rank1[0..made1]) |*s| s.deinit(a);
    var ptrs0: [4]*Stream = undefined;
    var ptrs1: [4]*Stream = undefined;
    var plans0: [4]win.Plan = undefined;
    var plans1: [4]win.Plan = undefined;
    for (positions, 0..) |pos, i| {
        rank0[i] = try Stream.init(a, .{ .id = "r0", .prompt = &.{ 1, 2, 3 }, .max_new = 64 });
        made0 += 1;
        rank0[i].cache_len = pos;
        rank1[i] = try Stream.init(a, .{ .id = "r1", .prompt = &.{ 1, 2, 3 }, .max_new = 64 });
        made1 += 1;
        rank1[i].cache_len = pos;
        ptrs0[i] = &rank0[i];
        ptrs1[i] = &rank1[i];
        plans0[i] = .{ .stream = &rank0[i], .position = pos, .kind = .head };
        plans1[i] = .{ .stream = &rank1[i], .position = pos, .kind = .head };
    }
    const b0 = ctx.ofStreams(&ptrs0);
    const b1 = ctx.ofStreams(&ptrs1);
    try t.expectEqual(b0, b1);
    try t.expectEqual(ctx.ofPlans(&plans0), ctx.ofPlans(&plans1));
    try t.expectEqual(b0, ctx.ofPlans(&plans0));
    try t.expectEqual(@as(u8, 3), b0);
}

test "ctx shared price: short and long buckets stay isolated with fallback and fast re-calibration" {
    const short_b = ctx.of(100);
    const long_b = ctx.of(16384);
    try t.expect(short_b != long_b);

    var p: prices.Prices = .{};
    defer p.deinit(a);
    // Warm up and calibrate short context (bucket 0): plain=2, drafted(8 rows)=4 => row=0.5.
    try p.observeFor(a, 4, short_b, 4, 2, false, true, false);
    try p.observeFor(a, 4, short_b, 8, 4, false, false, false);
    const p_short = p.priceFor(4, short_b, false, 0).?;
    try t.expectApproxEqAbs(@as(f64, 2.0), p_short.plain, 1e-9);
    try t.expectApproxEqAbs(@as(f64, 0.5), p_short.row, 1e-9);

    // Entering long context (bucket 2): clean fallback to nearest calibrated bucket (bucket 0).
    const fallback = p.priceFor(4, long_b, false, 0).?;
    try t.expectApproxEqAbs(@as(f64, 2.0), fallback.plain, 1e-9);
    try t.expectApproxEqAbs(@as(f64, 0.5), fallback.row, 1e-9);

    // Round 1 in long bucket: drafted round observes expensive residual (10 + 4 * 8 = 42).
    try t.expect(!try p.dueFor(a, 4, long_b, false));
    try p.observeFor(a, 4, long_b, 8, 42, false, false, false);

    // Round 2 in long bucket: fast re-calibration triggers immediately (within 2 rounds, not 64).
    try t.expect(try p.dueFor(a, 4, long_b, false));
    try p.probedFor(a, 4, long_b, false);
    try p.observeFor(a, 4, long_b, 4, 10, false, true, true);

    // Round 3: long bucket is fully converged on its own price while short bucket stays untouched.
    const p_long = p.priceFor(4, long_b, false, 0).?;
    try t.expectApproxEqAbs(@as(f64, 10.0), p_long.plain, 1e-9);
    try t.expectApproxEqAbs(@as(f64, 8.0), p_long.row, 1e-9);
    const p_short_after = p.priceFor(4, short_b, false, 0).?;
    try t.expectApproxEqAbs(@as(f64, 2.0), p_short_after.plain, 1e-9);
    try t.expectApproxEqAbs(@as(f64, 0.5), p_short_after.row, 1e-9);
}

test "ctx shared depth: rising long-context slope cuts K while short context keeps K, with flat control" {
    var table: Table = .{};
    defer table.deinit(a);
    for (1..25) |w| try table.put(a, @intCast(w), 20.0);

    const short_b = ctx.of(100);
    const long_b = ctx.of(16384);
    const prior = [_]f64{ 0.7, 0.7, 0.7, 0.7 };
    var bucketed: depth.Rule = .{ .gpa = a, .prior = &prior, .most_drafts = 4, .family_costs = &table, .shared_costs = &table, .mtp_step_ms = 0, .plain_guard = true, .node_probabilities = false, .batch_rows = 24 };
    defer bucketed.deinit();
    var flat: depth.Rule = .{ .gpa = a, .prior = &prior, .most_drafts = 4, .family_costs = &table, .shared_costs = &table, .mtp_step_ms = 0, .plain_guard = true, .node_probabilities = false, .batch_rows = 24 };
    defer flat.deinit();

    // Feed identical observations: short context has cheap rows (0.5 ms), long context has dear rows (12 ms).
    for (0..8) |_| {
        try bucketed.observeSharedAt(4, short_b, 4, 22.0, false, 0, true, false);
        try bucketed.observeSharedAt(4, short_b, 20, 22.0 + 16.0 * 0.5, false, 0, false, false);
        try bucketed.observeSharedAt(4, long_b, 4, 22.0, false, 0, true, false);
        try bucketed.observeSharedAt(4, long_b, 20, 22.0 + 16.0 * 12.0, false, 0, false, false);

        // Planted fault control: all observations collapse into bucket 0 (simulating bucketing disabled).
        try flat.observeSharedAt(4, 0, 4, 22.0, false, 0, true, false);
        try flat.observeSharedAt(4, 0, 20, 22.0 + 16.0 * 0.5, false, 0, false, false);
        try flat.observeSharedAt(4, 0, 4, 22.0, false, 0, true, false);
        try flat.observeSharedAt(4, 0, 20, 22.0 + 16.0 * 12.0, false, 0, false, false);
    }

    var unused: u8 = 0;
    const probe: depth.Probe = .{ .ptr = &unused, .copy = noCopy };
    var states_s: [4]?depth.State = @splat(null);
    var states_l: [4]?depth.State = @splat(null);
    var states_f: [4]?depth.State = @splat(null);
    defer for (&states_s) |*s| if (s.*) |*x| x.deinit(a);
    defer for (&states_l) |*s| if (s.*) |*x| x.deinit(a);
    defer for (&states_f) |*s| if (s.*) |*x| x.deinit(a);
    var whos_s: [4]depth.Who = undefined;
    var whos_l: [4]depth.Who = undefined;
    var whos_f: [4]depth.Who = undefined;
    for (0..4) |i| {
        whos_s[i] = .{ .state = &states_s[i], .draft_room = 64, .finished = false, .forced = false, .ctx_bucket = short_b };
        whos_l[i] = .{ .state = &states_l[i], .draft_room = 64, .finished = false, .forced = false, .ctx_bucket = long_b };
        whos_f[i] = .{ .state = &states_f[i], .draft_room = 64, .finished = false, .forced = false, .ctx_bucket = 0 };
    }
    var out_s: [4]i64 = undefined;
    var out_l: [4]i64 = undefined;
    var out_f: [4]i64 = undefined;
    try bucketed.budgetsForAt(&whos_s, probe, false, &out_s, 4, short_b);
    try bucketed.budgetsForAt(&whos_l, probe, false, &out_l, 4, long_b);
    try flat.budgetsForAt(&whos_f, probe, false, &out_f, 4, 0);

    // Bucketed: short context picks deep K=4, long context cuts to K=0 (plain wins at 12 ms/row).
    for (out_s) |k| try t.expectEqual(@as(i64, 4), k);
    for (out_l) |k| try t.expectEqual(@as(i64, 0), k);
    // Planted control: unbucketed rule is poisoned by long-context rounds and kills short-context drafting.
    for (out_f) |k| try t.expectEqual(@as(i64, 0), k);
    try t.expect(flat.sharedPriceAt(4, 0, false).?.row > 4.0);
    try t.expectApproxEqAbs(@as(f64, 0.5), bucketed.sharedPriceAt(4, short_b, false).?.row, 1e-9);
    try t.expectApproxEqAbs(@as(f64, 12.0), bucketed.sharedPriceAt(4, long_b, false).?.row, 1e-9);
}

test "ctx lone depth: rising verify slope shortens K and rising fixed KV cost lengthens K without poisoning bucket 0" {
    const short_b = ctx.of(100);
    const mid_b = ctx.of(16384);
    const deep_b = ctx.of(32768);
    try t.expect(short_b != mid_b and mid_b != deep_b);

    // Regime A: rising verify slope at 16K cuts K from 4 down to 1 (or 0 under plain_guard).
    for ([_]bool{ false, true }) |pg| {
        var fc: Table = .{};
        defer fc.deinit(a);
        for (1..6) |w| try fc.put(a, @intCast(w), 10.0 + 1.0 * @as(f64, @floatFromInt(w - 1)));
        const shared: Table = .{};
        var rule: depth.Rule = .{ .gpa = a, .prior = &.{ 0.85, 0.85, 0.85, 0.85 }, .most_drafts = 4, .family_costs = &fc, .shared_costs = &shared, .mtp_step_ms = 0.5, .plain_guard = pg, .node_probabilities = false, .batch_rows = 8 };
        defer rule.deinit();
        var st: ?depth.State = null;
        defer if (st) |*s| s.deinit(a);
        const w_short: depth.Who = .{ .state = &st, .draft_room = 64, .finished = false, .forced = false, .ctx_bucket = short_b };
        const w_long: depth.Who = .{ .state = &st, .draft_room = 64, .finished = false, .forced = false, .ctx_bucket = mid_b };

        // Short context observes baseline 10 + 1.5*d => picks K=4.
        for (0..5) |d| try rule.observeCost(@intCast(d), 10.0 + 1.5 * @as(f64, @floatFromInt(d)), false, w_short);
        try t.expectEqual(@as(i64, 4), try rule.depth(w_short));

        // Long context observes steep verify slope: 10 + 12.0*d (two widths suffice for exact excess line).
        try rule.observeCost(4, 10.0 + 48.0, false, w_long);
        try rule.observeCost(1, 10.0 + 12.0, false, w_long);
        const k_long = try rule.depth(w_long);
        try t.expect(k_long <= 1);
        // Short context bucket stays completely uncorrupted and still picks K=4.
        try t.expectEqual(@as(i64, 4), try rule.depth(w_short));

        // Planted fault control: feeding the same long-context times into bucket 0 corrupts short context.
        var flat_st: ?depth.State = null;
        defer if (flat_st) |*s| s.deinit(a);
        var flat_rule: depth.Rule = .{ .gpa = a, .prior = &.{ 0.85, 0.85, 0.85, 0.85 }, .most_drafts = 4, .family_costs = &fc, .shared_costs = &shared, .mtp_step_ms = 0.5, .plain_guard = pg, .node_probabilities = false, .batch_rows = 8 };
        defer flat_rule.deinit();
        const w_flat: depth.Who = .{ .state = &flat_st, .draft_room = 64, .finished = false, .forced = false, .ctx_bucket = 0 };
        for (0..5) |d| try flat_rule.observeCost(@intCast(d), 10.0 + 1.5 * @as(f64, @floatFromInt(d)), false, w_flat);
        for (0..12) |_| {
            try flat_rule.observeCost(4, 10.0 + 48.0, false, w_flat);
            try flat_rule.observeCost(1, 10.0 + 12.0, false, w_flat);
        }
        try t.expect((try flat_rule.depth(w_flat)) < 4);
    }

    // Regime B: dense model whose fixed KV-read cost jumps +45 ms at 32K amortizes longer K (2 -> 4).
    for ([_]bool{ false, true }) |pg| {
        var fc: Table = .{};
        defer fc.deinit(a);
        for (1..6) |w| try fc.put(a, @intCast(w), 10.0 + 2.5 * @as(f64, @floatFromInt(w - 1)));
        const shared: Table = .{};
        var rule: depth.Rule = .{ .gpa = a, .prior = &.{ 0.75, 0.55, 0.55, 0.55 }, .most_drafts = 4, .family_costs = &fc, .shared_costs = &shared, .mtp_step_ms = 0.5, .plain_guard = pg, .node_probabilities = false, .batch_rows = 8 };
        defer rule.deinit();
        var st: ?depth.State = null;
        defer if (st) |*s| s.deinit(a);
        const w_short: depth.Who = .{ .state = &st, .draft_room = 64, .finished = false, .forced = false, .ctx_bucket = short_b };
        const w_deep: depth.Who = .{ .state = &st, .draft_room = 64, .finished = false, .forced = false, .ctx_bucket = deep_b };

        // Short context: 10 + 3.0*d => rates: d=1: 1.75/13=0.1346, d=2: 2.1625/16=0.1352, d=3: 2.389/19=0.1257.
        for (0..5) |d| try rule.observeCost(@intCast(d), 10.0 + 3.0 * @as(f64, @floatFromInt(d)), false, w_short);
        const k_short = try rule.depth(w_short);
        try t.expect(k_short <= 2);

        // At 32K: fixed KV read adds +45 ms (55 + 3.0*d), observed at two widths (d=1 and d=2).
        try rule.observeCost(1, 55.0 + 3.0, false, w_deep);
        try rule.observeCost(2, 55.0 + 6.0, false, w_deep);
        // Predicted d=4 cost is 55 + 12 = 67 ms => 2.514/67 = 0.0375 > d=2 (2.1625/61 = 0.0355): K lengthens!
        const k_deep = try rule.depth(w_deep);
        try t.expect(k_deep > k_short);
        try t.expectEqual(@as(i64, 4), k_deep);
        // Bucket 0 stays untouched.
        try t.expectEqual(k_short, try rule.depth(w_short));
    }
}

const CtxClock = struct {
    target: *fake.Fake,
    long: bool,
    fn clock(c: *@This()) be.Clock {
        return .{ .ptr = c, .vtable = &.{ .start = start, .elapsed_ms = elapsed } };
    }
    fn start(_: *anyopaque) void {}
    fn elapsed(ptr: *anyopaque, _: be.Mark) f64 {
        const c: *@This() = @ptrCast(@alignCast(ptr));
        const row_ms: f64 = if (c.long) 12.0 else 0.5;
        return 12.0 + row_ms * @as(f64, @floatFromInt(c.target.last_rows -| 2));
    }
};

test "ctx end-to-end engine: long-context batch fast-recalibrates, shifts to plain, and keeps tokens exact" {
    const long_prompt = try a.alloc(u32, 16384);
    defer a.free(long_prompt);
    for (long_prompt, 0..) |*tok, i| tok.* = @intCast((i % 29) + 1);

    var cfg = try Config.init(a, .{ .exact_width = 4, .mtp = true, .speculate = true, .speculate_early = false, .drafts = 1, .draft_prior = &.{0.8}, .window_costs = &.{ .{ .width = 1, .ms = 10 }, .{ .width = 4, .ms = 10 } }, .plain_guard = true, .hidden_rows = true }, 4, 3);
    defer cfg.deinit(a);
    var target: fake.Fake = .{ .gpa = a, .head_accepts = 1 };
    defer target.deinit();
    var clock: CtxClock = .{ .target = &target, .long = false };
    var e = Engine.init(a, &cfg, target.backend(), clock.clock());
    defer e.deinit();

    // Pre-calibrate short context (bucket 0) with cheap row cost 0.5 ms.
    try e.rule.observeSharedAt(2, 0, 2, 12.0, false, 0, true, false);
    try e.rule.observeSharedAt(2, 0, 4, 13.0, false, 0, false, false);

    // Run a long-context 2-stream batch (ctx=16384 -> bucket 2) with dear row cost 12 ms.
    clock.long = true;
    var streams: [2]Stream = undefined;
    var made: usize = 0;
    defer for (streams[0..made]) |*s| s.deinit(a);
    for (&streams) |*s| {
        s.* = try Stream.init(a, .{ .id = "long", .prompt = long_prompt, .max_new = 32, .eos = &.{} });
        made += 1;
        try e.addStream(s);
    }
    var round: usize = 0;
    var plain_after_converge: usize = 0;
    while (e.activeCount() > 0) {
        round += 1;
        try e.step();
        if (round >= 5 and e.activeCount() == 2 and target.last_rows == 2) plain_after_converge += 1;
    }
    // Fast re-calibration converged in <= 3 rounds and kept plain rounds after that.
    try t.expect(plain_after_converge >= 10);
    const p_long = e.rule.sharedPriceAt(2, ctx.of(16384), false).?;
    try t.expect(p_long.row > 10.0);
    // Bucket 0 remained completely untouched.
    const p_short = e.rule.sharedPriceAt(2, 0, false).?;
    try t.expectApproxEqAbs(@as(f64, 0.5), p_short.row, 1e-9);

    // Verify exact tokens against plain-only oracle.
    var oracle_target: fake.Fake = .{ .gpa = a, .head_accepts = 1 };
    defer oracle_target.deinit();
    var oracle_clock: CtxClock = .{ .target = &oracle_target, .long = true };
    var oracle = Engine.init(a, &cfg, oracle_target.backend(), oracle_clock.clock());
    defer oracle.deinit();
    var ostreams: [2]Stream = undefined;
    var omade: usize = 0;
    defer for (ostreams[0..omade]) |*s| s.deinit(a);
    for (&ostreams) |*s| {
        s.* = try Stream.init(a, .{ .id = "long", .prompt = long_prompt, .max_new = 32, .eos = &.{}, .drafts = false });
        omade += 1;
        try oracle.addStream(s);
    }
    while (oracle.activeCount() > 0) try oracle.step();
    for (&streams, &ostreams) |s, os| try t.expectEqualSlices(u32, os.emitted(), s.emitted());
}

test "ctx row_cost and block price: learned slopes and fixed blocks stay isolated and fall back to nearest bucket" {
    const short_b = ctx.of(100);
    const mid_b = ctx.of(16384);
    const deep_b = ctx.of(32768);

    // RowCost (learn_rows) keeps distinct slopes per (streams, ctx_bucket) and falls back to nearest bucket.
    var rc: @import("row_cost.zig").RowCost = .{};
    defer rc.deinit(a);
    for ([_]u64{ 4, 6, 9 }) |rows| {
        for (0..8) |_| {
            try rc.observeAt(a, 4, short_b, rows, -2.0 * @as(f64, @floatFromInt(rows - 4)), false);
            try rc.observeAt(a, 4, mid_b, rows, 9.0 * @as(f64, @floatFromInt(rows - 4)), false);
        }
    }
    try t.expectApproxEqAbs(@as(f64, -2.0), rc.extraMsAt(4, short_b, false), 1e-9);
    try t.expectApproxEqAbs(@as(f64, 9.0), rc.extraMsAt(4, mid_b, false), 1e-9);
    try t.expectApproxEqAbs(@as(f64, 9.0), rc.extraMsAt(4, deep_b, false), 1e-9);

    // Fixed-block shared prices (DFlash) keep distinct block costs per context bucket and fall back to nearest.
    var bp: prices.Prices = .{};
    defer bp.deinit(a);
    try bp.observeHeadFor(a, 4, short_b, 4, 2.0, 0, false, true, false, true);
    try bp.observeHeadFor(a, 4, short_b, 12, 14.0, 3.0, false, false, false, true);
    try bp.observeHeadFor(a, 4, mid_b, 4, 8.0, 0, false, true, false, true);
    try bp.observeHeadFor(a, 4, mid_b, 12, 55.0, 5.0, false, false, false, true);

    const p0 = bp.blockPriceFor(4, short_b, false, 0, 0, 0).?;
    const p2 = bp.blockPriceFor(4, mid_b, false, 0, 0, 0).?;
    const p3 = bp.blockPriceFor(4, deep_b, false, 0, 0, 0).?;
    try t.expectApproxEqAbs(@as(f64, 14.0), p0.fixed, 1e-9);
    try t.expectApproxEqAbs(@as(f64, 55.0), p2.fixed, 1e-9);
    try t.expectApproxEqAbs(@as(f64, 55.0), p3.fixed, 1e-9);
}
