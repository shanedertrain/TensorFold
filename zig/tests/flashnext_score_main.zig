//! `tf-flashnext-score`: fitq-engine-score/1 over the Flash-Next CUDA engine; teacher-forced rows as JSON lines.
const std = @import("std");
const builtin = @import("builtin");
const cuda = @import("cuda");
const flash = @import("flashnext");
const options = @import("build_options");
const wire = @import("qwen35_score_wire.zig");
const plan = @import("flashnext_score_plan.zig");
const route = @import("flashnext_score_route.zig");

const prompt = flash.prompt;

const build_text = "tf-flashnext-score, zig " ++ builtin.zig_version_string ++ ", " ++ @tagName(builtin.mode) ++ ", " ++ @tagName(builtin.cpu.arch) ++ "-" ++ @tagName(builtin.os.tag);

fn seconds(io: std.Io, t0: std.Io.Timestamp) f64 {
    return @as(f64, @floatFromInt(t0.durationTo(std.Io.Clock.awake.now(io)).toNanoseconds())) / 1e9;
}


pub fn main(init: std.process.Init) !u8 {
    const gpa = init.gpa;
    const io = init.io;
    const a = init.arena.allocator();
    const argv = try init.minimal.args.toSlice(a);
    const o = plan.parseArgs(argv[1..], prompt.max_tokens) orelse {
        std.debug.print("{s}", .{plan.usage});
        return 2;
    };
    // the served weights' sha256 while the engine loads (wire.Hashing), not before it with the card idle
    var hashing: wire.Hashing = .{ .io = io, .model = o.model, .known = o.sha };
    defer hashing.deinit();
    hashing.start();
    const t_load = std.Io.Clock.awake.now(io);
    var driver = try cuda.Driver.open();
    defer driver.close();
    var ctx = try cuda.Context.init(&driver, @intCast(o.device));
    defer ctx.deinit();
    var glue = try flash.Glue.load(&driver);
    defer glue.deinit();
    // --kv-cache fp8: every lane's attention cache as kv8 rows, set before the engine sizes or makes any
    glue.kv8 = o.kv8;
    prompt.kv8 = o.kv8;
    if (o.kv8) std.debug.print("score: --kv-cache fp8 (8-bit attention caches)\n", .{});
    var stream = try cuda.Stream.init(&driver, true);
    defer stream.deinit();
    const tri: flash.Tri = .{ .own = &glue, .s = stream };
    const ranks = flash.rank_engine;
    var rank_sess: ?*ranks.Session = null;
    if (o.tp == 2) {
        const id = try ranks.identity(gpa, io, o.model, o.context, 2048);
        rank_sess = try ranks.Session.init(gpa, io, o.master, o.master_port, o.rank, id, ranks.linkWait(), false);
    }
    defer if (rank_sess) |r| {
        r.poison();
        r.deinit();
    };
    const e = try prompt.Engine.initRank(gpa, io, &driver, &stream, o.model, o.tp, o.rank);
    defer e.deinit();
    if (rank_sess) |r| {
        r.engine = e;
        const xchg = flash.tp2_xchg;
        const x = try xchg.open(gpa, &driver, r.link, o.rank, .{});
        e.tp2 = flash.tp2.Tp2.create(gpa, &driver, x, o.rank) catch |err| {
            xchg.close(gpa, x);
            return err;
        };
        e.lockstep = &r.lock;
    }
    std.debug.print("score: engine loaded in {d:.1} s (FITQ open and checks, uploads, tp={d} rank={d})\n", .{ seconds(io, t_load), o.tp, o.rank });
    const t_served = std.Io.Clock.awake.now(io);
    const hashed = try hashing.wait();
    const served = hashed.served;
    var origin_buf: [256]u8 = undefined;
    const origin = try wire.origin(&origin_buf, served, hashed.seconds);
    std.debug.print("score: {s} sha256 {s}, {d:.1} s of it after the load\n", .{ served.path, origin, seconds(io, t_served) });
    var s = try route.Scorer.init(gpa, &driver, e, tri, o.lanes, o.context);
    defer s.deinit();
    var out_buf: [1 << 16]u8 = undefined;
    var stdout = std.Io.File.stdout().writerStreaming(io, &out_buf);
    const w = &stdout.interface;
    if (o.rank == 0) {
        try wire.writeHello(w, .{ .version = options.version, .commit = options.commit, .build = build_text, .served = served, .vocab = prompt.vocabulary, .lanes = o.lanes });
        try w.flush();
    }
    std.debug.print("score: {s} {s}, served {s} sha256 {s} ({s}), {d} lanes of context {d}, window rows {d}, forward rows {d}\n", .{ options.version, options.commit orelse "(no commit)", served.path, served.sha256, origin, o.lanes, o.context, plan.window, plan.budget });
    var in_buf: [1 << 16]u8 = undefined;
    var stdin = std.Io.File.stdin().readerStreaming(io, &in_buf);
    var lines = wire.Lines.init(gpa, &stdin.interface);
    defer lines.deinit();
    var tally: plan.Tally = .{};
    var total: struct { scored: usize = 0, fed: usize = 0, s: f64 = 0 } = .{};
    while (try lines.next()) |line| {
        if (std.mem.trim(u8, line, " \t\r").len == 0) continue;
        var arena: std.heap.ArenaAllocator = .init(gpa);
        defer arena.deinit();
        const ra = arena.allocator();
        const t0 = std.Io.Clock.awake.now(io);
        const p = wire.parse(ra, line);
        const why = p.why orelse try wire.check(ra, p.items, prompt.vocabulary, o.context);
        if (why) |text| {
            if (o.rank == 0) {
                try wire.writeError(w, p.id, text);
                try w.flush();
            }
            std.debug.print("score: refused a request: {s}\n", .{text});
            continue;
        }
        const kept: ?[]plan.Kept = if (o.self_check) try ra.alloc(plan.Kept, p.items.len) else null;
        const outs = s.request(ra, p.items, kept, &tally) catch |err| {
            const text = try std.fmt.allocPrint(ra, "the request failed: {t}", .{err});
            if (o.rank == 0) {
                try wire.writeError(w, p.id, text);
                try w.flush();
            }
            std.debug.print("score: {s}\n", .{text});
            continue;
        };
        const busy = seconds(io, t0);
        const fed = s.fed;
        var scored: usize = 0;
        for (outs) |out| scored += out.argmax.len;
        if (o.rank == 0) {
            try wire.writeReply(w, p.id, outs);
            try w.flush();
        }
        total.scored += scored;
        total.fed += fed;
        total.s += busy;
        std.debug.print("score: request of {d} items, {d} scored rows, {d} positions fed, {d:.3} s, {d:.0} scored rows/s\n", .{ p.items.len, scored, fed, busy, @as(f64, @floatFromInt(scored)) / busy });
        if (kept) |kp| for (p.items, outs, kp) |it, out, k| try s.stepCheck(ra, it, out, k, &tally);
    }
    std.debug.print("score: total {d} scored rows, {d} positions fed, {d:.3} s, {d:.0} scored rows/s, {d:.0} positions/s\n", .{ total.scored, total.fed, total.s, @as(f64, @floatFromInt(total.scored)) / total.s, @as(f64, @floatFromInt(total.fed)) / total.s });
    if (!o.self_check) return 0;
    std.debug.print("self-check: {d}-lane scored rows against one-row steps alone: {d} of {d} bit-equal, argmax equal {d}\n", .{ o.lanes, tally.equal, tally.rows, tally.argmax });
    std.debug.print("self-check: card top-k against the host's: {d} of {d} rows equal\n", .{ tally.top_equal, tally.top_rows });
    std.debug.print("self-check: prefix's last prompt-chunk row against a one-row step: {d} of {d} bit-equal, argmax equal {d}\n", .{ tally.chunk_equal, tally.chunk_rows, tally.chunk_top });
    return if (tally.equal == tally.rows and tally.top_equal == tally.top_rows) 0 else 1;
}
