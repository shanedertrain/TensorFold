//! LaneHost with LaneHost.reply_ends: a finished reply's state is kept, and the next turn resumes past the reply.
const std = @import("std");
const lanes = @import("lanes");
const api = @import("engine_api.zig");
const pc = @import("prompt_cache.zig");
const LaneHost = api.LaneHost;
const Id = api.Id;
const Event = api.Event;
const Request = api.Request;
const Reason = api.Reason;
const gpa = std.testing.allocator;

const Box = struct {
    mutex: std.Io.Mutex = .init,
    tokens: std.ArrayList(u32) = .empty,
    cached: ?u32 = null,
    done: ?Reason = null,
    fn event(ctx: *anyopaque, _: Id, e: *const Event) void {
        const b: *@This() = @ptrCast(@alignCast(ctx));
        b.mutex.lockUncancelable(std.testing.io);
        defer b.mutex.unlock(std.testing.io);
        switch (e.*) {
            .prefilled => |c| b.cached = c,
            .logprobs, .prompt_logprobs, .audio, .progress => {},
            .tokens => |t| b.tokens.appendSlice(gpa, t) catch {},
            .finished => |f| b.done = f.reason,
        }
    }
    fn wait(b: *@This()) Reason {
        while (true) {
            b.mutex.lockUncancelable(std.testing.io);
            const d = b.done;
            b.mutex.unlock(std.testing.io);
            if (d) |r| return r;
            std.Io.sleep(std.testing.io, .fromMilliseconds(1), .awake) catch {};
        }
    }
};

const Snaps = struct {
    fn bytes(_: *anyopaque, at: u32) u64 {
        return 64 + 4 * @as(u64, at);
    }
    fn save(ptr: *anyopaque, owner: ?*anyopaque, at: u32) anyerror!pc.Saved {
        const f: *lanes.fake.Fake = @ptrCast(@alignCast(ptr));
        return f.save(@ptrCast(@alignCast(owner.?)), at);
    }
    fn restore(_: *anyopaque, _: ?*anyopaque, _: pc.Saved) anyerror!void {
        return error.BackendRestores; // lane-core backends restore inside their own prompt pass
    }
    fn drop(ptr: *anyopaque, saved: pc.Saved) void {
        const f: *lanes.fake.Fake = @ptrCast(@alignCast(ptr));
        f.drop(saved);
    }
};

const Turns = struct { cached: ?u32, end_kept: bool, exact: bool };

/// Two turns where turn 2 extends turn 1's reply; `plant` corrupts the kept end state as a control.
fn turns(reply_ends: bool, plant: bool) !Turns {
    var cfg = try lanes.Config.init(gpa, .{ .exact_width = 8, .hidden_rows = true }, 8, 7);
    defer cfg.deinit(gpa);
    var target: lanes.fake.Fake = .{ .gpa = gpa, .reply_ends = true };
    defer target.deinit();
    var clock: lanes.fake.FixedClock = .{};
    var core = lanes.Engine.init(gpa, &cfg, target.backend(), clock.clock());
    defer core.deinit();
    var store = pc.Store.init(gpa, .{ .ptr = &target, .vtable = &.{ .bytes = Snaps.bytes, .save = Snaps.save, .restore = Snaps.restore, .drop = Snaps.drop } }, .{ .lookahead = 1, .min_gap = 4, .min_prompt = 0 }, 1 << 20);
    defer store.deinit();
    var host = LaneHost.init(gpa, std.testing.io, &core, .{ .lanes = 2 });
    host.cache = &store;
    host.reply_ends = reply_ends;
    try host.start();
    defer host.stop();
    const e = host.engine();
    const t1 = [_]u32{ 3, 1, 4, 1, 5, 9, 2, 6, 5, 3 };
    var b1: Box = .{};
    defer b1.tokens.deinit(gpa);
    const r1: Request = .{ .prompt = &t1, .max_tokens = 6, .history_len = 8 };
    try e.submit(1, &r1, .{ .ctx = &b1, .event = Box.event });
    try std.testing.expectEqual(Reason.length, b1.wait());
    try std.testing.expectEqual(@as(usize, 6), b1.tokens.items.len);
    var context: std.ArrayList(u32) = .empty;
    defer context.deinit(gpa);
    try context.appendSlice(gpa, &t1);
    try context.appendSlice(gpa, b1.tokens.items);
    var end_kept = false;
    for (store.entries.items) |x| if (x.at == context.items.len - 1 and std.mem.eql(u32, x.tokens, context.items)) {
        end_kept = true;
        try std.testing.expectEqual(@as(u32, t1.len), x.born);
        if (plant) {
            const kept: *std.ArrayList(u32) = @ptrCast(@alignCast(x.saved));
            kept.items[0] +%= 1;
        }
    };
    var t2: std.ArrayList(u32) = .empty;
    defer t2.deinit(gpa);
    try t2.appendSlice(gpa, context.items);
    try t2.appendSlice(gpa, &.{ 7, 7, 5, 3 });
    var b2: Box = .{};
    defer b2.tokens.deinit(gpa);
    const r2: Request = .{ .prompt = t2.items, .max_tokens = 12, .history_len = @intCast(t2.items.len - 2) };
    try e.submit(2, &r2, .{ .ctx = &b2, .event = Box.event });
    try std.testing.expectEqual(Reason.length, b2.wait());
    var history: std.ArrayList(u32) = .empty;
    defer history.deinit(gpa);
    try history.appendSlice(gpa, t2.items);
    var exact = b2.tokens.items.len == 12;
    for (b2.tokens.items) |t| {
        exact = exact and lanes.fake.next(history.items, null, history.items.len) == t;
        try history.append(gpa, t);
    }
    return .{ .cached = b2.cached, .end_kept = end_kept, .exact = exact };
}

test "reply ends: the next turn resumes past the reply and decodes as if prefilled whole" {
    const got = try turns(true, false);
    try std.testing.expect(got.end_kept);
    try std.testing.expectEqual(@as(?u32, 15), got.cached); // t1 (10) and reply (6) less its last token
    try std.testing.expect(got.exact);
}

test "reply ends off: the next turn resumes at the history's mark, as before" {
    const got = try turns(false, false);
    try std.testing.expect(!got.end_kept);
    try std.testing.expectEqual(@as(?u32, 8), got.cached);
    try std.testing.expect(got.exact);
}

test "reply ends: a planted fault in the kept reply end shows in the next turn's tokens" {
    const got = try turns(true, true);
    try std.testing.expect(got.end_kept);
    try std.testing.expectEqual(@as(?u32, 15), got.cached);
    try std.testing.expect(!got.exact);
}
