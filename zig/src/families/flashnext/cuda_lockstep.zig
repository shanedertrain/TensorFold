//! Two ranks' graphs in lockstep: rank 0 decides every graph action of a command's passes (eager, capture, update or
const std = @import("std");
const cuda = @import("cuda");

pub const Action = cuda.step_graph.Action;
pub const Op = cuda.step_graph.Op;

/// The caches whose passes run exchanges or move both ranks' states: Action.cache.
pub const Which = enum(u8) { round = 1, window = 2, shared = 3, rollback = 4 };

/// Graph actions a command carries at most (a round, a lone or shared verify, a keep: one graphed pass each; a batched
pub const max_actions = 32;

pub const Role = enum { lead, follow };

pub const Lockstep = struct {
    role: Role,
    /// A command is under way: rank 0 records its actions, rank 1 takes them in order.
    open: bool = false,
    /// Rank 0: the command and its actions went out (no more actions this command).
    sent: bool = false,
    actions: [max_actions]Action = undefined,
    n: usize = 0,
    at: usize = 0,
    send: ?Send = null,

    /// Rank 0's sender: the opened command with `actions` behind its body, as one message.
    pub const Send = struct { ctx: *anyopaque, call: *const fn (ctx: *anyopaque, actions: []const Action) anyerror!void };

    /// Rank 0: a command whose actions the passes decide from here; `send` puts it out at the first launch.
    pub fn lead(l: *Lockstep, send: Send) void {
        l.* = .{ .role = .lead, .open = true, .send = send };
    }

    /// Rank 1: a command with rank 0's `actions`, applied in order by its passes.
    pub fn follow(l: *Lockstep, actions: []const Action) !void {
        if (actions.len > max_actions) return error.BadRankFrame;
        l.* = .{ .role = .follow, .open = true, .n = actions.len };
        @memcpy(l.actions[0..actions.len], actions);
    }

    /// Before a pass's first launch: rank 0 sends the command once (its actions so far); rank 1: nothing.
    pub fn go(l: *Lockstep) !void {
        if (l.role != .lead or !l.open or l.sent) return;
        l.sent = true;
        const s = l.send orelse return error.BadRankFrame;
        try s.call(s.ctx, l.actions[0..l.n]);
    }

    /// The command's end: rank 0 sends it if no pass did; rank 1 must have applied every action it was sent.
    pub fn close(l: *Lockstep) !void {
        defer l.open = false;
        switch (l.role) {
            .lead => try l.go(),
            .follow => if (l.at != l.n) return error.BadRankFrame,
        }
    }

    /// Rank 1 failed mid-command: the next command starts afresh.
    pub fn abandon(l: *Lockstep) void {
        l.open = false;
    }
};

/// The engine's lockstep when it has one (test engines may not).
pub fn of(e: anytype) ?*Lockstep {
    const E = @typeInfo(@TypeOf(e)).pointer.child;
    return if (@hasField(E, "lockstep")) e.lockstep else null;
}

/// A pass's graph action for cache `c` (`which`): one GPU decides it (`c.decide(args...)`); at two ranks rank 0
pub fn pick(l: ?*Lockstep, which: Which, c: anytype, args: anytype) !Action {
    const C = @typeInfo(@TypeOf(c)).pointer.child;
    const ls = l orelse return decide(C, c, args);
    if (!ls.open) {
        // outside a command: rank 0's own passes (none of them exchange); rank 1 only applies what it is sent
        if (ls.role == .follow) return error.BadRankFrame;
        return decide(C, c, args);
    }
    switch (ls.role) {
        .follow => {
            if (ls.at == ls.n) return error.BadRankFrame;
            const a = ls.actions[ls.at];
            if (a.cache != @backingInt(which)) return error.BadRankFrame;
            ls.at += 1;
            return a;
        },
        .lead => {
            if (ls.sent or ls.n == max_actions) return error.BadRankFrame;
            var a = try decide(C, c, args);
            a.cache = @backingInt(which);
            ls.actions[ls.n] = a;
            ls.n += 1;
            return a;
        },
    }
}

fn decide(comptime C: type, c: *C, args: anytype) !Action {
    const r = @call(.auto, C.decide, .{c} ++ args);
    return if (@typeInfo(@TypeOf(r)) == .error_union) try r else r;
}

test {
    _ = @import("cuda_lockstep_test.zig");
}
