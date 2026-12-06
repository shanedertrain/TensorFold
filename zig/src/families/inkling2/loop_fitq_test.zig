//! Host admission unit tests for Inkling-2-Mini FITQ 1.0 (loop_fitq.zig).
const std = @import("std");
const core = @import("core");
const cuda = @import("cuda");
const config = @import("config.zig");
const loop_fitq = @import("loop_fitq.zig");
const loop_fitq_load = @import("loop_fitq_load.zig");

const Record = core.fitq.Record;

fn makeTestFile(a: std.mem.Allocator, c: *const config.Config) ![]Record {
    const t = c.text;
    const h: usize = t.hidden;
    var list: std.ArrayList(Record) = .empty;
    const add = struct {
        fn f(al: std.mem.Allocator, l: *std.ArrayList(Record), comptime fmt: []const u8, args: anytype, r: Record) !void {
            var x = r;
            x.name = try std.fmt.allocPrint(al, fmt, args);
            try l.append(al, x);
        }
    }.f;
    try add(a, &list, "model.llm.embed.weight", .{}, .{ .name = "", .kind = .int8row, .layer = -1, .role = "embedding", .rank = 2, .shape = .{ t.vocab, h, 1, 1, 1 } });
    try add(a, &list, "model.llm.unembed.weight", .{}, .{ .name = "", .kind = .plain8, .layer = -1, .role = "head", .rank = 2, .shape = .{ t.vocab, h, 1, 1, 1 } });
    for (0..t.layers) |li| {
        const i: u32 = @intCast(li);
        const hd = t.heads(i);
        const q: usize = @as(usize, hd.q) * hd.dim;
        const kv: usize = @as(usize, hd.kv) * hd.dim;
        const gu_s = try std.fmt.allocPrint(a, "L{d}.in.mlp.experts.gate_up", .{i});
        try add(a, &list, "{s}", .{gu_s}, .{ .name = "", .kind = .signs, .layer = @intCast(i), .role = "signs", .rank = 1, .shape = .{ h, 1, 1, 1, 1 }, .n = h, .block = 128 });
        try add(a, &list, "model.llm.layers.{d}.attn.wq_du.weight", .{i}, .{ .name = "", .kind = .@"packed", .code = .t4, .layer = @intCast(i), .role = "attn", .rank = 2, .shape = .{ q, h, 1, 1, 1 } });
        try add(a, &list, "model.llm.layers.{d}.attn.wk_dv.weight", .{i}, .{ .name = "", .kind = .@"packed", .code = .t4, .layer = @intCast(i), .role = "attn", .rank = 2, .shape = .{ kv, h, 1, 1, 1 } });
        try add(a, &list, "model.llm.layers.{d}.attn.wv_dv.weight", .{i}, .{ .name = "", .kind = .@"packed", .code = .t4, .layer = @intCast(i), .role = "attn", .rank = 2, .shape = .{ kv, h, 1, 1, 1 } });
        try add(a, &list, "model.llm.layers.{d}.attn.wr_du.weight", .{i}, .{ .name = "", .kind = .plain8, .layer = @intCast(i), .role = "attn", .rank = 2, .shape = .{ @as(usize, hd.q) * t.d_rel, h, 1, 1, 1 } });
        try add(a, &list, "model.llm.layers.{d}.attn.wo_ud.weight", .{i}, .{ .name = "", .kind = .plain8, .layer = @intCast(i), .role = "attn", .rank = 2, .shape = .{ h, q, 1, 1, 1 } });
        try add(a, &list, "model.llm.layers.{d}.attn.gate_attn.weight", .{i}, .{ .name = "", .kind = .@"packed", .code = .t4, .layer = @intCast(i), .role = "attn", .rank = 2, .shape = .{ q, h, 1, 1, 1 } });
        for (0..t.experts) |e| {
            const c_gu: core.fitq.Code = if (e % 4 == 0) .t2p5 else .t3p5;
            try add(a, &list, "model.llm.layers.{d}.mlp.experts.{d}.gate_up", .{ i, e }, .{ .name = "", .kind = .@"packed", .code = c_gu, .layer = @intCast(i), .role = "experts", .rank = 2, .shape = .{ 2 * @as(usize, t.expert_inter), h, 1, 1, 1 }, .rot_in = 128, .sign_in = gu_s });
            try add(a, &list, "model.llm.layers.{d}.mlp.experts.{d}.down", .{ i, e }, .{ .name = "", .kind = .@"packed", .code = .t3, .layer = @intCast(i), .role = "experts", .rank = 2, .shape = .{ h, t.expert_inter, 1, 1, 1 } });
        }
    }
    std.mem.sort(Record, list.items, {}, struct {
        fn lt(_: void, x: Record, y: Record) bool {
            return std.mem.order(u8, x.name, y.name) == .lt;
        }
    }.lt);
    return list.items;
}

test "Inkling-2-Mini FITQ admission accepts full 24-layer mixed-code index and refuses planted faults" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var why: config.Why = .{};
    const c = try config.parse(a, @import("config_test.zig").mini, &why);
    const recs = try makeTestFile(a, &c);
    try loop_fitq.admit(.{ .records = recs }, &c);
    // Planted fault 1: wrong rot_in on one expert
    for (recs) |*r| if (std.mem.eql(u8, r.name, "model.llm.layers.3.mlp.experts.7.gate_up")) {
        r.rot_in = 64;
        try std.testing.expectError(error.UnexpectedTensor, loop_fitq.admit(.{ .records = recs }, &c));
        r.rot_in = 128;
    };
    // Planted fault 2: wrong shape on attention projection
    for (recs) |*r| if (std.mem.eql(u8, r.name, "model.llm.layers.0.attn.wq_du.weight")) {
        r.shape[0] = 2048;
        try std.testing.expectError(error.UnexpectedTensor, loop_fitq.admit(.{ .records = recs }, &c));
        r.shape[0] = 3072;
    };
    // Planted fault 3: missing required expert record
    for (recs) |*r| if (std.mem.eql(u8, r.name, "model.llm.layers.23.mlp.experts.127.down")) {
        r.name = "model.llm.layers.23.mlp.experts.127.down.gone";
        try std.testing.expectError(error.MissingTensor, loop_fitq.admit(.{ .records = recs }, &c));
        r.name = "model.llm.layers.23.mlp.experts.127.down";
    };
}

test "Inkling-2-Mini FITQ arena planner sizes every slice 256-byte aligned and deduplicates signs" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var why: config.Why = .{};
    const c = try config.parse(a, @import("config_test.zig").mini, &why);
    const recs = try makeTestFile(a, &c);
    // Attach realistic slice lengths to synthetic records so planArena exercises every branch.
    const dummy = try a.alloc(u8, 1 << 20);
    for (recs) |*r| switch (r.kind) {
        .int8row => {
            r.parts.u8 = dummy[0..4096];
            r.parts.scale = dummy[0..512];
        },
        .plain8 => {
            r.parts.u8 = dummy[0..8192];
            r.parts.s_row = dummy[0..1024];
        },
        .@"packed" => {
            r.parts.streams = dummy[0..4096];
            r.parts.s_row = dummy[0..512];
        },
        .signs => r.parts.bits = dummy[0..288],
        else => {},
    };
    const plan = try loop_fitq_load.planArena(std.testing.allocator, .{ .records = recs }, &c);
    try std.testing.expect(plan.arena_bytes > 0 and plan.arena_bytes % 256 == 0);
    try std.testing.expectEqual(@as(usize, 8192), plan.stage_bytes);
    try std.testing.expectEqual(@as(usize, cuda.fitq.rowPitch(c.text.hidden)), plan.ones_bytes);
    // 2 embed + 2 unembed + 24 * (512 expert + 1 shared sign + 12 attn + 4 t4 vsums) = 12700 slices
    try std.testing.expectEqual(@as(usize, 12700), plan.slices);
}
