//! FITQ routed experts' admission without a card: the records a layer takes, and every refusal naming it.
const std = @import("std");
const core = @import("core");
const moe = @import("cuda").fitq.moe;
const wt = @import("cuda_prompt_wt.zig");
const fx = @import("cuda_fitq_experts.zig");
const fm = @import("cuda_fitq_matrix.zig");
const fl = @import("cuda_fitq_load.zig");
const Fake = @import("cuda_fitq_fake_store.zig").Store;

const t = std.testing;
const prefix = "model.language_model.layers.3.mlp";
const count = 6;

/// `count` experts at Flash-Next's widths: gate_up 3-bit under one sign record, down plain or 3-bit with its own.
fn layer(s: *Fake, down_code: ?core.fitq.Code) !void {
    try layerAt(s, prefix, 3, .t3, down_code);
}

/// layer() under `pre` (decoder layer l) with gate_up at `gu`.
fn layerAt(s: *Fake, pre: []const u8, l: usize, gu: core.fitq.Code, down_code: ?core.fitq.Code) !void {
    var buf: [128]u8 = undefined;
    var sb: [128]u8 = undefined;
    for (0..count) |e| {
        try s.matrix(try std.fmt.bufPrint(&buf, "{s}.experts.{d}.gate_up", .{ pre, e }), gu, 2 * wt.moe_w, wt.dims, 512, 128, try std.fmt.bufPrint(&sb, "L{d}.in.mlp.experts.gate_up", .{l}));
        try s.matrix(try std.fmt.bufPrint(&buf, "{s}.experts.{d}.down", .{ pre, e }), down_code, wt.dims, wt.moe_w, 128, 128, try std.fmt.bufPrint(&sb, "L{d}.in.mlp.experts.{d}.down", .{ l, e }));
    }
}

test "FITQ experts: a layer's gate_up [2I, H] under one sign record and down [H, I] each with its own are admitted" {
    var s: Fake = .{ .gpa = t.allocator };
    defer s.deinit();
    try layer(&s, .t3);
    try fx.admit(&s, prefix, count, wt.moe_w, wt.dims);
}

test "FITQ experts: plain8 and mixed coded expert matrices are admitted (one encoding a kind, or a code an expert)" {
    const log_level = t.log_level;
    t.log_level = .err;
    defer t.log_level = log_level;
    var s: Fake = .{ .gpa = t.allocator };
    defer s.deinit();
    try layerAt(&s, prefix, 3, .t3, null);
    var buf: [128]u8 = undefined;
    for (0..count) |e| try s.matrix(try std.fmt.bufPrint(&buf, "{s}.experts.{d}.gate_up", .{ prefix, e }), null, 2 * wt.moe_w, wt.dims, 512, 128, "L3.in.mlp.experts.gate_up");
    try fx.admit(&s, prefix, count, wt.moe_w, wt.dims);
    const Code = @import("cuda").fitq.Code;
    const k = try kinds(&s, prefix);
    try t.expectEqualSlices(Code, &.{ .plain8, .plain8 }, &.{ k[0].code, k[1].code });
    // one expert's down t4 beside plain8 downs: admitted (moe.Mix: a down launch a code)
    try s.matrix(prefix ++ ".experts.4.down", .t4, wt.dims, wt.moe_w, 128, 128, "L3.in.mlp.experts.4.down");
    try fx.admit(&s, prefix, count, wt.moe_w, wt.dims);
    try t.expectEqual(Code.t4, (try fm.admit(&s, prefix ++ ".experts.4.down", wt.dims, wt.moe_w)).code);
    try t.expectEqual(Code.plain8, (try fm.admit(&s, prefix ++ ".experts.3.down", wt.dims, wt.moe_w)).code);
}

test "FITQ experts: refusals for a missing expert, another block, and gate_up signs not shared (another code is admitted)" {
    const log_level = t.log_level;
    t.log_level = .err;
    defer t.log_level = log_level;
    var s: Fake = .{ .gpa = t.allocator };
    defer s.deinit();
    try layer(&s, .t3);
    try t.expectError(error.MissingTensor, fx.admit(&s, prefix, count + 1, wt.moe_w, wt.dims));
    try t.expectError(error.UnexpectedTensor, fx.admit(&s, prefix, count, wt.dims, wt.moe_w));
    const gu = prefix ++ ".experts.4.gate_up";
    const dn = prefix ++ ".experts.2.down";
    const keep = [2]@import("core").fitq.Record{ try s.record(gu), try s.record(dn) };
    // expert 2's down 4-bit beside its layer's 3-bit downs: admitted (a code an expert); another block is not
    try s.matrix(dn, .t4, wt.dims, wt.moe_w, 128, 128, "L3.in.mlp.experts.2.down");
    _ = try fm.admit(&s, dn, wt.dims, wt.moe_w);
    try fx.admit(&s, prefix, count, wt.moe_w, wt.dims);
    try s.put(keep[1]);
    var r = keep[1];
    r.rot_in = 64;
    try s.signs("L3.in.mlp.experts.2.down64", wt.moe_w, 64);
    r.sign_in = "L3.in.mlp.experts.2.down64";
    try s.put(r);
    try t.expectError(error.UnexpectedTensor, fx.admit(&s, prefix, count, wt.moe_w, wt.dims));
    try s.put(keep[1]);
    try fx.admit(&s, prefix, count, wt.moe_w, wt.dims);
    r = keep[0];
    try s.signs("L3.in.mlp.experts.4.gate_up", wt.dims, 512);
    r.sign_in = "L3.in.mlp.experts.4.gate_up";
    try s.put(r);
    try t.expectError(error.UnexpectedTensor, fx.admit(&s, prefix, count, wt.moe_w, wt.dims));
}

test "FITQ experts: two ranks hold the even and the odd ids, half of every layer each, every expert once" {
    var seen: [wt.experts_n]u8 = @splat(0);
    for (0..2) |r| {
        const own = try fx.Owned.of(wt.experts_n, 2, r);
        try t.expectEqual(@as(usize, wt.experts_n / 2), own.count);
        try t.expectEqual(r, own.first);
        for (0..own.count) |i| {
            const e = own.id(i);
            try t.expectEqual(r, e % 2);
            try t.expectEqual(i, e / 2); // the local index fn_ep_picks_strided maps the router's id to
            seen[e] += 1;
        }
    }
    for (seen) |c| try t.expectEqual(@as(u8, 1), c);
    const one = try fx.Owned.of(wt.experts_n, 1, 0);
    try t.expectEqual(@as(usize, wt.experts_n), one.count);
    try t.expectEqual(@as(usize, 7), one.id(7));
    try t.expectError(error.UnevenExpertSplit, fx.Owned.of(wt.experts_n, 2, 2));
    try t.expectError(error.UnevenExpertSplit, fx.Owned.of(wt.experts_n, 3, 0));
}

test "FITQ experts: --tp 3 refuses before any record is read" {
    const log_level = t.log_level;
    t.log_level = .err;
    defer t.log_level = log_level;
    var s: Fake = .{ .gpa = t.allocator };
    defer s.deinit();
    var u: @import("cuda_fitq_matrix.zig").Uploads = undefined;
    const shared: [3]wt.Q4 = undefined;
    for (0..3) |r| try t.expectError(error.UnexpectedTensor, fx.native(t.allocator, undefined, &u, undefined, &s, prefix, 3, r, shared, .whole));
}

/// Layer `pre`'s kinds as load() hands them to moe.Owned: fm.matrix of each admitted record at stand-in addresses.
fn kinds(s: *Fake, pre: []const u8) ![2]moe.Kind {
    var buf: [128]u8 = undefined;
    var ms: [2][count]@import("cuda").fitq.Matrix = undefined;
    var signs: [2][count]u64 = undefined;
    for (0..count) |e| for ([_][]const u8{ "gate_up", "down" }, [_]usize{ 2 * wt.moe_w, wt.dims }, [_]usize{ wt.dims, wt.moe_w }, 0..) |part, n, k, j| {
        const a = try fm.admit(s, try std.fmt.bufPrint(&buf, "{s}.experts.{d}.{s}", .{ pre, e, part }), n, k);
        const at: u64 = (1 << 30) * (j + 1) + (1 << 24) * e;
        ms[j][e] = fm.matrix(a, at, at + (1 << 22), at + (1 << 23));
        signs[j][e] = (std.hash.Wyhash.hash(0, a.r.sign_in.?) >> 8) << 8;
    };
    return .{ try moe.kindOf(&ms[0], &signs[0], true), try moe.kindOf(&ms[1], &signs[1], false) };
}

test "FITQ experts: file 2's layers each one code, another layer another; the shared expert pinned to gate_up's signs" {
    var s: Fake = .{ .gpa = t.allocator };
    defer s.deinit();
    const other = "model.language_model.layers.7.mlp";
    try layerAt(&s, prefix, 3, .t3, .t4);
    try layerAt(&s, other, 7, .t4, .t4);
    try fx.admit(&s, prefix, count, wt.moe_w, wt.dims);
    try fx.admit(&s, other, count, wt.moe_w, wt.dims);
    const k3 = try kinds(&s, prefix);
    const k7 = try kinds(&s, other);
    const Code = @import("cuda").fitq.Code;
    try t.expectEqualSlices(Code, &.{ .t3, .t4, .t4, .t4 }, &.{ k3[0].code, k3[1].code, k7[0].code, k7[1].code });
    // the shared expert 4-bit on the routed 3-bit gate_up's sign record (converter: pinned sign groups)
    var nb: [160]u8 = undefined;
    for (fl.shared_roles[0..2]) |r| try s.matrix(try std.fmt.bufPrint(&nb, "{s}{s}{s}.weight", .{ prefix, r.at, r.ms[0].name }), .t4, r.ms[0].n, r.k, 512, 128, "L3.in.mlp.experts.gate_up");
    const dn = fl.shared_roles[2];
    try s.matrix(prefix ++ ".shared_expert.down_proj.weight", .t4, dn.ms[0].n, dn.k, 128, 128, "L3.in.mlp.shared_expert.down_proj");
    for (fl.shared_roles) |r| try fl.admit(&s, prefix, r);
    try fx.admit(&s, prefix, count, wt.moe_w, wt.dims);
}
