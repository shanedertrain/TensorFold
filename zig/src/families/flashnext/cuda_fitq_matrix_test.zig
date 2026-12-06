//! FITQ matrix admission without a card: the record a role takes, and every refusal naming it.
const std = @import("std");
const fm = @import("cuda_fitq_matrix.zig");
const Fake = @import("cuda_fitq_fake_store.zig").Store;

const t = std.testing;

test "FITQ matrix: a packed record of the role's shape is admitted with its input signs" {
    var s: Fake = .{ .gpa = t.allocator };
    defer s.deinit();
    try s.matrix("a.weight", .t3, 640, 2560, 512, 128, "L0.in.a");
    const a = try fm.admit(&s, "a.weight", 640, 2560);
    try t.expectEqual(.t3, a.code);
    try t.expectEqual(@as(usize, 2560), a.signs.?.n);
    try s.matrix("h.weight", null, 1024, 2560, 1, 1, null);
    const h = try fm.admit(&s, "h.weight", 1024, 2560);
    try t.expectEqual(.plain8, h.code);
    try t.expect(h.signs == null);
}

test "FITQ matrix: refusals for a wrong kind, shape, code, block or sign record" {
    const log_level = t.log_level;
    t.log_level = .err;
    defer t.log_level = log_level;
    var s: Fake = .{ .gpa = t.allocator };
    defer s.deinit();
    try s.exact("ex.weight", 640, 2560);
    try t.expectError(error.UnexpectedTensor, fm.admit(&s, "ex.weight", 640, 2560));
    try s.matrix("m.weight", .t4, 640, 2560, 256, 1, "L0.in.m");
    try t.expectError(error.UnexpectedTensor, fm.admit(&s, "m.weight", 2560, 640));
    try t.expectError(error.UnexpectedTensor, fm.admit(&s, "m.weight", 640, 2048));
    try t.expectError(error.MissingTensor, fm.admit(&s, "absent.weight", 640, 2560));
    // a code whose tiles do not fit the stored streams (3-bit streams under a 4-bit code)
    var r = try s.record("m.weight");
    r.code = .t3;
    r.name = "c.weight";
    try s.put(r);
    try t.expectError(error.UnexpectedTensor, fm.admit(&s, "c.weight", 640, 2560));
    // rows the kernels' 16-row tiles cannot hold
    try s.matrix("odd.weight", .t3, 324, 2560, 256, 1, "L0.in.m");
    try t.expectError(error.UnexpectedTensor, fm.admit(&s, "odd.weight", 324, 2560));
    // an input block the producer does not have, and a sign record for another block or width
    r = try s.record("m.weight");
    r.name = "b.weight";
    r.rot_in = 8192;
    try s.put(r);
    try t.expectError(error.UnexpectedTensor, fm.admit(&s, "b.weight", 640, 2560));
    try s.signs("L0.in.wide", 2560, 512);
    r = try s.record("m.weight");
    r.name = "s.weight";
    r.sign_in = "L0.in.wide";
    try s.put(r);
    try t.expectError(error.UnexpectedTensor, fm.admit(&s, "s.weight", 640, 2560));
    try s.signs("L0.in.short", 2048, 256);
    r.name = "w.weight";
    r.sign_in = "L0.in.short";
    try s.put(r);
    try t.expectError(error.UnexpectedTensor, fm.admit(&s, "w.weight", 640, 2560));
    r.name = "k.weight";
    r.sign_in = "m.weight";
    try s.put(r);
    try t.expectError(error.UnexpectedTensor, fm.admit(&s, "k.weight", 640, 2560));
    // an input block without signs, and signs with no block
    r.name = "n.weight";
    r.sign_in = null;
    try s.put(r);
    try t.expectError(error.UnexpectedTensor, fm.admit(&s, "n.weight", 640, 2560));
    r.name = "o.weight";
    r.rot_in = 1;
    r.sign_in = "L0.in.m";
    try s.put(r);
    try t.expectError(error.UnexpectedTensor, fm.admit(&s, "o.weight", 640, 2560));
}

test "FITQ matrix: the uploader compiles against a store with record(name)" {
    var s: Fake = .{ .gpa = t.allocator };
    defer s.deinit();
    var u: fm.Uploads = undefined;
    var run = false;
    _ = &run;
    if (run) _ = try fm.upload(&u, &s, "a.weight", 16, 16);
}

test "FITQ matrix: the reader's and the kernels' code tables agree on every name, old and new; a made-up name is refused by both" {
    const core = @import("core");
    const fq = @import("cuda").fitq;
    var n: usize = 0;
    for (std.enums.values(core.fitq.Code)) |c| {
        const k = fq.Code.parse(@tagName(c)).?; // how the loaders turn a record's code into a kernel's
        try t.expectEqualStrings(c.name(), k.name());
        try t.expectEqual(k, fq.Code.parse(c.name()).?);
        try t.expectEqual(c, core.fitq.Code.parse(k.name()).?);
        try t.expect(k.called(c.name()) and k.called(@tagName(c)));
        n += 1;
    }
    try t.expectEqual(@as(usize, 7), n);
    for ([_][]const u8{ "t7", "T3", "t1", "plain8", "" }) |bad| {
        try t.expect(fq.Code.parse(bad) == null and core.fitq.Code.parse(bad) == null);
        try t.expect(!fq.Code.t2.called(bad));
    }
}
