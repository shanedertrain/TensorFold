//! What the Metal loader admits for one layer's routed experts. Each expert may take its own code (one launch a
const std = @import("std");

pub const Error = error{FitqUnexpectedRecord};

pub const Kind = enum(u1) { gate_up, down };

/// One expert matrix as the loader reads it: shape, input block, the name of its input-sign record.
pub const Expert = struct { n: u32, k: u32, rot_in: u32, sign_in: ?[]const u8 };

pub const Layer = struct {
    dims: u32,
    width: u32,
    first: [2]?Expert = .{ null, null },

    /// Admit an expert's matrix of `kind`; the first of each kind sets the layer's rot_in (and gate_up's signs).
    pub fn admit(l: *Layer, kind: Kind, x: Expert) Error!void {
        const want: [2]u32 = switch (kind) {
            .gate_up => .{ 2 * l.width, l.dims },
            .down => .{ l.dims, l.width },
        };
        if (x.n != want[0] or x.k != want[1]) return error.FitqUnexpectedRecord;
        const f = l.first[@intFromEnum(kind)] orelse {
            l.first[@intFromEnum(kind)] = x;
            return;
        };
        if (f.rot_in != x.rot_in) return error.FitqUnexpectedRecord;
        if (kind == .gate_up and !sameName(f.sign_in, x.sign_in)) return error.FitqUnexpectedRecord;
    }

    /// The layer's rot_in per kind (0 before any expert of that kind).
    pub fn rot(l: *const Layer) [2]u32 {
        return .{ if (l.first[0]) |f| f.rot_in else 0, if (l.first[1]) |f| f.rot_in else 0 };
    }
};

fn sameName(a: ?[]const u8, b: ?[]const u8) bool {
    if (a == null or b == null) return a == null and b == null;
    return std.mem.eql(u8, a.?, b.?);
}

const t = std.testing;
const gu = Expert{ .n = 1280, .k = 2560, .rot_in = 512, .sign_in = "layers.0.mlp.experts.sign_in" };
const dn = Expert{ .n = 2560, .k = 640, .rot_in = 128, .sign_in = "layers.0.mlp.experts.0.down.sign_in" };

fn layer() Layer {
    return .{ .dims = 2560, .width = 640 };
}

test "expert layer: a layer of matching experts is admitted, down's own signs per expert allowed" {
    var l = layer();
    for (0..3) |_| try l.admit(.gate_up, gu);
    try l.admit(.down, dn);
    var d2 = dn;
    d2.sign_in = "layers.0.mlp.experts.1.down.sign_in";
    try l.admit(.down, d2);
    try t.expectEqual([2]u32{ 512, 128 }, l.rot());
}

test "expert layer: a shape other than the layer's is refused" {
    var l = layer();
    try l.admit(.gate_up, gu);
    var bad = gu;
    bad.n = 1024;
    try t.expectError(error.FitqUnexpectedRecord, l.admit(.gate_up, bad));
    bad = gu;
    bad.k = 2048;
    try t.expectError(error.FitqUnexpectedRecord, l.admit(.gate_up, bad));
    var bd = dn;
    bd.k = 512;
    try t.expectError(error.FitqUnexpectedRecord, l.admit(.down, bd));
    // also as the first of its kind: the layer's shape is fixed, not taken from expert 0
    var l2 = layer();
    try t.expectError(error.FitqUnexpectedRecord, l2.admit(.down, bd));
}

test "expert layer: gate_up's input-sign record other than the layer's is refused" {
    var l = layer();
    try l.admit(.gate_up, gu);
    var other = gu;
    other.sign_in = "layers.0.mlp.experts.7.gate_up.sign_in";
    try t.expectError(error.FitqUnexpectedRecord, l.admit(.gate_up, other));
    other.sign_in = null;
    try t.expectError(error.FitqUnexpectedRecord, l.admit(.gate_up, other));
    var l2 = layer();
    try l2.admit(.gate_up, other);
    try t.expectError(error.FitqUnexpectedRecord, l2.admit(.gate_up, gu));
}

test "expert layer: a kind's rot_in other than the layer's is refused" {
    var l = layer();
    try l.admit(.down, dn);
    var other = dn;
    other.rot_in = 64;
    try t.expectError(error.FitqUnexpectedRecord, l.admit(.down, other));
}
