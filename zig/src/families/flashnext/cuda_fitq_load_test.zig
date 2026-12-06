//! FITQ dense roles of Flash Next at the real shapes, admitted from a record store without a card, and refused.
const std = @import("std");
const core = @import("core");
const fq = @import("cuda").fitq;
const wt = @import("cuda_prompt_wt.zig");
const gdn = @import("cuda_gdn.zig");
const fl = @import("cuda_fitq_load.zig");
const fm = @import("cuda_fitq_matrix.zig");
const fp = @import("cuda_fitq_proj.zig");
const Fake = @import("cuda_fitq_fake_store.zig").Store;

const t = std.testing;
const dims = wt.dims;
const wide = wt.wide;
const L = "model.language_model.layers.";
const Code = core.fitq.Code;

/// One role's records as a converter writes them: 3-bit packed members sharing their input's signs, exact tails.
fn put(s: *Fake, root: []const u8, role: fl.Role, sign: []const u8, rot_in: usize) !void {
    try putAs(s, root, role, &.{.t3}, sign, rot_in);
}

/// put() with each member's code (one entry: every member's; null: plain8, one-sided as the converter writes it).
fn putAs(s: *Fake, root: []const u8, role: fl.Role, codes: []const ?Code, sign: []const u8, rot_in: usize) !void {
    var buf: [256]u8 = undefined;
    for (role.ms, 0..) |m, i| {
        const code = codes[if (codes.len == 1) 0 else i];
        const rot_out: usize = if (code == null) 1 else if (m.n % 128 == 0) 128 else 16;
        try s.matrix(try std.fmt.bufPrint(&buf, "{s}{s}{s}.weight", .{ root, role.at, m.name }), code, m.n, role.k, rot_in, rot_out, sign);
    }
    for (role.tail) |m| try s.exact(try std.fmt.bufPrint(&buf, "{s}{s}{s}.weight", .{ root, role.at, m.name }), m.n, role.k);
}

fn layer(s: *Fake, i: usize, linear: bool, with_ple: bool) !void {
    var root_buf: [96]u8 = undefined;
    const root = try std.fmt.bufPrint(&root_buf, "model.language_model.layers.{d}", .{i});
    var at: [160]u8 = undefined;
    var sign: [160]u8 = undefined;
    for ([_][]const u8{ ".attn_hyper_connection", ".mlp_hyper_connection" }) |h| {
        const p = try std.fmt.bufPrint(&at, "{s}{s}", .{ root, h });
        try put(s, p, fl.hc_down, try std.fmt.bufPrint(&sign, "L{d}.in{s}.down", .{ i, h }), 2048);
        try put(s, p, fl.hc_up, try std.fmt.bufPrint(&sign, "L{d}.in{s}.up", .{ i, h }), 64);
    }
    if (linear) {
        try put(s, root, fl.gdn_proj, try std.fmt.bufPrint(&sign, "L{d}.in.linear_attn.in_proj_qkv", .{i}), 512);
        try put(s, root, fl.gdn_out, try std.fmt.bufPrint(&sign, "L{d}.in.linear_attn.out_proj", .{i}), 2048);
    } else {
        try put(s, root, fl.attn_proj, try std.fmt.bufPrint(&sign, "L{d}.in.self_attn.q_proj", .{i}), 512);
        try put(s, root, fl.attn_out, try std.fmt.bufPrint(&sign, "L{d}.in.self_attn.o_proj", .{i}), 2048);
    }
    if (with_ple) {
        try put(s, root, fl.ple_key, try std.fmt.bufPrint(&sign, "L{d}.in.ple.key_proj", .{i}), 512);
        try put(s, root, fl.ple_val, try std.fmt.bufPrint(&sign, "L{d}.in.ple.value_proj", .{i}), 512);
    }
    const mlp = try std.fmt.bufPrint(&at, "{s}.mlp", .{root});
    try put(s, mlp, fl.shared_roles[0], try std.fmt.bufPrint(&sign, "L{d}.in.mlp.shared_expert.gate_up", .{i}), 512);
    try put(s, mlp, fl.shared_roles[1], try std.fmt.bufPrint(&sign, "L{d}.in.mlp.shared_expert.gate_up", .{i}), 512);
    try put(s, mlp, fl.shared_roles[2], try std.fmt.bufPrint(&sign, "L{d}.in.mlp.shared_expert.down_proj", .{i}), 128);
}

fn folder(s: *Fake) !void {
    try layer(s, 0, true, false);
    try layer(s, 1, true, true);
    try layer(s, 3, false, false);
    try put(s, "model.language_model.hyper_connection_mixer", fl.mix_down, "MIX.in.down", 2048);
    try put(s, "model.language_model.hyper_connection_mixer", fl.hc_up, "MIX.in.up", 64);
    try s.matrix(fl.head_name, null, wt.vocab, dims, 512, 1, "HEAD.in.lm_head");
}

fn admitAll(s: *Fake) !void {
    var buf: [200]u8 = undefined;
    try fl.admitLayer(s, "model.language_model.layers.0", true, false, &buf);
    try fl.admitLayer(s, "model.language_model.layers.1", true, true, &buf);
    try fl.admitLayer(s, "model.language_model.layers.3", false, false, &buf);
    try fl.admit(s, "model.language_model.hyper_connection_mixer", fl.mix_down);
    try fl.admit(s, "model.language_model.hyper_connection_mixer", fl.hc_up);
    try fl.admit(s, "", .{ .at = "", .ms = &.{.{ .name = "lm_head", .n = wt.vocab }}, .k = dims });
}

test "FITQ dense loader: every dense role at Flash Next's shapes is admitted, stitched as the lanes read it" {
    var s: Fake = .{ .gpa = t.allocator };
    defer s.deinit();
    try folder(&s);
    try admitAll(&s);
    // the stitched rows the pass reads: q|gate, k, v, indexer = 13952; qkv, z, then b|a = the DeltaNet's width
    var n: usize = 0;
    for (fl.attn_proj.ms) |m| n += m.n;
    try t.expectEqual(wt.proj_n, n);
    n = 0;
    for (fl.gdn_proj.ms) |m| n += m.n;
    for (fl.gdn_proj.tail) |m| n += m.n;
    try t.expectEqual(gdn.proj_width, n);
    try t.expectEqual(wt.low + wt.streams, fl.hc_down.ms[0].n + fl.hc_down.tail[0].n);
}

fn refused(edit: anytype) !void {
    var s: Fake = .{ .gpa = t.allocator };
    defer s.deinit();
    try folder(&s);
    try edit(&s);
    try t.expectError(error.UnexpectedTensor, admitAll(&s));
}

fn swap(s: *Fake, name: []const u8, comptime f: fn (*core.fitq.Record) void) !void {
    var r = try s.record(name);
    f(&r);
    try s.put(r);
}

/// Layer 3's attention members from `from` on stored exact BF16 (file 2 keeps k, v and the indexer exact).
fn exactFrom(s: *Fake, from: usize) !void {
    var buf: [160]u8 = undefined;
    for (fl.attn_proj.ms[from..]) |m| try s.exact(try std.fmt.bufPrint(&buf, L ++ "3.self_attn{s}.weight", .{m.name}), m.n, dims);
}

test "FITQ dense loader: file 2's attention (q coded; k, v and the indexer exact) is coded q with the rest as its exact tail" {
    var s: Fake = .{ .gpa = t.allocator };
    defer s.deinit();
    try folder(&s);
    var tail: [fl.most_members]fl.Member = undefined;
    // stored one kind: the role as declared
    const coded = try fl.asStored(&s, L ++ "3", fl.attn_proj, &tail);
    try t.expectEqual(@as(usize, 4), coded.ms.len);
    try t.expectEqual(@as(usize, 0), coded.tail.len);
    try exactFrom(&s, 1);
    try admitAll(&s);
    try t.expect(!try fl.exactRole(&s, L ++ "3", fl.attn_proj));
    const r = try fl.asStored(&s, L ++ "3", fl.attn_proj, &tail);
    try t.expectEqual(@as(usize, 1), r.ms.len);
    try t.expectEqualStrings(".q_proj", r.ms[0].name);
    try t.expectEqual(@as(usize, 3), r.tail.len);
    var n: usize = 0;
    for (r.ms) |m| n += m.n;
    for (r.tail, fl.attn_proj.ms[1..]) |m, want| {
        try t.expectEqualStrings(want.name, m.name);
        n += m.n;
    }
    // the same columns in the same order: q, then k, v, indexer
    try t.expectEqual(wt.proj_n, n);
    // q and k coded, v and the indexer exact: coded k and the exact tail
    var s2: Fake = .{ .gpa = t.allocator };
    defer s2.deinit();
    try folder(&s2);
    try exactFrom(&s2, 2);
    try admitAll(&s2);
    const r2 = try fl.asStored(&s2, L ++ "3", fl.attn_proj, &tail);
    try t.expectEqual(@as(usize, 2), r2.ms.len);
    try t.expectEqual(@as(usize, 2), r2.tail.len);
    // every member exact: the whole role on the native lane, as before
    var s3: Fake = .{ .gpa = t.allocator };
    defer s3.deinit();
    try folder(&s3);
    try exactFrom(&s3, 0);
    try admitAll(&s3);
    try t.expect(try fl.exactRole(&s3, L ++ "3", fl.attn_proj));
}

test "FITQ dense loader: a coded attention member after an exact one is refused by name" {
    const log_level = t.log_level;
    t.log_level = .err;
    defer t.log_level = log_level;
    try refused(struct {
        fn f(s: *Fake) !void { // k exact between coded q and coded v
            try s.exact(L ++ "3.self_attn.k_proj.weight", wt.kv_heads * wt.head_dim, dims);
        }
    }.f);
}

test "FITQ dense loader: a wrong kind, shape, code, sign record or exact tail is refused, naming the record" {
    const log_level = t.log_level;
    t.log_level = .err;
    defer t.log_level = log_level;
    try refused(struct {
        fn f(s: *Fake) !void { // a packed q_proj stored exact
            try s.exact(L ++ "3.self_attn.q_proj.weight", 12288, dims);
        }
    }.f);
    try refused(struct {
        fn f(s: *Fake) !void { // the indexer at another width
            try s.matrix(L ++ "3.self_attn.indexer.index_qk_proj.weight", .t3, 512, dims, 512, 128, "L3.in.self_attn.q_proj");
        }
    }.f);
    try refused(struct {
        fn f(s: *Fake) !void { // in_proj_z's streams under another code
            try swap(s, L ++ "0.linear_attn.in_proj_z.weight", struct {
                fn g(r: *core.fitq.Record) void {
                    r.code = .t4;
                }
            }.g);
        }
    }.f);
    try refused(struct {
        fn f(s: *Fake) !void { // out_proj's signs for another block
            try s.signs("L0.in.linear_attn.out_proj", gdn.value_dim, 1024);
        }
    }.f);
    try refused(struct {
        fn f(s: *Fake) !void { // in_proj_a in fp32: the tail rows are BF16
            try swap(s, L ++ "1.linear_attn.in_proj_a.weight", struct {
                fn g(r: *core.fitq.Record) void {
                    r.dtype = .f32;
                }
            }.g);
        }
    }.f);
    try refused(struct {
        fn f(s: *Fake) !void { // block_inject for three streams
            try s.exact(L ++ "0.mlp_hyper_connection.block_inject_weight.weight", 3, wide);
        }
    }.f);
    try refused(struct {
        fn f(s: *Fake) !void { // a shared expert widened by a pocket
            try s.matrix(L ++ "1.mlp.shared_expert.up_proj.weight", .t3, 672, dims, 512, 16, "L1.in.mlp.shared_expert.gate_up");
        }
    }.f);
    try refused(struct {
        fn f(s: *Fake) !void { // the head in the wrong orientation
            try s.matrix(fl.head_name, null, dims, wt.vocab, 1, 1, null);
        }
    }.f);
}

/// `role` under `root` stored exact BF16 as shipped (a converter's `--kind exact` role), members and tail.
fn putExact(s: *Fake, root: []const u8, role: fl.Role) !void {
    var buf: [256]u8 = undefined;
    for ([2][]const fl.Member{ role.ms, role.tail }) |ms| for (ms) |m| try s.exact(try std.fmt.bufPrint(&buf, "{s}{s}{s}.weight", .{ root, role.at, m.name }), m.n, role.k);
}

/// Layer 1 with its read-out mixers and n-gram key / value exact, the rest coded; `mixed`: one up coded, down exact.
fn layerExact(s: *Fake, mixed: bool) !void {
    const root = L ++ "1";
    for ([_][]const u8{ ".attn_hyper_connection", ".mlp_hyper_connection" }, 0..) |h, j| {
        var at: [160]u8 = undefined;
        const p = try std.fmt.bufPrint(&at, "{s}{s}", .{ root, h });
        try putExact(s, p, fl.hc_down);
        if (mixed and j == 0) try put(s, p, fl.hc_up, "L1.in.up", 64) else try putExact(s, p, fl.hc_up);
    }
    try put(s, root, fl.gdn_proj, "L1.in.linear_attn.in_proj_qkv", 512);
    try put(s, root, fl.gdn_out, "L1.in.linear_attn.out_proj", 2048);
    try putExact(s, root, fl.ple_key);
    try putExact(s, root, fl.ple_val);
    try put(s, root ++ ".mlp", fl.shared_roles[0], "L1.in.mlp.shared_expert.gate_up", 512);
    try put(s, root ++ ".mlp", fl.shared_roles[1], "L1.in.mlp.shared_expert.gate_up", 512);
    try put(s, root ++ ".mlp", fl.shared_roles[2], "L1.in.mlp.shared_expert.down_proj", 128);
}

test "FITQ dense loader: exact read-out mixers and n-gram key / value are admitted as native roles; mixed kinds refused" {
    const log_level = t.log_level;
    t.log_level = .err;
    defer t.log_level = log_level;
    var buf: [200]u8 = undefined;
    {
        var s: Fake = .{ .gpa = t.allocator };
        defer s.deinit();
        try layerExact(&s, false);
        try fl.admitLayer(&s, L ++ "1", true, true, &buf);
        try t.expect(try fl.exactRole(&s, L ++ "1.attn_hyper_connection", fl.hc_down));
        try t.expect(try fl.exactRole(&s, L ++ "1", fl.ple_key));
        try t.expect(!try fl.exactRole(&s, L ++ "1", fl.gdn_proj));
    }
    {
        var s: Fake = .{ .gpa = t.allocator };
        defer s.deinit();
        try layerExact(&s, true);
        try t.expectError(error.UnexpectedTensor, fl.admitLayer(&s, L ++ "1", true, true, &buf));
    }
    {
        // an exact role at the wrong shape is refused as a coded one is
        var s: Fake = .{ .gpa = t.allocator };
        defer s.deinit();
        try s.exact(L ++ "1.ple.key_proj.weight", wide, dims / 2);
        try t.expectError(error.UnexpectedTensor, fl.admit(&s, L ++ "1", fl.ple_key));
    }
}

/// Every member of `role` under `root` in the folder: packed or plain8 on one sign record; tails exact BF16.
pub fn names(store: anytype, root: []const u8, role: fl.Role, exact_ok: bool) !void {
    var buf: [256]u8 = undefined;
    var sign: ?[]const u8 = null;
    for (role.ms) |m| {
        const r = try store.record(try std.fmt.bufPrint(&buf, "{s}{s}{s}.weight", .{ root, role.at, m.name }));
        if (exact_ok and r.kind == .exact) continue;
        try t.expect(r.kind == .@"packed" or r.kind == .plain8);
        // one producer a projection: its members read one sign record
        if (sign) |sn| try t.expectEqualStrings(sn, r.sign_in.?) else sign = r.sign_in;
    }
    for (role.tail) |m| {
        const r = try store.record(try std.fmt.bufPrint(&buf, "{s}{s}{s}.weight", .{ root, role.at, m.name }));
        try t.expect(r.kind == .exact and r.dtype.? == .bf16);
    }
}

test "FITQ dense loader: a real-architecture folder names every dense role's records as the loader asks for them" {
    const v = std.c.getenv("TF_FLASHNEXT_FITQ_TEST_DIR") orelse return error.SkipZigTest;
    var store = try @import("cuda_store.zig").Store.open(t.allocator, t.io, std.mem.span(v));
    defer store.deinit();
    var root_buf: [96]u8 = undefined;
    var at: [160]u8 = undefined;
    for (0..4) |i| {
        // the engine's spelling: the store resolves it to the folder's model.language_model. names
        const root = try std.fmt.bufPrint(&root_buf, "language_model.model.layers.{d}", .{i});
        for ([_][]const u8{ ".attn_hyper_connection", ".mlp_hyper_connection" }) |h| {
            const p = try std.fmt.bufPrint(&at, "{s}{s}", .{ root, h });
            try names(&store, p, fl.hc_down, false);
            try names(&store, p, fl.hc_up, false);
        }
        for (if (wt.linearLayer(i)) [2]fl.Role{ fl.gdn_proj, fl.gdn_out } else [2]fl.Role{ fl.attn_proj, fl.attn_out }) |r| try names(&store, root, r, false);
        if (i == wt.ple_layer) for ([2]fl.Role{ fl.ple_key, fl.ple_val }) |r| try names(&store, root, r, false);
        const mlp = try std.fmt.bufPrint(&at, "{s}.mlp", .{root});
        try names(&store, mlp, .{ .at = ".shared_expert", .ms = &.{ fl.shared_roles[0].ms[0], fl.shared_roles[1].ms[0] }, .k = dims }, false);
        try names(&store, mlp, fl.shared_roles[2], false);
    }
    // the final mixer may stay exact (hc() then loads its BF16 lanes)
    try names(&store, "language_model.model.hyper_connection_mixer", fl.mix_down, true);
    try names(&store, "language_model.model.hyper_connection_mixer", fl.hc_up, true);
    try t.expect((try store.record(fl.head_name)).kind == .plain8);
}

/// A trunk's codes by converter role (`--role-code`; null: plain8). Roles not given keep the file's 3-bit code.
const Roles = struct { attn: ?Code, indexer: ?Code = .t3, linear: ?Code, shared: ?Code, mixer: ?Code, ple: ?Code = .t3 };
/// File 2 (Main 15 Nov): attention and DeltaNet 4-bit, shared expert 4-bit, read-out mixers plain8.
const file2: Roles = .{ .attn = .t4, .linear = .t4, .shared = .t4, .mixer = null };
/// Its 8-bit arm: attention, DeltaNet and the shared expert plain8.
const file2_8: Roles = .{ .attn = null, .linear = null, .shared = null, .mixer = null };

const mixer = "model.language_model.hyper_connection_mixer";
const head_role: fl.Role = .{ .at = "", .ms = &.{.{ .name = "lm_head", .n = wt.vocab }}, .k = dims };

/// Decoder layer i as `--role-code` writes it: the shared gate|up on the routed experts' gate_up signs (pinned).
fn layerAs(s: *Fake, i: usize, linear: bool, with_ple: bool, c: Roles) !void {
    var root_buf: [96]u8 = undefined;
    const root = try std.fmt.bufPrint(&root_buf, L ++ "{d}", .{i});
    var at: [160]u8 = undefined;
    var sign: [160]u8 = undefined;
    for ([_][]const u8{ ".attn_hyper_connection", ".mlp_hyper_connection" }) |h| {
        const p = try std.fmt.bufPrint(&at, "{s}{s}", .{ root, h });
        try putAs(s, p, fl.hc_down, &.{c.mixer}, try std.fmt.bufPrint(&sign, "L{d}.in{s}.down", .{ i, h }), 2048);
        try putAs(s, p, fl.hc_up, &.{c.mixer}, try std.fmt.bufPrint(&sign, "L{d}.in{s}.up", .{ i, h }), 64);
    }
    if (linear) {
        try putAs(s, root, fl.gdn_proj, &.{c.linear}, try std.fmt.bufPrint(&sign, "L{d}.in.linear_attn.in_proj_qkv", .{i}), 512);
        try putAs(s, root, fl.gdn_out, &.{c.linear}, try std.fmt.bufPrint(&sign, "L{d}.in.linear_attn.out_proj", .{i}), 2048);
    } else {
        try putAs(s, root, fl.attn_proj, &.{ c.attn, c.attn, c.attn, c.indexer }, try std.fmt.bufPrint(&sign, "L{d}.in.self_attn.q_proj", .{i}), 512);
        try putAs(s, root, fl.attn_out, &.{c.attn}, try std.fmt.bufPrint(&sign, "L{d}.in.self_attn.o_proj", .{i}), 2048);
    }
    // key and value read the n-gram rows: one sign group
    if (with_ple) for ([2]fl.Role{ fl.ple_key, fl.ple_val }) |r| try putAs(s, root, r, &.{c.ple}, try std.fmt.bufPrint(&sign, "L{d}.in.ple.key_proj", .{i}), 512);
    const mlp = try std.fmt.bufPrint(&at, "{s}.mlp", .{root});
    for (fl.shared_roles[0..2]) |r| try putAs(s, mlp, r, &.{c.shared}, try std.fmt.bufPrint(&sign, "L{d}.in.mlp.experts.gate_up", .{i}), 512);
    try putAs(s, mlp, fl.shared_roles[2], &.{c.shared}, try std.fmt.bufPrint(&sign, "L{d}.in.mlp.shared_expert.down_proj", .{i}), 128);
}

/// Layers 0 (DeltaNet), 1 (DeltaNet, PLE) and 3 (attention); the final mixer exact BF16, the head plain8.
fn folderAs(s: *Fake, c: Roles) !void {
    try layerAs(s, 0, true, false, c);
    try layerAs(s, 1, true, true, c);
    try layerAs(s, 3, false, false, c);
    try s.exact(mixer ++ ".input_mix_weight_down.weight", wt.low, wide);
    try s.exact(mixer ++ ".input_mix_weight_up.weight", wide, wt.low);
    try s.matrix(fl.head_name, null, wt.vocab, dims, 512, 1, "HEAD.in.lm_head");
}

fn kernelCode(c: ?Code) fq.Code {
    return if (c) |p| fq.Code.parse(@tagName(p)).? else .plain8;
}

/// Every member of `role` under `root` admitted at the code its own record holds.
fn expectCodes(s: *Fake, root: []const u8, role: fl.Role, want: []const ?Code) !void {
    var buf: [256]u8 = undefined;
    for (role.ms, 0..) |m, i| {
        const a = try fm.admit(s, try std.fmt.bufPrint(&buf, "{s}{s}{s}.weight", .{ root, role.at, m.name }), m.n, role.k);
        try t.expectEqual(kernelCode(want[if (want.len == 1) 0 else i]), a.code);
    }
}

test "FITQ file 2: per-role codes are admitted at every dense role, each member at its own record's code" {
    for ([_]Roles{ file2, file2_8 }) |c| {
        var s: Fake = .{ .gpa = t.allocator };
        defer s.deinit();
        try folderAs(&s, c);
        var buf: [200]u8 = undefined;
        try fl.admitLayer(&s, L ++ "0", true, false, &buf);
        try fl.admitLayer(&s, L ++ "1", true, true, &buf);
        try fl.admitLayer(&s, L ++ "3", false, false, &buf);
        try fl.admit(&s, "", head_role);
        // hc() loads an exact final mixer as BF16 lanes, never as FITQ members
        try t.expect((try s.record(mixer ++ ".input_mix_weight_down.weight")).kind == .exact);
        try expectCodes(&s, L ++ "3", fl.attn_proj, &.{ c.attn, c.attn, c.attn, c.indexer });
        try expectCodes(&s, L ++ "3", fl.attn_out, &.{c.attn});
        try expectCodes(&s, L ++ "0", fl.gdn_proj, &.{c.linear});
        try expectCodes(&s, L ++ "0", fl.gdn_out, &.{c.linear});
        try expectCodes(&s, L ++ "1", fl.ple_key, &.{c.ple});
        try expectCodes(&s, L ++ "1", fl.ple_val, &.{c.ple});
        for (fl.shared_roles) |r| try expectCodes(&s, L ++ "3.mlp", r, &.{c.shared});
        try expectCodes(&s, L ++ "0.attn_hyper_connection", fl.hc_down, &.{c.mixer});
        try expectCodes(&s, L ++ "0.mlp_hyper_connection", fl.hc_up, &.{c.mixer});
        try expectCodes(&s, "", head_role, &.{null});
    }
}

/// A call the pass makes, its members as fl.load() stitches them at stand-in addresses, each role's rows at `out`.
const Built = struct {
    c: fp.Call = .{},
    next: u64 = 1 << 20,

    fn add(b: *Built, s: *Fake, root: []const u8, role: fl.Role, out: u64) !void {
        var buf: [256]u8 = undefined;
        var width: usize = 0;
        for (role.ms) |m| width += m.n;
        for (role.tail) |m| width += m.n;
        var col: usize = 0;
        for (role.ms) |m| {
            const a = try fm.admit(s, try std.fmt.bufPrint(&buf, "{s}{s}{s}.weight", .{ root, role.at, m.name }), m.n, role.k);
            const w = b.take(try fq.layout(a.code, @intCast(m.n), @intCast(role.k)));
            const srow = b.take(2 * m.n);
            const osign = if (a.r.rot_out > 1) b.take(a.r.parts.out_signs.len) else 0;
            const isign: u64 = if (a.r.sign_in) |sn| (std.hash.Wyhash.hash(0, sn) >> 8) << 8 else 0;
            b.c.ms[b.c.n] = .{ .m = fm.matrix(a, w, srow, osign), .isign = isign };
            b.c.outs[b.c.n] = out + col * 2;
            b.c.ldo[b.c.n] = @intCast(width);
            b.c.n += 1;
            col += m.n;
        }
    }

    fn take(b: *Built, len: usize) u64 {
        const p = b.next;
        b.next += std.mem.alignForward(u64, len, 256);
        return p;
    }
};

/// Call c cut into launches as Kit.planCall cuts it: `want` launches, every member in exactly one.
fn expectLaunches(c: fp.Call, want: usize) !void {
    var order: [fp.most]usize = undefined;
    var sp: [fp.most]fp.Span = undefined;
    const count = fp.spans(c, &order, &sp);
    try t.expectEqual(want, count);
    var k_most: u32 = 0;
    for (c.ms[0..c.n]) |m| k_most = @max(k_most, m.m.k);
    const x: fq.Rows = .{ .xq = 1 << 40, .ldx = fq.rowPitch(k_most), .amax = 2 << 40, .sum = 3 << 40 };
    var segs: [fp.most]fq.Seg = undefined;
    for (order[0..c.n], segs[0..c.n]) |i, *sg| sg.* = try fq.segment(c.ms[i].m, x, .{ .y = c.outs[i], .ldo = c.ldo[i], .acc = 4 << 40, .cnt = 5 << 40 });
    var seen: [fp.most]bool = @splat(false);
    for (sp[0..count], 0..) |s, j| {
        const f = c.ms[order[s.at]];
        try t.expect(fq.plan(segs[s.at..s.end], 108, 0).blocks > 0);
        const prev = if (j == 0) null else c.ms[order[sp[j - 1].at]];
        try t.expectEqual(if (prev) |p| p.isign != f.isign or p.m.k != f.m.k or p.m.rot_in != f.m.rot_in else true, s.produce);
        for (order[s.at..s.end], segs[s.at..s.end]) |i, sg| {
            const m = c.ms[i];
            try t.expect(m.m.code == f.m.code and m.isign == f.isign and m.m.k == f.m.k and m.m.rot_in == f.m.rot_in);
            // the segment the launch decodes is this member's: its tiles, rows, output columns and code's centre
            try t.expect(sg.w == m.m.w and sg.out == c.outs[i] and sg.n == @as(i32, @intCast(m.m.n)) and sg.c == m.m.code.centre());
            try t.expect(!seen[i]);
            seen[i] = true;
        }
    }
    for (seen[0..c.n]) |v| try t.expect(v);
}

test "FITQ file 2: every call the pass makes is one launch a code under one producer a sign group" {
    const out: u64 = 1 << 32;
    for ([_]Roles{ file2, file2_8 }) |c| {
        var s: Fake = .{ .gpa = t.allocator };
        defer s.deinit();
        try folderAs(&s, c);
        // q|k|v at the attention's code, the indexer at the file's: two launches, one producer
        var b: Built = .{};
        try b.add(&s, L ++ "3", fl.attn_proj, out);
        try expectLaunches(b.c, 2);
        for ([_]struct { []const u8, fl.Role }{ .{ L ++ "3", fl.attn_out }, .{ L ++ "0", fl.gdn_proj }, .{ L ++ "0", fl.gdn_out }, .{ L ++ "3.mlp", fl.shared_roles[2] }, .{ L ++ "0.attn_hyper_connection", fl.hc_down }, .{ L ++ "0.mlp_hyper_connection", fl.hc_up }, .{ "", head_role } }) |one| {
            b = .{};
            try b.add(&s, one[0], one[1], out);
            try expectLaunches(b.c, 1);
        }
        // n-gram key and value (fitq_pass.calls: one call), shared gate and up (one call): one launch each
        b = .{};
        try b.add(&s, L ++ "1", fl.ple_key, out);
        try b.add(&s, L ++ "1", fl.ple_val, out + (1 << 28));
        try expectLaunches(b.c, 1);
        b = .{};
        try b.add(&s, L ++ "3.mlp", fl.shared_roles[0], out);
        try b.add(&s, L ++ "3.mlp", fl.shared_roles[1], out + (1 << 28));
        try expectLaunches(b.c, 1);
    }
}


test {
    _ = @import("cuda_fitq_load_split_test.zig");
}
