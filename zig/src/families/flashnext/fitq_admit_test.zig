//! fitq_admit on a whole Flash Next FITQ 1.0 header in memory; checks admission, --mtp omit, and planted faults.
const std = @import("std");
const admit = @import("fitq_admit.zig");
const t = std.testing;

const Kind = enum { @"packed", packedrow, plain8, int8row, exact, signs };
const Code = enum { t2, t2p5, t3, t3p5, t4, t5, t6, no_mac_decoder };
const DType = enum { bf16, f32 };
const PartRef = struct { name: []const u8 };
const Rec = struct {
    name: []const u8,
    kind: Kind,
    code: ?Code = null,
    rank: u8 = 2,
    shape: [4]usize = .{ 0, 0, 1, 1 },
    dtype: ?DType = null,
    rot_in: usize = 1,
    rot_out: usize = 1,
    sign_in: ?[]const u8 = null,
    refs: []const PartRef = &.{},
};

const packed_parts = [_]PartRef{ .{ .name = "streams" }, .{ .name = "s_row" } };
const plain8_parts = [_]PartRef{ .{ .name = "u8" }, .{ .name = "s_row" } };
const int8row_parts = [_]PartRef{ .{ .name = "u8" }, .{ .name = "scale" } };
const data_part = [_]PartRef{.{ .name = "data" }};
const bits_part = [_]PartRef{.{ .name = "bits" }};

const File = struct {
    a: std.mem.Allocator,
    list: std.ArrayList(Rec) = .empty,

    fn add(f: *File, comptime fmt: []const u8, args: anytype, r: Rec) !void {
        var x = r;
        x.name = try std.fmt.allocPrint(f.a, fmt, args);
        try f.list.append(f.a, x);
    }
    fn exact(f: *File, comptime fmt: []const u8, args: anytype, rank: u8, n: usize, k: usize) !void {
        try f.add(fmt, args, .{ .name = "", .kind = .exact, .dtype = .bf16, .rank = rank, .shape = .{ n, k, 1, 1 }, .refs = &data_part });
    }
    fn coded(f: *File, comptime fmt: []const u8, args: anytype, kind: Kind, code: ?Code, n: usize, k: usize) !void {
        const parts: []const PartRef = if (kind == .plain8) &plain8_parts else &packed_parts;
        try f.add(fmt, args, .{ .name = "", .kind = kind, .code = code, .shape = .{ n, k, 1, 1 }, .refs = parts });
    }
    fn hc(f: *File, stem: []const u8, inject: bool) !void {
        try f.exact("{s}.hc_norm.weight", .{stem}, 1, 2560, 1);
        try f.coded("{s}.input_mix_weight_down.weight", .{stem}, .plain8, null, 128, 10240);
        if (inject) try f.exact("{s}.block_inject_weight.weight", .{stem}, 2, 4, 10240);
        try f.coded("{s}.input_mix_weight_up.weight", .{stem}, .@"packed", .t4, 10240, 128);
    }
    fn experts(f: *File, stem: []const u8, mixed: bool) !void {
        try f.exact("{s}.mlp.gate.weight", .{stem}, 2, 512, 2560);
        try f.exact("{s}.mlp.shared_expert_gate.weight", .{stem}, 2, 1, 2560);
        try f.add("{s}.mlp.experts.sign_in", .{stem}, .{ .name = "", .kind = .signs, .refs = &bits_part });
        const sign = try std.fmt.allocPrint(f.a, "{s}.mlp.experts.sign_in", .{stem});
        for (0..admit.EXPERTS) |e| {
            const gu_code: Code = if (mixed and e % 3 == 1) .t2p5 else .t4;
            try f.add("{s}.mlp.experts.{d}.gate_up", .{ stem, e }, .{ .name = "", .kind = .@"packed", .code = gu_code, .shape = .{ 1280, 2560, 1, 1 }, .rot_in = 512, .sign_in = sign, .refs = &packed_parts });
            try f.add("{s}.mlp.experts.{d}.down", .{ stem, e }, .{ .name = "", .kind = .plain8, .shape = .{ 2560, 640, 1, 1 }, .rot_in = 128, .refs = &plain8_parts });
        }
        try f.coded("{s}.mlp.shared_expert.gate_proj.weight", .{stem}, .plain8, null, 640, 2560);
        try f.coded("{s}.mlp.shared_expert.up_proj.weight", .{stem}, .plain8, null, 640, 2560);
        try f.exact("{s}.mlp.shared_expert.down_proj.weight", .{stem}, 2, 2560, 640);
    }
    fn attn(f: *File, stem: []const u8) !void {
        for ([_][]const u8{ "q_proj", "k_proj", "v_proj", "indexer.index_qk_proj" }) |n| try f.coded("{s}.self_attn.{s}.weight", .{ stem, n }, .@"packed", .t4, 1024, 2560);
        try f.coded("{s}.self_attn.o_proj.weight", .{stem}, .plain8, null, 2560, 4096);
        for ([_][]const u8{ "q_norm", "k_norm", "indexer.q_layernorm", "indexer.k_layernorm" }) |n| try f.exact("{s}.self_attn.{s}.weight", .{ stem, n }, 1, 256, 1);
    }
};

fn wholeFileOpt(a: std.mem.Allocator, with_mtp: bool) ![]Rec {
    var f: File = .{ .a = a };
    for (0..admit.LAYERS) |i| {
        const stem = try std.fmt.allocPrint(a, "model.language_model.layers.{d}", .{i});
        try f.hc(try std.fmt.allocPrint(a, "{s}.attn_hyper_connection", .{stem}), true);
        try f.hc(try std.fmt.allocPrint(a, "{s}.mlp_hyper_connection", .{stem}), true);
        try f.experts(stem, i % 2 == 0);
        if (i % 4 != 3) {
            try f.coded("{s}.linear_attn.in_proj_qkv.weight", .{stem}, .@"packed", .t4, 8192, 2560);
            try f.coded("{s}.linear_attn.in_proj_z.weight", .{stem}, .@"packed", .t4, 4096, 2560);
            try f.exact("{s}.linear_attn.in_proj_b.weight", .{stem}, 2, 32, 2560);
            try f.exact("{s}.linear_attn.in_proj_a.weight", .{stem}, 2, 32, 2560);
            try f.coded("{s}.linear_attn.out_proj.weight", .{stem}, .plain8, null, 2560, 4096);
            try f.add("{s}.linear_attn.conv1d.weight", .{stem}, .{ .name = "", .kind = .exact, .dtype = .bf16, .rank = 3, .shape = .{ 8192, 1, 4, 1 }, .refs = &data_part });
            try f.add("{s}.linear_attn.A_log", .{stem}, .{ .name = "", .kind = .exact, .dtype = .f32, .rank = 1, .shape = .{ 32, 1, 1, 1 }, .refs = &data_part });
            try f.exact("{s}.linear_attn.dt_bias", .{stem}, 1, 32, 1);
            try f.exact("{s}.linear_attn.norm.weight", .{stem}, 1, 128, 1);
        } else try f.attn(stem);
    }
    try f.hc("model.language_model.hyper_connection_mixer", false);
    try f.coded("lm_head.weight", .{}, .plain8, null, 248320, 2560);
    try f.exact("model.language_model.embed_tokens.weight", .{}, 2, 248320, 2560);
    const ple = admit.ple_stem;
    try f.coded("{s}.key_proj.weight", .{ple}, .plain8, null, 160, 2560);
    try f.coded("{s}.value_proj.weight", .{ple}, .plain8, null, 160, 2560);
    for ([_][]const u8{ "norm_key", "norm_query", "norm_conv" }) |n| try f.exact("{s}.{s}.weight", .{ ple, n }, 1, 160, 1);
    try f.add("{s}.conv1d.weight", .{ple}, .{ .name = "", .kind = .exact, .dtype = .bf16, .rank = 3, .shape = .{ 160, 1, 4, 1 }, .refs = &data_part });
    for (0..2) |s| try f.add("{s}.ple_embedding.ngram_embedding.shard_{d}.weight", .{ ple, s }, .{ .name = "", .kind = .int8row, .shape = .{ 1000, 160, 1, 1 } });
    if (with_mtp) {
        const m = admit.mtp_stem;
        try f.hc(m ++ ".attn_hyper_connection", true);
        try f.hc(m ++ ".mlp_hyper_connection", true);
        try f.hc("mtp.hyper_connection_mixer", false);
        try f.attn(m);
        try f.coded("mtp.fc_embedding.weight", .{}, .@"packed", .t4, 2560, 2560);
        try f.coded("mtp.fc_hidden.weight", .{}, .@"packed", .t4, 2560, 2560);
        try f.exact("mtp.pre_fc_norm_embedding.weight", .{}, 1, 2560, 1);
        try f.exact("mtp.pre_fc_norm_hidden.weight", .{}, 1, 2560, 1);
        try f.experts(m, true);
    }
    return f.list.items;
}

fn wholeFile(a: std.mem.Allocator) ![]Rec {
    return wholeFileOpt(a, true);
}

fn find(recs: []Rec, name: []const u8) *Rec {
    for (recs) |*r| if (std.mem.eql(u8, r.name, name)) return r;
    unreachable;
}

fn expectRefused(a: std.mem.Allocator, recs: []const Rec, name: []const u8) !void {
    const rep = try admit.model(a, recs, &.{}, false, true);
    const why = rep.refusal orelse return error.TestExpectedRefusal;
    try t.expectEqualStrings(name, why.name);
}

test "fitq_admit: a whole FITQ 1.0 header is admitted; mixed expert sides are counted" {
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const recs = try wholeFile(a);
    const rep = try admit.model(a, recs, &.{}, false, true);
    if (rep.refusal) |r| std.debug.print("refused {s}: {s}\n", .{ r.name, r.why });
    try t.expect(rep.refusal == null);
    try t.expectEqual(@as(usize, 24 + 1), rep.mixed_sides);
    try t.expect(rep.records > 2 * admit.EXPERTS * admit.LAYERS);
}

test "fitq_admit: --mtp omit (0 mtp.* records) is admitted cleanly" {
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const recs = try wholeFileOpt(a, false);
    const rep = try admit.model(a, recs, &.{}, false, true);
    try t.expect(rep.refusal == null);
    try t.expectEqual(@as(usize, 24), rep.mixed_sides);
}

test "fitq_admit: each planted fault is refused by its record" {
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const name_rot = "model.language_model.layers.5.mlp.experts.7.gate_up";
    {
        const recs = try wholeFile(a);
        find(recs, name_rot).rot_in = 256;
        try expectRefused(a, recs, name_rot);
    }
    {
        const recs = try wholeFile(a);
        find(recs, name_rot).sign_in = "model.language_model.layers.5.mlp.experts.sign_in.other";
        try expectRefused(a, recs, name_rot);
    }
    {
        const recs = try wholeFile(a);
        const n = "model.language_model.layers.3.self_attn.k_proj.weight";
        find(recs, n).code = .no_mac_decoder;
        try expectRefused(a, recs, n);
    }
    {
        const recs = try wholeFile(a);
        const n = "model.language_model.layers.0.linear_attn.in_proj_z.weight";
        find(recs, n).shape[1] = 2048;
        try expectRefused(a, recs, n);
    }
    {
        const recs = try wholeFile(a);
        const n = "model.language_model.layers.0.linear_attn.out_proj.weight";
        find(recs, n).refs = &.{.{ .name = "s_row" }};
        try expectRefused(a, recs, n);
    }
    {
        const recs = try wholeFile(a);
        find(recs, "lm_head.weight").kind = .exact;
        find(recs, "lm_head.weight").dtype = .bf16;
        find(recs, "lm_head.weight").refs = &data_part;
        try expectRefused(a, recs, "lm_head.weight");
    }
    {
        const recs = try wholeFile(a);
        const n = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_1.weight";
        find(recs, n).kind = .exact;
        const rep = try admit.model(a, recs, &.{}, false, true);
        try t.expect(rep.refusal != null);
    }
    {
        const recs = try wholeFile(a);
        const n = "model.language_model.layers.47.mlp.experts.511.down";
        find(recs, n).name = "model.language_model.layers.47.mlp.experts.511.down_renamed";
        try expectRefused(a, recs, n);
    }
    {
        const recs = try wholeFile(a);
        const n = "model.language_model.layers.0.linear_attn.out_proj.weight";
        find(recs, n).rot_in = 8192;
        try expectRefused(a, recs, n);
    }
    {
        const recs = try wholeFile(a);
        const n = "model.language_model.layers.0.linear_attn.out_proj.weight";
        find(recs, n).rot_out = 256;
        try expectRefused(a, recs, n);
    }
}

test "fitq_admit: a record the reader skipped (SPEC §4.3) is refused by name and why when the loader needs it" {
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const n = "lm_head.weight";
    const skipped = [_]@import("core").fitq.Skipped{.{ .name = n, .err = error.UnknownKind, .why = "tensors['lm_head.weight'].kind: unknown kind 'nvfp4'", .role = "head", .refs = &.{} }};
    const recs = try wholeFile(a);
    find(recs, n).name = "lm_head.weight.gone";
    const rep = try admit.model(a, recs, &skipped, false, true);
    const why = rep.refusal orelse return error.TestExpectedRefusal;
    try t.expectEqualStrings(n, why.name);
    try t.expectEqualStrings("tensors['lm_head.weight'].kind: unknown kind 'nvfp4' (needed)", why.why);
    const plain = try admit.model(a, recs, &.{}, false, true);
    try t.expectEqualStrings("the loader needs this record and the file has none", plain.refusal.?.why);
    const fine = try wholeFile(a);
    const unused = [_]@import("core").fitq.Skipped{.{ .name = "model.extra.nvfp4.weight", .err = error.UnknownKind, .why = "tensors['model.extra.nvfp4.weight'].kind: unknown kind 'nvfp4'", .role = "extra", .refs = &.{} }};
    try t.expect((try admit.model(a, fine, &unused, false, true)).refusal == null);
}

test "fitq_admit: FITQ 1.0 Option-2 (--mtp omit, int8row embed/table, plain8 attn/DN/head, t3..t6 experts) and red controls" {
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const recs = try wholeFileOpt(a, false);
    // Switch embedding to int8row [248320, 2560], attn/DN projections to plain8, routed experts to t3..t6.
    const emb = find(recs, "model.language_model.embed_tokens.weight");
    emb.* = .{ .name = emb.name, .kind = .int8row, .rank = 2, .shape = .{ 248320, 2560, 1, 1 }, .refs = &int8row_parts };
    const expert_codes = [_]Code{ .t3, .t3p5, .t4, .t5, .t6 };
    for (recs) |*r| {
        if (std.mem.indexOf(u8, r.name, ".self_attn.") != null or std.mem.indexOf(u8, r.name, ".linear_attn.") != null) {
            if (r.kind == .@"packed") {
                r.kind = .plain8;
                r.code = null;
                r.refs = &plain8_parts;
            }
        } else if (std.mem.indexOf(u8, r.name, ".mlp.experts.") != null and r.kind == .@"packed") {
            r.code = expert_codes[r.name.len % expert_codes.len];
        }
    }
    const ok = try admit.model(a, recs, &.{}, false, true);
    try t.expect(ok.refusal == null);
    try t.expectEqual(@as(usize, 48), ok.mixed_sides);
    // Planted red control 1: int8row embedding missing scale part must be refused.
    emb.refs = &.{.{ .name = "u8" }};
    try expectRefused(a, recs, emb.name);
    // Planted red control 2: int8row embedding wrong hidden dim must be refused.
    emb.refs = &int8row_parts;
    emb.shape[1] = 2048;
    try expectRefused(a, recs, emb.name);
}
