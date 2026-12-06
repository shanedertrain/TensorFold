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
const names = @import("cuda_fitq_load_test.zig").names;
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


fn exactFrom(s: *Fake, from: usize) !void {
    var buf: [160]u8 = undefined;
    for (fl.attn_proj.ms[from..]) |m| try s.exact(try std.fmt.bufPrint(&buf, L ++ "3.self_attn{s}.weight", .{m.name}), m.n, dims);
}

fn head(s: *Fake) !void {
    const M = fl.mtp_root;
    try put(s, M, fl.mtp_fc[0], "MTP.in.fc_embedding", 512);
    try put(s, M, fl.mtp_fc[1], "MTP.in.fc_hidden", 512);
    try put(s, fl.mtp_mixer, fl.mix_down, "MTP.in.mixer.down", 2048);
    try put(s, fl.mtp_mixer, fl.hc_up, "MTP.in.mixer.up", 64);
    const L0 = fl.mtp_layer;
    for ([_][]const u8{ ".attn_hyper_connection", ".mlp_hyper_connection" }) |h| {
        var at: [160]u8 = undefined;
        const p = try std.fmt.bufPrint(&at, "{s}{s}", .{ L0, h });
        try put(s, p, fl.hc_down, "MTP.in.hc.down", 2048);
        try put(s, p, fl.hc_up, "MTP.in.hc.up", 64);
    }
    try put(s, L0, fl.attn_proj, "MTP.in.self_attn.q_proj", 512);
    try put(s, L0, fl.attn_out, "MTP.in.self_attn.o_proj", 2048);
    try put(s, L0 ++ ".mlp", fl.shared_roles[0], "MTP.in.mlp.shared_expert.gate_up", 512);
    try put(s, L0 ++ ".mlp", fl.shared_roles[1], "MTP.in.mlp.shared_expert.gate_up", 512);
    try put(s, L0 ++ ".mlp", fl.shared_roles[2], "MTP.in.mlp.shared_expert.down_proj", 128);
}

test "FITQ MTP head: every dense record the head loads is admitted from the folder's one store; one missing or misshapen is refused" {
    const log_level = t.log_level;
    t.log_level = .err;
    defer t.log_level = log_level;
    var s: Fake = .{ .gpa = t.allocator };
    defer s.deinit();
    try folder(&s);
    try head(&s);
    var buf: [200]u8 = undefined;
    try fl.admitHead(&s, &buf);
    // a final mixer kept exact (down and up) is hc()'s to load as stored; down alone exact is refused
    try s.exact(fl.mtp_mixer ++ ".input_mix_weight_down.weight", wt.low, wide);
    try t.expectError(error.UnexpectedTensor, fl.admitHead(&s, &buf));
    try s.exact(fl.mtp_mixer ++ ".input_mix_weight_up.weight", wide, wt.low);
    try fl.admitHead(&s, &buf);
    try put(&s, fl.mtp_mixer, fl.mix_down, "MTP.in.mixer.down", 2048);
    try put(&s, fl.mtp_mixer, fl.hc_up, "MTP.in.mixer.up", 64);
    // fc_hidden at another width, then absent
    try s.matrix(fl.mtp_root ++ ".fc_hidden.weight", .t3, dims, wide, 512, 128, "MTP.in.fc_wide");
    try t.expectError(error.UnexpectedTensor, fl.admitHead(&s, &buf));
    _ = s.records.remove(fl.mtp_root ++ ".fc_hidden.weight");
    try t.expectError(error.MissingTensor, fl.admitHead(&s, &buf));
    try put(&s, fl.mtp_root, fl.mtp_fc[1], "MTP.in.fc_hidden", 512);
    // the layer's o_proj stored exact is an exact role (native lane); at another width it is refused
    try s.exact(fl.mtp_layer ++ ".self_attn.o_proj.weight", dims, wt.out_k);
    try fl.admitHead(&s, &buf);
    try s.exact(fl.mtp_layer ++ ".self_attn.o_proj.weight", dims, wt.out_k / 2);
    try t.expectError(error.UnexpectedTensor, fl.admitHead(&s, &buf));
}

test "FITQ MTP head: a real-architecture folder names every record the head loads as the loader asks for it" {
    const v = std.c.getenv("TF_FLASHNEXT_FITQ_TEST_DIR") orelse return error.SkipZigTest;
    var store = try @import("cuda_store.zig").Store.open(t.allocator, t.io, std.mem.span(v));
    defer store.deinit();
    var at: [160]u8 = undefined;
    for (fl.mtp_fc) |r| try names(&store, fl.mtp_root, r, false);
    try names(&store, fl.mtp_mixer, fl.mix_down, true);
    try names(&store, fl.mtp_mixer, fl.hc_up, true);
    for ([_][]const u8{ ".attn_hyper_connection", ".mlp_hyper_connection" }) |h| {
        const p = try std.fmt.bufPrint(&at, "{s}{s}", .{ fl.mtp_layer, h });
        try names(&store, p, fl.hc_down, false);
        try names(&store, p, fl.hc_up, false);
    }
    for ([2]fl.Role{ fl.attn_proj, fl.attn_out }) |r| try names(&store, fl.mtp_layer, r, false);
    try names(&store, fl.mtp_layer ++ ".mlp", .{ .at = ".shared_expert", .ms = &.{ fl.shared_roles[0].ms[0], fl.shared_roles[1].ms[0] }, .k = dims }, false);
    try names(&store, fl.mtp_layer ++ ".mlp", fl.shared_roles[2], false);
    for ([_][]const u8{ ".pre_fc_norm_embedding.weight", ".pre_fc_norm_hidden.weight" }) |n| {
        try t.expect((try store.record(try std.fmt.bufPrint(&at, "{s}{s}", .{ fl.mtp_root, n }))).kind == .exact);
    }
}

const cut = @import("fitq_split").cut;
const Heads = @import("cuda_heads.zig").Heads;

/// Record `name`'s parts filled with bytes that differ from row to row (a misplaced row or tile cannot match).
fn fill(s: *Fake, name: []const u8) !void {
    const r = try s.record(name);
    inline for (.{ "streams", "u8", "s_row", "out_signs", "data" }) |f| {
        for (@constCast(@field(r.parts, f)), 0..) |*b, i| b.* = @truncate((i *% 0x9E3779B1) >> 11 ^ i);
    }
}

fn bit(bits: []const u8, i: usize) u1 {
    return @truncate(bits[i / 8] >> @intCast(i % 8));
}

/// Both ranks' cuts of member `m` of `role` under `root`, put back at their rows, rebuild the one-card record byte for
fn restitch(s: *Fake, root: []const u8, role: fl.Role, m: fl.Member) ![2]usize {
    var buf: [256]u8 = undefined;
    const name = try std.fmt.bufPrint(&buf, "{s}{s}{s}.weight", .{ root, role.at, m.name });
    try fill(s, name);
    const r = try s.record(name);
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var ranges: [2][fl.most_ranges][2]usize = undefined;
    var rows: [2]?[]const [2]usize = undefined;
    for (0..2) |rank| rows[rank] = try fl.memberRows((try fl.Split.of(2, rank)).?, role, m, &ranges[rank]);
    var kept: [2]usize = .{ m.n, m.n };
    if (rows[0] == null) {
        try t.expect(rows[1] == null);
        return kept;
    }
    // the indexer: one range of every row on both ranks, the member copied
    if (rows[0].?.len == 1 and rows[0].?[0][0] == 0 and rows[0].?[0][1] == m.n) {
        try t.expectEqualSlices([2]usize, rows[0].?, rows[1].?);
        return kept;
    }
    const coded = r.kind != .exact;
    const whole = if (coded) cut.filePart(r) else r.parts.data;
    // bytes of 16 rows of the file part (tile rows), of one row of an exact record
    const unit: usize = if (coded) 16 else 1;
    const per = whole.len / (m.n / unit);
    const back = try a.alloc(u8, whole.len);
    const srow = try a.alloc(u8, r.parts.s_row.len);
    const cover = try a.alloc(u8, m.n);
    @memset(cover, 0);
    for (0..2) |rank| {
        kept[rank] = 0;
        var tiles: []const u8 = undefined;
        var scales: []const u8 = &.{};
        var osigns: []const u8 = &.{};
        if (coded) {
            const ad = try fm.admit(s, name, m.n, role.k);
            const sl = try fm.cutRows(a, name, ad, rows[rank].?);
            const tb = try a.alloc(u8, sl.tiles.len());
            sl.tiles.copyTo(tb);
            const sb = try a.alloc(u8, sl.s_row.len());
            sl.s_row.copyTo(sb);
            tiles = tb;
            scales = sb;
            osigns = sl.out_signs;
            // every input kept: the record's own input signs, shared by name with its group
            try t.expectEqual(@as(u32, @intCast(role.k)), sl.k);
            try t.expectEqualStrings(r.sign_in.?, sl.sign_name.?);
        } else tiles = r.parts.data;
        var at: usize = 0;
        var j: usize = 0;
        for (rows[rank].?) |rg| {
            const len = (rg[1] - rg[0]) / unit * per;
            const from = if (coded) at else rg[0] / unit * per;
            @memcpy(back[rg[0] / unit * per ..][0..len], tiles[from..][0..len]);
            at += len;
            if (coded) @memcpy(srow[2 * rg[0] ..][0 .. 2 * (rg[1] - rg[0])], scales[2 * (j) ..][0 .. 2 * (rg[1] - rg[0])]);
            for (rg[0]..rg[1]) |i| {
                cover[i] += 1;
                if (coded and r.rot_out > 1) try t.expectEqual(bit(r.parts.out_signs, i), bit(osigns, j));
                j += 1;
            }
            kept[rank] += rg[1] - rg[0];
        }
        if (coded) try t.expectEqual(at, tiles.len);
    }
    for (cover) |c| try t.expectEqual(@as(u8, 1), c);
    try t.expectEqualSlices(u8, whole, back);
    if (coded) try t.expectEqualSlices(u8, r.parts.s_row, srow);
    return kept;
}

/// Every member's rows kept by each rank, summed over `role` as stored under `root`.
fn restitchRole(s: *Fake, root: []const u8, role_: fl.Role) ![2]usize {
    var tail: [fl.most_members]fl.Member = undefined;
    const role = try fl.asStored(s, root, role_, &tail);
    var n: [2]usize = .{ 0, 0 };
    for ([2][]const fl.Member{ role.ms, role.tail }) |ms| for (ms) |m| {
        const k = try restitch(s, root, role, m);
        n[0] += k[0];
        n[1] += k[1];
    };
    return n;
}

test "FITQ two-card split: rank 0's and rank 1's records re-stitched are one card's, byte for byte, at the half heads' widths" {
    var s: Fake = .{ .gpa = t.allocator };
    defer s.deinit();
    try folder(&s);
    try exactFrom(&s, 1); // file 2's attention: q coded, k / v / indexer exact
    try admitAll(&s);
    // DeltaNet: q, k, v channels of 8 key / 24 value heads, z, then b and a (coded qkv / z, exact tail)
    try t.expectEqual([2]usize{ Heads.half.projWidth(), Heads.half.projWidth() }, try restitchRole(&s, L ++ "0", fl.gdn_proj));
    // attention: 12 query heads' q and gate, one KV head's k and v, the whole indexer
    try t.expectEqual([2]usize{ Heads.half.projN(), Heads.half.projN() }, try restitchRole(&s, L ++ "3", fl.attn_proj));
    // shared-expert down by output rows: coded, then plain8 as the head is (row-major rows, no tiles), then exact
    try t.expectEqual([2]usize{ dims / 2, dims / 2 }, try restitchRole(&s, L ++ "0.mlp", fl.shared_roles[2]));
    const down = L ++ "0.mlp.shared_expert.down_proj.weight";
    try s.matrix(down, null, dims, wt.moe_w, 128, 128, "L0.in.mlp.shared_expert.down_proj");
    try t.expectEqual([2]usize{ dims / 2, dims / 2 }, try restitchRole(&s, L ++ "0.mlp", fl.shared_roles[2]));
    try s.exact(down, dims, wt.moe_w);
    try t.expectEqual([2]usize{ dims / 2, dims / 2 }, try restitchRole(&s, L ++ "0.mlp", fl.shared_roles[2]));
    // copied on both: the mixer output, read-outs, shared gate and up
    for ([_]fl.Role{ fl.gdn_out, fl.attn_out }, [_][]const u8{ L ++ "0", L ++ "3" }) |r, root| try t.expectEqual([2]usize{ dims, dims }, try restitchRole(&s, root, r));
    try t.expectEqual([2]usize{ wt.moe_w, wt.moe_w }, try restitchRole(&s, L ++ "0.mlp", fl.shared_roles[0]));
    try t.expectEqual([2]usize{ wide, wide }, try restitchRole(&s, L ++ "0.attn_hyper_connection", fl.hc_up));
}

test "FITQ two-card split: each member's rows per rank are the contract's (local://tp2-contract.md Split)" {
    var out: [fl.most_ranges][2]usize = undefined;
    const R = [2]usize;
    const want = struct {
        fn rows(sp: fl.Split, role: fl.Role, i: usize, o: *[fl.most_ranges][2]usize) ![]const R {
            return (try fl.memberRows(sp, role, if (i < role.ms.len) role.ms[i] else role.tail[i - role.ms.len], o)).?;
        }
    };
    for (0..2) |r| {
        const sp = (try fl.Split.of(2, r)).?;
        try t.expectEqualSlices(R, &.{ .{ 1024 * r, 1024 * r + 1024 }, .{ 2048 + 1024 * r, 3072 + 1024 * r }, .{ 4096 + 3072 * r, 7168 + 3072 * r } }, try want.rows(sp, fl.gdn_proj, 0, &out));
        try t.expectEqualSlices(R, &.{.{ 3072 * r, 3072 * r + 3072 }}, try want.rows(sp, fl.gdn_proj, 1, &out));
        for (2..4) |i| try t.expectEqualSlices(R, &.{.{ 24 * r, 24 * r + 24 }}, try want.rows(sp, fl.gdn_proj, i, &out));
        try t.expectEqualSlices(R, &.{.{ 6144 * r, 6144 * r + 6144 }}, try want.rows(sp, fl.attn_proj, 0, &out));
        for (1..3) |i| try t.expectEqualSlices(R, &.{.{ 256 * r, 256 * r + 256 }}, try want.rows(sp, fl.attn_proj, i, &out));
        try t.expectEqualSlices(R, &.{.{ 0, 640 }}, try want.rows(sp, fl.attn_proj, 3, &out));
        try t.expectEqualSlices(R, &.{.{ 1280 * r, 1280 * r + 1280 }}, try want.rows(sp, fl.shared_roles[2], 0, &out));
        try t.expectEqualSlices(R, &.{.{ 124160 * r, 124160 * r + 124160 }}, try want.rows(sp, fl.head_role, 0, &out));
        for ([_]fl.Role{ fl.gdn_out, fl.attn_out, fl.shared_roles[0], fl.shared_roles[1], fl.hc_down, fl.hc_up, fl.ple_key, fl.ple_val }) |role|
            try t.expect(try fl.memberRows(sp, role, role.ms[0], &out) == null);
    }
    try t.expect(try fl.Split.of(1, 0) == null);
    try t.expectError(error.BadRank, fl.Split.of(2, 2));
    try t.expectError(error.UnevenHeadSplit, fl.Split.of(3, 0));
}

const Part = @import("cuda_shared_plan.zig").Part;

/// What putExact's cuts of exact record `name` ([n, k] bf16) give over every rank of `part`, put back at their
const Cuts = struct { none: usize, once: usize, twice: usize, equal: bool };

fn cuts(s: *Fake, root: []const u8, role: fl.Role, part: Part, skew: bool) !Cuts {
    var buf: [256]u8 = undefined;
    const m = role.ms[0];
    const name = try std.fmt.bufPrint(&buf, "{s}{s}{s}.weight", .{ root, role.at, m.name });
    try fill(s, name);
    const whole = (try s.record(name)).parts.data;
    const k = role.k;
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const back = try a.alloc(u8, whole.len);
    @memset(back, 0);
    const cover = try a.alloc(u8, m.n * k);
    @memset(cover, 0);
    var equal = true;
    for (0..2) |rank| {
        const sp = (try fl.Split.of(2, if (skew) 0 else rank)).?.withShared(part);
        var ranges: [fl.most_ranges][2]usize = undefined;
        const rows = try fl.memberRows(sp, role, m, &ranges);
        const cols = try fl.memberCols(sp, role, m);
        const piece = try a.alloc(u8, whole.len);
        var at: usize = 0;
        const kept = try fl.putExact(piece, &at, s, name, m, k, rows, cols);
        // the piece is row-major over the kept rows, each its kept columns
        const c = cols orelse [2]usize{ 0, k };
        const whole_rows = [1][2]usize{.{ 0, m.n }};
        var seen: usize = 0;
        var from: usize = 0;
        for (rows orelse &whole_rows) |r| for (r[0]..r[1]) |row| {
            const len = (c[1] - c[0]) * 2;
            @memcpy(back[(row * k + c[0]) * 2 ..][0..len], piece[from..][0..len]);
            for (c[0]..c[1]) |col| cover[row * k + col] += 1;
            from += len;
            seen += 1;
        };
        try t.expectEqual(kept, seen);
        try t.expectEqual(at, from);
    }
    var out: Cuts = .{ .none = 0, .once = 0, .twice = 0, .equal = true };
    for (cover, 0..) |n, i| {
        switch (n) {
            0 => out.none += 1,
            1 => out.once += 1,
            2 => out.twice += 1,
            else => return error.CoveredMoreThanTwice,
        }
        if (n > 0 and !std.mem.eql(u8, back[2 * i ..][0..2], whole[2 * i ..][0..2])) equal = false;
    }
    out.equal = equal;
    return out;
}

test "FITQ two-card shared expert: each part's rows and columns cover gate, up and down as the plan says, bytes unchanged" {
    var s: Fake = .{ .gpa = t.allocator };
    defer s.deinit();
    const mlp = L ++ "0.mlp";
    var nb: [256]u8 = undefined;
    for (fl.shared_roles) |r| try s.exact(try std.fmt.bufPrint(&nb, "{s}{s}{s}.weight", .{ mlp, r.at, r.ms[0].name }), r.ms[0].n, r.k);
    const cells = [3]usize{ wt.moe_w * dims, wt.moe_w * dims, dims * wt.moe_w };
    // cols (today): gate and up copied on both ranks, the down's output rows once
    for (fl.shared_roles, cells, 0..) |role, n, i| {
        const c = try cuts(&s, mlp, role, .cols, false);
        try t.expect(c.equal);
        try t.expectEqual(@as(usize, 0), c.none);
        if (i == 2) try t.expectEqual(@as(usize, n), c.once) else try t.expectEqual(@as(usize, n), c.twice);
        const w = try cuts(&s, mlp, role, .width, false);
        try t.expect(w.equal);
        try t.expectEqual(@as(usize, n), w.once);
        try t.expectEqual(@as(usize, 0), w.none + w.twice);
        const h = try cuts(&s, mlp, role, .whole, false);
        try t.expect(h.equal);
        try t.expectEqual(@as(usize, n), h.twice);
        // planted: rank 1 cuts rank 0's range -> a half of the cells is never covered, the other half twice
        const bad = try cuts(&s, mlp, role, .width, true);
        try t.expect(bad.none == n / 2 and bad.twice == n / 2 and bad.once == 0);
    }
}

test "FITQ two-card shared expert: the rows and columns per rank and part are the plan's (gate/up 320 rows, down 320 inputs)" {
    var out: [fl.most_ranges][2]usize = undefined;
    const R = [2]usize;
    const roles = fl.shared_roles;
    for (0..2) |r| {
        const sp = (try fl.Split.of(2, r)).?;
        // width
        for (roles[0..2]) |g| {
            try t.expectEqualSlices(R, &.{.{ 320 * r, 320 * r + 320 }}, (try fl.memberRows(sp.withShared(.width), g, g.ms[0], &out)).?);
            try t.expect(try fl.memberCols(sp.withShared(.width), g, g.ms[0]) == null);
        }
        try t.expect(try fl.memberRows(sp.withShared(.width), roles[2], roles[2].ms[0], &out) == null);
        try t.expectEqual(@as(?[2]usize, .{ 320 * r, 320 * r + 320 }), try fl.memberCols(sp.withShared(.width), roles[2], roles[2].ms[0]));
        // cols (the default share): the down's output rows, no column cut
        try t.expectEqualSlices(R, &.{.{ 1280 * r, 1280 * r + 1280 }}, (try fl.memberRows(sp.withShared(.cols), roles[2], roles[2].ms[0], &out)).?);
        try t.expect(try fl.memberCols(sp.withShared(.cols), roles[2], roles[2].ms[0]) == null);
        // whole: nothing cut
        for (roles) |g| {
            try t.expect(try fl.memberRows(sp.withShared(.whole), g, g.ms[0], &out) == null);
            try t.expect(try fl.memberCols(sp.withShared(.whole), g, g.ms[0]) == null);
        }
        // the head keeps its rows whatever the shared part
        for ([_]Part{ .cols, .width, .whole, .none }) |p| try t.expectEqualSlices(R, &.{.{ 124160 * r, 124160 * r + 124160 }}, (try fl.memberRows(sp.withShared(p), fl.head_role, fl.head_role.ms[0], &out)).?);
    }
}
