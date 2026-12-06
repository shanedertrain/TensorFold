const std = @import("std");
const place = @import("metal_fitq_place.zig");
const fitq_map = @import("fitq_map.zig");
const Record = @import("core").fitq.Record;

const GiB: u64 = 1 << 30;

const header =
    \\{"format":"FITQ","meta":{"snapshot":"1.0"},"tensors":{
    \\"model.language_model.embed_tokens.weight":{"kind":"int8row","shape":[4,8],"parts":{"scale":[0,8],"u8":[64,32]}},
    \\"model.language_model.layers.0.mlp.experts.0.gate_up.weight":{"kind":"packed","code":"t2p5","layer":0,"shape":[32,64],"parts":{"out_signs":[0,4],"s_row":[0,64],"streams":[0,1000]}},
    \\"model.language_model.layers.0.mlp.experts.1.down.weight":{"kind":"packed","code":"t3","layer":0,"shape":[64,16],"parts":{"s_row":[0,128],"streams":[0,300]}},
    \\"model.language_model.layers.0.self_attn.o_proj.weight":{"kind":"plain8","layer":0,"shape":[16,16],"parts":{"s_row":[0,32],"u8":[0,256]}},
    \\"L0.in.self_attn.o_proj":{"kind":"signs","layer":0,"n":16,"block":16,"shape":[16],"parts":{"bits":[0,2]}},
    \\"model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight":{"kind":"int8row","layer":1,"shape":[9,4],"parts":{"scale":[0,18],"u8":[0,36]}},
    \\"model.language_model.layers.1.ple.ple_embedding.ngram_heads_offsets":{"kind":"exact","dtype":"I64","layer":1,"shape":[16],"parts":{"data":[0,128]}},
    \\"model.language_model.norm.weight":{"kind":"exact","shape":[8],"parts":{"data":[0,16]}},
    \\"mtp.fc_embedding.weight":{"kind":"packed","code":"t4","shape":[16,16],"parts":{"streams":[0,96],"s_row":[0,32]}},
    \\"model.visual.pos_embed.weight":{"kind":"exact","shape":[4,4],"parts":{"data":[0,32]}},
    \\"lm_head.weight":{"kind":"plain8","shape":[16,8],"parts":{"u8":[0,128],"s_row":[0,32]}}},"version":1}
;

fn records(a: std.mem.Allocator) ![]Record {
    var sink: std.Io.Writer.Discarding = .init(&.{});
    return (try fitq_map.read(a, header, &sink.writer)).records;
}

fn find(rs: []const Record, name: []const u8) *const Record {
    for (rs) |*r| if (std.mem.eql(u8, r.name, name)) return r;
    unreachable;
}

test "Mac FITQ placement: every record's home, the table and its constants never wired" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const rs = try records(arena.allocator());
    const want = [_]struct { []const u8, place.Home }{
        .{ "model.language_model.embed_tokens.weight", .ends },
        .{ "model.language_model.layers.0.mlp.experts.0.gate_up.weight", .experts },
        .{ "model.language_model.layers.0.self_attn.o_proj.weight", .dense },
        .{ "L0.in.self_attn.o_proj", .dense },
        .{ "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight", .table },
        .{ "model.language_model.layers.1.ple.ple_embedding.ngram_heads_offsets", .host },
        .{ "model.language_model.norm.weight", .ends },
        .{ "mtp.fc_embedding.weight", .draft },
        .{ "model.visual.pos_embed.weight", .vision },
        .{ "lm_head.weight", .ends },
    };
    for (want) |w| try std.testing.expectEqual(w[1], place.homeOf(find(rs, w[0])));
    try std.testing.expect(!place.Home.table.wired() and !place.Home.host.wired());
}

test "Mac FITQ placement: FITQ 1.0 codes and plain8/int8row read cleanly" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const rs = try records(arena.allocator());
    const p = try place.plan(arena.allocator(), rs, .{});
    try std.testing.expectEqual(@as(usize, 0), p.refused.len);
}

test "Mac FITQ placement: exact BF16 embedding and int8row n-gram table admitted; BF16 table refused" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    var sink: std.Io.Writer.Discarding = .init(&.{});
    const ok_text =
        \\{"format":"FITQ","meta":{},"tensors":{
        \\"model.language_model.embed_tokens.weight":{"kind":"exact","shape":[9,4],"parts":{"data":[0,72]}},
        \\"model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight":{"kind":"int8row","layer":1,"shape":[4,8],"parts":{"scale":[128,8],"u8":[192,32]}}},"version":1}
    ;
    const ok_rs = (try fitq_map.read(arena.allocator(), ok_text, &sink.writer)).records;
    const ok = try place.plan(arena.allocator(), ok_rs, .{ .drafting = false });
    try std.testing.expectEqual(@as(usize, 0), ok.refused.len);
    for (ok_rs) |*r| if (std.mem.indexOf(u8, r.name, "ngram_embedding") != null) try std.testing.expectEqual(place.Home.table, place.homeOf(r));
    const bad_text =
        \\{"format":"FITQ","meta":{},"tensors":{
        \\"model.language_model.embed_tokens.weight":{"kind":"int8row","shape":[9,4],"parts":{"scale":[0,18],"u8":[64,36]}},
        \\"model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight":{"kind":"exact","layer":1,"shape":[4,8],"parts":{"data":[128,64]}}},"version":1}
    ;
    const bad_rs = (try fitq_map.read(arena.allocator(), bad_text, &sink.writer)).records;
    const bad = try place.plan(arena.allocator(), bad_rs, .{ .drafting = false });
    try std.testing.expectEqual(@as(usize, 1), bad.refused.len);
    try std.testing.expect(std.mem.indexOf(u8, bad.refused[0].name, "ngram_embedding") != null);
    try std.testing.expect(!bad.ok());
}

test "Mac FITQ placement: parts 256-aligned, arenas whole 16 KiB pages, stored bytes summed exactly" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const rs = try records(arena.allocator());
    const p = try place.plan(arena.allocator(), rs, .{ .drafting = false });
    try std.testing.expectEqual(@as(u64, 1068 + 428), p.stored[@intFromEnum(place.Home.experts)]);
    try std.testing.expectEqual(@as(u64, 288 + 2), p.stored[@intFromEnum(place.Home.dense)]);
    try std.testing.expectEqual(@as(u64, (256 + 256 + 1024) + (256 + 512)), p.placed[@intFromEnum(place.Home.experts)]);
    try std.testing.expectEqual(@as(u64, 54), p.stored[@intFromEnum(place.Home.table)]);
    try std.testing.expectEqual(@as(u64, 128), p.host);
    try std.testing.expectEqual(@as(usize, 4), p.arenas.len);
    try std.testing.expectEqual(@as(i64, 0), p.arenas[0].key);
    for (p.arenas) |ar| try std.testing.expect(ar.bytes % place.page == 0 and ar.bytes > 0);
    try std.testing.expectEqual(@as(u64, 3 * place.page), p.weights);
    try std.testing.expectEqual(@as(u64, 0), p.draft_head);
}

test "Mac FITQ placement: drafting gathers head draft rows; table on SSD leaves only staging in RAM" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const rs = try records(arena.allocator());
    const on = try place.plan(arena.allocator(), rs, .{ .draft_rows = 1000 });
    try std.testing.expectEqual(std.mem.alignForward(u64, 1000 * 10, place.page), on.draft_head);
    try std.testing.expectEqual(on.draft_head + 4 * place.page, on.weights);
    const ssd = try place.plan(arena.allocator(), rs, .{ .table = .ssd });
    try std.testing.expectEqual(@as(u64, 54), ssd.table_ssd);
    try std.testing.expectEqual((place.Options{}).ssd_staging, ssd.table_ram);
    const paged = try place.plan(arena.allocator(), rs, .{ .table = .paged });
    try std.testing.expectEqual(@as(u64, 54), paged.table_ssd);
    try std.testing.expectEqual(@as(u64, 0), paged.table_ram);
    try std.testing.expect(paged.ram_total + (place.Options{}).ssd_staging == ssd.ram_total);
}

test "Mac FITQ placement: KV at 1M tokens is load_memory's bf16 figure, 8-bit rows smaller; the three limits" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const rs = try records(arena.allocator());
    const bf = try place.plan(arena.allocator(), rs, .{});
    try std.testing.expectEqual(@as(u64, 13 * 1048576 * 2368), bf.kv);
    const q8 = try place.plan(arena.allocator(), rs, .{ .kv = .int8 });
    try std.testing.expectEqual(@as(u64, 13 * 1048576 * 1360), q8.kv);
    try std.testing.expectEqual(bf.runtime, q8.runtime);
    try std.testing.expectEqual(@as(u64, 128 * GiB / 10 * 9 - 768 * GiB / 100), bf.gpu_limit);
    try std.testing.expectEqual(@as(u64, 128 * GiB / 100 * 70), bf.load_ceiling);
    const raised = try place.plan(arena.allocator(), rs, .{ .load_limit_gb = "200" });
    try std.testing.expectEqual(raised.gpu_limit, raised.load_ceiling);
    const small = try place.plan(arena.allocator(), rs, .{ .ram = 16 * GiB });
    try std.testing.expect(!small.fits_gpu and !small.fits_load and !small.fits_ram);
}

const one_code_header =
    \\{"format":"FITQ","meta":{META},"tensors":{
    \\"model.language_model.layers.0.mlp.experts.0.gate_up.weight":{"kind":"packed","code":"CODE","layer":0,"shape":[32,64],"parts":{"out_signs":[0,4],"s_row":[0,64],"streams":[0,1000]}}},"version":1}
;

fn withCode(a: std.mem.Allocator, meta: []const u8, code: []const u8) ![]const u8 {
    const m = try std.mem.replaceOwned(u8, a, one_code_header, "META", meta);
    return std.mem.replaceOwned(u8, a, m, "CODE", code);
}

fn printed(a: std.mem.Allocator, meta: []const u8, code: []const u8, count: *usize) !struct { report: []const u8, json: []const u8 } {
    var sink: std.Io.Writer.Discarding = .init(&.{});
    const rs = (try fitq_map.read(a, try withCode(a, meta, code), &sink.writer)).records;
    count.* = rs.len;
    const p = try place.plan(a, rs, .{ .drafting = false });
    var rep: std.Io.Writer.Allocating = .init(a);
    try place.report(&p, .{ .drafting = false }, &rep.writer);
    var js: std.Io.Writer.Allocating = .init(a);
    try place.json(&p, .{ .drafting = false }, &js.writer);
    return .{ .report = rep.written(), .json = js.written() };
}

test "Mac FITQ placement: FITQ 1.0 code table agrees with reader; retired/unknown codes rejected" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const core = @import("core");
    try std.testing.expectEqual(place.mac_codes.len, place.mac_names.len);
    for (place.mac_codes, place.mac_names) |tag, shown| try std.testing.expectEqualStrings(shown, core.fitq.Code.parse(tag).?.name());
    for ([_][]const u8{ "t2", "t2p5", "t3", "t3p5", "t4", "t5", "t6" }) |c10| {
        var n10: usize = 0;
        const out10 = try printed(a, "\"snapshot\":\"1.0\"", c10, &n10);
        try std.testing.expectEqual(@as(usize, 1), n10);
        try std.testing.expect(std.mem.indexOf(u8, out10.json, try std.fmt.allocPrint(a, "\"{s}\":1068", .{c10})) != null);
    }
    var n: usize = 0;
    for ([_][]const u8{ "cu_x32", "sd_es3m", "v2_pd0102", "sd_pair_famA24k8", "pdf6", "t7" }) |bad| {
        _ = try printed(a, "\"snapshot\":\"1.0\"", bad, &n);
        try std.testing.expectEqual(@as(usize, 0), n);
    }
}
