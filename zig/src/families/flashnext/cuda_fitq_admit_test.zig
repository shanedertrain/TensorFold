//! The admission dry run over a planned tensors map (minimal fields, no parts): several refusals listed in one run.
const std = @import("std");
const wt = @import("cuda_prompt_wt.zig");
const fl = @import("cuda_fitq_load.zig");
const dry = @import("cuda_fitq_admit.zig");

const t = std.testing;
const L = "model.language_model.layers.";

/// A width map's records by name as JSON entries (`kind`, `shape`, `code` for packed); a later put replaces the record.
const Map = struct {
    arena: std.heap.ArenaAllocator,
    entries: std.StringArrayHashMapUnmanaged([]const u8) = .empty,

    fn init() Map {
        return .{ .arena = .init(t.allocator) };
    }

    fn deinit(m: *Map) void {
        m.arena.deinit();
    }

    fn put(m: *Map, name: []const u8, code: ?[]const u8, n: usize, k: usize) !void {
        const a = m.arena.allocator();
        const entry = if (code) |c|
            try std.fmt.allocPrint(a, "{{\"kind\":\"packed\",\"code\":\"{s}\",\"shape\":[{d},{d}]}}", .{ c, n, k })
        else
            try std.fmt.allocPrint(a, "{{\"kind\":\"exact\",\"shape\":[{d},{d}]}}", .{ n, k });
        try m.entries.put(a, try a.dupe(u8, name), entry);
    }

    fn role(m: *Map, root: []const u8, r: fl.Role, code: []const u8) !void {
        var buf: [256]u8 = undefined;
        for (r.ms) |mem| try m.put(try std.fmt.bufPrint(&buf, "{s}{s}{s}.weight", .{ root, r.at, mem.name }), code, mem.n, r.k);
        for (r.tail) |mem| try m.put(try std.fmt.bufPrint(&buf, "{s}{s}{s}.weight", .{ root, r.at, mem.name }), null, mem.n, r.k);
    }

    /// Decoder layer `i` as a converter names it (model.language_model.): 4-bit dense roles, 3-bit experts.
    fn layer(m: *Map, i: usize) !void {
        var root_buf: [96]u8 = undefined;
        var at: [160]u8 = undefined;
        var buf: [256]u8 = undefined;
        const root = try std.fmt.bufPrint(&root_buf, L ++ "{d}", .{i});
        for ([_][]const u8{ ".attn_hyper_connection", ".mlp_hyper_connection" }) |h| {
            const p = try std.fmt.bufPrint(&at, "{s}{s}", .{ root, h });
            try m.role(p, fl.hc_down, "t4");
            try m.role(p, fl.hc_up, "t4");
        }
        for (if (wt.linearLayer(i)) [2]fl.Role{ fl.gdn_proj, fl.gdn_out } else [2]fl.Role{ fl.attn_proj, fl.attn_out }) |r| try m.role(root, r, "t4");
        const mlp = try std.fmt.bufPrint(&at, "{s}.mlp", .{root});
        for (fl.shared_roles) |r| try m.role(mlp, r, "t4");
        for (0..wt.experts_n) |e| {
            try m.put(try std.fmt.bufPrint(&buf, "{s}.experts.{d}.gate_up", .{ mlp, e }), "t3", 2 * wt.moe_w, wt.dims);
            try m.put(try std.fmt.bufPrint(&buf, "{s}.experts.{d}.down", .{ mlp, e }), "t3", wt.dims, wt.moe_w);
        }
    }

    /// The map as a dry run's input: a layer set of layers 3 (full attention) and 4 (DeltaNet).
    fn text(m: *Map) ![]const u8 {
        var w: std.Io.Writer.Allocating = .init(m.arena.allocator());
        try w.writer.writeAll("{\"meta\":{\"partial\":{\"layers\":[3,4]}},\"tensors\":{");
        for (m.entries.keys(), m.entries.values(), 0..) |name, entry, i| try w.writer.print("{s}\"{s}\":{s}", .{ if (i == 0) "" else ",", name, entry });
        try w.writer.writeAll("}}");
        return w.written();
    }
};

fn dryRun(m: *Map, report: *std.Io.Writer) !dry.Summary {
    var store = try dry.parse(t.allocator, try m.text(), report);
    defer store.deinit();
    return dry.run(t.allocator, t.io, &store, .{}, report);
}

test "FITQ admission dry run: a planned layer-set map at Flash Next's shapes is admitted group by group" {
    var m = Map.init();
    defer m.deinit();
    try m.layer(3);
    try m.layer(4);
    var report: std.Io.Writer.Allocating = .init(t.allocator);
    defer report.deinit();
    // two layers: two read-outs, the mixer, the shared expert and the routed experts each; no ends in a layer set
    const sum = try dryRun(&m, &report.writer);
    try t.expectEqual(@as(usize, 10), sum.admitted);
    try t.expectEqual(@as(usize, 0), sum.refused + sum.skipped);
    try t.expect(!sum.over_cap);
    try t.expect(std.mem.endsWith(u8, report.written(), "ADMITTED: 10 groups admitted, 0 refused, 0 skipped\n"));
}

test "FITQ admission dry run: a layer set holding the n-gram layer without the ends skips the table (its shards ride with the ends)" {
    var m = Map.init();
    defer m.deinit();
    try m.layer(wt.ple_layer);
    try m.role(L ++ "1", fl.ple_key, "t4");
    try m.role(L ++ "1", fl.ple_val, "t4");
    var report: std.Io.Writer.Allocating = .init(t.allocator);
    defer report.deinit();
    var store = try dry.parse(t.allocator, try m.text(), &report.writer);
    defer store.deinit();
    const sum = try dry.run(t.allocator, t.io, &store, .{ .layers = &.{wt.ple_layer}, .config_dir = "." }, &report.writer);
    try t.expectEqual(@as(usize, 0), sum.refused);
    try t.expectEqual(@as(usize, 1), sum.skipped);
    try t.expect(std.mem.indexOf(u8, report.written(), "SKIPPED n-gram table: written with the ends") != null);
}

test "FITQ admission dry run: every refused group is listed in one run, the rest admitted" {
    const log_level = t.log_level;
    t.log_level = .err;
    defer t.log_level = log_level;
    var m = Map.init();
    defer m.deinit();
    try m.layer(3);
    try m.layer(4);
    // layer 3: q exact before a coded k (exact members only after the coded ones)
    try m.put(L ++ "3.self_attn.q_proj.weight", null, fl.attn_proj.ms[0].n, wt.dims);
    // layer 3: expert 9's gate_up at another code than expert 0's (admitted: a code an expert, moe.Mix)
    try m.put(L ++ "3.mlp.experts.9.gate_up", "t4", 2 * wt.moe_w, wt.dims);
    // layer 4: the mlp read-out's up exact under a coded down
    try m.put(L ++ "4.mlp_hyper_connection.input_mix_weight_up.weight", null, wt.wide, wt.low);
    // layer 4: the shared expert without its down_proj
    _ = m.entries.orderedRemove(L ++ "4.mlp.shared_expert.down_proj.weight");
    var report: std.Io.Writer.Allocating = .init(t.allocator);
    defer report.deinit();
    const sum = try dryRun(&m, &report.writer);
    try t.expectEqual(@as(usize, 7), sum.admitted);
    try t.expectEqual(@as(usize, 3), sum.refused);
    try t.expect(!sum.ok());
    const got = report.written();
    for ([_][]const u8{
        "REFUSED layer 3 attention language_model.model.layers.3: ",
        "REFUSED layer 4 mlp read-out language_model.model.layers.4: ",
        "REFUSED layer 4 shared expert language_model.model.layers.4: ",
        "REFUSED: 7 groups admitted, 3 refused, 0 skipped\n",
    }) |line| if (std.mem.indexOf(u8, got, line) == null) {
        std.debug.print("missing {s} in:\n{s}", .{ line, got });
        return error.TestExpectedEqual;
    };
}

test "FITQ admission dry run: a malformed entry is refused as input, naming it" {
    var report: std.Io.Writer.Allocating = .init(t.allocator);
    defer report.deinit();
    try t.expectError(error.BadInput, dry.parse(t.allocator, "{\"tensors\":{\"x\":{\"kind\":\"packed\",\"code\":\"sd_es3m\",\"shape\":16}}}", &report.writer));
    try t.expectEqualStrings("input: tensors['x'].shape: not an array\n", report.written());
}

test "FITQ admission dry run: a record of an unknown code type or kind is skipped, refused by name only when needed" {
    var report: std.Io.Writer.Allocating = .init(t.allocator);
    defer report.deinit();
    var store = try dry.parse(t.allocator, "{\"tensors\":{\"w\":{\"kind\":\"nvfp4\",\"shape\":[16,16]},\"x\":{\"kind\":\"packed\",\"code\":\"two_bit\",\"shape\":[16,16]},\"y\":{\"kind\":\"exact\",\"dtype\":\"BF16\",\"shape\":[4]}}}", &report.writer);
    defer store.deinit();
    try t.expectEqualStrings("input: tensors['w'].kind: unknown kind 'nvfp4' (skipped: not indexed; refused if needed)\n" ++
        "input: tensors['x'].code: unknown code type 'two_bit' (skipped: not indexed; refused if needed)\n", report.written());
    try t.expectEqual(@as(usize, 1), store.index.records.len);
    try t.expectEqual(@as(usize, 2), store.index.skipped.len);
    _ = try store.record("y");
    try t.expectError(error.UnknownCode, store.record("x"));
    try t.expectError(error.UnknownKind, store.record("w"));
    try t.expectError(error.MissingTensor, store.record("z"));
}

test "FITQ admission dry run: retired pre-1.0 code names are skipped everywhere; FITQ 1.0 codes open" {
    const names = [_]struct { []const u8, ?@import("core").fitq.Code }{ .{ "t2", .t2 }, .{ "t3", .t3 }, .{ "t4", .t4 }, .{ "t6", .t6 }, .{ "t7", null }, .{ "sd_es3m", null } };
    for (names) |n| {
        const text = try std.fmt.allocPrint(t.allocator, "{{\"tensors\":{{\"x\":{{\"kind\":\"packed\",\"code\":\"{s}\",\"shape\":[16,16]}}}}}}", .{n[0]});
        defer t.allocator.free(text);
        var report: std.Io.Writer.Allocating = .init(t.allocator);
        defer report.deinit();
        var store = try dry.parse(t.allocator, text, &report.writer);
        defer store.deinit();
        if (n[1]) |want| {
            try t.expectEqual(want, (try store.record("x")).code.?);
        } else {
            try t.expectEqual(@as(usize, 1), store.index.skipped.len);
            try t.expectError(error.UnknownCode, store.record("x"));
        }
    }
}

const bytes = @import("cuda_fitq_bytes.zig");
const header =
    \\{"format":"FITQ","meta":{},"tensors":{
    \\"model.language_model.embed_tokens.weight":{"kind":"int8row","shape":[4,8],"parts":{"scale":[0,8],"u8":[64,32]}},
    \\"model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight":{"kind":"exact","shape":[9,4],"parts":{"data":[128,72]}},
    \\"model.language_model.norm.weight":{"kind":"exact","shape":[8],"parts":{"data":[256,16]}},
    \\"mtp.fc.weight":{"kind":"packed","code":"t3","shape":[16,16],"parts":{"streams":[320,96],"s_row":[448,32]}},
    \\"lm_head.weight":{"kind":"plain8","shape":[16,16],"parts":{"u8":[512,256],"s_row":[768,32]}}},"version":1}
;

test "FITQ admission dry run: card-resident bytes are the engine admission's own sum (the n-gram table and MTP on the host)" {
    var report: std.Io.Writer.Allocating = .init(t.allocator);
    defer report.deinit();
    var store = try dry.parse(t.allocator, header, &report.writer);
    defer store.deinit();
    const want = try bytes.headerBytes(t.allocator, header);
    try t.expectEqual(@as(u64, 8 + 32 + 16 + 256 + 32), want); // the int8 embedding at its stored scale and u8 bytes
    try t.expectEqual(want, try bytes.recordsBytes(store.index.records));
}

test "FITQ admission dry run: a whole file over the card cap is refused, under it passes the cap; a layer set is never capped" {
    const log_level = t.log_level;
    t.log_level = .err;
    defer t.log_level = log_level;
    var report: std.Io.Writer.Allocating = .init(t.allocator);
    defer report.deinit();
    var store = try dry.parse(t.allocator, header, &report.writer);
    defer store.deinit();
    const over = try dry.run(t.allocator, t.io, &store, .{ .cap = .{ .fixed = 100 } }, &report.writer);
    try t.expect(over.over_cap and !over.ok());
    try t.expect(std.mem.indexOf(u8, report.written(), "REFUSED card-resident: ") != null);
    const under = try dry.run(t.allocator, t.io, &store, .{}, &report.writer);
    try t.expect(!under.over_cap);
    const none = try dry.run(t.allocator, t.io, &store, .{ .cap = .none }, &report.writer);
    try t.expect(!none.over_cap);
    var m = Map.init();
    defer m.deinit();
    try m.layer(3);
    try m.layer(4);
    var part = try dry.parse(t.allocator, try m.text(), &report.writer);
    defer part.deinit();
    const layer_set = try dry.run(t.allocator, t.io, &part, .{ .cap = .{ .fixed = 1 } }, &report.writer);
    try t.expect(!layer_set.over_cap and layer_set.ok());
    try t.expect(std.mem.indexOf(u8, report.written(), "in these records only (a layer set)") != null);
}

test "FITQ admission dry run: 0 mtp.* tensors with DFlash2 serving is admitted and skips MTP cleanly" {
    var report: std.Io.Writer.Allocating = .init(t.allocator);
    defer report.deinit();
    const no_mtp =
        \\{"format":"FITQ","meta":{},"tensors":{
        \\"model.language_model.embed_tokens.weight":{"kind":"int8row","shape":[248320,2560]},
        \\"language_model.model.hyper_connection_mixer.input_mix_weight_down.weight":{"kind":"exact","dtype":"BF16","shape":[320,10240]},
        \\"language_model.model.hyper_connection_mixer.input_mix_weight_up.weight":{"kind":"exact","dtype":"BF16","shape":[10240,320]},
        \\"lm_head.weight":{"kind":"plain8","shape":[248320,2560]}},"version":1}
    ;
    var store = try dry.parse(t.allocator, no_mtp, &report.writer);
    defer store.deinit();
    const sum = try dry.run(t.allocator, t.io, &store, .{
        .layers = &.{},
        .ends = true,
        .cap = .computed,
        .placement = .tp2,
        .serving = &.{.{ .users = 16, .context = 16_384, .drafting = .dflash2 }},
    }, &report.writer);
    try t.expect(sum.ok());
    try t.expectEqual(@as(usize, 3), sum.admitted);
    try t.expectEqual(@as(usize, 0), sum.refused);
    try t.expectEqual(@as(usize, 1), sum.skipped);
    try t.expect(std.mem.indexOf(u8, report.written(), "SKIPPED mtp head:") != null);
}
