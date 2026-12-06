//! A layer-set copy of the FITQ folder at TF_FLASHNEXT_FITQ_TEST_DIR (unset: skipped): serving refuses, checks open.

const std = @import("std");
const core = @import("core");
const Store = @import("cuda_store.zig").Store;
const plan = @import("cuda_layer_plan.zig");
const wt = @import("cuda_prompt_wt.zig");

const Sha256 = std.crypto.hash.sha2.Sha256;
const testing = std.testing;

fn folder() ![]const u8 {
    const v = std.c.getenv("TF_FLASHNEXT_FITQ_TEST_DIR") orelse return error.SkipZigTest;
    return std.mem.span(v);
}

/// `src`'s folder into `dst` with `meta.partial` set to `partial` and the signature taken again (SPEC §4.2.1).
fn layerSetCopy(a: std.mem.Allocator, io: std.Io, src: []const u8, dst: std.Io.Dir, partial: []const u8) !void {
    var f = try core.fitq.File.open(a, io, src, .{});
    defer f.close(io);
    const h = f.header;
    const meta = f.root.get("meta").?;
    const tensors = h[f.root.get("tensors").?.begin..f.root.get("tensors").?.end];
    var signed: std.ArrayList(u8) = .empty;
    var members: std.ArrayList([]const u8) = .empty;
    for (meta.object().?) |m| {
        const text = if (std.mem.eql(u8, m.key, "partial")) try std.fmt.allocPrint(a, "\"partial\":{s}", .{partial}) else h[m.at..m.node.end];
        try members.append(a, text);
        if (std.mem.eql(u8, m.key, "signature")) continue;
        if (signed.items.len > 0) try signed.append(a, ',');
        try signed.appendSlice(a, text);
    }
    var sig: [32]u8 = undefined;
    Sha256.hash(try std.mem.concat(a, u8, &.{ "{\"meta\":{", signed.items, "},\"tensors\":", tensors, "}" }), &sig, .{});
    for (meta.object().?, members.items) |m, *text| if (std.mem.eql(u8, m.key, "signature")) {
        text.* = try std.fmt.allocPrint(a, "\"signature\":\"{x}\"", .{&sig});
    };
    const header = try std.mem.concat(a, u8, &.{ h[0..meta.begin], "{", try std.mem.join(a, ",", members.items), "}", h[meta.end..] });
    const raw = try std.Io.Dir.cwd().readFileAlloc(io, f.base.path, a, .limited(1 << 28));
    const old = std.mem.readInt(u64, raw[8..16], .little);
    const hlen = std.mem.alignForward(usize, 16 + header.len, 64) - 16;
    const out = try a.alloc(u8, 16 + hlen + raw.len - 16 - old);
    @memcpy(out[0..8], raw[0..8]);
    std.mem.writeInt(u64, out[8..16], hlen, .little);
    @memset(out[16..][0..hlen], ' ');
    @memcpy(out[16..][0..header.len], header);
    @memcpy(out[16 + hlen ..], raw[16 + old ..]);
    try dst.writeFile(io, .{ .sub_path = core.fitq.folder_file, .data = out });
    for (f.source_files) |s| {
        const path = try std.fs.path.join(a, &.{ src, s.name });
        try dst.writeFile(io, .{ .sub_path = s.name, .data = try std.Io.Dir.cwd().readFileAlloc(io, path, a, .limited(1 << 26)) });
    }
}

test "FITQ layer check: the serving store refuses a layer-set copy of the folder, the layer check's store opens it" {
    const src = try folder();
    const io = testing.io;
    var arena: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    try layerSetCopy(a, io, src, tmp.dir, "{\"ends\":true,\"layers\":[0,1]}");
    const dir = try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}", .{tmp.sub_path});
    // Store.open, what Engine.initRank opens: the serving path's only store (openWhy: the same, its reason kept)
    var why: core.fitq.Why = .{};
    try testing.expectError(error.PartialFitqFile, Store.openWhy(testing.allocator, io, dir, &why));
    try testing.expectEqualStrings("meta.partial: a layer-set file (2 decoder layers) is not a model", why.text());
    var store = try Store.openLayerCheck(testing.allocator, io, dir, &why);
    defer store.deinit();
    const set = store.layerSet().?;
    try testing.expectEqualSlices(usize, &.{ 0, 1 }, set.layers);
    try testing.expect(set.ends and store.fitq());
    // the copy's records are the folder's: the same bytes behind the same names
    var whole = try Store.open(testing.allocator, io, src);
    defer whole.deinit();
    try testing.expect(whole.layerSet() == null);
    const name = "language_model.model.layers.0.attn_hyper_connection.hc_norm.weight";
    try testing.expectEqualSlices(u8, (try whole.tensor(name)).bytes, (try store.tensor(name)).bytes);
    // the plan admits the file's layers with the embedding and the n-gram table, and refuses any other
    var buf: [wt.layers_n]usize = undefined;
    const base = [_][]const u8{ "--model", dir, "--refs", "r", "--tag", "t", "--out", "o" };
    const both = try plan.parse(&(base ++ [_][]const u8{ "--layers", "0,1" }), &buf, null);
    try testing.expectEqual(plan.Needs{ .embed = true, .ngram = true }, try plan.admit(set, both, false, null));
    const four = try plan.parse(&base, &buf, null);
    try testing.expectError(error.LayerNotInFile, plan.admit(set, four, false, &why));
    try testing.expectEqualStrings("layer 2: not in the file's layer set", why.text());
}

test "FITQ layer check: a complete folder opens for a layer check with no layer set" {
    const src = try folder();
    var store = try Store.openLayerCheck(testing.allocator, testing.io, src, null);
    defer store.deinit();
    try testing.expect(store.fitq() and store.layerSet() == null);
}
