//! A layer check's plan: its options, what the folder must hold for them, and each layer's reference inputs.
const std = @import("std");
const core = @import("core");
const wt = @import("cuda_prompt_wt.zig");

pub const usage =
    \\usage: tf-flashnext-layers --model DIR --refs DIR --tag NAME --out FILE.safetensors [--json FILE]
    \\         [--layers 0,1,2,3] [--rows N] [--tokens N] [--chain] [--paths prompt,decode]
    \\  Runs the engine's own decoder layers of a FITQ folder (a layer-set file too) on the references
    \\  REFS/NAME_L<l>.safetensors: one prompt pass a row and one-row decode steps; --chain feeds layer l + 1
    \\  the engine's output of layer l. Writes the engine's streams and router picks, and a JSON summary.
    \\
;

/// Where a refusal's reason goes instead of the log.
pub const Why = core.fitq.Why;

pub const Args = struct {
    model: []const u8 = "",
    refs: []const u8 = "",
    tag: []const u8 = "",
    out: []const u8 = "",
    json: ?[]const u8 = null,
    layers: []const usize = &.{},
    /// The first rows and tokens of the references (null: all).
    rows: ?usize = null,
    tokens: ?usize = null,
    chain: bool = false,
    prompt: bool = true,
    decode: bool = true,

    pub fn has(a: Args, layer: usize) bool {
        return std.mem.indexOfScalar(usize, a.layers, layer) != null;
    }
};

pub fn refuse(why: ?*Why, err: anyerror, comptime fmt: []const u8, args: anytype) anyerror {
    if (why) |w| {
        w.len = if (std.fmt.bufPrint(&w.buf, fmt, args)) |t| t.len else |_| 0;
    } else std.log.err("tf-flashnext-layers: " ++ fmt, args);
    return err;
}

fn count(v: []const u8, what: []const u8, why: ?*Why) !usize {
    const n = std.fmt.parseInt(usize, v, 10) catch return refuse(why, error.BadOption, "{s} {s}: not a count", .{ what, v });
    if (n == 0) return refuse(why, error.BadOption, "{s}: zero", .{what});
    return n;
}

/// The command line (program name excluded); `layers` holds the parsed layer list.
pub fn parse(argv: []const []const u8, layers: *[wt.layers_n]usize, why: ?*Why) !Args {
    var a: Args = .{};
    const default = [_]usize{ 0, 1, 2, 3 };
    @memcpy(layers[0..default.len], &default);
    a.layers = layers[0..default.len];
    var i: usize = 0;
    while (i < argv.len) : (i += 1) {
        const k = argv[i];
        if (std.mem.eql(u8, k, "--chain")) {
            a.chain = true;
            continue;
        }
        if (i + 1 >= argv.len) return refuse(why, error.BadOption, "{s}: missing its value", .{k});
        i += 1;
        const v = argv[i];
        if (std.mem.eql(u8, k, "--model")) {
            a.model = v;
        } else if (std.mem.eql(u8, k, "--refs")) {
            a.refs = v;
        } else if (std.mem.eql(u8, k, "--tag")) {
            a.tag = v;
        } else if (std.mem.eql(u8, k, "--out")) {
            a.out = v;
        } else if (std.mem.eql(u8, k, "--json")) {
            a.json = v;
        } else if (std.mem.eql(u8, k, "--rows")) {
            a.rows = try count(v, k, why);
        } else if (std.mem.eql(u8, k, "--tokens")) {
            a.tokens = try count(v, k, why);
        } else if (std.mem.eql(u8, k, "--layers")) {
            a.layers = try layerList(v, layers, why);
        } else if (std.mem.eql(u8, k, "--paths")) {
            a.prompt = false;
            a.decode = false;
            var it = std.mem.splitScalar(u8, v, ',');
            while (it.next()) |p| {
                if (std.mem.eql(u8, p, "prompt")) {
                    a.prompt = true;
                } else if (std.mem.eql(u8, p, "decode")) {
                    a.decode = true;
                } else return refuse(why, error.BadOption, "--paths {s}: not prompt or decode", .{p});
            }
        } else return refuse(why, error.BadOption, "{s}: unknown option", .{k});
    }
    if (a.model.len == 0 or a.refs.len == 0 or a.tag.len == 0 or a.out.len == 0) return refuse(why, error.BadOption, "--model, --refs, --tag and --out are required", .{});
    if (a.chain) for (a.layers[1..], a.layers[0 .. a.layers.len - 1]) |l, prev| if (l != prev + 1)
        return refuse(why, error.BadOption, "--chain: layers {d} and {d} are not consecutive", .{ prev, l });
    return a;
}

/// Ascending distinct decoder layers, comma separated.
fn layerList(v: []const u8, out: *[wt.layers_n]usize, why: ?*Why) ![]const usize {
    var n: usize = 0;
    var it = std.mem.splitScalar(u8, v, ',');
    while (it.next()) |p| {
        const l = std.fmt.parseInt(usize, p, 10) catch return refuse(why, error.BadOption, "--layers {s}: not a layer", .{p});
        if (l >= wt.layers_n) return refuse(why, error.BadOption, "--layers {d}: past the model's {d} layers", .{ l, wt.layers_n });
        if (n > 0 and l <= out[n - 1]) return refuse(why, error.BadOption, "--layers {s}: not ascending and distinct", .{v});
        out[n] = l;
        n += 1;
    }
    return out[0..n];
}

/// What a run loads beside its layers: the embedding (layer 0, when the file holds it) and the n-gram table.
pub const Needs = struct { embed: bool, ngram: bool };

/// `set`: the folder's layer set (null: complete); `table_file`: the n-gram table comes from its own file.
pub fn admit(set: ?core.fitq.Partial, a: Args, table_file: bool, why: ?*Why) !Needs {
    if (set) |p| for (a.layers) |l| if (!p.has(l)) return refuse(why, error.LayerNotInFile, "layer {d}: not in the file's layer set", .{l});
    const ends = if (set) |p| p.ends else true;
    const ngram = a.has(wt.ple_layer);
    if (ngram and !ends and !table_file) return refuse(why, error.NgramTableMissing, "layer {d}: its n-gram table is not in a layer-set file without its ends", .{wt.ple_layer});
    return .{ .embed = a.has(0) and ends, .ngram = ngram };
}

/// A layer's streams in a reference file: one layer's input or output.
pub const Side = struct { layer: usize, out: bool };

/// Where layer `l`'s input and expected output come from, `have[i]`: a reference of layer i exists.
pub const Sources = struct {
    in: ?Side,
    out: ?Side,
    /// The router's picks are in layer l's own file.
    router: bool,
};

pub fn sources(l: usize, have: []const bool) Sources {
    const own = l < have.len and have[l];
    const in: ?Side = if (own) .{ .layer = l, .out = false } else if (l > 0 and l - 1 < have.len and have[l - 1]) .{ .layer = l - 1, .out = true } else null;
    const out: ?Side = if (own) .{ .layer = l, .out = true } else if (l + 1 < have.len and have[l + 1]) .{ .layer = l + 1, .out = false } else null;
    return .{ .in = in, .out = out, .router = own };
}

const testing = std.testing;

test "FITQ layer check: options parse with their defaults, and every bad one is refused naming it" {
    var buf: [wt.layers_n]usize = undefined;
    const base = [_][]const u8{ "--model", "m", "--refs", "r", "--tag", "t", "--out", "o.safetensors" };
    const a = try parse(&base, &buf, null);
    try testing.expectEqualSlices(usize, &.{ 0, 1, 2, 3 }, a.layers);
    try testing.expect(a.prompt and a.decode and !a.chain and a.rows == null and a.json == null);
    const more = base ++ [_][]const u8{ "--layers", "1,2", "--rows", "1", "--tokens", "16", "--chain", "--paths", "decode", "--json", "s.json" };
    const b = try parse(&more, &buf, null);
    try testing.expectEqualSlices(usize, &.{ 1, 2 }, b.layers);
    try testing.expect(b.chain and !b.prompt and b.decode and b.rows.? == 1 and b.tokens.? == 16);
    try testing.expectEqualStrings("s.json", b.json.?);
    const bad = [_]struct { argv: []const []const u8, why: []const u8 }{
        .{ .argv = &.{ "--model", "m" }, .why = "--model, --refs, --tag and --out are required" },
        .{ .argv = &(base ++ [_][]const u8{"--rows"}), .why = "--rows: missing its value" },
        .{ .argv = &(base ++ [_][]const u8{ "--rows", "0" }), .why = "--rows: zero" },
        .{ .argv = &(base ++ [_][]const u8{ "--tokens", "x" }), .why = "--tokens x: not a count" },
        .{ .argv = &(base ++ [_][]const u8{ "--layers", "48" }), .why = "--layers 48: past the model's 48 layers" },
        .{ .argv = &(base ++ [_][]const u8{ "--layers", "3,1" }), .why = "--layers 3,1: not ascending and distinct" },
        .{ .argv = &(base ++ [_][]const u8{ "--layers", "1,1" }), .why = "--layers 1,1: not ascending and distinct" },
        .{ .argv = &(base ++ [_][]const u8{ "--layers", "0,1,3", "--chain" }), .why = "--chain: layers 1 and 3 are not consecutive" },
        .{ .argv = &(base ++ [_][]const u8{ "--paths", "both" }), .why = "--paths both: not prompt or decode" },
        .{ .argv = &(base ++ [_][]const u8{ "--frob", "1" }), .why = "--frob: unknown option" },
    };
    for (bad) |c| {
        var why: Why = .{};
        try testing.expectError(error.BadOption, parse(c.argv, &buf, &why));
        try testing.expectEqualStrings(c.why, why.text());
    }
}

test "FITQ layer check: a layer outside the file's set, or the n-gram layer without the table, is refused" {
    var buf: [wt.layers_n]usize = undefined;
    const argv = [_][]const u8{ "--model", "m", "--refs", "r", "--tag", "t", "--out", "o" };
    const a = try parse(&argv, &buf, null);
    const ends: core.fitq.Partial = .{ .layers = &.{ 0, 1, 2, 3, 47 }, .ends = true };
    try testing.expectEqual(Needs{ .embed = true, .ngram = true }, try admit(ends, a, false, null));
    try testing.expectEqual(Needs{ .embed = true, .ngram = true }, try admit(null, a, false, null));
    var why: Why = .{};
    const bare: core.fitq.Partial = .{ .layers = &.{ 0, 1, 2, 3 }, .ends = false };
    try testing.expectError(error.NgramTableMissing, admit(bare, a, false, &why));
    try testing.expectEqualStrings("layer 1: its n-gram table is not in a layer-set file without its ends", why.text());
    try testing.expectEqual(Needs{ .embed = false, .ngram = true }, try admit(bare, a, true, null));
    const few: core.fitq.Partial = .{ .layers = &.{ 0, 1, 3 }, .ends = true };
    try testing.expectError(error.LayerNotInFile, admit(few, a, false, &why));
    try testing.expectEqualStrings("layer 2: not in the file's layer set", why.text());
    var one: [wt.layers_n]usize = undefined;
    const b = try parse(&(argv ++ [_][]const u8{ "--layers", "3" }), &one, null);
    try testing.expectEqual(Needs{ .embed = false, .ngram = false }, try admit(few, b, false, null));
}

test "FITQ layer check: a layer's input and expected output come from its own file, else its neighbours'" {
    const have = [_]bool{ true, true, false, true };
    const s0 = sources(0, &have);
    try testing.expectEqual(Side{ .layer = 0, .out = false }, s0.in.?);
    try testing.expectEqual(Side{ .layer = 0, .out = true }, s0.out.?);
    const s2 = sources(2, &have);
    try testing.expectEqual(Side{ .layer = 1, .out = true }, s2.in.?);
    try testing.expectEqual(Side{ .layer = 3, .out = false }, s2.out.?);
    try testing.expect(!s2.router and s0.router);
    const s4 = sources(4, &have);
    try testing.expectEqual(Side{ .layer = 3, .out = true }, s4.in.?);
    try testing.expect(s4.out == null);
    try testing.expect(sources(6, &have).in == null);
    // layer 2's own file, when the references hold one, wins over L1's output and L3's input
    const all = [_]bool{ true, true, true, true };
    const own2 = sources(2, &all);
    try testing.expectEqual(Side{ .layer = 2, .out = false }, own2.in.?);
    try testing.expectEqual(Side{ .layer = 2, .out = true }, own2.out.?);
    try testing.expect(own2.router);
}
