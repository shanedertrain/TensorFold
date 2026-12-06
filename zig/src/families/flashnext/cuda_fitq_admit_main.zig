//! `tf-fitq-admit`: FITQ admission and card cap check; exit 0 admitted, 1 refused or over the cap, 2 malformed input.
const std = @import("std");
const dry = @import("flashnext").fitq_admit;

pub const std_options: std.Options = .{ .log_level = .warn, .logFn = dry.logFn };

const usage =
    \\usage: tf-fitq-admit INPUT [--config DIR] [--layers LIST [--ends]] [--serve USERSxCONTEXT[:DRAFTING]]...
    \\                     [--fit USERS[:DRAFTING]]... [--tp2 | --ring SPLIT] [--chunk ROWS] [--card-gib GIB]
    \\                     [--card-cap GIB] [-v]
    \\  INPUT       a model.fitq (or its folder; the header alone is read) or a JSON object with a FITQ header's
    \\              `tensors` map: per tensor kind, shape, code (packed), rot_in / rot_out / sign_in (packed, plain8;
    \\              default 1, 1, null), dtype (exact; default BF16), n / block (signs); parts optional
    \\  --config    the folder of the model's config.json (the n-gram table's hash); default: INPUT's folder, if it has one
    \\  --layers    decoder layers to admit, e.g. 0-3,47 (default: the input's meta.partial, else all 48 and the ends)
    \\  --ends      with --layers: the embedding, final mixer, lm_head and MTP head too
    \\  --serve     refuse a whole file whose card-resident weights exceed the engine's room when served by USERS
    \\              streams of CONTEXT tokens with DRAFTING off, mtp or dflash2 (default off): a card's 62.70 GiB
    \\              after load less 2.0 reserve, 1.59 CUDA overhead, the load's scratch and scores, the streams'
    \\              caches and the drafting's bytes; repeatable
    \\              (default: 16x16384 and 7x40960, the scoring configuration)
    \\  --fit       also report the longest context each of USERS streams can hold with DRAFTING (a multiple of 256
    \\              tokens, at most the model's window) on the placement, by the same budget; repeatable
    \\  --tp2       the two cards of the tensor split (--tp 2): each card its experts (even ids on card 0, odd on 1),
    \\              half of the in-projections, shared-expert down and head, the rest whole, half of every stream's
    \\              caches, the drafting on both
    \\  --ring      the 2-card ring split by layers: card 1 from decoder layer SPLIT on, card 0 the rest, the ends and
    \\              the drafting
    \\  --chunk     prompt rows a pass (default 1536, TF_FLASHNEXT_CHUNK's): DFlash2's prompt taps are sized by it
    \\  --card-gib  free card VRAM after CUDA context load in GiB (default 62.70 for CMP 170HX; e.g. 23.0 on 24 GiB)
    \\  --card-cap  a fixed cap on the card-resident weights (drafting off) instead: GIB GiB, 0 for none
    \\  -v          also list each admitted group
    \\
;

fn fail(io: std.Io, comptime fmt: []const u8, args: anytype) u8 {
    var buf: [1024]u8 = undefined;
    const text = std.fmt.bufPrint(&buf, fmt, args) catch fmt;
    std.Io.File.stderr().writeStreamingAll(io, text) catch {};
    return 2;
}

fn layerList(a: std.mem.Allocator, text: []const u8) ![]usize {
    var out: std.ArrayList(usize) = .empty;
    var it = std.mem.splitScalar(u8, text, ',');
    while (it.next()) |item| {
        const dash = std.mem.indexOfScalar(u8, item, '-');
        const lo = try std.fmt.parseInt(usize, if (dash) |d| item[0..d] else item, 10);
        const hi = if (dash) |d| try std.fmt.parseInt(usize, item[d + 1 ..], 10) else lo;
        if (hi < lo) return error.InvalidCharacter;
        for (lo..hi + 1) |l| try out.append(a, l);
    }
    return out.items;
}

fn exists(io: std.Io, path: []const u8) bool {
    std.Io.Dir.cwd().access(io, path, .{}) catch return false;
    return true;
}

/// The input's JSON text: a FITQ file's header (16 + H bytes read, no payload byte) or the whole JSON file.
fn inputText(a: std.mem.Allocator, io: std.Io, path: []const u8) ![]const u8 {
    var file = try std.Io.Dir.cwd().openFile(io, path, .{});
    defer file.close(io);
    var prefix: [16]u8 = undefined;
    const got = try file.readPositionalAll(io, &prefix, 0);
    if (got == 16 and std.mem.eql(u8, prefix[0..4], "FITQ")) {
        const h = std.math.cast(usize, try dry.headerLength(&prefix)) orelse return error.FileTooBig;
        const text = try a.alloc(u8, h);
        if (try file.readPositionalAll(io, text, 16) != h) return error.EndOfStream;
        return std.mem.trimEnd(u8, text, " ");
    }
    return std.Io.Dir.cwd().readFileAlloc(io, path, a, .unlimited);
}

pub fn main(init: std.process.Init) !u8 {
    const gpa = init.gpa;
    const io = init.io;
    var arena_state: std.heap.ArenaAllocator = .init(gpa);
    defer arena_state.deinit();
    const a = arena_state.allocator();
    const argv = try init.minimal.args.toSlice(a);
    var input: ?[]const u8 = null;
    var opt: dry.Options = .{};
    var ends = false;
    var servings: std.ArrayList(dry.cap_mod.Serving) = .empty;
    var fits: std.ArrayList(dry.cap_mod.Fit) = .empty;
    var i: usize = 1;
    while (i < argv.len) : (i += 1) {
        const arg: []const u8 = argv[i];
        if (std.mem.eql(u8, arg, "--config") and i + 1 < argv.len) {
            i += 1;
            opt.config_dir = argv[i];
        } else if (std.mem.eql(u8, arg, "--layers") and i + 1 < argv.len) {
            i += 1;
            opt.layers = layerList(a, argv[i]) catch return fail(io, "--layers {s}: not a list like 0-3,47\n" ++ usage, .{argv[i]});
        } else if (std.mem.eql(u8, arg, "--ends")) {
            ends = true;
        } else if (std.mem.eql(u8, arg, "-v")) {
            opt.verbose = true;
        } else if (std.mem.eql(u8, arg, "--card-gib") and i + 1 < argv.len) {
            i += 1;
            const g = std.fmt.parseFloat(f64, argv[i]) catch return fail(io, "--card-gib {s}: not a number of GiB\n" ++ usage, .{argv[i]});
            if (!(g > 0 and g < 1 << 20)) return fail(io, "--card-gib {s}: not a positive number of GiB\n" ++ usage, .{argv[i]});
            opt.card_after_load = @intFromFloat(g * (1 << 30));
        } else if (std.mem.eql(u8, arg, "--card-cap") and i + 1 < argv.len) {
            i += 1;
            const g = std.fmt.parseFloat(f64, argv[i]) catch return fail(io, "--card-cap {s}: not a number of GiB\n" ++ usage, .{argv[i]});
            if (!(g >= 0 and g < 1 << 20)) return fail(io, "--card-cap {s}: not a number of GiB\n" ++ usage, .{argv[i]});
            opt.cap = if (g == 0) .none else .{ .fixed = @intFromFloat(g * (1 << 30)) };
        } else if (std.mem.eql(u8, arg, "--serve") and i + 1 < argv.len) {
            i += 1;
            try servings.append(a, dry.cap_mod.parseServing(argv[i]) catch return fail(io, "--serve {s}: not USERSxCONTEXT[:off|mtp|dflash2]\n" ++ usage, .{argv[i]}));
        } else if (std.mem.eql(u8, arg, "--fit") and i + 1 < argv.len) {
            i += 1;
            try fits.append(a, dry.cap_mod.parseFit(argv[i]) catch return fail(io, "--fit {s}: not USERS[:off|mtp|dflash2]\n" ++ usage, .{argv[i]}));
        } else if (std.mem.eql(u8, arg, "--tp2")) {
            if (opt.placement != .one) return fail(io, "--tp2 and --ring are two placements: give one\n" ++ usage, .{});
            opt.placement = .tp2;
        } else if (std.mem.eql(u8, arg, "--ring") and i + 1 < argv.len) {
            i += 1;
            if (opt.placement != .one) return fail(io, "--tp2 and --ring are two placements: give one\n" ++ usage, .{});
            const split = std.fmt.parseInt(usize, argv[i], 10) catch return fail(io, "--ring {s}: not a layer\n" ++ usage, .{argv[i]});
            if (split == 0 or split >= 48) return fail(io, "--ring {s}: a layer from 1 to 47\n" ++ usage, .{argv[i]});
            opt.placement = .{ .ring = split };
        } else if (std.mem.eql(u8, arg, "--chunk") and i + 1 < argv.len) {
            i += 1;
            opt.chunk = std.fmt.parseInt(usize, argv[i], 10) catch return fail(io, "--chunk {s}: not a row count\n" ++ usage, .{argv[i]});
            if (opt.chunk == 0) return fail(io, "--chunk 0: not a row count\n" ++ usage, .{});
        } else if (input == null and !std.mem.startsWith(u8, arg, "-")) {
            input = arg;
        } else return fail(io, "unknown argument {s}\n" ++ usage, .{arg});
    }
    if (ends and opt.layers == null) return fail(io, "--ends goes with --layers\n" ++ usage, .{});
    if (opt.layers != null) opt.ends = ends;
    if (servings.items.len > 0) opt.serving = servings.items;
    opt.fits = fits.items;
    var path = input orelse return fail(io, usage, .{});
    const is_dir = if (std.Io.Dir.cwd().openDir(io, path, .{})) |d| blk: {
        d.close(io);
        break :blk true;
    } else |_| false;
    const folder = if (is_dir) path else std.fs.path.dirname(path) orelse ".";
    if (is_dir) {
        path = (dry.resolveFitqInDir(a, io, path, null) catch |err| return fail(io, "{s}: {s}\n", .{ path, @errorName(err) })) orelse
            return fail(io, "{s}: no .fitq file found\n", .{path});
    }
    if (opt.config_dir == null and exists(io, try std.fs.path.join(a, &.{ folder, "config.json" }))) opt.config_dir = folder;

    const text = inputText(a, io, path) catch |err| return fail(io, "{s}: {s}\n", .{ path, @errorName(err) });
    var buf: [1 << 16]u8 = undefined;
    var stdout = std.Io.File.stdout().writer(io, &buf);
    const out = &stdout.interface;
    var store = dry.parse(gpa, text, out) catch |err| {
        try out.flush();
        return if (err == error.BadInput) 2 else err;
    };
    defer store.deinit();
    try out.print("{s}: {d} records{s}\n", .{ path, store.index.records.len, if (store.partial != null) " (a layer set: meta.partial)" else "" });
    const sum = try dry.run(gpa, io, &store, opt, out);
    try out.flush();
    return if (sum.ok()) 0 else 1;
}
