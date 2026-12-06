//! `tf-mac-fitq-place`: where Flash Next on Metal puts a FITQ file's records, and whether the load fits a Mac. Exit
const std = @import("std");
const core = @import("core");
const lib = @import("flashnext_mac_place.zig");
// `core` is this module itself (zig/build/mac_fitq_place.zig): the core files its files name
pub const fitq = lib.fitq;
pub const safetensors = lib.safetensors;
const place = lib.place;

const usage =
    \\usage: tf-mac-fitq-place INPUT [--context N] [--kv bf16|int8] [--table ram|ssd|paged] [--drafting on|off]
    \\                         [--draft-rows N] [--ram-gib G] [--wired-limit-mb M] [--load-limit-gb X] [--json]
    \\  INPUT            a model.fitq or its folder (the header alone is read, with every header check), or a
    \\                   converter's planned JSON `tensors` map (parts optional: SPEC §5 sizes)
    \\  --context        tokens of attention memory in total (default 1048576)
    \\  --kv             attention memory rows: bf16 (TensorFold today) or int8 (decision 3)
    \\  --table          the n-gram table's rows from RAM (pageable, not wired), SSD (uncached reads) or paged (the
    \\                   file's map in the page cache, not counted) (default ram)
    \\  --drafting       load the drafting layer and gather the draft head (default on)
    \\  --ram-gib        the Mac's physical RAM in GiB (default 128)
    \\  --wired-limit-mb iogpu.wired_limit_mb (default 0: macOS's own GPU limit)
    \\  --load-limit-gb  FLASHNEXT_LOAD_LIMIT_GB as the engine reads it (default: unset, 70 % of RAM)
    \\  --json           one JSON object instead of the text report
    \\  --load           a FITQ file: also load it into host memory (every payload check) and check every copy
    \\Every input is also walked as the Metal loader builds it (fitq_admit: lanes, experts, embedding, head, table,
    \\drafting layer): ADMITTED, or REFUSED with the record and why (exit 1).
    \\
;

fn fail(io: std.Io, comptime fmt: []const u8, args: anytype) u8 {
    var buf: [1024]u8 = undefined;
    const text = std.fmt.bufPrint(&buf, fmt, args) catch fmt;
    std.Io.File.stderr().writeStreamingAll(io, text) catch {};
    return 2;
}

fn isFitq(io: std.Io, path: []const u8) bool {
    var dir = std.Io.Dir.cwd().openDir(io, path, .{}) catch {
        var file = std.Io.Dir.cwd().openFile(io, path, .{}) catch return false;
        defer file.close(io);
        var magic: [4]u8 = undefined;
        const got = file.readPositionalAll(io, &magic, 0) catch return false;
        return got == 4 and std.mem.eql(u8, &magic, core.fitq.format_magic);
    };
    dir.close(io);
    return true;
}

pub fn main(init: std.process.Init) !u8 {
    const io = init.io;
    var arena_state: std.heap.ArenaAllocator = .init(init.gpa);
    defer arena_state.deinit();
    const a = arena_state.allocator();
    const args = try init.minimal.args.toSlice(a);
    var opt: place.Options = .{};
    var as_json = false;
    var input: ?[]const u8 = null;
    var i: usize = 1;
    var load_check = false;
    while (i < args.len) : (i += 1) {
        const arg = args[i];
        const value = if (i + 1 < args.len) args[i + 1] else null;
        if (std.mem.eql(u8, arg, "--json")) {
            as_json = true;
            continue;
        }
        if (std.mem.eql(u8, arg, "--load")) {
            load_check = true;
            continue;
        }
        if (std.mem.startsWith(u8, arg, "--")) {
            const v = value orelse return fail(io, "{s}: missing value\n" ++ usage, .{arg});
            i += 1;
            if (std.mem.eql(u8, arg, "--context")) {
                opt.context = std.fmt.parseInt(usize, v, 10) catch return fail(io, "--context: {s}\n", .{v});
            } else if (std.mem.eql(u8, arg, "--kv")) {
                opt.kv = std.meta.stringToEnum(place.Kv, v) orelse return fail(io, "--kv: {s}\n", .{v});
            } else if (std.mem.eql(u8, arg, "--table")) {
                opt.table = std.meta.stringToEnum(place.TablePlace, v) orelse return fail(io, "--table: {s}\n", .{v});
            } else if (std.mem.eql(u8, arg, "--drafting")) {
                if (!std.mem.eql(u8, v, "on") and !std.mem.eql(u8, v, "off")) return fail(io, "--drafting: {s}\n", .{v});
                opt.drafting = std.mem.eql(u8, v, "on");
            } else if (std.mem.eql(u8, arg, "--draft-rows")) {
                opt.draft_rows = std.fmt.parseInt(u64, v, 10) catch return fail(io, "--draft-rows: {s}\n", .{v});
            } else if (std.mem.eql(u8, arg, "--ram-gib")) {
                opt.ram = (std.fmt.parseInt(u64, v, 10) catch return fail(io, "--ram-gib: {s}\n", .{v})) << 30;
            } else if (std.mem.eql(u8, arg, "--wired-limit-mb")) {
                opt.wired_limit_mb = std.fmt.parseInt(u64, v, 10) catch return fail(io, "--wired-limit-mb: {s}\n", .{v});
            } else if (std.mem.eql(u8, arg, "--load-limit-gb")) {
                opt.load_limit_gb = v;
            } else return fail(io, "unknown option {s}\n" ++ usage, .{arg});
            continue;
        }
        if (input != null) return fail(io, usage, .{});
        input = arg;
    }
    const path = input orelse return fail(io, usage, .{});

    var buf: [4096]u8 = undefined;
    var stdout = std.Io.File.stdout().writerStreaming(io, &buf);
    const out = &stdout.interface;
    var records: []const core.fitq.Record = undefined;
    var skipped: []const core.fitq.Skipped = &.{};
    var partial: ?core.fitq.Partial = null;
    if (isFitq(io, path)) {
        var why: core.fitq.Why = .{};
        const h = core.fitq.Header.read(a, io, path, &why) catch |err| return fail(io, "{s}: {t}: {s}\n", .{ path, err, why.text() });
        records = h.head.records;
        skipped = h.head.skipped;
        partial = h.partial;
        if (!as_json) try out.print("{s}: FITQ snapshot {s}, weights_sha256 {x}, header {d} B, file {d} B, header checks passed; {d} records skipped by the reader\n", .{ path, h.head.snapshot orelse "(none)", &h.weights_sha256, h.head.data, h.file_bytes, skipped.len });
    } else {
        const text = std.Io.Dir.cwd().readFileAlloc(io, path, a, .unlimited) catch |err| return fail(io, "{s}: {t}\n", .{ path, err });
        var errs: std.Io.Writer.Allocating = .init(a);
        const m = fitq_map.read(a, text, &errs.writer) catch return fail(io, "{s}: {s}", .{ path, errs.written() });
        records = m.records;
        skipped = m.skipped;
        partial = m.partial;
        if (!as_json) try out.print("{s}: planned map, {d} records (sizes from parts or SPEC §5), {d} skipped by the reader\n", .{ path, records.len, skipped.len });
    }
    for (skipped) |s| if (!as_json) try out.print("skipped (refused if the loader needs it): {s}\n", .{s.why});
    if (partial) |p| if (!as_json) try out.print("layer set: layers {any}{s}; totals cover these records only\n", .{ p.layers, if (p.ends) " and the ends" else "" });
    const p = try place.plan(a, records, opt);
    if (as_json) try place.json(&p, opt, out) else try place.report(&p, opt, out);
    // the Metal loader's build, walked on the header (a layer-set file: its layers only)
    const adm = try lib.admit.model(a, records, skipped, partial != null, opt.drafting);
    if (!as_json) {
        if (adm.refusal) |why| {
            try out.print("REFUSED by the Metal loader's rules: {s}: {s}\n", .{ why.name, why.why });
        } else try out.print("ADMITTED by the Metal loader's rules: {d} records walked, {d} lane members coded and {d} exact, {d} routed-expert layer sides mixing codes\n", .{ adm.records, adm.coded, adm.exact, adm.mixed_sides });
    }
    if (load_check and p.ok() and adm.refusal == null) {
        // the whole load into host memory, every FITQ payload check first, then every copy checked against the file
        const l = try lib.load.HostLoad.open(init.gpa, io, .{ .gpa = init.gpa }, path, opt, .{}, out);
        defer l.close(init.gpa, io);
        const checked = try lib.load.verify(l, 64);
        try out.print("LOADED (host device): {d} records byte-equal in {d} arenas, draft head {d} rows, {d} table shards x 64 rows map = SSD\n", .{ checked, l.plan.arenas.len, l.draft_ids.len, l.table.len });
    }
    try out.flush();
    return if (p.ok() and adm.refusal == null) 0 else 1;
}

const fitq_map = lib.map;
