//! Flash Next on Metal from a FITQ file: which records the Mac kernels read, where each one lives in unified memory
const std = @import("std");
const memory = @import("flashnext_memory");
const node = @import("../../cluster/node.zig");

const GiB: u64 = 1 << 30;

/// A FITQ prompt chunk's own scratch at `rows` rows (fitq_prompt.zig: the dense matrices' Seam.Many for 4 x rows
pub fn promptScratch(rows: u64) u64 {
    const D: u64 = 2560;
    const W: u64 = 4 * D;
    const I: u64 = 640;
    const n = 4 * rows; // dense producer rows
    const many = [_]u64{ 16, n * 12, 16, n * 4, n * 4, n * 4, @max(n * D, rows * W), n * 4, n * 4, rows * 16 * (2 + 160) };
    const p = rows * 10; // routed pairs
    const work = [_]u64{ p * 12, 16, p * 4, p * 4, rows * D, rows * 4, rows * 4, p * D, p * 4, p * 4, p * 2 * I * 2, p * I * 2, p * I, p * 4, p * 4, p * 4 };
    var total: u64 = 0;
    for (many) |x| total += x + 256;
    for (work) |x| total += x + 256;
    return total;
}

/// Where a record's bytes live once loaded.
pub const Home = enum {
    /// routed experts (`.mlp.experts.`), GPU-wired in their layer's arena
    experts,
    /// every other decoder-layer record (attention, DeltaNet, shared expert, read-outs, norms, signs), GPU-wired
    dense,
    /// embedding, lm_head, the final mixer and norm, their signs: GPU-wired
    ends,
    /// the drafting (MTP) layer and its signs: GPU-wired when drafting is on, else never read
    draft,
    /// the vision tower: GPU-wired
    vision,
    /// the n-gram table's rows: pageable (the file's map) or SSD, never wired
    table,
    /// the n-gram table's hash constants: host memory, read by the CPU's row lookup
    host,

    pub fn wired(h: Home) bool {
        return switch (h) {
            .experts, .dense, .ends, .draft, .vision => true,
            .table, .host => false,
        };
    }
};

pub const homes = std.enums.values(Home);

/// `r`: a FITQ record (*const fitq.Record) of the engine's or the core module's reader: the same fields either way.
pub fn homeOf(r: anytype) Home {
    const n = r.name;
    if (std.mem.indexOf(u8, n, ".ple_embedding.ngram_embedding.") != null and r.kind == .int8row) return .table;
    if (std.mem.indexOf(u8, n, ".ple_embedding.ngram_heads_") != null) return .host;
    if (std.mem.startsWith(u8, n, "model.visual.") or std.mem.startsWith(u8, n, "vision_tower.")) return .vision;
    if (std.mem.startsWith(u8, n, "mtp.") or std.mem.startsWith(u8, n, "language_model.mtp.") or std.mem.startsWith(u8, n, "MTP.")) return .draft;
    if (r.layer >= 0) return if (std.mem.indexOf(u8, n, ".mlp.experts.") != null) .experts else .dense;
    return .ends;
}

/// The FITQ 1.0 packed code types the Mac decoders read (fitq_decode.h).
pub const mac_codes = [_][]const u8{ "t2", "t2p5", "t3", "t3p5", "t4", "t5", "t6" };

/// Canonical display names for the Mac FITQ 1.0 packed codes.
pub const mac_names = [_][]const u8{ "t2", "t2p5", "t3", "t3p5", "t4", "t5", "t6" };

/// The slot of `r`'s code type in mac_codes, or null (a code with no Mac decoder).
fn codeIndex(r: anytype) ?usize {
    for (mac_codes, 0..) |name, i| if (std.mem.eql(u8, name, @tagName(r.code.?))) return i;
    return null;
}

/// Why the Mac engine cannot read `r`, or null when a Metal kernel (or the CPU row lookup) reads it.
pub fn refusalOf(r: anytype) ?[]const u8 {
    if (std.mem.indexOf(u8, r.name, ".ple_embedding.ngram_embedding.") != null and r.kind != .int8row) return "an n-gram table other than int8row has no Mac kernel yet";
    if (std.mem.eql(u8, r.name, "model.language_model.embed_tokens.weight") and r.kind != .int8row and r.kind != .exact) return "an embedding other than int8row / exact BF16 has no Mac kernel yet";
    return switch (r.kind) {
        .@"packed" => if (codeIndex(r) == null) "a code type with no Mac decoder" else null,
        .packedrow => "packedrow has no Mac kernel",
        .plain8, .int8row, .exact, .signs => null,
    };
}

/// The record's bytes as stored (the sum of its parts).
pub fn storedBytes(r: anytype) u64 {
    var total: u64 = 0;
    for (r.refs) |p| total += p.nbytes;
    return total;
}

/// Each part starts at a multiple of this inside its arena (Metal's strictest buffer-offset rule is 256 on M1-M5).
pub const part_align: u64 = 256;
/// Arenas are whole pages, so each is one page-aligned shared MTLBuffer.
pub const page: u64 = 16 << 10;

pub fn packedBytes(r: anytype) u64 {
    var total: u64 = 0;
    for (r.refs) |p| total += std.mem.alignForward(u64, p.nbytes, part_align);
    return total;
}

/// One GPU-wired buffer: a decoder layer (key = layer), the ends (-1), the drafting layer (-2) or vision (-3).
pub const Arena = struct {
    key: i64,
    records: u32 = 0,
    stored: u64 = 0,
    /// bytes with every part 256-aligned, rounded up to whole 16 KiB pages
    bytes: u64 = 0,

    pub fn label(a: Arena, buf: []u8) []const u8 {
        return switch (a.key) {
            -1 => "ends",
            -2 => "draft",
            -3 => "vision",
            else => std.fmt.bufPrint(buf, "layer {d}", .{a.key}) catch "layer",
        };
    }
};

fn arenaKey(r: anytype, home: Home) ?i64 {
    return switch (home) {
        .experts, .dense => r.layer,
        .ends => -1,
        .draft => -2,
        .vision => -3,
        .table, .host => null,
    };
}

/// Attention memory (KV) on Metal: TensorFold's bf16 rows, or the 8-bit rows of decision 3.
pub const Kv = enum { bf16, int8 };
/// Where the n-gram table's rows are read from: `ram` the file's map, counted in RAM; `ssd` uncached reads into a
pub const TablePlace = enum { ram, ssd, paged };

/// Flash Next's attention-memory bytes per token per attention layer (12 trunk + the drafting layer = 13): bf16 is
pub const kv_row_bf16: u64 = 2304 + 64;
pub const kv_row_int8: u64 = 2 * 2 * 256 + 2 * 2 * 4 + 256 + 64;
pub const kv_layers: u64 = 13;

/// The slice check's largest prompt chunk (its 1,024-row reference chunk).
pub const SLICE_ROWS = 1024;

pub const Options = struct {
    /// tokens of attention memory in total (the rule file: 1M on the 128 GB Mac)
    context: usize = 4 * memory.trained,
    kv: Kv = .bf16,
    table: TablePlace = .ram,
    drafting: bool = true,
    /// draft-vocabulary rows of the head gathered at load (draft_vocab_default.txt's 79,591 ids)
    draft_rows: u64 = 79591,
    /// physical RAM: a "128 GB" Mac reports 128 GiB (hw.memsize 137,438,953,472)
    ram: u64 = 128 * GiB,
    /// macOS, the window server and apps (DESIGN.md §4.6)
    os_reserve: u64 = 7 * GiB + GiB / 2,
    /// iogpu.wired_limit_mb (0: macOS's default GPU limit for `ram`)
    wired_limit_mb: u64 = 0,
    /// FLASHNEXT_LOAD_LIMIT_GB as the engine reads it (null: its 70 % policy)
    load_limit_gb: ?[]const u8 = null,
    /// staging rows for the table on SSD: one prompt window's rows (8,192 tokens x 16 heads x 160 B)
    ssd_staging: u64 = 8192 * 16 * 160,
    /// the slice check's load (tf-mac-fitq-slice): one prompt plane and prompt scratch of SLICE_ROWS rows
    slice: bool = false,
};

pub const Refused = struct { name: []const u8, why: []const u8 };

pub const Plan = struct {
    records: usize = 0,
    /// stored bytes by home
    stored: [homes.len]u64 = @splat(0),
    /// arena bytes by home (parts aligned; pages are per arena)
    placed: [homes.len]u64 = @splat(0),
    /// stored bytes by storage kind: one slot per Mac code, then plain8, int8row, exact, signs, other
    by_kind: [mac_codes.len + 5]u64 = @splat(0),
    arenas: []Arena = &.{},
    largest_arena: u64 = 0,
    refused: []Refused = &.{},
    /// the head's draft-vocabulary rows as bytes, gathered into their own buffer at load (0: drafting off)
    draft_head: u64 = 0,
    /// the wired weights: every wired arena (the draft arena only when drafting) and the draft head
    weights: u64 = 0,
    kv: u64 = 0,
    /// load_memory's other long-lived buffers: prompt planes, states, selectors, keepalive and its runtime reserve
    runtime: u64 = 0,
    wired: u64 = 0,
    /// the table held in RAM outside the wired set (pageable), or its SSD staging buffer (nothing for `paged`)
    table_ram: u64 = 0,
    table_ssd: u64 = 0,
    host: u64 = 0,
    ram_total: u64 = 0,
    gpu_limit: u64 = 0,
    load_ceiling: u64 = 0,
    fits_gpu: bool = false,
    fits_load: bool = false,
    fits_ram: bool = false,

    pub fn ok(p: *const Plan) bool {
        return p.refused.len == 0 and p.fits_gpu and p.fits_load and p.fits_ram;
    }
};

pub const kind_labels = blk: {
    var names: [mac_codes.len + 5][]const u8 = undefined;
    for (mac_names, 0..) |c, i| names[i] = c;
    names[mac_codes.len..].* = .{ "plain8", "int8row", "exact", "signs", "other" };
    break :blk names;
};

fn kindSlot(r: anytype) usize {
    return switch (r.kind) {
        .@"packed" => codeIndex(r) orelse mac_codes.len + 4,
        .plain8 => mac_codes.len,
        .int8row => mac_codes.len + 1,
        .exact => mac_codes.len + 2,
        .signs => mac_codes.len + 3,
        .packedrow => mac_codes.len + 4,
    };
}

/// Bytes of one gathered draft-vocabulary row of the head: its K values, one byte each (a packed head is
fn draftRow(r: anytype) u64 {
    for (r.refs) |p| if (std.mem.eql(u8, p.name, "s_row")) return r.shape[1] + p.nbytes / r.shape[0];
    return 0;
}

fn byKey(_: void, x: Arena, y: Arena) bool {
    const kx = if (x.key < 0) std.math.maxInt(i64) + x.key else x.key;
    const ky = if (y.key < 0) std.math.maxInt(i64) + y.key else y.key;
    return kx < ky;
}

/// The placement of `records` (a whole file or plan) under `opt`, its lists in `a`. `records`: a slice of FITQ
pub fn plan(a: std.mem.Allocator, records: anytype, opt: Options) !Plan {
    var p: Plan = .{ .records = records.len };
    var arenas: std.AutoArrayHashMapUnmanaged(i64, Arena) = .empty;
    var refused: std.ArrayList(Refused) = .empty;
    var head_row: u64 = 0;
    for (records) |*r| {
        if (refusalOf(r)) |why| try refused.append(a, .{ .name = r.name, .why = why });
        const home = homeOf(r);
        const stored = storedBytes(r);
        p.stored[@intFromEnum(home)] += stored;
        p.by_kind[kindSlot(r)] += stored;
        if (std.mem.eql(u8, r.name, "lm_head.weight") and r.shape[0] > 0 and refusalOf(r) == null) head_row = draftRow(r);
        const key = arenaKey(r, home) orelse continue;
        const slot = try arenas.getOrPut(a, key);
        if (!slot.found_existing) slot.value_ptr.* = .{ .key = key };
        slot.value_ptr.records += 1;
        slot.value_ptr.stored += stored;
        slot.value_ptr.bytes += packedBytes(r);
        p.placed[@intFromEnum(home)] += packedBytes(r);
    }
    p.arenas = arenas.values();
    std.mem.sort(Arena, p.arenas, {}, byKey);
    for (p.arenas) |*ar| {
        ar.bytes = std.mem.alignForward(u64, ar.bytes, page);
        p.largest_arena = @max(p.largest_arena, ar.bytes);
        if (ar.key == -2 and !opt.drafting) continue;
        p.weights += ar.bytes;
    }
    p.refused = refused.items;
    if (opt.drafting) p.draft_head = std.mem.alignForward(u64, opt.draft_rows * head_row, page);
    p.weights += p.draft_head;

    const base = if (opt.slice) try memory.planRows(p.weights, opt.context, 1, SLICE_ROWS) else try memory.planFor(p.weights, opt.context, true);
    p.kv = kv_layers * @as(u64, opt.context) * switch (opt.kv) {
        .bf16 => kv_row_bf16,
        .int8 => kv_row_int8,
    };
    std.debug.assert(opt.kv == .int8 or p.kv == base.attention);
    p.runtime = try base.total() - base.weights - base.attention + if (opt.slice) promptScratch(SLICE_ROWS) else promptScratch(memory.prompt.PMAX);
    p.wired = p.weights + p.kv + p.runtime;
    const table = p.stored[@intFromEnum(Home.table)];
    switch (opt.table) {
        .ram => p.table_ram = table,
        .ssd => {
            p.table_ssd = table;
            p.table_ram = opt.ssd_staging;
        },
        .paged => p.table_ssd = table,
    }
    p.host = p.stored[@intFromEnum(Home.host)];
    p.ram_total = p.wired + p.table_ram + p.host + opt.os_reserve;
    p.gpu_limit = node.gpuLimitFor(opt.ram, opt.wired_limit_mb);
    p.load_ceiling = try memory.ceiling(opt.ram, p.gpu_limit, opt.load_limit_gb);
    p.fits_gpu = p.wired <= p.gpu_limit;
    p.fits_load = p.wired <= p.load_ceiling;
    p.fits_ram = p.ram_total <= opt.ram;
    return p;
}

fn gib(n: u64) f64 {
    return @as(f64, @floatFromInt(n)) / GiB;
}

/// The plan as text: totals by home and kind, the arenas, the memory sum and its three limits, any refusals.
pub fn report(p: *const Plan, opt: Options, out: *std.Io.Writer) !void {
    try out.print("records: {d}\n", .{p.records});
    for (homes) |h| {
        const i = @intFromEnum(h);
        try out.print("home {s:<8} stored {d:>15} B ({d:7.2} GiB)  placed {d:>15} B  {s}\n", .{ @tagName(h), p.stored[i], gib(p.stored[i]), p.placed[i], if (h.wired()) "wired" else "not wired" });
    }
    for (kind_labels, p.by_kind) |label, bytes| if (bytes > 0)
        try out.print("kind {s:<15} {d:>15} B ({d:7.2} GiB)\n", .{ label, bytes, gib(bytes) });
    var buf: [32]u8 = undefined;
    for (p.arenas) |ar| try out.print("arena {s:<9} {d:>6} records {d:>13} B stored {d:>13} B placed\n", .{ ar.label(&buf), ar.records, ar.stored, ar.bytes });
    try out.print("largest arena: {d} B ({d:.2} GiB)\n", .{ p.largest_arena, gib(p.largest_arena) });
    try out.print("drafting {s}: draft head {d} B ({d} rows)\n", .{ if (opt.drafting) "on" else "off", p.draft_head, if (opt.drafting) opt.draft_rows else 0 });
    try out.print("wired weights {d:.2} GiB + KV ({s}, {d} tokens) {d:.2} GiB + runtime {d:.2} GiB = wired {d:.2} GiB\n", .{ gib(p.weights), @tagName(opt.kv), opt.context, gib(p.kv), gib(p.runtime), gib(p.wired) });
    try out.print("n-gram table on {s}: {d:.2} GiB in RAM, {d:.2} GiB read from SSD; host constants {d} B\n", .{ @tagName(opt.table), gib(p.table_ram), gib(p.table_ssd), p.host });
    try out.print("RAM: wired + table + host + OS reserve {d:.2} = {d:.2} GiB of {d:.2} GiB: {s}\n", .{ gib(opt.os_reserve), gib(p.ram_total), gib(opt.ram), if (p.fits_ram) "fits" else "SHORT" });
    try out.print("GPU limit {d:.2} GiB (wired_limit_mb {d}): {s}\n", .{ gib(p.gpu_limit), opt.wired_limit_mb, if (p.fits_gpu) "fits" else "SHORT" });
    try out.print("load ceiling {d:.2} GiB (FLASHNEXT_LOAD_LIMIT_GB {s}): {s}\n", .{ gib(p.load_ceiling), opt.load_limit_gb orelse "unset: 70 %", if (p.fits_load) "fits" else "SHORT" });
    for (p.refused, 0..) |r, i| {
        if (i == 8) {
            try out.print("... {d} more refused\n", .{p.refused.len - 8});
            break;
        }
        try out.print("REFUSED {s}: {s}\n", .{ r.name, r.why });
    }
    try out.print("{s}: {d} refused records\n", .{ if (p.ok()) "PLACED" else "NOT PLACED", p.refused.len });
}

/// One JSON object of the plan's numbers, for scripts (engine/mac/check_place.py checks them against the header).
pub fn json(p: *const Plan, opt: Options, out: *std.Io.Writer) !void {
    try out.print("{{\"records\":{d},\"stored\":{{", .{p.records});
    for (homes, 0..) |h, i| try out.print("{s}\"{s}\":{d}", .{ if (i > 0) "," else "", @tagName(h), p.stored[i] });
    try out.writeAll("},\"placed\":{");
    for (homes, 0..) |h, i| try out.print("{s}\"{s}\":{d}", .{ if (i > 0) "," else "", @tagName(h), p.placed[i] });
    try out.writeAll("},\"by_kind\":{");
    for (kind_labels, p.by_kind, 0..) |label, bytes, i| try out.print("{s}\"{s}\":{d}", .{ if (i > 0) "," else "", label, bytes });
    try out.print("}},\"arenas\":{d},\"largest_arena\":{d},\"draft_head\":{d},\"weights\":{d},\"kv\":{d},\"runtime\":{d},\"wired\":{d},\"table_ram\":{d},\"table_ssd\":{d},\"host\":{d},\"ram_total\":{d},\"ram\":{d},\"gpu_limit\":{d},\"load_ceiling\":{d},\"refused\":{d},\"context\":{d},\"kv_kind\":\"{s}\",\"table\":\"{s}\",\"drafting\":{},\"fits_gpu\":{},\"fits_load\":{},\"fits_ram\":{}}}\n", .{ p.arenas.len, p.largest_arena, p.draft_head, p.weights, p.kv, p.runtime, p.wired, p.table_ram, p.table_ssd, p.host, p.ram_total, opt.ram, p.gpu_limit, p.load_ceiling, p.refused.len, opt.context, @tagName(opt.kv), @tagName(opt.table), opt.drafting, p.fits_gpu, p.fits_load, p.fits_ram });
}

test {
    _ = @import("metal_fitq_place_test.zig");
}
