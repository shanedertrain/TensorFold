//! Flash Next on Metal from a FITQ folder: the engine's load with fitq_build.zig in place of the MLX packs.
const std = @import("std");
const Io = std.Io;
const Allocator = std.mem.Allocator;
const mtl = @import("metal");
const platform = @import("sys");
const fz = @import("replay.zig");
const ks = @import("kernel_sources");
const config = @import("config.zig");
const place = @import("metal_fitq_place.zig");
const fitq_build = @import("fitq_build.zig");
const Engine = @import("engine.zig").Engine;

const Run = fz.Run;
const Buf = fz.Buf;
const Model = fz.Model;
const Prompt = fz.Prompt;
const MAXR = fz.MAXR;
const D = fz.D;
const WIDE = fz.WIDE;
const VOCAB = fz.VOCAB;
const Select = fz.Select;
const GSelect = fz.GSelect;
const i32Buf = fz.i32Buf;
const f32Buf = fz.f32Buf;

/// Whether `dir` is a FITQ folder (holds model.fitq): the engine then loads it here.
pub fn present(io: Io, dir: []const u8) !bool {
    return @import("../../core/fitq.zig").present(io, dir);
}

/// The placement options this load serves: the window's capacity, the table where the window puts it (on SSD, or
fn options(window: fz.WindowSettings, ram: u64, slice: ?fitq_build.Slice) place.Options {
    const hold = platform.environment.Process.get(.{}, "TF_FLASHNEXT_PLE_HOLD") orelse "";
    var o: place.Options = .{
        .context = window.capacity,
        .kv = .bf16,
        .table = if (window.ple_on_ssd) .ssd else if (std.mem.eql(u8, hold, "mapped")) .paged else .ram,
        .drafting = if (slice) |s| s.drafting else true,
        .ram = ram,
        .load_limit_gb = if (platform.c.getenv("FLASHNEXT_LOAD_LIMIT_GB")) |v| std.mem.span(v) else null,
        .slice = slice != null,
    };
    if (slice) |s| if (s.os_reserve) |v| {
        o.os_reserve = v;
    };
    return o;
}

pub fn load(gpa: Allocator, io: Io, model_dir: []const u8, window: fz.WindowSettings) !*Engine {
    return loadWith(gpa, io, model_dir, window, null);
}

/// `load` of a layer-set file for the slice check (tf-mac-fitq-slice): the layers it holds, the others absent
pub fn loadSlice(gpa: Allocator, io: Io, model_dir: []const u8, window: fz.WindowSettings, slice: fitq_build.Slice) !*Engine {
    return loadWith(gpa, io, model_dir, window, slice);
}

fn loadWith(gpa: Allocator, io: Io, model_dir: []const u8, window: fz.WindowSettings, slice_: ?fitq_build.Slice) !*Engine {
    const slice = slice_ != null;
    try @import("env_validate.zig").startup();
    try window.validate(false);
    if (window.ssd_experts != null) return error.FitqSsdExperts; // the FITQ experts stay resident (decision 3)
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    const device = try mtl.Device.init();
    errdefer device.deinit();
    const ram = std.process.totalSystemMemory() catch return error.NoMemoryReading;
    const opt = options(window, ram, slice_);
    const e = try gpa.create(Engine);
    errdefer gpa.destroy(e);
    e.gpa = gpa;
    e.copy = true;
    e.copy_min = 3;
    e.copy_long = 6;
    e.segments = false; // one prompt object: no staggered prompt segments
    e.mark_taps = false;
    e.pair_min = 0;
    e.call_log = platform.c.getenv("FZ_CALL_LOG") != null;
    e.passed = null;
    e.handoff_ns = 0;
    e.peer_drops = .empty;
    e.peer_kept = .empty;
    e.peer_budget = 0;
    e.peer_held = 0;
    e.identity_hash = std.hash.Wyhash.hash(0x6964, model_dir);
    e.tree = null;
    e.gate = null;
    e.penalties = null;
    e.df = null;
    e.df_live = false;
    e.arena_state = std.heap.ArenaAllocator.init(gpa);
    errdefer e.arena_state.deinit();
    const arena = e.arena_state.allocator();
    const r = try arena.create(Run);
    r.* = .{ .arena = arena, .device = device, .queue = try device.queue(), .window = window, .load_limit = 0, .rotary_enabled = false };
    errdefer r.deinit();
    r.fused_xsum = true;
    r.serial = true;
    r.xnew = true;
    r.dense = true;
    r.hc_up = true;
    r.event = try r.ownResource(try device.event());
    try r.compileChecked();
    r.sel = try Select.init(r, MAXR);
    if (!std.mem.eql(u8, std.mem.span(platform.c.getenv("FZ_ATTN2") orelse @as([*:0]const u8, "on")), "off")) {
        r.attn2 = try @import("attn2.zig").init(r, "q4_attn_parts#[24, 256]");
        r.attn2_mtp = try @import("attn2.zig").init(r, "mtp:q4_attn_parts#[24, 256]");
    }
    var cfg = try config.Config.read(arena, io, model_dir);
    const ple_values = try config.pleRef(&cfg);
    const m = try arena.create(Model);
    m.* = .{ .r = r, .cap = window.capacity, .layers = undefined, .mix = undefined, .head = undefined, .embed = undefined, .ple = undefined, .t = undefined };
    const right_kn = true;
    const fx = @import("../../core/fitq_experts_metal.zig");
    const groups = fx.defaultGroups(fx.gpuCores(r.device));
    var log: Io.Writer.Allocating = .init(arena);
    const built = fitq_build.model(gpa, io, r, m, model_dir, opt, right_kn, groups, slice_, &log.writer) catch |err| {
        if (log.written().len > 0) std.log.err("flash next FITQ placement:\n{s}", .{log.written()});
        return err;
    };
    r.load_limit = built.opened.load.plan.load_ceiling;
    std.log.info("flash next FITQ: {d:.2} GiB wired of a {d:.2} GiB ceiling ({d} arenas, n-gram table on {t})", .{ gib(built.opened.load.plan.wired), gib(r.load_limit), built.opened.load.plan.arenas.len, opt.table });
    m.ple.cin = .{ .b = try r.buffer((fz.PLE_TAIL + MAXR) * WIDE * 2) };
    m.ple.eos = ple_values.eos;
    for (0..3) |k| m.ple.mult[k] = ple_values.multipliers[k];
    for (0..16) |k| {
        m.ple.sizes[k] = ple_values.sizes[k];
        m.ple.offsets[k] = ple_values.offsets[k];
    }
    m.ple.scale = null;
    m.ple.w = null;
    try temporaries(r, m, cfg.eps, 1.0 / std.math.sqrt(@as(f64, @floatFromInt(cfg.head_dim))));
    try mtpBuffers(r, m);
    try r.shapes.put(arena, "Kc_shape", (try i32Buf(r, &.{ 1, 2, @intCast(window.capacity), 256 })).b);
    try r.shapes.put(arena, "IDS_shape", (try i32Buf(r, &.{ MAXR, 1 })).b);
    e.r = r;
    e.m = m;
    e.snap_pool = .{ .load_limit = r.load_limit };
    e.pr = try arena.create(Prompt);
    // a slice load's chunks stay small (its layer-set file must fit a 16 GB Mac beside the planes)
    e.pr.* = if (slice) try @import("fitq_prompt.zig").initRows(r, r.xnew_header, m, place.SLICE_ROWS) else try Prompt.initFitq(r, r.xnew_header, m);
    e.pr2 = e.pr;
    try e.rounds();
    e.tsel = try GSelect.init(r, 0);
    e.msel = try GSelect.init(r, 0);
    return e;
}

fn gib(n: u64) f64 {
    return @as(f64, @floatFromInt(n)) / (1 << 30);
}

fn bufOf(r: *Run, n: usize) !Buf {
    return .{ .b = try r.buffer(n) };
}

/// The window's temporaries, as engine_load.zig sizes them for any checkpoint.
fn temporaries(r: *Run, m: *Model, eps: f32, attention_scale: f64) !void {
    m.t = .{
        .h = .{ try bufOf(r, MAXR * WIDE * 2), try bufOf(r, MAXR * WIDE * 2) },
        .ssp = try bufOf(r, MAXR * 10 * 4 * 4),
        .part = try bufOf(r, 10 * MAXR * 324 * 4),
        .mixed = try bufOf(r, MAXR * D * 2),
        .inj_a = try bufOf(r, MAXR * 4 * 2),
        .inj_m = try bufOf(r, MAXR * 4 * 2),
        .xs = try bufOf(r, 192 * 16 * 4),
        .p = try bufOf(r, MAXR * 16480 * 2),
        .gout = try bufOf(r, MAXR * 6144 * 2),
        .branch = try bufOf(r, MAXR * D * 2),
        .lg = try bufOf(r, MAXR * 513 * 4),
        .act = try bufOf(r, MAXR * 11 * 640 * 2),
        .pick = try bufOf(r, MAXR * 10 * 4),
        .wts = try bufOf(r, MAXR * 10 * 4),
        .ydown = try bufOf(r, MAXR * 11 * D * 2),
        .q = try bufOf(r, MAXR * 24 * 256 * 2),
        .kout = try bufOf(r, MAXR * 2 * 256 * 2),
        .iq = try bufOf(r, MAXR * 4 * 128 * 2),
        .po = try bufOf(r, MAXR * 24 * 16 * 256 * 4),
        .pm = try bufOf(r, MAXR * 24 * 16 * 2 * 4),
        .aout = try bufOf(r, MAXR * 6144 * 2),
        .emb = try bufOf(r, MAXR * D * 2),
        .kvp = try bufOf(r, MAXR * (WIDE + D) * 2),
        .gated = try bufOf(r, MAXR * WIDE * 2),
        .hout = try bufOf(r, MAXR * WIDE * 2),
        .logits = try bufOf(r, MAXR * VOCAB * 2),
        .picks = try bufOf(r, MAXR * 4),
        .rows = try i32Buf(r, &.{1}),
        .mdims = try i32Buf(r, &.{ 1, 16, 0, 0, 0, 0, 0, 0 }),
        .eps = try f32Buf(r, eps),
        .ids8 = try i32Buf(r, &(@as([MAXR]i32, @splat(0)))),
        .pos8 = try i32Buf(r, &(@as([MAXR]i32, @splat(0)))),
        .nk8 = try i32Buf(r, &(@as([MAXR]i32, @splat(0)))),
        .zero8 = try i32Buf(r, &(@as([MAXR]i32, @splat(0)))),
        .ids81 = try i32Buf(r, &(@as([MAXR]i32, @splat(0)))),
        .scale = try f32Buf(r, @floatCast(attention_scale)),
        .log2base = try fz.ropeBuf(r, 23.253496170043945, r.window.factor),
        .ple_ids = try i32Buf(r, &(@as([16 * MAXR]i32, @splat(0)))),
        .ple_meta = try bufOf(r, 39 * 8),
        .kvmeta = try i32Buf(r, &.{ 0, @intCast(r.window.capacity), 1 }),
        .vocab = try i32Buf(r, &.{VOCAB}),
    };
}

/// The drafting layer's own buffers (its weights came from fitq_build.zig), as engine_load.zig sizes them.
fn mtpBuffers(r: *Run, m: *Model) !void {
    const h = &m.mtp;
    h.keys = .{ .b = try r.buffer(2 * r.window.capacity * 256 * 2) };
    h.vals = .{ .b = try r.buffer(2 * r.window.capacity * 256 * 2) };
    h.raw = .{ .b = try r.buffer(r.window.capacity * 128 * 2) };
    h.pooled = .{ .b = try r.buffer(r.window.capacity / 4 * 128 * 2) };
    h.pooled_n = 0;
    h.pos = 0;
    h.drafted = 0;
    h.xw = null;
    h.gsel = null;
    h.h = .{ try bufOf(r, MAXR * WIDE * 2), try bufOf(r, MAXR * WIDE * 2) };
    h.emb = try bufOf(r, MAXR * D * 2);
    h.en = try bufOf(r, MAXR * D * 2);
    h.e = try bufOf(r, MAXR * D * 2);
    h.hn = try bufOf(r, MAXR * WIDE * 2);
    h.hs = try bufOf(r, MAXR * WIDE * 2);
    h.logits = try bufOf(r, h.ids_n * 2);
    h.pick = try bufOf(r, 16);
    h.md1 = try i32Buf(r, &.{ 1, 16, 0, 0, 0, 0, 0, 0 });
    for (&h.slots) |*sl| sl.* = .{
        .rows = try i32Buf(r, &.{1}),
        .md = try i32Buf(r, &.{ 1, 16, 0, 0, 0, 0, 0, 0 }),
        .md4 = try i32Buf(r, &.{ 4, 16, 0, 0, 0, 0, 0, 0 }),
        .ids8 = try i32Buf(r, &(@as([MAXR]i32, @splat(0)))),
        .pos8 = try i32Buf(r, &(@as([MAXR]i32, @splat(0)))),
        .nk8 = try i32Buf(r, &(@as([MAXR]i32, @splat(0)))),
        .kvmeta = try i32Buf(r, &.{ 0, @intCast(r.window.capacity), 1 }),
        .n_add = try i32Buf(r, &.{0}),
    };
    h.n_ids = try i32Buf(r, &.{@intCast(h.ids_n)});
}
