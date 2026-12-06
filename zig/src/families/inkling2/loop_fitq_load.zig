//! Contiguous GPU weight arena planner and pipelined async FITQ 1.0 loader for Inkling-2-Mini.
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const config = @import("config.zig");
const loop_fitq = @import("loop_fitq.zig");

const fq = cuda.fitq;
const fd = cuda.fitq_dense;
const Record = core.fitq.Record;
const Dense = loop_fitq.Dense;
const Embed = loop_fitq.Embed;
const Layer = loop_fitq.Layer;
const Weights = loop_fitq.Weights;

/// Exact byte sizes needed to load every Inkling-2-Mini FITQ weight into one contiguous GPU arena.
pub const ArenaPlan = struct {
    arena_bytes: usize = 0,
    stage_bytes: usize = 0,
    ones_bytes: usize = 0,
    slices: usize = 0,
};

/// 256-byte aligned arena stride for a single sub-allocation (distinct non-zero span even for 0 bytes).
pub fn alignArena(len: usize) usize {
    return std.mem.alignForward(usize, @max(len, 1), 256);
}

fn codedKind(r: *const Record) !fq.Code {
    if (r.kind == .plain8) return .plain8;
    if (r.kind != .@"packed") return error.UnexpectedTensor;
    return fq.Code.parse(@tagName(r.code orelse return error.UnexpectedTensor)) orelse error.UnexpectedTensor;
}

fn codedSource(r: *const Record) []const u8 {
    return if (r.kind == .plain8) r.parts.u8 else r.parts.streams;
}

const SizePass = struct {
    gpa: std.mem.Allocator,
    index: core.fitq.Index,
    signs: std.StringHashMapUnmanaged(void) = .empty,
    plan: ArenaPlan = .{},

    fn deinit(sp: *SizePass) void {
        sp.signs.deinit(sp.gpa);
    }

    fn take(sp: *SizePass, len: usize) !void {
        sp.plan.arena_bytes = try std.math.add(usize, sp.plan.arena_bytes, alignArena(len));
        sp.plan.slices += 1;
    }

    fn addSign(sp: *SizePass, name: []const u8) !void {
        if (sp.signs.contains(name)) return;
        const sr = try sp.index.lookup(name, null) orelse return error.MissingTensor;
        if (sr.kind != .signs) return error.UnexpectedTensor;
        try sp.take(sr.parts.bits.len);
        try sp.signs.put(sp.gpa, name, {});
    }

    fn addMatrix(sp: *SizePass, r: *const Record, n: usize, k: usize, with_vsum: bool) !void {
        const code = try codedKind(r);
        const src = codedSource(r);
        sp.plan.stage_bytes = @max(sp.plan.stage_bytes, src.len);
        try sp.take(try fq.layout(code, @intCast(n), @intCast(k)));
        try sp.take(r.parts.s_row.len);
        if (r.rot_out > 1) try sp.take(r.parts.out_signs.len);
        if (r.sign_in) |sn| try sp.addSign(sn);
        if (with_vsum and code.hasVsum()) {
            sp.plan.ones_bytes = @max(sp.plan.ones_bytes, fq.rowPitch(@intCast(k)));
            try sp.take(fq.host.rows128(@intCast(n)) * 4);
        }
    }

    fn addDense(sp: *SizePass, comptime fmt: []const u8, args: anytype, n: usize, k: usize) !void {
        var buf: [256]u8 = undefined;
        const name = try std.fmt.bufPrint(&buf, fmt, args);
        const r = try sp.index.lookup(name, null) orelse return error.MissingTensor;
        if (r.kind == .exact) {
            if (r.dtype != .bf16 or r.rank != 2 or r.shape[0] != n or r.shape[1] != k) return error.UnexpectedTensor;
            return sp.take(r.parts.data.len);
        }
        return sp.addMatrix(r, n, k, true);
    }
};

/// Pure host-side 256-byte aligned size calculation matching `load()` sub-allocation for sub-allocation.
pub fn planArena(gpa: std.mem.Allocator, index: core.fitq.Index, c: *const config.Config) !ArenaPlan {
    const t = c.text;
    const h: usize = t.hidden;
    var sp: SizePass = .{ .gpa = gpa, .index = index };
    defer sp.deinit();
    const emb = try index.lookup("model.llm.embed.weight", null) orelse return error.MissingTensor;
    switch (emb.kind) {
        .exact => try sp.take(emb.parts.data.len),
        .int8row => {
            try sp.take(emb.parts.u8.len);
            try sp.take(emb.parts.scale.len);
        },
        else => return error.UnexpectedTensor,
    }
    try sp.addDense("model.llm.unembed.weight", .{}, t.vocab, h);
    var buf: [160]u8 = undefined;
    for (0..t.layers) |li| {
        const i: u32 = @intCast(li);
        const hd = t.heads(i);
        const q: usize = @as(usize, hd.q) * hd.dim;
        const kv: usize = @as(usize, hd.kv) * hd.dim;
        for (0..t.experts) |e| {
            const gu = try index.lookup(try std.fmt.bufPrint(&buf, "model.llm.layers.{d}.mlp.experts.{d}.gate_up", .{ i, e }), null) orelse return error.MissingTensor;
            try sp.addMatrix(gu, 2 * @as(usize, t.expert_inter), h, false);
            const dn = try index.lookup(try std.fmt.bufPrint(&buf, "model.llm.layers.{d}.mlp.experts.{d}.down", .{ i, e }), null) orelse return error.MissingTensor;
            try sp.addMatrix(dn, h, t.expert_inter, false);
        }
        try sp.addDense("model.llm.layers.{d}.attn.wq_du.weight", .{i}, q, h);
        try sp.addDense("model.llm.layers.{d}.attn.wk_dv.weight", .{i}, kv, h);
        try sp.addDense("model.llm.layers.{d}.attn.wv_dv.weight", .{i}, kv, h);
        try sp.addDense("model.llm.layers.{d}.attn.wr_du.weight", .{i}, @as(usize, hd.q) * t.d_rel, h);
        try sp.addDense("model.llm.layers.{d}.attn.wo_ud.weight", .{i}, h, q);
        try sp.addDense("model.llm.layers.{d}.attn.gate_attn.weight", .{i}, q, h);
    }
    return sp.plan;
}

/// Mapped FITQ file backing `pread` directly into pinned host staging (avoids millions of mmap page faults).
const Source = struct { base: [*]const u8, len: usize, fd: std.Io.File.Handle };

/// Pinned host staging ring: packs small transfers into a slot before recording one ordering event and rotating.
const Pipe = struct {
    const slots = 4;
    const slot_bytes: usize = 16 << 20;

    source: ?Source = null,
    bufs: [slots]?cuda.HostBuffer = @splat(null),
    events: [slots]?cuda.Event = @splat(null),
    busy: [slots]bool = @splat(false),
    cur: usize = 0,
    used: usize = 0,

    fn deinit(p: *Pipe, s: cuda.Stream) void {
        s.synchronize() catch {};
        for (&p.bufs, &p.events) |*b, *e| {
            if (e.*) |*ev| ev.deinit();
            if (b.*) |*buf| buf.free();
        }
        p.* = .{};
    }

    fn rotate(p: *Pipe, d: *const cuda.Driver, s: cuda.Stream) !void {
        if (p.used > 0) {
            try p.events[p.cur].?.record(s);
            p.busy[p.cur] = true;
            p.cur = (p.cur + 1) % slots;
            p.used = 0;
        }
        if (p.bufs[p.cur] == null) {
            var b = try cuda.HostBuffer.alloc(d, slot_bytes);
            errdefer b.free();
            const ev = try cuda.Event.init(d, false);
            p.bufs[p.cur] = b;
            p.events[p.cur] = ev;
        }
        if (p.busy[p.cur]) {
            try p.events[p.cur].?.synchronize();
            p.busy[p.cur] = false;
        }
    }

    fn fill(p: *const Pipe, out: []u8, bytes: []const u8) void {
        if (@import("builtin").os.tag == .linux) if (p.source) |src| {
            const lo = @intFromPtr(bytes.ptr);
            const base = @intFromPtr(src.base);
            if (lo >= base and lo - base + bytes.len <= src.len) {
                var done: usize = 0;
                while (done < bytes.len) {
                    const got = std.os.linux.pread(src.fd, out[done..].ptr, bytes.len - done, @intCast(lo - base + done));
                    if (std.os.linux.errno(got) != .SUCCESS or got == 0) break;
                    done += got;
                }
                @memcpy(out[done..bytes.len], bytes[done..]);
                return;
            }
        };
        @memcpy(out[0..bytes.len], bytes);
    }

    fn send(p: *Pipe, d: *const cuda.Driver, s: cuda.Stream, dst: u64, bytes: []const u8) !void {
        if (bytes.len == 0) return;
        var at: usize = 0;
        while (at < bytes.len) {
            if (p.bufs[p.cur] == null or p.used == slot_bytes) try p.rotate(d, s);
            const take = @min(bytes.len - at, slot_bytes - p.used);
            const buf = p.bufs[p.cur].?.bytes;
            p.fill(buf[p.used..][0..take], bytes[at..][0..take]);
            try d.check(d.api.cuMemcpyHtoDAsync_v2(dst + at, buf.ptr + p.used, take, s.handle), "cuMemcpyHtoDAsync");
            p.used = std.mem.alignForward(usize, p.used + take, 16);
            at += take;
        }
    }
};

const Uploader = struct {
    gpa: std.mem.Allocator,
    d: *const cuda.Driver,
    s: cuda.Stream,
    fk: *const fq.Kernels,
    w: *Weights,
    arena: cuda.DeviceBuffer,
    used: usize = 0,
    stage: ?cuda.DeviceBuffer = null,
    ones: ?cuda.DeviceBuffer = null,
    pipe: Pipe = .{},
    signs: std.StringHashMapUnmanaged(u64) = .empty,

    fn deinit(u: *Uploader) void {
        u.s.synchronize() catch {};
        u.pipe.deinit(u.s);
        if (u.ones) |*b| b.free();
        if (u.stage) |*b| b.free();
        u.signs.deinit(u.gpa);
    }

    fn allocArena(u: *Uploader, len: usize) !u64 {
        const step = alignArena(len);
        const end = try std.math.add(usize, u.used, step);
        if (end > u.arena.len) return error.FitqArenaOverflow;
        const ptr = u.arena.ptr + u.used;
        u.used = end;
        u.w.bytes += len;
        return ptr;
    }

    fn uploadBytes(u: *Uploader, bytes: []const u8) !u64 {
        const ptr = try u.allocArena(bytes.len);
        try u.pipe.send(u.d, u.s, ptr, bytes);
        return ptr;
    }

    fn uploadSign(u: *Uploader, ck: *core.Checkpoint, name: []const u8) !u64 {
        if (u.signs.get(name)) |ptr| return ptr;
        const sr = try ck.record(name);
        if (sr.kind != .signs) return error.UnexpectedTensor;
        const ptr = try u.uploadBytes(sr.parts.bits);
        try u.signs.put(u.gpa, name, ptr);
        return ptr;
    }

    fn uploadMatrix(u: *Uploader, ck: *core.Checkpoint, r: Record, n: usize, k: usize, with_vsum: bool) !struct { m: fq.Matrix, isign: u64 } {
        const code = try codedKind(&r);
        const src = codedSource(&r);
        const need = try fq.layout(code, @intCast(n), @intCast(k));
        const w_ptr = try u.allocArena(need);
        const stage_ptr = u.stage.?.ptr;
        try u.pipe.send(u.d, u.s, stage_ptr, src);
        try u.fk.repack(u.s, code, stage_ptr, @intCast(n), @intCast(k), w_ptr);
        const srow_ptr = try u.uploadBytes(r.parts.s_row);
        const osign_ptr: u64 = if (r.rot_out > 1) try u.uploadBytes(r.parts.out_signs) else 0;
        const isign_ptr: u64 = if (r.sign_in) |sn| try u.uploadSign(ck, sn) else 0;
        var m: fq.Matrix = .{
            .code = code,
            .n = @intCast(n),
            .k = @intCast(k),
            .w = w_ptr,
            .srow = srow_ptr,
            .osign = osign_ptr,
            .unit = if (r.kind == .@"packed") r.unit else 1.0,
            .rot_in = @intCast(r.rot_in),
            .rot_out = @intCast(r.rot_out),
        };
        if (with_vsum and code.hasVsum()) {
            const vsum_ptr = try u.allocArena(fq.host.rows128(@intCast(n)) * 4);
            try fd.rowSumsInto(u.s, u.fk, u.ones.?.ptr, m, vsum_ptr);
            m.vsum = vsum_ptr;
        }
        return .{ .m = m, .isign = isign_ptr };
    }

    fn loadDense(u: *Uploader, ck: *core.Checkpoint, comptime fmt: []const u8, args: anytype, n: usize, k: usize) !Dense {
        var buf: [256]u8 = undefined;
        const name = try std.fmt.bufPrint(&buf, fmt, args);
        const r = try ck.record(name);
        if (r.kind == .exact) {
            if (r.dtype != .bf16 or r.rank != 2 or r.shape[0] != n or r.shape[1] != k) return error.UnexpectedTensor;
            return .{ .exact = try u.uploadBytes(r.parts.data) };
        }
        const up = try u.uploadMatrix(ck, r, n, k, true);
        return .{ .coded = .{ .m = up.m, .isign = up.isign } };
    }
};

/// Upload and repack every Inkling-2-Mini FITQ 1.0 tensor into one contiguous GPU arena on stream `s`.
pub fn load(gpa: std.mem.Allocator, d: *const cuda.Driver, s: cuda.Stream, fk: *const fq.Kernels, ck: *core.Checkpoint, c: *const config.Config) !Weights {
    return loadWithHeadroom(gpa, d, s, fk, ck, c, null);
}

pub fn loadWithHeadroom(gpa: std.mem.Allocator, d: *const cuda.Driver, s: cuda.Stream, fk: *const fq.Kernels, ck: *core.Checkpoint, c: *const config.Config, headroom_bytes: ?usize) !Weights {
    const index = ck.records orelse return error.MissingFitqIndex;
    try loop_fitq.admit(index, c);
    const plan = try planArena(gpa, index, c);
    const t = c.text;
    const h: usize = t.hidden;
    const arena = try cuda.DeviceBuffer.alloc(d, @max(plan.arena_bytes, 256));
    var w: Weights = .{ .gpa = gpa, .embed = undefined, .unembed = undefined, .arena = arena };
    errdefer w.deinit();

    var u: Uploader = .{ .gpa = gpa, .d = d, .s = s, .fk = fk, .w = &w, .arena = arena };
    defer u.deinit();
    if (@import("builtin").os.tag == .linux and ck.files.items.len > 0 and ck.files.items[0].map.section != null) {
        const f0 = &ck.files.items[0];
        u.pipe.source = .{ .base = f0.map.memory.ptr, .len = f0.map.memory.len, .fd = f0.file.handle };
    }
    if (plan.stage_bytes > 0) u.stage = try cuda.DeviceBuffer.alloc(d, @max(plan.stage_bytes, 256));
    if (plan.ones_bytes > 0) {
        const ones = try cuda.DeviceBuffer.alloc(d, @max(plan.ones_bytes, 256));
        u.ones = ones;
        try ones.fill8(1, s.handle);
    }

    const emb = try ck.record("model.llm.embed.weight");
    w.embed = switch (emb.kind) {
        .exact => .{ .exact = try u.uploadBytes(emb.parts.data) },
        .int8row => .{ .int8row = .{ .u8_ptr = try u.uploadBytes(emb.parts.u8), .scale_ptr = try u.uploadBytes(emb.parts.scale) } },
        else => return error.UnexpectedTensor,
    };
    w.unembed = try u.loadDense(ck, "model.llm.unembed.weight", .{}, t.vocab, h);

    const layers = try gpa.alloc(Layer, t.layers);
    var built: usize = 0;
    errdefer {
        for (layers[0..built]) |*l| l.experts.free();
        gpa.free(layers);
    }
    const gu_ms = try gpa.alloc(fq.Matrix, t.experts);
    defer gpa.free(gu_ms);
    const gu_sg = try gpa.alloc(u64, t.experts);
    defer gpa.free(gu_sg);
    const dn_ms = try gpa.alloc(fq.Matrix, t.experts);
    defer gpa.free(dn_ms);
    const dn_sg = try gpa.alloc(u64, t.experts);
    defer gpa.free(dn_sg);
    const all_gu = try gpa.alloc(fq.Matrix, @as(usize, t.layers) * t.experts);
    defer gpa.free(all_gu);
    const all_dn = try gpa.alloc(fq.Matrix, @as(usize, t.layers) * t.experts);
    defer gpa.free(all_dn);

    var buf: [160]u8 = undefined;
    for (0..t.layers) |li| {
        const i: u32 = @intCast(li);
        const hd = t.heads(i);
        const q: usize = @as(usize, hd.q) * hd.dim;
        const kv: usize = @as(usize, hd.kv) * hd.dim;
        for (0..t.experts) |e| {
            const gu = try u.uploadMatrix(ck, try ck.record(try std.fmt.bufPrint(&buf, "model.llm.layers.{d}.mlp.experts.{d}.gate_up", .{ i, e })), 2 * @as(usize, t.expert_inter), h, false);
            const dn = try u.uploadMatrix(ck, try ck.record(try std.fmt.bufPrint(&buf, "model.llm.layers.{d}.mlp.experts.{d}.down", .{ i, e })), h, t.expert_inter, false);
            gu_ms[e] = gu.m;
            gu_sg[e] = gu.isign;
            dn_ms[e] = dn.m;
            dn_sg[e] = dn.isign;
            all_gu[li * t.experts + e] = gu.m;
            all_dn[li * t.experts + e] = dn.m;
        }
        layers[li] = .{
            .wq = try u.loadDense(ck, "model.llm.layers.{d}.attn.wq_du.weight", .{i}, q, h),
            .wk = try u.loadDense(ck, "model.llm.layers.{d}.attn.wk_dv.weight", .{i}, kv, h),
            .wv = try u.loadDense(ck, "model.llm.layers.{d}.attn.wv_dv.weight", .{i}, kv, h),
            .wr = try u.loadDense(ck, "model.llm.layers.{d}.attn.wr_du.weight", .{i}, @as(usize, hd.q) * t.d_rel, h),
            .wo = try u.loadDense(ck, "model.llm.layers.{d}.attn.wo_ud.weight", .{i}, h, q),
            .gate = try u.loadDense(ck, "model.llm.layers.{d}.attn.gate_attn.weight", .{i}, q, h),
            .experts = try fq.moe.Owned.init(d, s, gpa, gu_ms, gu_sg, dn_ms, dn_sg),
        };
        built += 1;
    }
    if (u.used != plan.arena_bytes) return error.FitqArenaMismatch;
    try s.synchronize();
    w.layers = layers;
    if (u.stage) |*st| {
        st.free();
        u.stage = null;
    }
    if (u.ones) |*on| {
        on.free();
        u.ones = null;
    }
    const prefill_mod = @import("loop_fitq_prefill.zig");
    w.prefill = if (headroom_bytes) |hb|
        try prefill_mod.buildWithHeadroom(gpa, d, s, fk, c, layers, all_gu, all_dn, hb)
    else
        try prefill_mod.build(gpa, d, s, fk, c, layers, all_gu, all_dn);
    return w;
}
