//! A FITQ file's prompt chunks: the prompt-chunk graph (replay_prompt*.zig: its tensor-unit attention, DeltaNet
const std = @import("std");
const mtl = @import("metal");
const fz = @import("replay.zig");
const seam_mod = @import("fitq_seam.zig");
const fx = @import("../../core/fitq_experts_metal.zig");
const place = @import("metal_fitq_place.zig");

const Buf = fz.Buf;
const Model = fz.Model;
const Prompt = fz.Prompt;
const Layer = fz.Layer;
const D = fz.D;
const WIDE = fz.WIDE;
const LAYERS = fz.LAYERS;
const PMAX = fz.PMAX;

/// Rows a FITQ prompt chunk takes (its expert pairs and producer rows are sized for it).
pub const STEP: u32 = PMAX;

const Key = struct { id: usize, off: usize };

fn key(b: Buf) Key {
    return .{ .id = @intFromPtr(b.b.id), .off = b.off };
}

fn view(b: Buf) fx.View {
    return .{ .buffer = b.b, .offset = b.off };
}

pub const Fitq = struct {
    seam: *seam_mod.Seam,
    many: seam_mod.Many,
    work: fx.Work,
    lanes: std.AutoHashMapUnmanaged(Key, *const seam_mod.Lane) = .empty,
    /// a launch met a projection without a FITQ lane, a shape it doesn't have, or more rows than the scratch holds
    missed: bool = false,
    /// the chunk's n-gram reads, started when layer 1 is encoded, joined before the commit (joinStaging)
    staging: seam_mod.StageJob = .{},

    /// The pass's refusal when a launch was left out (the prompt rows would be wrong); the n-gram reads joined
    pub fn check(f: *Fitq) !void {
        try f.joinStaging();
        if (f.missed) return error.FitqPromptMissed;
    }

    /// Waits for the chunk's n-gram reads: before the command buffer that reads the staged rows is committed.
    pub fn joinStaging(f: *Fitq) !void {
        try f.staging.wait();
    }

    /// y[rows, n] (row stride ldy, 0: n) = the FITQ lane behind placeholder `w` over x[rows, k].
    pub fn qmm(f: *Fitq, p: *Prompt, x: Buf, w: [3]Buf, k: usize, n: usize, rows: usize, y: Buf, ldy: usize) void {
        const l = f.lanes.get(key(w[0])) orelse return f.miss();
        if (l.n != n or l.k != k) return f.miss();
        f.seam.laneMany(p.r, l, &f.many, x, rows, y, @intCast(if (ldy == 0) n else ldy)) catch f.miss();
    }

    fn miss(f: *Fitq) void {
        f.missed = true;
    }

    /// Prompt.hc's block input with the FITQ down and up lanes: normed streams, down (+ inject), act, up, the mix.
    pub fn hc(f: *Fitq, p: *Prompt, m: *Model, hn: Buf, h: *const seam_mod.Hc, rows: usize, inj: Buf) void {
        const b = &p.b;
        const r = p.r;
        p.bind(p.pl[0], &.{ hn, b.ssp, h.nw, m.t.eps, b.normed });
        r.enc.dispatchThreads(mtl.Size.of(WIDE, rows, 1), mtl.Size.of(256, 1, 1));
        p.barrier();
        const nd = h.down.n;
        if (p.skip & 8 == 0) f.seam.laneMany(r, &h.down, &f.many, b.normed, rows, b.dn, nd) catch f.miss();
        p.bind(p.pl[1], &.{b.dn});
        const ndi: i32 = @intCast(nd);
        r.enc.setBytes(std.mem.asBytes(&ndi), 1);
        r.enc.setBuffer(b.hact.b, b.hact.off, 2);
        r.enc.setBuffer(inj.b, inj.off, 3);
        r.enc.dispatchThreads(mtl.Size.of(nd, rows, 1), mtl.Size.of(256, 1, 1));
        p.barrier();
        if (p.skip & 8 == 0) f.seam.laneMany(r, &h.up, &f.many, b.hact, rows, b.up, WIDE) catch f.miss();
        p.bind(p.pl[2], &.{ b.up, b.normed, b.mixed });
        r.enc.dispatchThreads(mtl.Size.of(D, rows, 1), mtl.Size.of(256, 1, 1));
        p.barrier();
    }

    /// The routed experts over the chunk's sorted slots (b.xs, first slots b.off) into b.ds in slot order.
    pub fn routed(f: *Fitq, p: *Prompt, x: *const seam_mod.Experts, pairs: usize) !void {
        const b = &p.b;
        try fx.encodeSorted(x.pipes, p.r.enc, x.tables, &f.work, .{ .x = view(b.xs), .ldx = D, .off = view(b.off), .pairs = @intCast(pairs), .out = view(b.ds), .ldo = D, .gemm = f.seam.gemm, .experts = seam_mod.EXPERTS, .barriers = !p.r.serial });
        p.barrier();
    }

    /// The shared expert over the chunk's rows into slot 10 of b.ydown [rows][11][D].
    pub fn shared(f: *Fitq, p: *Prompt, x: *const seam_mod.Experts, rows: usize) void {
        const b = &p.b;
        const r = p.r;
        const W = seam_mod.WIDTH;
        f.seam.laneMany(r, &x.shared_gu, &f.many, b.mixed, rows, b.g, 2 * W) catch return f.miss();
        f.seam.swigluRows(r, b.g, b.sa, rows);
        f.seam.laneMany(r, &x.shared_down, &f.many, b.sa, rows, b.ydown.at(10 * D * 2), 11 * D) catch f.miss();
    }

    /// The chunk's n-gram rows (layer 1) from the file's table into b.emb.
    pub fn ple(f: *Fitq, p: *Prompt, t: *const seam_mod.Table, rows: usize) !void {
        const b = &p.b;
        try f.seam.pleMany(p.r, t, &f.many, &f.staging, b.pids.b.slice(u32, 16 * PMAX)[0 .. 16 * rows], rows, b.emb);
        // the FSR prompt path commits by its own schedule (fsr_prompt.zig): its rows staged before it goes on
        if (p.r.fsr != null) try f.joinStaging();
    }
};

/// The prompt object of a FITQ load (fitq_engine_load.zig): the chunk graph's kernels and planes (Prompt.kernels)
pub fn init(r: *fz.Run, header: []const u8, m: *const Model) !Prompt {
    return initRows(r, header, m, STEP);
}

/// `init` for chunks of up to `step` rows (the slice check's smaller chunks).
pub fn initRows(r: *fz.Run, header: []const u8, m: *const Model, comptime step: u32) !Prompt {
    var p = try Prompt.kernels(r, header);
    const seam = r.fitq orelse return error.FitqPromptNoSeam;
    const f = try r.arena.create(Fitq);
    // the routed calls' threadgroup count, from the drafting layer's experts, else (a slice load without it) the
    const ex = m.mtp.fitq_ex orelse for (m.layers) |L| {
        if (L.fitq_ex) |x| break x;
    } else return error.FitqPromptNoSeam;
    const groups = ex.pipes.groups;
    // producer rows: 4 x step of the MTP head's hidden streams (fc_hidden reads each stream as a row), at most step
    const rows = 4 * step;
    const xq_bytes = @max(@as(usize, rows) * fx.rowPitch(D), @as(usize, step) * fx.rowPitch(WIDE));
    f.* = .{
        .seam = seam,
        .many = try seam_mod.Many.init(r, rows, xq_bytes, step, groups),
        .work = try fx.Work.init(r.device, .{ .experts = seam_mod.EXPERTS, .dims = D, .width = seam_mod.WIDTH, .gu_rot_in = 0, .dn_rot_in = 0 }, step, seam_mod.TOPK),
    };
    const scratch = f.many.bytes() + f.work.buf.length();
    if (scratch > place.promptScratch(step)) {
        std.log.err("flash next FITQ: prompt scratch {d} bytes over the plan's {d}", .{ scratch, place.promptScratch(step) });
        return error.FitqPromptScratch;
    }
    // one placeholder triple a projection: the byte at its index in `marks`
    const marks = try r.buffer(2 * LAYERS + 4);
    var next: usize = 0;
    const slot = struct {
        fn of(fq: *Fitq, a: std.mem.Allocator, mk: mtl.Buffer, at: *usize, l: fz.Lane) ![3]Buf {
            const b: Buf = .{ .b = mk, .off = at.* };
            at.* += 1;
            // a slice load's absent layer has no lane: its placeholder stays unmapped, and a launch on it fails the
            if (l.fitq) |lane| try fq.lanes.put(a, key(b), lane);
            return .{ b, b, b };
        }
    }.of;
    for (&m.layers, 0..) |*L, i| {
        p.proj[i] = try slot(f, r.arena, marks, &next, L.proj);
        p.out[i] = try slot(f, r.arena, marks, &next, L.out);
    }
    p.ple_kv = try slot(f, r.arena, marks, &next, m.ple.kv);
    p.mtp_w = .{ try slot(f, r.arena, marks, &next, m.mtp.proj), try slot(f, r.arena, marks, &next, m.mtp.fce), try slot(f, r.arena, marks, &next, m.mtp.fch) };
    p.fitq = f;
    p.step = step;
    try p.planesRows(step);
    return p;
}
