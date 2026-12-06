//! A FITQ file into the Flash Next Metal model: every weight the engine's pack would hold, from the file's records.
const std = @import("std");
const mtl = @import("metal");
const replay = @import("replay.zig");
const seam_mod = @import("fitq_seam.zig");
const device_mod = @import("metal_fitq_device.zig");
const place = @import("metal_fitq_place.zig");
const fx = @import("../../core/fitq_experts_metal.zig");
const fitq = @import("../../core/fitq.zig");
const expert_layer = @import("fitq_expert_layer.zig");
// the lane member lists and sizes shared with the host-side walk (tf-mac-fitq-place's admission)
const names = @import("fitq_admit.zig");

const Run = replay.Run;
const Buf = replay.Buf;
const Model = replay.Model;
const Layer = replay.Layer;
const Hc = replay.Hc;
const Lane = replay.Lane;
const Load = device_mod.Load;
const Record = fitq.Record;

const D = seam_mod.D;
const WIDE = seam_mod.W;
const LAYERS = replay.LAYERS;
comptime {
    if (names.D != D or names.WIDTH != seam_mod.WIDTH or names.EXPERTS != seam_mod.EXPERTS or names.LAYERS != LAYERS)
        @compileError("fitq_admit's Flash Next sizes differ from the engine's");
}

pub const Error = error{ FitqRecordMissing, FitqUnexpectedRecord, AmbiguousNormStorage };

/// What a build keeps: the held load, the seams and the routed calls' scratch (the Run points at the last two).
pub const Built = struct { opened: device_mod.Opened, seam: *seam_mod.Seam, work: *fx.Work };

/// The builder over a load (fitq_build.model; stage 2b's seam check builds single lanes with it).
pub const B = struct {
    r: *Run,
    l: *Load,
    seam: *seam_mod.Seam,
    around_one: bool,
    pipes: std.AutoHashMapUnmanaged([4]u32, *fx.Pipelines) = .empty,
    groups: u32,
    /// bitmask of `fx.Code` ids present in routed experts across the file (0: compute per layer)
    routed_mask: u32 = 0,

    fn rec(b: *const B, comptime fmt: []const u8, args: anytype) !*const Record {
        var buf: [256]u8 = undefined;
        const name = try std.fmt.bufPrint(&buf, fmt, args);
        return try b.l.file.index.lookup(name, null) orelse {
            std.log.err("flash next FITQ: the file has no record {s}", .{name});
            return error.FitqRecordMissing;
        };
    }

    fn at(b: *const B, r: *const Record, part: []const u8) !seam_mod.View {
        const p = b.l.locate(r.name, part) orelse {
            std.log.err("flash next FITQ: {s} has no loaded part {s}", .{ r.name, part });
            return error.FitqUnexpectedRecord;
        };
        return .{ .buffer = p.buffer, .offset = p.offset };
    }

    fn exactBytes(r: *const Record) ![]const u8 {
        if (r.kind != .exact) return error.FitqUnexpectedRecord;
        return r.parts.data;
    }

    fn upload(b: *const B, bytes: []const u8) !Buf {
        const buf = try b.r.buffer(@max(bytes.len, 16));
        @memcpy(buf.contents()[0..bytes.len], bytes);
        return .{ .b = buf };
    }

    /// pack.centeredScale: f32 of 1 + w (after the loader's -1 when the norms are stored around one).
    fn centered(b: *const B, r: *const Record) !Buf {
        const bytes = try exactBytes(r);
        if (r.dtype != .bf16) return error.FitqUnexpectedRecord;
        const n = bytes.len / 2;
        const out = try b.r.arena.alloc(f32, n);
        for (out, 0..) |*o, i| {
            var v: f32 = @bitCast(@as(u32, std.mem.readInt(u16, bytes[2 * i ..][0..2], .little)) << 16);
            if (b.around_one) v -= 1.0;
            o.* = 1.0 + v;
        }
        return b.upload(std.mem.sliceAsBytes(out));
    }

    /// A bf16 copy of a BF16 or F32 vector (pack: the DeltaNet A_log and dt_bias).
    fn bf16Of(b: *const B, r: *const Record) !Buf {
        const bytes = try exactBytes(r);
        if (r.dtype == .bf16) return b.upload(bytes);
        if (r.dtype != .f32) return error.FitqUnexpectedRecord;
        const out = try b.r.arena.alloc(u16, bytes.len / 4);
        for (out, 0..) |*o, i| {
            const bits = std.mem.readInt(u32, bytes[4 * i ..][0..4], .little);
            o.* = @intCast((bits +% 0x7FFF +% (bits >> 16 & 1)) >> 16);
        }
        return b.upload(std.mem.sliceAsBytes(out));
    }

    /// pack.putConvSlice: channel-major [C, W] taps from [C, W, 1], [C, 1, W] (the checkpoint's own) or [W, 1, C]
    fn conv(b: *const B, r: *const Record, widen: bool) !Buf {
        const t = try exactBytes(r);
        const es: usize = if (r.dtype == .bf16) 2 else if (r.dtype == .f32) 4 else return error.FitqUnexpectedRecord;
        if (r.rank != 3) return error.FitqUnexpectedRecord;
        // channel-major in the file: [C, W, 1] or [C, 1, W]; else [W, 1, C]
        const cw = r.shape[2] == 1 or (r.shape[1] == 1 and r.shape[2] < r.shape[0]);
        if (!cw and r.shape[1] != 1) return error.FitqUnexpectedRecord;
        const c = if (cw) r.shape[0] else r.shape[2];
        const w = if (cw) r.shape[1] * r.shape[2] else r.shape[0];
        if (widen and r.dtype != .bf16) return error.FitqUnexpectedRecord;
        const oes: usize = if (widen) 4 else es;
        const out = try b.r.arena.alloc(u8, c * w * oes);
        for (0..c) |ch| for (0..w) |tap| {
            const src = t[(if (cw) ch * w + tap else tap * c + ch) * es ..][0..es];
            const dst = out[(ch * w + tap) * oes ..][0..oes];
            if (widen) {
                std.mem.writeInt(u32, dst[0..4], @as(u32, std.mem.readInt(u16, src[0..2], .little)) << 16, .little);
            } else @memcpy(dst, src);
        };
        return b.upload(out);
    }

    /// pack.putRouter: the gate's rows, then the shared expert's gate row, bf16.
    fn router(b: *const B, stem: []const u8) !Buf {
        const g = try exactBytes(try b.rec("{s}.mlp.gate.weight", .{stem}));
        const s = try exactBytes(try b.rec("{s}.mlp.shared_expert_gate.weight", .{stem}));
        const out = try b.r.arena.alloc(u8, g.len + s.len);
        @memcpy(out[0..g.len], g);
        @memcpy(out[g.len..], s);
        return b.upload(out);
    }

    /// A coded record as the 8-bit route reads it (fx.Matrix), with its input signs.
    fn matrix(b: *const B, r: *const Record) !struct { m: fx.Matrix, signs: ?seam_mod.View } {
        if (r.rot_in > names.max_rot_in or r.rot_out > names.max_rot_out) {
            std.log.err("flash next FITQ: {s}: rotation blocks {d} in, {d} out: past the Metal kernels' {d}, {d}", .{ r.name, r.rot_in, r.rot_out, names.max_rot_in, names.max_rot_out });
            return error.FitqUnexpectedRecord;
        }
        const code: fx.Code = switch (r.kind) {
            .@"packed" => std.meta.stringToEnum(fx.Code, @tagName(r.code.?)) orelse return error.FitqUnexpectedRecord,
            .plain8 => .plain8,
            else => return error.FitqUnexpectedRecord,
        };
        const w_part = switch (r.kind) {
            .@"packed" => "streams",
            else => "u8",
        };
        const m: fx.Matrix = .{
            .code = code,
            .n = @intCast(r.shape[0]),
            .k = @intCast(r.shape[1]),
            .w = try b.at(r, w_part),
            .srow = try b.at(r, "s_row"),
            .osign = if (r.rot_out > 1) try b.at(r, "out_signs") else null,
            .unit = if (r.kind == .@"packed") r.unit else 1,
            .rot_in = @intCast(r.rot_in),
            .rot_out = @intCast(r.rot_out),
        };
        const signs: ?seam_mod.View = if (r.sign_in) |name| blk: {
            const sr = try b.l.file.index.lookup(name, null) orelse return error.FitqRecordMissing;
            break :blk try b.at(sr, "bits");
        } else null;
        return .{ .m = m, .signs = signs };
    }

    /// One lane member: a coded record on the 8-bit route, or an exact BF16 one on the bf16 row projection.
    fn member(b: *B, r: *const Record, col: u32) !seam_mod.Member {
        if (r.kind == .exact) {
            if (r.dtype != .bf16 or r.rank != 2) return error.FitqUnexpectedRecord;
            return .{ .col = col, .what = .{ .exact = .{ .w = try b.at(r, "data"), .n = @intCast(r.shape[0]), .k = @intCast(r.shape[1]) } } };
        }
        const mx = try b.matrix(r);
        return .{ .col = col, .what = .{ .dense = try b.seam.denseOf(b.r, mx.m, mx.signs) } };
    }

    fn sameView(a: ?seam_mod.View, c: ?seam_mod.View) bool {
        const va = a orelse return c == null;
        const vc = c orelse return false;
        return va.buffer.gpuAddress() + va.offset == vc.buffer.gpuAddress() + vc.offset;
    }

    /// Concatenate compatible coded matrices along output rows into one GPU buffer (bit-exact file-order stitch).
    fn concatCoded(b: *B, ms: []const fx.Matrix) !struct { m: fx.Matrix, buf: mtl.Buffer } {
        var total_n: u32 = 0;
        var w_total: usize = 0;
        for (ms) |m| {
            total_n += m.n;
            w_total += m.code.bytes(m.n, m.k);
        }
        const srow_off = std.mem.alignForward(usize, w_total, 64);
        const srow_total = @as(usize, total_n) * 2;
        const has_osign = ms[0].rot_out > 1;
        const osign_off = std.mem.alignForward(usize, srow_off + srow_total, 64);
        const osign_total: usize = if (has_osign) (@as(usize, total_n) / 32) * 4 else 0;
        const buf = try b.r.buffer(osign_off + osign_total);
        const dst = buf.contents();
        var wp: usize = 0;
        var sp: usize = srow_off;
        var op: usize = osign_off;
        for (ms) |m| {
            const wb = m.code.bytes(m.n, m.k);
            @memcpy(dst[wp .. wp + wb], m.w.buffer.contents()[m.w.offset .. m.w.offset + wb]);
            wp += wb;
            const sb = @as(usize, m.n) * 2;
            @memcpy(dst[sp .. sp + sb], m.srow.buffer.contents()[m.srow.offset .. m.srow.offset + sb]);
            sp += sb;
            if (has_osign) {
                const ob = (@as(usize, m.n) / 32) * 4;
                const os = m.osign.?;
                @memcpy(dst[op .. op + ob], os.buffer.contents()[os.offset .. os.offset + ob]);
                op += ob;
            }
        }
        var out = ms[0];
        out.n = total_n;
        out.w = .{ .buffer = buf, .offset = 0 };
        out.srow = .{ .buffer = buf, .offset = srow_off };
        out.osign = if (has_osign) .{ .buffer = buf, .offset = osign_off } else null;
        return .{ .m = out, .buf = buf };
    }

    fn codedCompat(a: fx.Matrix, sa: ?seam_mod.View, c: fx.Matrix, sc: ?seam_mod.View) bool {
        return a.code == c.code and a.unit == c.unit and a.k == c.k and a.rot_in == c.rot_in and a.rot_out == c.rot_out and
            a.n % 32 == 0 and a.n % a.rot_out == 0 and c.n % 32 == 0 and c.n % c.rot_out == 0 and sameView(sa, sc);
    }

    /// Fused lane of `list` under `stem` (coalesces adjacent compatible small members <= 4096 rows on M5+).
    pub fn lane(b: *B, stem: []const u8, list: []const []const u8) !*const seam_mod.Lane {
        var recs = try b.r.arena.alloc(*const Record, list.len);
        var n_total: u32 = 0;
        var k: u32 = 0;
        for (list, 0..) |name, i| {
            const r = try b.rec("{s}{s}", .{ stem, name });
            recs[i] = r;
            n_total += @intCast(r.shape[0]);
            if (k != 0 and k != r.shape[1]) return error.FitqUnexpectedRecord;
            k = @intCast(r.shape[1]);
        }
        var out: std.ArrayListUnmanaged(seam_mod.Member) = .empty;
        var col: u32 = 0;
        var i: usize = 0;
        while (i < recs.len) {
            const r0 = recs[i];
            if (b.seam.opts.mpp and r0.kind == .exact and r0.dtype == .bf16 and r0.rank == 2) {
                var j = i + 1;
                var sum_n: u32 = @intCast(r0.shape[0]);
                while (j < recs.len and recs[j].kind == .exact and recs[j].dtype == .bf16 and recs[j].rank == 2 and sum_n + recs[j].shape[0] <= 4096) : (j += 1)
                    sum_n += @intCast(recs[j].shape[0]);
                if (j > i + 1) {
                    const buf = try b.r.buffer(@as(usize, sum_n) * k * 2);
                    var pos: usize = 0;
                    for (recs[i..j]) |rr| {
                        const bytes = try exactBytes(rr);
                        @memcpy(buf.contents()[pos .. pos + bytes.len], bytes);
                        pos += bytes.len;
                    }
                    try out.append(b.r.arena, .{ .col = col, .what = .{ .exact = .{ .w = .{ .buffer = buf }, .n = sum_n, .k = k } } });
                    col += sum_n;
                    i = j;
                    continue;
                }
            } else if (b.seam.opts.mpp and r0.kind != .exact) {
                const max_cat: u32 = if (b.l.plan.load_ceiling -| b.l.plan.wired >= 8 * (1 << 30)) 16384 else 4096;
                if (r0.shape[0] <= max_cat) {
                    const mx0 = try b.matrix(r0);
                    var run_ms: [8]fx.Matrix = undefined;
                    run_ms[0] = mx0.m;
                    var cnt: usize = 1;
                    var sum_n: u32 = mx0.m.n;
                    while (i + cnt < recs.len and cnt < run_ms.len and recs[i + cnt].kind != .exact and sum_n + recs[i + cnt].shape[0] <= max_cat) {
                        const mxj = try b.matrix(recs[i + cnt]);
                        if (!codedCompat(mx0.m, mx0.signs, mxj.m, mxj.signs)) break;
                        run_ms[cnt] = mxj.m;
                        sum_n += mxj.m.n;
                        cnt += 1;
                    }
                    if (cnt > 1) {
                        const cat = try b.concatCoded(run_ms[0..cnt]);
                        try out.append(b.r.arena, .{ .col = col, .what = .{ .dense = try b.seam.denseOf(b.r, cat.m, mx0.signs) } });
                        col += sum_n;
                        i += cnt;
                        continue;
                    }
                }
            }
            try out.append(b.r.arena, try b.member(r0, col));
            col += @intCast(r0.shape[0]);
            i += 1;
        }
        const l = try b.r.arena.create(seam_mod.Lane);
        l.* = .{ .n = n_total, .k = k, .members = out.items };
        return l;
    }

    fn laneOf(b: *B, stem: []const u8, list: []const []const u8) !Lane {
        return .{ .fitq = try b.lane(stem, list) };
    }

    /// A hyper-connection (`inject`: its block inject rows follow the down projection's).
    fn hc(b: *B, stem: []const u8, inject: bool) !Hc {
        const h = try b.r.arena.create(seam_mod.Hc);
        h.* = .{
            .nw = try b.centered(try b.rec("{s}.hc_norm.weight", .{stem})),
            .down = (try b.lane(stem, if (inject) &names.hc_down_inject else &names.hc_down)).*,
            .up = (try b.lane(stem, &names.hc_up)).*,
        };
        return .{ .scale = h.nw, .dw = undefined, .ds = undefined, .db = undefined, .uw = undefined, .us = undefined, .ub = undefined, .fitq = h };
    }

    /// A layer's routed experts (and shared expert folded as #512 on M5+ when compatible).
    fn experts(b: *B, stem: []const u8) !*const seam_mod.Experts {
        const E = seam_mod.EXPERTS;
        const sstride: u32 = (seam_mod.WIDTH + 31) / 32;
        var gu_descs: [E + 1]fx.MoeW = undefined;
        var dn_descs: [E + 1]fx.MoeW = undefined;
        var dn_sign_src: [E + 1]?seam_mod.View = @splat(null);
        // codes may differ per expert; shapes, rot_in and gate_up's input signs must be the layer's
        var layer: expert_layer.Layer = .{ .dims = D, .width = seam_mod.WIDTH };
        var gu_signs: ?seam_mod.View = null;
        for (0..E) |e| {
            for ([_]expert_layer.Kind{ .gate_up, .down }, 0..) |kind, j| {
                const r = try b.rec("{s}.mlp.experts.{d}.{s}", .{ stem, e, @tagName(kind) });
                const mx = try b.matrix(r);
                try layer.admit(kind, .{ .n = mx.m.n, .k = mx.m.k, .rot_in = mx.m.rot_in, .sign_in = r.sign_in });
                if (kind == .gate_up) {
                    gu_descs[e] = try fx.descriptor(mx.m);
                    if (e == 0) gu_signs = mx.signs;
                } else {
                    dn_descs[e] = try fx.descriptor(mx.m);
                    dn_sign_src[e] = mx.signs;
                }
                _ = j;
            }
        }
        const rot = layer.rot();
        var fused_shared = false;
        var shared_buf: ?mtl.Buffer = null;
        if (b.seam.opts.mpp) {
            const sg_r = try b.rec("{s}{s}", .{ stem, names.shared_gu[0] });
            const su_r = try b.rec("{s}{s}", .{ stem, names.shared_gu[1] });
            const sd_r = try b.rec("{s}{s}", .{ stem, names.shared_down[0] });
            if (sg_r.kind != .exact and su_r.kind != .exact and sd_r.kind != .exact) {
                const sg = try b.matrix(sg_r);
                const su = try b.matrix(su_r);
                const sd = try b.matrix(sd_r);
                if (sg.m.n == seam_mod.WIDTH and su.m.n == seam_mod.WIDTH and sg.m.k == D and sd.m.n == D and sd.m.k == seam_mod.WIDTH and
                    codedCompat(sg.m, sg.signs, su.m, su.signs) and sg.m.rot_in == rot[0] and sd.m.rot_in == rot[1] and sameView(sg.signs, gu_signs))
                {
                    const cat = try b.concatCoded(&.{ sg.m, su.m });
                    shared_buf = cat.buf;
                    gu_descs[E] = try fx.descriptor(cat.m);
                    dn_descs[E] = try fx.descriptor(sd.m);
                    dn_sign_src[E] = sd.signs;
                    fused_shared = true;
                }
            }
        }
        const E_tab: usize = if (fused_shared) E + 1 else E;
        const tbl = try b.r.buffer(2 * E_tab * @sizeOf(fx.MoeW));
        const descs = std.mem.bytesAsSlice(fx.MoeW, tbl.contents()[0 .. 2 * E_tab * @sizeOf(fx.MoeW)]);
        @memcpy(descs[0..E_tab], gu_descs[0..E_tab]);
        @memcpy(descs[E_tab .. 2 * E_tab], dn_descs[0..E_tab]);
        const dn_signs = try b.r.buffer(E_tab * sstride * 4);
        @memset(dn_signs.contents()[0 .. E_tab * sstride * 4], 0);
        for (0..E_tab) |e| if (dn_sign_src[e]) |v| {
            @memcpy(dn_signs.contents()[e * sstride * 4 ..][0 .. sstride * 4], v.buffer.contents()[v.offset..][0 .. sstride * 4]);
        };
        var layer_mask: u32 = 0;
        for (descs) |d| layer_mask |= @as(u32, 1) << @intCast(d.code);
        const mask = if (b.routed_mask != 0) (b.routed_mask | layer_mask) else layer_mask;
        const key = [4]u32{ rot[0], rot[1], mask, @intCast(E_tab) };
        const pipes = b.pipes.get(key) orelse blk: {
            const p = try b.r.arena.create(fx.Pipelines);
            var opts = b.seam.opts;
            opts.code_mask = mask;
            p.* = try fx.Pipelines.load(b.r.arena, b.r.device, .{ .experts = @intCast(E_tab), .dims = D, .width = seam_mod.WIDTH, .gu_rot_in = rot[0], .dn_rot_in = rot[1] }, opts, b.groups);
            try b.pipes.put(b.r.arena, key, p);
            break :blk p;
        };
        // routed code order 0..E-1 with fused #512 last so encodeSorted(E=512) stays in bounds
        var ids: [E + 1]i32 = undefined;
        const order: ?seam_mod.View = if (fx.codeOrder(descs[0..E], descs[E_tab .. E_tab + E], ids[0..E])) blk: {
            if (fused_shared) ids[E] = E;
            const obuf = try b.r.buffer(E_tab * 4);
            @memcpy(obuf.contents()[0 .. E_tab * 4], std.mem.sliceAsBytes(ids[0..E_tab]));
            break :blk .{ .buffer = obuf };
        } else null;
        const x = try b.r.arena.create(seam_mod.Experts);
        x.* = .{
            .pipes = pipes,
            .tables = .{ .w = .{ .buffer = tbl }, .dn_signs = .{ .buffer = dn_signs }, .sstride = sstride, .gu_signs = gu_signs, .order = order },
            .shared_gu = (try b.lane(stem, &names.shared_gu)).*,
            .shared_down = (try b.lane(stem, &names.shared_down)).*,
            .shared_buf = shared_buf,
            .fused_shared = fused_shared,
        };
        return x;
    }
};

/// pack.normsAroundOne over the file's attention hc_norm records: gamma (around one) or gamma - 1 (around zero).
fn aroundOne(l: *Load, slice: bool) !bool {
    var means: [LAYERS]f64 = undefined;
    var n: usize = 0;
    var above: usize = 0;
    for (0..LAYERS) |i| {
        var buf: [128]u8 = undefined;
        const r = try l.file.index.lookup(try std.fmt.bufPrint(&buf, "model.language_model.layers.{d}.attn_hyper_connection.hc_norm.weight", .{i}), null) orelse {
            if (slice) continue;
            return error.FitqRecordMissing;
        };
        const bytes = r.parts.data;
        var sum: f64 = 0;
        for (0..bytes.len / 2) |j| sum += @as(f32, @bitCast(@as(u32, std.mem.readInt(u16, bytes[2 * j ..][0..2], .little)) << 16));
        means[n] = sum / @as(f64, @floatFromInt(bytes.len / 2));
        if (means[n] > 0.5) above += 1;
        n += 1;
    }
    if (n == 0) return error.FitqRecordMissing;
    std.mem.sort(f64, means[0..n], {}, std.sort.asc(f64));
    const median = means[n / 2];
    const share = @as(f64, @floatFromInt(above)) / @as(f64, @floatFromInt(n));
    if (share >= 0.9 and 0.75 <= median and median <= 1.5) return true;
    if (share <= 0.1 and -0.5 <= median and median <= 0.25) return false;
    return error.AmbiguousNormStorage;
}

/// A slice load's options (tf-mac-fitq-slice): `ngram`, the n-gram rows its prompts touch when the folder left the
pub const Slice = struct { ngram: ?seam_mod.Side = null, drafting: bool = true, os_reserve: ?u64 = null };

/// Every weight of `m` from the FITQ folder `dir` (its layers, mixer, head, embedding, n-gram table and drafting
pub fn model(gpa: std.mem.Allocator, io: std.Io, r: *Run, m: *Model, dir: []const u8, opt: place.Options, right_kn: bool, groups: u32, slice_: ?Slice, log: *std.Io.Writer) !Built {
    const slice = slice_ != null;
    const opened = try device_mod.open(gpa, io, r.device, r.queue, dir, opt, log);
    const l = opened.load;
    const seam = try seam_mod.Seam.init(r, right_kn);
    seam.opts.fill = 3;
    seam.opts.simt_rows = 0;
    seam.gemm = .tile2;
    if (seam.opts.mpp) std.log.info("flash next FITQ: int8 matrix-unit kernels, prompt chunks on the {t} gemm", .{seam.gemm});
    const work = try r.arena.create(fx.Work);
    work.* = try fx.Work.init(r.device, .{ .experts = seam_mod.EXPERTS, .dims = D, .width = seam_mod.WIDTH, .gu_rot_in = 0, .dn_rot_in = 0 }, seam_mod.MAXR, seam_mod.TOPK + 1);
    if (seam.opts.mpp) try work.addSplit(r.device, .{ .experts = seam_mod.EXPERTS, .dims = D, .width = seam_mod.WIDTH, .gu_rot_in = 0, .dn_rot_in = 0 });
    seam.ksplit = 0;
    r.fitq = seam;
    r.fitq_work = work;
    // Scan the file's routed + shared expert codes once so Metal 4 compiles only the codes present in this model.
    var routed_mask: u32 = 0;
    for (l.file.records()) |r_rec| {
        if (std.mem.indexOf(u8, r_rec.name, ".mlp.experts.") == null and
            std.mem.indexOf(u8, r_rec.name, ".mlp.shared_expert.") == null) continue;
        const c: ?fx.Code = switch (r_rec.kind) {
            .@"packed" => if (r_rec.code) |rc| std.meta.stringToEnum(fx.Code, @tagName(rc)) else null,
            .plain8 => .plain8,
            else => null,
        };
        if (c) |code| routed_mask |= code.maskBit();
    }
    var b: B = .{ .r = r, .l = l, .seam = seam, .around_one = try aroundOne(l, slice), .groups = groups, .routed_mask = routed_mask };
    var buf: [128]u8 = undefined;
    for (0..LAYERS) |i| {
        const stem = try r.arena.dupe(u8, try std.fmt.bufPrint(&buf, "model.language_model.layers.{d}", .{i}));
        const linear = i % 4 != 3;
        if (slice and try l.file.index.lookup(try std.fmt.allocPrint(r.arena, "{s}.attn_hyper_connection.hc_norm.weight", .{stem}), null) == null) {
            m.layers[i] = .{ .ahc = undefined, .mhc = undefined, .linear = linear, .proj = .{}, .out = .{}, .router = undefined, .ex = undefined };
            continue;
        }
        var L: Layer = .{
            .ahc = try b.hc(try std.fmt.allocPrint(r.arena, "{s}.attn_hyper_connection", .{stem}), true),
            .mhc = try b.hc(try std.fmt.allocPrint(r.arena, "{s}.mlp_hyper_connection", .{stem}), true),
            .linear = linear,
            .proj = undefined,
            .out = undefined,
            .router = try b.router(stem),
            .ex = undefined,
            .fitq_ex = try b.experts(stem),
        };
        if (linear) {
            L.proj = try b.laneOf(stem, &names.linear_proj);
            L.out = try b.laneOf(stem, &names.linear_out);
            L.conv = try b.conv(try b.rec("{s}.linear_attn.conv1d.weight", .{stem}), false);
            L.alog = try b.bf16Of(try b.rec("{s}.linear_attn.A_log", .{stem}));
            L.dt = try b.bf16Of(try b.rec("{s}.linear_attn.dt_bias", .{stem}));
            L.norm = try b.upload(try B.exactBytes(try b.rec("{s}.linear_attn.norm.weight", .{stem})));
        } else {
            L.proj = try b.laneOf(stem, &names.attn_proj);
            L.out = try b.laneOf(stem, &names.attn_out);
            L.qn = try b.centered(try b.rec("{s}.self_attn.q_norm.weight", .{stem}));
            L.kn = try b.centered(try b.rec("{s}.self_attn.k_norm.weight", .{stem}));
            L.iqn = try b.centered(try b.rec("{s}.self_attn.indexer.q_layernorm.weight", .{stem}));
            L.pool = try b.centered(try b.rec("{s}.self_attn.indexer.k_layernorm.weight", .{stem}));
            L.keys = .{ .b = try r.buffer(2 * r.window.capacity * 256 * 2) };
            L.vals = .{ .b = try r.buffer(2 * r.window.capacity * 256 * 2) };
            L.raw = .{ .b = try r.buffer(r.window.capacity * 128 * 2) };
            L.pooled = .{ .b = try r.buffer(r.window.capacity / 4 * 128 * 2) };
        }
        m.layers[i] = L;
    }
    m.mix = try b.hc("model.language_model.hyper_connection_mixer", false);
    m.head = try b.laneOf("", &names.head);
    const emb = try b.rec("model.language_model.embed_tokens.weight", .{});
    m.fitq_embed = switch (try seam_mod.embedKind(emb)) {
        .i8 => .{ .values = try b.at(emb, "u8"), .scale = try b.at(emb, "scale"), .kind = .i8 },
        // the exact table (`--embedding exact`): BF16 [vocab][D] rows gathered as stored (no scale part)
        .bf16 => blk: {
            const v = try b.at(emb, "data");
            break :blk .{ .values = v, .scale = v, .kind = .bf16 };
        },
    };
    m.embed = undefined;
    // the n-gram layer: its key/value lane, norm scales and gate convolution; the table's rows stay with the loader
    const ple_stem = names.ple_stem;
    m.ple.kv = try b.laneOf(ple_stem, &names.ple_kv);
    m.ple.ks = try b.centered(try b.rec("{s}.norm_key.weight", .{ple_stem}));
    m.ple.qs = try b.centered(try b.rec("{s}.norm_query.weight", .{ple_stem}));
    m.ple.cs = try b.centered(try b.rec("{s}.norm_conv.weight", .{ple_stem}));
    m.ple.conv = try b.conv(try b.rec("{s}.conv1d.weight", .{ple_stem}), true);
    m.ple.starts = undefined;
    m.ple.tables = undefined;
    m.ple.fitq = try table(r, l, if (slice_) |s| s.ngram else null);
    // the drafting layer is optional (--mtp omit or slice load without drafting)
    const mx = &m.mtp;
    if (!opt.drafting or try l.file.index.lookup("mtp.pre_fc_norm_embedding.weight", null) == null) {
        mx.ahc = std.mem.zeroes(Hc);
        mx.mhc = std.mem.zeroes(Hc);
        mx.mix = std.mem.zeroes(Hc);
        mx.proj, mx.out, mx.fce, mx.fch, mx.draft = .{ .{}, .{}, .{}, .{}, .{} };
        mx.ids_n = 0;
        mx.xw = null;
        mx.tfq3 = null;
        mx.fitq_ex = null;
        mx.pos, mx.drafted, mx.pooled_n = .{ 0, 0, 0 };
        mx.gsel = null;
        return .{ .opened = opened, .seam = seam, .work = work };
    }
    const mtp_stem = names.mtp_stem;
    mx.ahc = try b.hc(mtp_stem ++ ".attn_hyper_connection", true);
    mx.mhc = try b.hc(mtp_stem ++ ".mlp_hyper_connection", true);
    mx.mix = try b.hc("mtp.hyper_connection_mixer", false);
    mx.proj = try b.laneOf(mtp_stem, &names.attn_proj);
    mx.out = try b.laneOf(mtp_stem, &names.attn_out);
    mx.fce = try b.laneOf("mtp", &.{".fc_embedding.weight"});
    mx.fch = try b.laneOf("mtp", &.{".fc_hidden.weight"});
    mx.qn = try b.centered(try b.rec(mtp_stem ++ ".self_attn.q_norm.weight", .{}));
    mx.kn = try b.centered(try b.rec(mtp_stem ++ ".self_attn.k_norm.weight", .{}));
    mx.iqn = try b.centered(try b.rec(mtp_stem ++ ".self_attn.indexer.q_layernorm.weight", .{}));
    mx.pool = try b.centered(try b.rec(mtp_stem ++ ".self_attn.indexer.k_layernorm.weight", .{}));
    mx.enorm = try b.centered(try b.rec("mtp.pre_fc_norm_embedding.weight", .{}));
    mx.hnorm = try b.centered(try b.rec("mtp.pre_fc_norm_hidden.weight", .{}));
    mx.router = try b.router(mtp_stem);
    mx.ex = undefined;
    mx.fitq_ex = try b.experts(mtp_stem);
    mx.draft = try draftLane(&b, l);
    mx.ids = try b.upload(std.mem.sliceAsBytes(l.draft_ids));
    mx.ids_n = l.draft_ids.len;
    return .{ .opened = opened, .seam = seam, .work = work };
}

/// The draft head: the head's rows for the draft ids, gathered by the loader ([rows][K] values one byte each, then
fn draftLane(b: *B, l: *Load) !Lane {
    const head = try b.rec("lm_head.weight", .{});
    const buf = l.draft_head orelse return error.FitqRecordMissing;
    const rows: u32 = @intCast(l.draft_ids.len);
    const k: u32 = @intCast(head.shape[1]);
    const hm = try b.matrix(head);
    var m = hm.m;
    m.centre256 = m.code.centre256();
    m.code = .plain8;
    m.n = rows;
    m.w = .{ .buffer = buf };
    m.srow = .{ .buffer = buf, .offset = @as(usize, rows) * k };
    const members = try b.r.arena.alloc(seam_mod.Member, 1);
    members[0] = .{ .col = 0, .what = .{ .dense = try b.seam.denseOf(b.r, m, hm.signs) } };
    const lane = try b.r.arena.create(seam_mod.Lane);
    lane.* = .{ .n = rows, .k = k, .members = members };
    return .{ .fitq = lane };
}

/// The n-gram table (seam_mod.Table.of over the loader's shard rows); `side` (a slice load whose folder left the
fn table(r: *Run, l: *Load, side: ?seam_mod.Side) !*const seam_mod.Table {
    const tab = try r.arena.create(seam_mod.Table);
    tab.* = try seam_mod.Table.of(r.arena, l.table, side);
    tab.workers = seam_mod.STAGE_WORKERS_DEFAULT;
    tab.stage_min = seam_mod.STAGE_MIN_DEFAULT;
    return tab;
}
