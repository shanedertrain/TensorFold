//! Flash Next's `prefill_steps`: several streams' prompt chunks in one shared pass (cuda_prompt_share.zig), each row's
const std = @import("std");
const lanes = @import("lanes");
const chunk = @import("cuda_chunk.zig");
const share = @import("cuda_prompt_share.zig");

/// Prompt chunk calls so far (the engine thread's): shared passes with their streams and rows, and one-stream chunks.
pub const Counts = struct { shared: u64 = 0, streams: u64 = 0, rows: u64 = 0, alone: u64 = 0 };
pub var counts: Counts = .{};

/// The counts as one log line, when any chunk ran (at release).
pub fn report() void {
    const c = counts;
    if (c.shared + c.alone == 0) return;
    std.log.info("flashnext: prompt chunk calls: {d} shared ({d} streams, {d} rows), {d} of one stream", .{ c.shared, c.streams, c.rows, c.alone });
}

/// A stream joins a shared pass with at least this many rows, unless they end its prompt.
pub const min_join: usize = 128;

pub fn Steps(comptime Cuda: type, comptime Tri: type) type {
    return struct {
        /// One chunk of each stream's prompt in one pass, the rows `chunk.passRows` allows in all, in the callers'
        pub fn call(ptr: *anyopaque, ss: []const *lanes.Stream, max_rows: u32, rows: []u32, done: []bool, errs: []?anyerror) anyerror!void {
            const self: *Cuda = @ptrCast(@alignCast(ptr));
            if (ss.len > share.max_parts) return error.TooManyStreams;
            for (rows, done, errs) |*r, *d, *e| {
                r.* = 0;
                d.* = false;
                e.* = null;
            }
            if (self.ranks) |r| return callTp2(self, r, ss, max_rows, rows, done, errs);
            var parts: [share.max_parts]share.Part = undefined;
            var who: [share.max_parts]usize = undefined;
            var starts: [share.max_parts]usize = undefined;
            var np: usize = 0;
            var used: usize = 0;
            var budget: usize = 0;
            // every lane that needs opening first: an open can grow the lanes' table, which moves the lanes already fou
            for (ss, 0..) |s, i| {
                const found = self.lanes.getPtr(s);
                if (found == null or found.?.filled == null) _ = self.open(s) catch |e| {
                    errs[i] = e;
                };
            }
            for (ss, 0..) |s, i| {
                if (errs[i] != null) continue;
                const l = self.lane(s) catch |e| {
                    errs[i] = e;
                    continue;
                };
                const at = l.filled orelse {
                    done[i] = true;
                    continue;
                };
                if (!joinable(self, s, l)) {
                    if (i == 0) single(self, s, l, i, max_rows, rows, done, errs);
                    continue;
                }
                if (s.isCancelled()) {
                    s.keepInterruptedPrefill(@intCast(at));
                    errs[i] = error.Cancelled;
                    continue;
                }
                if (l.draft) |*d| if (l.seq.fed != at or d.drafted != 0) {
                    errs[i] = error.PositionMismatch;
                    continue;
                };
                const ids = s.prompt();
                if (budget == 0) budget = capped(chunk.passRows(&self.lanes, s, self.engine.chunk, self.engine.busy_chunk), max_rows);
                if (used >= budget) continue; // the pass's rows are spent
                var stop = @min(ids.len, at + @min(ids.len - at, budget - used));
                // Align non-final chunks to 32-row GDN blocks so shared prefill stays bit-identical to solo/TP2.
                if (stop < ids.len and stop - at >= 32) stop = at + ((stop - at) & ~@as(usize, 31));
                // a stream with little room joins only to end its prompt
                if (np > 0 and stop < ids.len and stop - at < min_join) continue;
                // a cache mark cuts the chunk there: the state is kept after the pass, as without `in pass` keeping
                for (s.reuse.marks) |m| if (m > at and m < stop) {
                    stop = m;
                };
                self.engine.ngram.warmAhead(ids, stop, @min(ids.len, stop + (stop - at)));
                parts[np] = .{ .seq = &l.seq, .ids = ids[at..stop], .last = stop == ids.len };
                who[np] = i;
                starts[np] = at;
                used += stop - at;
                np += 1;
            }
            if (np == 0) return;
            if (np == 1) {
                const i = who[0];
                const l = try self.lane(ss[i]);
                return single(self, ss[i], l, i, max_rows, rows, done, errs);
            }
            const taps = if (self.dflash) |dr| dr.promptTaps() else null;
            self.engine.sharedPrompt(Tri, self.tri(), parts[0..np], taps, self.logits.ptr) catch |err| {
                for (who[0..np]) |i| errs[i] = err;
                return;
            };
            counts.shared += 1;
            counts.streams += np;
            counts.rows += used;
            var row0: usize = 0;
            for (parts[0..np], who[0..np], starts[0..np]) |p, i, at| {
                const s = ss[i];
                const l = try self.lane(s);
                const stop = at + p.ids.len;
                if (self.dflash) |dr| if (l.draft != null) dr.promptAt(self.stream, &l.slot.?, row0, at, p.ids.len, s.prompt().len) catch |err| {
                    errs[i] = err;
                    row0 += p.ids.len;
                    continue;
                };
                row0 += p.ids.len;
                l.filled = if (p.last) null else stop;
                rows[i] = @intCast(p.ids.len);
                done[i] = p.last;
                if (!p.last and std.mem.indexOfScalar(u32, s.reuse.marks, @intCast(stop)) != null) if (s.reuse.hook) |k| k.at(k.ptr, s, @intCast(stop));
            }
        }

        /// TP2 `prefill_steps`: pair two long prompts as halves or batch short prompts into one shared pass.
        fn callTp2(self: *Cuda, r: anytype, ss: []const *lanes.Stream, max_rows: u32, rows: []u32, done: []bool, errs: []?anyerror) anyerror!void {
            const halves = @import("cuda_tp2_halves.zig");
            for (ss, 0..) |s, i| {
                const found = self.lanes.getPtr(s);
                if (found == null or found.?.filled == null) _ = self.open(s) catch |e| {
                    errs[i] = e;
                };
            }
            var ready: [share.max_parts]usize = undefined;
            var rem: [share.max_parts]usize = undefined;
            var nr: usize = 0;
            for (ss, 0..) |s, i| {
                if (errs[i] != null) continue;
                const l = self.lane(s) catch |e| {
                    errs[i] = e;
                    continue;
                };
                const at = l.filled orelse {
                    done[i] = true;
                    continue;
                };
                if (!joinableTp2(self, s, l)) {
                    if (i == 0) single(self, s, l, i, max_rows, rows, done, errs);
                    continue;
                }
                if (s.isCancelled()) {
                    s.keepInterruptedPrefill(@intCast(at));
                    errs[i] = error.Cancelled;
                    continue;
                }
                if (l.draft) |*d| if (l.seq.fed != at or d.drafted != 0) {
                    errs[i] = error.PositionMismatch;
                    continue;
                };
                ready[nr] = i;
                rem[nr] = s.prompt().len - at;
                nr += 1;
            }
            if (nr == 0) return;
            if (nr == 1) {
                const i = ready[0];
                const l = try self.lane(ss[i]);
                return single(self, ss[i], l, i, max_rows, rows, done, errs);
            }
            const budget = capped(chunk.passRows(&self.lanes, ss[ready[0]], self.engine.chunk, self.engine.busy_chunk), max_rows);
            const q16_wire = if (self.engine.tp2) |t| (t.sum_q16 or !t.sum_f32) else false;
            const slot_max: usize = if (q16_wire) 3072 else 2048;
            const tap_ok = if (self.dflash) |dr| dr.tap_rows >= 4096 else true;
            const half_lim: usize = if (tap_ok) slot_max else if (self.dflash) |dr| dr.tap_rows / 2 else 2048;
            const pair_budget = if (max_rows == 0) @max(self.engine.chunk, 2 * half_lim) else budget;
            const half_cap = @min(pair_budget / 2, half_lim);
            // Prefer pairing the two streams with the most remaining tokens (keeps solo chunk across all streams).
            var a_k: ?usize = null;
            var b_k: ?usize = null;
            for (0..nr) |k| {
                if (rem[k] < halves.from_rows) continue;
                if (a_k == null or rem[k] > rem[a_k.?]) {
                    b_k = a_k;
                    a_k = k;
                } else if (b_k == null or rem[k] > rem[b_k.?]) {
                    b_k = k;
                }
            }
            if (a_k != null and b_k != null and half_cap >= halves.from_rows) {
                const ia = ready[a_k.?];
                const ib = ready[b_k.?];
                const sa = ss[ia];
                const sb = ss[ib];
                const la = try self.lane(sa);
                const lb = try self.lane(sb);
                const ata = la.filled.?;
                const atb = lb.filled.?;
                const idsa = sa.prompt();
                const idsb = sb.prompt();
                const stopa = cutStop(sa, idsa, ata, half_cap);
                const stopb = cutStop(sb, idsb, atb, half_cap);
                const na = stopa - ata;
                const nb = stopb - atb;
                if (halves.fitsPair(self.engine, &la.seq, na, &lb.seq, nb)) {
                    self.engine.ngram.warmAhead(idsa, stopa, @min(idsa.len, stopa + na));
                    self.engine.ngram.warmAhead(idsb, stopb, @min(idsb.len, stopb + nb));
                    const taps = if (self.dflash) |dr| dr.promptTaps() else null;
                    const plena: usize = if (la.draft != null) idsa.len else 0;
                    const plenb: usize = if (lb.draft != null) idsb.len else 0;
                    const pair_mod = @import("cuda_rank_pair.zig");
                    const ka: pair_mod.TapRange = if (plena > 0) pair_mod.keptTapRange(ata, na, plena) else .{};
                    const kb: pair_mod.TapRange = if (plenb > 0) pair_mod.keptTapRange(atb, nb, plenb) else .{};
                    if (self.dflash) |dr| {
                        const h = r.forwardPairBegin(Tri, self.tri(), &la.seq, idsa[ata..stopa], stopa == idsa.len, plena, &lb.seq, idsb[atb..stopb], stopb == idsb.len, plenb, taps) catch |err| {
                            errs[ia] = err;
                            errs[ib] = err;
                            return;
                        };
                        var runs: [2]@import("dflash.zig").Run = undefined;
                        var nr_in: usize = 0;
                        var ingest_err: ?anyerror = null;
                        if (la.draft != null and ka.kept > 0) {
                            if (@import("dflash.zig").promptRun(la.slot.?.ring.ptr, dr.taps_prefill, ata + ka.skip, ka.kept, idsa.len, dr.tap_rows)) |opt| {
                                if (opt) |run| { runs[nr_in] = run; nr_in += 1; }
                            } else |err| ingest_err = err;
                        }
                        if (ingest_err == null and lb.draft != null and kb.kept > 0) {
                            if (@import("dflash.zig").promptRun(lb.slot.?.ring.ptr, dr.taps_prefill + ka.kept * @import("dflash.zig").TAP_ROW, atb + kb.skip, kb.kept, idsb.len, dr.tap_rows)) |opt| {
                                if (opt) |run| { runs[nr_in] = run; nr_in += 1; }
                            } else |err| ingest_err = err;
                        }
                        if (ingest_err == null and nr_in > 0) {
                            @import("dflash_ranks.zig").ingestRunsBatched(dr, self.stream, runs[0..nr_in]) catch |err| { ingest_err = err; };
                        }
                        r.ack(h) catch |err| {
                            errs[ia] = err;
                            errs[ib] = err;
                            return;
                        };
                        if (ingest_err) |err| {
                            errs[ia] = err;
                            errs[ib] = err;
                            return;
                        }
                        counts.shared += 1;
                        counts.streams += 2;
                        counts.rows += na + nb;
                        finishPartNoIngest(sa, la, ia, ata, na, stopa == idsa.len, rows, done);
                        finishPartNoIngest(sb, lb, ib, atb, nb, stopb == idsb.len, rows, done);
                        return;
                    }
                    r.forwardPair(Tri, self.tri(), &la.seq, idsa[ata..stopa], stopa == idsa.len, plena, &lb.seq, idsb[atb..stopb], stopb == idsb.len, plenb, taps) catch |err| {
                        errs[ia] = err;
                        errs[ib] = err;
                        return;
                    };
                    counts.shared += 1;
                    counts.streams += 2;
                    counts.rows += na + nb;
                    finishPartSkip(self, sa, la, ia, 0, ata, na, ka.skip, ka.kept, stopa == idsa.len, rows, done, errs);
                    finishPartSkip(self, sb, lb, ib, ka.kept, atb, nb, kb.skip, kb.kept, stopb == idsb.len, rows, done, errs);
                    return;
                }
            }
            // Otherwise batch short prompts into one TP2 sharedPrompt pass (<= 1024 rows fits the 20 MiB mailbox).
            var parts: [share.max_parts]share.Part = undefined;
            var who: [share.max_parts]usize = undefined;
            var starts: [share.max_parts]usize = undefined;
            var plens: [share.max_parts]usize = undefined;
            var np: usize = 0;
            var used: usize = 0;
            const sh_cap = @min(budget, @as(usize, 1024));
            for (ready[0..nr]) |i| {
                const s = ss[i];
                const l = try self.lane(s);
                const at = l.filled.?;
                const ids = s.prompt();
                if (used >= sh_cap) break;
                const stop = cutStop(s, ids, at, sh_cap - used);
                if (np > 0 and stop < ids.len and stop - at < min_join) continue;
                self.engine.ngram.warmAhead(ids, stop, @min(ids.len, stop + (stop - at)));
                parts[np] = .{ .seq = &l.seq, .ids = ids[at..stop], .last = stop == ids.len };
                who[np] = i;
                starts[np] = at;
                plens[np] = if (l.draft != null) ids.len else 0;
                used += stop - at;
                np += 1;
            }
            if (np == 0) return;
            if (np == 1) {
                const i = who[0];
                const l = try self.lane(ss[i]);
                return single(self, ss[i], l, i, max_rows, rows, done, errs);
            }
            const taps = if (self.dflash) |dr| dr.promptTaps() else null;
            if (self.dflash) |dr| {
                const h = r.sharedPromptBegin(Tri, self.tri(), parts[0..np], plens[0..np], taps, self.logits.ptr) catch |err| {
                    for (who[0..np]) |i| errs[i] = err;
                    return;
                };
                var runs: [share.max_parts]@import("dflash.zig").Run = undefined;
                var nr_in: usize = 0;
                var row0: usize = 0;
                var ingest_err: ?anyerror = null;
                for (parts[0..np], who[0..np], starts[0..np]) |p, i, at| {
                    const l = try self.lane(ss[i]);
                    if (ingest_err == null and l.draft != null and p.ids.len > 0) {
                        if (@import("dflash.zig").promptRun(l.slot.?.ring.ptr, dr.taps_prefill + row0 * @import("dflash.zig").TAP_ROW, at, p.ids.len, ss[i].prompt().len, dr.tap_rows)) |opt| {
                            if (opt) |run| { runs[nr_in] = run; nr_in += 1; }
                        } else |err| ingest_err = err;
                    }
                    row0 += p.ids.len;
                }
                if (ingest_err == null and nr_in > 0) {
                    @import("dflash_ranks.zig").ingestRunsBatched(dr, self.stream, runs[0..nr_in]) catch |err| { ingest_err = err; };
                }
                r.ack(h) catch |err| {
                    for (who[0..np]) |i| errs[i] = err;
                    return;
                };
                if (ingest_err) |err| {
                    for (who[0..np]) |i| errs[i] = err;
                    return;
                }
                counts.shared += 1;
                counts.streams += np;
                counts.rows += used;
                for (parts[0..np], who[0..np], starts[0..np]) |p, i, at| {
                    const l = try self.lane(ss[i]);
                    finishPartNoIngest(ss[i], l, i, at, p.ids.len, p.last, rows, done);
                }
                return;
            }
            r.sharedPrompt(Tri, self.tri(), parts[0..np], plens[0..np], taps, self.logits.ptr) catch |err| {
                for (who[0..np]) |i| errs[i] = err;
                return;
            };
            counts.shared += 1;
            counts.streams += np;
            counts.rows += used;
            var row0: usize = 0;
            for (parts[0..np], who[0..np], starts[0..np]) |p, i, at| {
                const l = try self.lane(ss[i]);
                finishPart(self, ss[i], l, i, row0, at, p.ids.len, p.last, rows, done, errs);
                row0 += p.ids.len;
            }
        }

        fn finishPartNoIngest(s: *lanes.Stream, l: anytype, i: usize, at: usize, n: usize, last: bool, rows: []u32, done: []bool) void {
            const stop = at + n;
            l.filled = if (last) null else stop;
            rows[i] = @intCast(n);
            done[i] = last;
            if (!last and std.mem.indexOfScalar(u32, s.reuse.marks, @intCast(stop)) != null) if (s.reuse.hook) |k| k.at(k.ptr, s, @intCast(stop));
        }

        fn cutStop(s: *const lanes.Stream, ids: []const u32, at: usize, room: usize) usize {
            var stop = @min(ids.len, at + @min(ids.len - at, room));
            if (stop < ids.len and stop - at >= 32) stop = at + ((stop - at) & ~@as(usize, 31));
            for (s.reuse.marks) |m| if (m > at and m < stop) {
                stop = m;
            };
            return stop;
        }

        fn finishPart(self: *Cuda, s: *lanes.Stream, l: anytype, i: usize, row0: usize, at: usize, n: usize, last: bool, rows: []u32, done: []bool, errs: []?anyerror) void {
            finishPartSkip(self, s, l, i, row0, at, n, 0, n, last, rows, done, errs);
        }

        fn finishPartSkip(self: *Cuda, s: *lanes.Stream, l: anytype, i: usize, row0: usize, at: usize, n: usize, skip: usize, kept: usize, last: bool, rows: []u32, done: []bool, errs: []?anyerror) void {
            const stop = at + n;
            if (self.dflash) |dr| if (l.draft != null and kept > 0) dr.promptAt(self.stream, &l.slot.?, row0, at + skip, kept, s.prompt().len) catch |err| {
                errs[i] = err;
                return;
            };
            l.filled = if (last) null else stop;
            rows[i] = @intCast(n);
            done[i] = last;
            if (!last and std.mem.indexOfScalar(u32, s.reuse.marks, @intCast(stop)) != null) if (s.reuse.hook) |k| k.at(k.ptr, s, @intCast(stop));
        }

        fn joinableTp2(self: *const Cuda, s: *const lanes.Stream, l: anytype) bool {
            return self.engine.tp2 != null and self.engine.pockets.mask() == 0 and s.images.len == 0 and l.seq.media == null and (l.draft == null or self.dflash != null);
        }

        /// The pass's rows under the host's cap (--decode-share's chunk hint; 0: none).
        fn capped(rows: usize, max_rows: u32) usize {
            return if (max_rows == 0) rows else @max(1, @min(rows, max_rows));
        }

        /// Whether the shared pass takes this stream: one GPU, text only, no head pass of its own to run on its rows.
        fn joinable(self: *const Cuda, s: *const lanes.Stream, l: anytype) bool {
            return self.ranks == null and s.images.len == 0 and l.seq.media == null and (l.draft == null or self.dflash != null);
        }

        /// The stream's own chunk, as `prefill_step` runs it.
        fn single(self: *Cuda, s: *lanes.Stream, l: anytype, i: usize, max_rows: u32, rows: []u32, done: []bool, errs: []?anyerror) void {
            const at = l.filled orelse {
                done[i] = true;
                return;
            };
            counts.alone += 1;
            done[i] = self.step(s, l, max_rows) catch |e| {
                errs[i] = e;
                return;
            };
            rows[i] = @intCast((l.filled orelse s.prompt().len) - at);
        }
    };
}
