// FITQ routed experts on Apple GPUs (SPEC 8.2), 1-16 token rows: the router's picks -> a work list of (expert item
#pragma once
#ifndef __METAL_VERSION__   // a Metal library is one text with the headers in order (sources.zig)
#include "fitq_epi.h"
#include "fitq_rot.h"
#endif

// Code ids: the host's Code enum order (fitq_plan.zig). Macros (not enum) so #if FQ_CODE_ON(...) sees the real ids.
#define FQ_CODE_T2 0
#define FQ_CODE_T2P5 1
#define FQ_CODE_T3 2
#define FQ_CODE_T3P5 3
#define FQ_CODE_T4 4
#define FQ_CODE_T5 5
#define FQ_CODE_T6 6
#define FQ_CODE_PLAIN8 7
#ifndef FQ_CODE_MASK
#define FQ_CODE_MASK 0xFFu
#endif
#define FQ_CODE_ON(C) (((FQ_CODE_MASK) & (1u << (C))) != 0u)

enum { FQ_MOE_TILE = 16, FQ_MOE_EXPERTS_MAX = 1024, FQ_MOE_PLAN_THREADS = 256 };
// The plane's token rows: an item's, up to FQ_MOE_TILE, or FQ_MMA_PLANE with the tensor-op unit (Metal without
#if FQ_METAL && !FQ_MPP
enum { FQ_PLANE_ROWS = FQ_MMA_PLANE };
#else
enum { FQ_PLANE_ROWS = FQ_MOE_TILE };
#endif

// One expert's matrix of one kind (40 bytes, as the CUDA MoeW): its weights in FILE order (packed tiles row-major
struct FqMoeW {
    FQ_DEV const fq_u32* w;
    FQ_DEV const fq_u16* srow;
    FQ_DEV const fq_u32* osign;
    float g, c;
    int bo, code;
};

// A matrix kind of a layer: every expert's record, the shape all share, the int8 rows it reads (by sorted pair), the
struct FqMoeSide {
    FQ_DEV const FqMoeW* w;   // [experts]
    int n, kt;                // rows, 64-column k-tiles (K = 64 kt)
    FQ_DEV const fq_i8* xq;   // [sorted pair][ldx]
    int ldx;
    FQ_DEV const float* xamax;
    FQ_DEV const int* xsum;
    FQ_DEV fq_u16* out;       // bf16 rows, ldo apart
    int ldo;
    int out_by_pair;          // 0: out row = sorted pair; 1: out row = its pair id (row topk + slot)
    FQ_DEV int* acc;          // null, or int32 sums [sorted pair][n128]
    int int_rows;             // without matrix units: items of <= int_rows token rows on fq_unit_int, else fq_unit_fma
    int stage;                // without matrix units: -1 each code's decode form (FqMoeStaged), 0 / 1 forced
    // K split (M5's matrix units; the host sets it only when every item has <= FQ_PLANE_ROWS rows): ksplit <= 1
    FQ_DEV int* part;
    int ksplit;
};

// The router plan: picks in, the sorted order and the items out (fitq_moe_plan writes them).
struct FqMoePlan {
    FQ_DEV const int* picks;  // [rows][topk]; an id outside [0, experts) is skipped
    int rows, topk, experts;
    FQ_DEV int* items;        // [rows topk][3]: expert, first sorted pair, pairs (<= 16)
    FQ_DEV int* head;         // [0] items, [1] routed pairs
    FQ_DEV int* sorted;       // [rows topk]: sorted pair -> pair id
    FQ_DEV int* pos;          // [rows topk]: pair id -> sorted pair, -1 when skipped
    // null, or [experts] a permutation of the expert ids: the items' order (a mixed-code layer's experts grouped by
    FQ_DEV const int* order;
};

// ---------------------------------------------------------------------------------------------------- the plan

struct FqPlanSmem {
    int cnt[FQ_MOE_EXPERTS_MAX];
    int start[FQ_MOE_EXPERTS_MAX];
    int istart[FQ_MOE_EXPERTS_MAX];
    int part[2][32];
};

// Exclusive prefix sums of (a, b) over the threadgroup in thread order, and their totals (every thread calls it).
FQ_FN void fq_tg_scan2(fq_ids id, FQ_TG FqPlanSmem* sm, int a, int b, FQ_TH int* ea, FQ_TH int* eb, FQ_TH int* ta,
                       FQ_TH int* tb) {
    const int pa = fq_simd_prefix_excl(a), pb = fq_simd_prefix_excl(b);
    if (id.lane == 31) {
        sm->part[0][id.sg] = pa + a;
        sm->part[1][id.sg] = pb + b;
    }
    fq_tg_barrier();
    int oa = 0, ob = 0, sa = 0, sb = 0;
    for (uint s = 0; s < id.nsg; ++s) {
        if (s < id.sg) {
            oa += sm->part[0][s];
            ob += sm->part[1][s];
        }
        sa += sm->part[0][s];
        sb += sm->part[1][s];
    }
    *ea = oa + pa;
    *eb = ob + pb;
    *ta = sa;
    *tb = sb;
    fq_tg_barrier();
}

// Sorted pairs and items of one call (one threadgroup). Within an expert, pairs keep their pair-id order, so the
FQ_FN void fq_moe_plan(fq_ids id, FQ_TG FqPlanSmem* sm, FqMoePlan p) {
    const int P = p.rows * p.topk, E = p.experts;
    for (int e = int(id.tid); e < E; e += int(id.ntid)) sm->cnt[e] = 0;
    fq_tg_barrier();
    for (int i = int(id.tid); i < P; i += int(id.ntid)) {
        const int e = p.picks[i];
        if (e >= 0 && e < E) fq_tg_atomic_add(&sm->cnt[e], 1);
    }
    fq_tg_barrier();
    // each thread scans a run of experts: run = ceil(E / threads); pairs in expert-id order, items in `order`
    const int run = (E + int(id.ntid) - 1) / int(id.ntid), e0 = int(id.tid) * run;
    int a = 0, b = 0;
    for (int k = e0; k < e0 + run && k < E; ++k) {
        a += sm->cnt[k];
        const int e = p.order != nullptr ? p.order[k] : k;
        b += (sm->cnt[e] + FQ_MOE_TILE - 1) / FQ_MOE_TILE;
    }
    int ea, eb, ta, tb;
    fq_tg_scan2(id, sm, a, b, &ea, &eb, &ta, &tb);
    for (int k = e0; k < e0 + run && k < E; ++k) {
        sm->start[k] = ea;
        ea += sm->cnt[k];
        const int e = p.order != nullptr ? p.order[k] : k;
        sm->istart[e] = eb;
        eb += (sm->cnt[e] + FQ_MOE_TILE - 1) / FQ_MOE_TILE;
    }
    fq_tg_barrier();
    for (int i = int(id.tid); i < P; i += int(id.ntid)) {
        const int e = p.picks[i];
        if (e < 0 || e >= E) {
            p.pos[i] = -1;
            continue;
        }
        int r = 0;
        for (int j = 0; j < i; ++j) r += p.picks[j] == e ? 1 : 0;
        const int s = sm->start[e] + r;
        p.sorted[s] = i;
        p.pos[i] = s;
        if (r % FQ_MOE_TILE == 0) {
            const int it = sm->istart[e] + r / FQ_MOE_TILE, left = sm->cnt[e] - r;
            p.items[3 * it] = e;
            p.items[3 * it + 1] = s;
            p.items[3 * it + 2] = left < FQ_MOE_TILE ? left : FQ_MOE_TILE;
        }
    }
    if (id.tid == 0) {
        p.head[0] = tb;
        p.head[1] = ta;
    }
}

// The plan of pairs already sorted by expert (a prompt chunk's own routing: off[e] = expert e's first slot, its
struct FqMoePlanSorted {
    FQ_DEV const int* off;   // [experts] each expert's first slot
    int experts, pairs;
    FQ_DEV int* items;
    FQ_DEV int* head;
    FQ_DEV int* sorted;
    FQ_DEV int* picks;
    int tile;
    FQ_DEV const int* order;   // null, or the items' expert order
};
FQ_FN void fq_moe_plan_sorted(fq_ids id, FQ_TG FqPlanSmem* sm, FqMoePlanSorted p) {
    const int E = p.experts, run = (E + int(id.ntid) - 1) / int(id.ntid), e0 = int(id.tid) * run;
    const int T = p.tile > 0 ? p.tile : int(FQ_MOE_TILE);
    int b = 0;
    for (int k = e0; k < e0 + run && k < E; ++k) {
        const int e = p.order != nullptr ? p.order[k] : k;
        const int cnt = (e + 1 < E ? p.off[e + 1] : p.pairs) - p.off[e];
        b += (cnt + T - 1) / T;
    }
    int ea, eb, ta, tb;
    fq_tg_scan2(id, sm, 0, b, &ea, &eb, &ta, &tb);
    for (int k = e0; k < e0 + run && k < E; ++k) {
        const int e = p.order != nullptr ? p.order[k] : k;
        const int first = p.off[e], cnt = (e + 1 < E ? p.off[e + 1] : p.pairs) - first;
        for (int j = 0; j < cnt; j += T) {
            p.items[3 * eb] = e;
            p.items[3 * eb + 1] = first + j;
            p.items[3 * eb + 2] = cnt - j < T ? cnt - j : T;
            ++eb;
        }
        for (int s = first; s < first + cnt; ++s) p.picks[s] = e;
    }
    for (int s = int(id.tid); s < p.pairs; s += int(id.ntid)) p.sorted[s] = s;
    if (id.tid == 0) {
        p.head[0] = tb;
        p.head[1] = p.pairs;
    }
}

// ------------------------------------------------------------------------------------------------ the producers

// The gate_up input group's producer, a threadgroup a token row r: x bf16 [rows][ldi] with the group's signs; the
struct FqMoeRotIn {
    FQ_DEV const fq_u16* x;
    int ldi, D;
    FQ_DEV const fq_u32* sg;   // input signs, null at rot_in 1
    FQ_DEV fq_i8* xq_tok;      // [rows][ldq] or null
    FQ_DEV float* amax_tok;
    FQ_DEV int* sum_tok;
    FQ_DEV fq_i8* xq;          // [sorted pair][ldq]
    int ldq;
    int plan;                  // 1: threadgroup 0 writes the plan too (no fitq_moe_plan launch)
    FQ_DEV float* xamax;
    FQ_DEV int* xsum;
};

// The producer's threadgroup memory: the rotation's, the plan's (threadgroup 0 with `plan`), the row's sorted places.
struct FqRotInSmem {
    FqRotSmem rot;
    FqPlanSmem plan;
    int rowpos[32];
};

// Sorted place of pair i (fq_moe_plan's order: by expert, then pair id), -1 when skipped; O(pairs).
FQ_FN int fq_moe_place(FqMoePlan p, int i) {
    const int e = p.picks[i], P = p.rows * p.topk;
    if (e < 0 || e >= p.experts) return -1;
    int s = 0;
    for (int j = 0; j < P; ++j) {
        const int f = p.picks[j];
        s += (f >= 0 && f < p.experts && (f < e || (f == e && j < i))) ? 1 : 0;
    }
    return s;
}

// Token row r's producer from its values already in registers (E a thread, signs applied): the entry a norm kernel
template <int E, int BS>
FQ_FN void fq_moe_rot_in_vals(fq_ids id, FQ_TG FqRotInSmem* sm, FqMoePlan p, FqMoeRotIn a, int r, FQ_TH float* v) {
    if (a.plan != 0 && id.tg == 0) {
        fq_moe_plan(id, &sm->plan, p);
        fq_tg_barrier();
    }
    if (int(id.tid) < p.topk) sm->rowpos[id.tid] = fq_moe_place(p, r * p.topk + int(id.tid));
    fq_tg_barrier();
    fq_rot_stages<E, BS>(id, &sm->rot, v);
    FqRotDst d;
    d.q = a.xq;
    d.ldq = a.ldq;
    d.amax = a.xamax;
    d.sum = a.xsum;
    d.rows = sm->rowpos;
    d.nrows = p.topk;
    if (a.xq_tok != nullptr) fq_rot_quant2<E>(id, &sm->rot, v, a.xq_tok + size_t(r) * a.ldq, a.amax_tok + r, a.sum_tok + r, d);
    else fq_rot_quant2<E>(id, &sm->rot, v, nullptr, nullptr, nullptr, d);
}

template <int E, int BS> FQ_FN void fq_moe_rot_in(fq_ids id, FQ_TG FqRotInSmem* sm, FqMoePlan p, FqMoeRotIn a) {
    const int r = int(id.tg);
    const int base = int(id.tid) * E;
    float v[E];
    FQ_UNROLL
    for (int j = 0; j < E; ++j) {
        const int i = base + j;
        v[j] = i < a.D ? fq_bf2f(a.x[size_t(r) * a.ldi + i]) : 0.0f;
        if (a.sg != nullptr && i < a.D) v[j] = fq_fneg_if(v[j], fq_sign_bit(a.sg, i));
    }
    fq_moe_rot_in_vals<E, BS>(id, sm, p, a, r, v);
}

// Sorted pair s's SiLU row and down producer, a threadgroup a sorted pair: h = gate_up's bf16 rows [sorted][ldh]
struct FqMoeActRot {
    FQ_DEV const fq_u16* h;
    int ldh, I;
    FQ_DEV fq_u16* act;
    int lda;
    FQ_DEV const fq_u32* signs;   // null at rot_in 1
    int sstride;
    FQ_DEV fq_i8* xq;             // [sorted pair][ldq]
    int ldq;
    FQ_DEV float* xamax;
    FQ_DEV int* xsum;
};
template <int E, int BS> FQ_FN void fq_moe_act_rot(fq_ids id, FQ_TG FqRotSmem* sm, FqMoePlan p, FqMoeActRot a) {
    const int s = int(id.tg);
    if (s >= p.head[1]) return;   // the whole threadgroup: past the routed pairs
    const int e = p.picks[p.sorted[s]];
    const FQ_DEV fq_u32* sg = a.signs != nullptr ? a.signs + size_t(e) * a.sstride : nullptr;
    fq_act_rot_row<E, BS>(id, sm, a.h + size_t(s) * a.ldh, a.I, a.act + size_t(s) * a.lda, sg,
                          a.xq + size_t(s) * a.ldq, a.ldq, a.xamax + s, a.xsum + s);
}

// Per-expert down producer from pre-computed BF16 activations (for families with custom MoE activations).
template <int E, int BS> FQ_FN void fq_moe_rot_act(fq_ids id, FQ_TG FqRotSmem* sm, FqMoePlan p, FqMoeActRot a) {
    const int s = int(id.tg);
    if (s >= p.head[1]) return;
    const int e = p.picks[p.sorted[s]];
    const FQ_DEV fq_u32* sg = a.signs != nullptr ? a.signs + size_t(e) * a.sstride : nullptr;
    fq_rot_row<E, BS>(id, sm, a.act + size_t(s) * a.lda, a.I, sg, a.xq + size_t(s) * a.ldq, a.ldq, a.xamax + s, a.xsum + s);
}

// ------------------------------------------------------------------------------------------------- the units

// Integer unit for GPUs without int8 matrix units (M1-M4) and the CPU's second path: the same int32 sums as
template <class Dec, class P>
FQ_FN void fq_int_row(P tile, int f, int tr, int c, FQ_DEV const fq_i8* xq, int ldx, int nt, FQ_TG int* plane) {
    fq_u32 q[4];
    fq_regs<Dec>(tile, f, q);
    for (int m = 0; m < nt; ++m) {
        const FQ_DEV fq_u32* xw = (const FQ_DEV fq_u32*)(xq + size_t(m) * ldx + 16 * c);
        int s = 0;
        FQ_UNROLL
        for (int i = 0; i < 4; ++i) {
            const fq_u32 a = xw[i];
            FQ_UNROLL
            for (int b = 0; b < 4; ++b) s += int((q[i] >> (8 * b)) & 255u) * fq_byte_i8(a, b);
        }
        fq_tg_atomic_add(&plane[m * 128 + 16 * tr + f], s);
    }
}
template <class Dec>
FQ_FN void fq_unit_int(fq_ids id, FQ_DEV const fq_u32* w, int n, int kt, int blk, FQ_DEV const fq_i8* xq, int ldx,
                       int nt, FQ_TG int* plane, bool staged) {
    const int K = 64 * kt, kc = K / 16, left = n / 16 - 8 * blk, trows = left < 8 ? left : 8;
    staged = staged && Dec::TURN;
    for (int e = int(id.tid); e < FQ_MOE_TILE * 128; e += int(id.ntid)) plane[e] = 0;
    fq_tg_barrier();
    for (int t = int(id.tid); t < trows * kc; t += int(id.ntid)) {
        const int tr = t / kc, c = t % kc;
        const auto tile = FqTileOf<Dec>::at(w, K, 8 * blk + tr, c);
        if (staged) {
            fq_u32 tw[Dec::WORDS];
            FQ_UNROLL
            for (int j = 0; j < Dec::WORDS; ++j) tw[j] = tile[j];
            FQ_UNROLL
            for (int f = 0; f < 16; ++f) fq_int_row<Dec>(tw, f, tr, c, xq, ldx, nt, plane);
        } else {
            for (int f = 0; f < 16; ++f) fq_int_row<Dec>(tile, f, tr, c, xq, ldx, nt, plane);
        }
    }
    fq_tg_barrier();
}

// Float multiply-add unit for GPUs without int8 matrix units (M1-M4) and the CPU's second path: the same int32 sums
template <class Dec, int TURN = Dec::TURN> struct FqFmaStage {
    static void fill(fq_ids id, FQ_TG fq_u32* st, FQ_DEV const fq_u32* w, int K, int R, int c0, int kc) {
        for (int j = int(id.lane); j < FQ_FMA_XCH / 16 * 64 / Dec::QCHUNK; j += 32) {
            const int p = j * Dec::QCHUNK / 64, t = j % (64 / Dec::QCHUNK);
            if (c0 + p < kc) {
                const FqTurned<Dec::WORDS> v{FqTileOf<Dec>::at(w, K, R, c0 + p), t * Dec::QCHUNK * Dec::QBITS / 32};
                FQ_UNROLL
                for (int i = 0; i < Dec::QCHUNK; ++i) st[64 * p + t * Dec::QCHUNK + i] = Dec::quad(v, i);
            }
        }
    }
};
template <class Dec> struct FqFmaStage<Dec, 0> {   // plain codes: their rows are read directly
    static void fill(fq_ids, FQ_TG fq_u32*, FQ_DEV const fq_u32*, int, int, int, int) {}
};
template <class Dec, class Smem>
FQ_FN void fq_unit_fma(fq_ids id, FQ_TG Smem* us, FQ_DEV const fq_u32* w, int n, int kt, int blk,
                       FQ_DEV const fq_i8* xq, int ldx, int nt, FQ_TG int* plane, bool staged) {
    enum { XC = FQ_FMA_XCH / 16 };   // tile columns a chunk
    const int K = 64 * kt, kc = K / 16, left = n / 16 - 8 * blk, trows = left < 8 ? left : 8;
    const int f = int(id.lane) & 15, h = int(id.lane) >> 4;
    staged = staged && Dec::TURN;
    FQ_TG fq_u32* st = us->st + int(id.sg) * (XC * 64);
    int s[2][FQ_SIMT_TOK];
    FQ_UNROLL
    for (int i = 0; i < 2; ++i) {
        FQ_UNROLL
        for (int m = 0; m < FQ_SIMT_TOK; ++m) s[i][m] = 0;
    }
    for (int c0 = 0; c0 < kc; c0 += XC) {
        fq_tg_barrier();   // the previous chunk's readers are done
        for (int e = int(id.tid); e < nt * FQ_FMA_XCH; e += int(id.ntid)) {
            const int m = e / FQ_FMA_XCH, col = 16 * c0 + e % FQ_FMA_XCH;
            us->xf[e] = col < K ? float(xq[size_t(m) * ldx + col]) : 0.0f;
        }
        fq_tg_barrier();
        FQ_UNROLL
        for (int i = 0; i < 2; ++i) {
            const int tr = int(id.sg) + int(id.nsg) * i;
            if (tr >= trows) continue;
            if (staged) {
                FqFmaStage<Dec>::fill(id, st, w, K, 8 * blk + tr, c0, kc);
                fq_sg_barrier();
            }
            for (int c = c0 + h; c < c0 + XC && c < kc; c += 2) {
                fq_u32 q[4];
                if (staged) {
                    FQ_UNROLL
                    for (int j = 0; j < 4; ++j) q[j] = st[64 * (c - c0) + 4 * f + j];
                } else {
                    fq_regs<Dec>(FqTileOf<Dec>::at(w, K, 8 * blk + tr, c), f, q);
                }
                float wf[16];
                FQ_UNROLL
                for (int e = 0; e < 16; ++e) wf[e] = float((q[e >> 2] >> (8 * (e & 3))) & 255u);
                const FQ_TG float* xc = us->xf + 16 * (c - c0);
                FQ_UNROLL
                for (int m = 0; m < FQ_SIMT_TOK; ++m) {
                    if (m < nt) {
                        float d = 0.0f;
                        FQ_UNROLL
                        for (int e = 0; e < 16; ++e) d = FQ_FMAF(wf[e], xc[m * FQ_FMA_XCH + e], d);
                        s[i][m] += int(d);
                    }
                }
            }
            if (staged) fq_sg_barrier();   // the next tile row rewrites the staging
        }
    }
    FQ_UNROLL
    for (int i = 0; i < 2; ++i) {
        const int tr = int(id.sg) + int(id.nsg) * i;
        FQ_UNROLL
        for (int m = 0; m < FQ_SIMT_TOK; ++m) s[i][m] += fq_shfl_xor(s[i][m], 16u);
        if (h == 0 && tr < trows) {
            FQ_UNROLL
            for (int m = 0; m < FQ_SIMT_TOK; ++m)
                if (m < nt) plane[m * 128 + 16 * tr + f] = s[i][m];
        }
    }
    fq_tg_barrier();
}

#if (FQ_METAL && !FQ_MPP && FQ_MMA_WIDE) || !FQ_METAL || FQ_MPP
// The epilogue of an item's rows m0 .. m1 - 1 of block blk: plane row m - m0 holds row m's int32 sums; each row into
FQ_FN void fq_moe_epi(fq_ids id, FQ_TG const int* plane, FqMoePlan p, FqMoeSide s, FqMoeW W, int first, int m0, int m1,
                      int blk) {
    const int n128 = (s.n + 127) / 128 * 128;
    FqEpi ep;
    ep.srow = W.srow;
    ep.osign = W.osign;
    ep.g = W.g;
    ep.c = W.c;
    ep.bo = W.bo;
    for (int m = m0 + int(id.sg); m < m1; m += int(id.nsg)) {
        const int sp = first + m, orow = s.out_by_pair ? p.sorted[sp] : sp;
        fq_epi_a8(id.lane, plane + (m - m0) * 128, blk, s.n, ep, s.xamax[sp], s.xsum[sp], s.out + size_t(orow) * s.ldo);
        if (s.acc != nullptr)
            for (int r = int(id.lane); r < 128 && blk * 128 + r < s.n; r += 32)
                s.acc[size_t(sp) * n128 + blk * 128 + r] = plane[(m - m0) * 128 + r];
    }
}
#endif

// What the tensor-op unit needs to run the epilogue of an item larger than the plane itself.
