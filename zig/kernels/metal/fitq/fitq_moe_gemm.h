// FITQ Metal MoE MMA/wide/split GEMM dispatch (split from fitq_moe.h).
struct FqMmaEpi {
    FqMoePlan p;
    FqMoeSide s;
    FqMoeW W;
    int first, blk;
};

#if !FQ_METAL || FQ_MPP
// M5 (int8 matrix units), items of up to FQ_I8_TOK token rows (the prompt chunks' sorted plans): fq_prompt_tile's
enum { FQ_I8_TOK = 4 * FQ_UNIT_TOK };
#define FQ_I8_PART(G, D)                                                                                                \
    if (part == (G) && live)                                                                                            \
        for (int i = 0; i < int(D.get_capacity()); ++i) {                                                             \
            const auto ix = D.get_multidimensional_index(i);                                                            \
            const int m = int(ix[1]);                                                                                   \
            const int row = 32 * p + (runs.mode == 4 ? fq_fill4_row(int(ix[0])) : int(ix[0]));                         \
            if (16 * (G) + m < nt) plane[m * 128 + row] = D[i] + (Dec::XOR8 != 0 ? 128 * xsum[16 * (G) + m] : 0);      \
        }
template <class Dec, int FILL = FQ_FILL>
FQ_FN void fq_unit_i8_wide(fq_ids id, FQ_DEV const fq_u32* w, int n, int kt, int blk, FQ_DEV const fq_i8* xq, int ldx,
                           FQ_DEV const int* xsum, int nt, FQ_TG int* plane, FQ_TH const FqMmaEpi* ep) {
#if FQ_METAL && FQ_MPP && !defined(FQ_V1_FALLBACK)
    (void)w; (void)n; (void)kt; (void)xq; (void)ldx; (void)xsum;
    fq_moe_v2_pgemm<Dec>(id, plane, (FQ_TG fq_u32*)plane, ep->p, ep->s, ep->W, ep->first, nt, blk, FQ_PLANE_ROWS);
    return;
#endif
    const int K = 64 * kt, left = n / 16 - 8 * blk, trows = left < 8 ? left : 8;
    const fq_u32 x8 = fq_u32(Dec::XOR8) * 0x01010101u;
    constexpr auto desc = matmul2d_descriptor(16, 32, 16, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    auto lt = op.template get_left_input_cooperative_tensor<fq_mi8, fq_mi8, int>();
    auto rt = op.template get_right_input_cooperative_tensor<fq_mi8, fq_mi8, int>();
    constexpr bool FQ_CAN4 = (FILL == 4) && Dec::TURN && (Dec::QBITS % 4 == 0);
    constexpr bool FQ_CAN3 = false;
    constexpr bool FQ_CAN2 = (FILL == 2) && FqTileOf<Dec>::SHFL;
    constexpr bool FQ_CAN1 = (FILL != 0);
    FqRuns runs = fq_runs_of<Dec>(rt, FILL == 3 ? 1 : FILL);   // fill 3 stages a column for 16 rows only
    if (runs.mode == 3) runs.mode = 1;                          // (fill 4's fall-back here: fill 1)
    FQ_TG const fq_u32* const stage = (FQ_TG const fq_u32*)0;   // never read: runs.mode is never 3
    auto d0 = op.template get_destination_cooperative_tensor<FQ_NOAS(lt), FQ_NOAS(rt), int>();
    auto d1 = op.template get_destination_cooperative_tensor<FQ_NOAS(lt), FQ_NOAS(rt), int>();
    auto d2 = op.template get_destination_cooperative_tensor<FQ_NOAS(lt), FQ_NOAS(rt), int>();
    auto d3 = op.template get_destination_cooperative_tensor<FQ_NOAS(lt), FQ_NOAS(rt), int>();
    for (int i = 0; i < int(d0.get_capacity()); ++i) d0[i] = d1[i] = d2[i] = d3[i] = 0;
    const int p = int(id.sg), m0 = 0, mt = nt;
    const FQ_DEV int* const rows_in = (const FQ_DEV int*)0;
    const bool live = 2 * p < trows;
    if (live) {
        for (int g0 = 0; FQ_CAN4 && runs.mode == 4 && g0 < 4 * kt; g0 += 4) {
            FQ_UNROLL
            for (int j = 0; j < 4; ++j) {
                FQ_FILL_RIGHT4(p, j)
                FQ_PROMPT_OPS4(0, d0, j)
                FQ_PROMPT_OPS4(1, d1, j)
                FQ_PROMPT_OPS4(2, d2, j)
                FQ_PROMPT_OPS4(3, d3, j)
            }
        }
        for (int kc = 0; (!FQ_CAN4 || runs.mode != 4) && kc < 4 * kt; ++kc) {
            FQ_FILL_RIGHT(p)
            FQ_PROMPT_OPS(0, d0)
            FQ_PROMPT_OPS(1, d1)
            FQ_PROMPT_OPS(2, d2)
            FQ_PROMPT_OPS(3, d3)
        }
    }
    for (int part = 0; 16 * part < nt; ++part) {
        fq_tg_barrier();   // the plane's previous readers are done
        FQ_I8_PART(0, d0)
        FQ_I8_PART(1, d1)
        FQ_I8_PART(2, d2)
        FQ_I8_PART(3, d3)
        fq_tg_barrier();
        fq_moe_epi(id, plane, ep->p, ep->s, ep->W, ep->first, 16 * part, nt < 16 * part + 16 ? nt : 16 * part + 16, ep->blk);
    }
    fq_tg_barrier();   // the plane is the next unit's
}
#undef FQ_I8_PART
#endif

#if FQ_METAL && !FQ_MPP
// Tensor-op unit for Metal GPUs without int8 matrix units (M1-M4): Metal 4's 16x32x16 operation on the simdgroups
FQ_FN void fq_mma(thread tfp::frag<float>& lo, thread tfp::frag<float>& hi, thread const tfp::frag<bfloat>& a,
                  thread const tfp::frag<bfloat>& b0, thread const tfp::frag<bfloat>& b1) {
    using namespace mpp::tensor_ops;
    constexpr auto shape = matmul2d_descriptor(16, 32, 16, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<shape, execution_simdgroup> op;
    auto left = op.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    auto right = op.template get_right_input_cooperative_tensor<bfloat, bfloat, float>();
    auto acc = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(left)>,
                                                              metal::remove_addrspace_t<decltype(right)>, float>();
    FQ_UNROLL
    for (short e = 0; e < 8; e++) {
        const short j = (e >> 2) * 8 + (e & 3);
        left[e] = a[e];
        right[j] = b0[e];
        right[j + 4] = b1[e];
        acc[j] = lo[e];
        acc[j + 4] = hi[e];
    }
    op.run(left, right, acc);
    FQ_UNROLL
    for (short e = 0; e < 8; e++) {
        const short j = (e >> 2) * 8 + (e & 3);
        lo[e] = acc[j];
        hi[e] = acc[j + 4];
    }
}

// nt <= FQ_MMA_TOK token rows: up to four 16-row token groups share each decoded chunk. Tiles decode from registers
template <class Dec, class Smem>
FQ_FN void fq_unit_mma(fq_ids id, FQ_TG Smem* us, FQ_DEV const fq_u32* w, int n, int kt, int blk,
                       FQ_DEV const fq_i8* xq, int ldx, int nt, FQ_TG int* plane, thread const FqMmaEpi* ep) {
    using namespace tfp;
    enum { LD = FQ_MMA_XCH, XC = FQ_MMA_XCH / 16, G = FQ_MMA_TOK / 16, PG = FQ_PLANE_ROWS / 16 };
    const int K = 64 * kt, kc = K / 16, left = n / 16 - 8 * blk, trows = left < 8 ? left : 8;
    const int f = int(id.lane) & 15, h = int(id.lane) >> 4;
    FQ_TG bfloat* wb = us->wb + int(id.sg) * (32 * LD);
    const short2 home = frag_home(ushort(id.lane));
    int s[G][2][8];   // token group, tile row (g, g + 4), element
    FQ_UNROLL
    for (int t = 0; t < G; ++t) {
        FQ_UNROLL
        for (int i = 0; i < 2; ++i) {
            FQ_UNROLL
            for (int e = 0; e < 8; ++e) s[t][i][e] = 0;
        }
    }
    for (int c0 = 0; c0 < kc; c0 += XC) {
        fq_tg_barrier();   // the previous chunk's readers are done
        for (int e = int(id.tid); e < FQ_MMA_TOK * LD; e += int(id.ntid)) {
            const int m = e / LD, col = 16 * c0 + e % LD;
            us->xb[e] = bfloat(m < nt && col < K ? float(xq[size_t(m) * ldx + col]) : 0.0f);
        }
        FQ_UNROLL
        for (int i = 0; i < 2; ++i) {   // lane (f, h): row f of tile column c0 + h, tile rows g and g + 4
            const int tr = int(id.sg) + 4 * i, c = c0 + h;
            fq_u32 q[4] = {0u, 0u, 0u, 0u};
            if (tr < trows && c < kc) fq_regs<Dec>(FqTileOf<Dec>::at(w, K, 8 * blk + tr, c), f, q);
            FQ_TG bfloat* row = wb + (16 * i + f) * LD + 16 * h;
            FQ_UNROLL
            for (int e = 0; e < 16; ++e) row[e] = bfloat(float((q[e >> 2] >> (8 * (e & 3))) & 255u));
        }
        fq_tg_barrier();   // the token rows (every simdgroup's) and this simdgroup's weight rows are in place
        FQ_UNROLL
        for (int t = 0; t < G; ++t) {
            if (16 * t >= nt) continue;
            frag<float> lo(0.0f), hi(0.0f);
            FQ_UNROLL
            for (int kk = 0; kk < LD; kk += 16) {
                frag<bfloat> a, b0, b1;
                // token rows staged once a chunk for all four simdgroups: reading them from device memory in each
                frag_get(a, (const threadgroup bfloat*)us->xb, LD, 16 * t, kk, home);
                frag_get_t(b0, (const threadgroup bfloat*)wb, LD, 0, kk, home);
                frag_get_t(b1, (const threadgroup bfloat*)wb, LD, 16, kk, home);
                fq_mma(lo, hi, a, b0, b1);
            }
            FQ_UNROLL
            for (int e = 0; e < 8; ++e) {
                s[t][0][e] += int(lo[e]);
                s[t][1][e] += int(hi[e]);
            }
        }
    }
    // lo / hi: tokens 16 t + home.y + (e >> 2) 8, rows home.x + TF_COL(e) of tile rows g and g + 4; the plane takes
    FQ_UNROLL
    for (int part = 0; part < G / PG; ++part) {
        if (part * FQ_PLANE_ROWS >= nt) continue;
        if (part > 0) fq_tg_barrier();   // the previous part's epilogue has read the plane
        FQ_UNROLL
        for (int u = 0; u < PG; ++u) {
            const int t = part * PG + u;
            FQ_UNROLL
            for (int i = 0; i < 2; ++i) {
                const int tr = int(id.sg) + 4 * i;
                if (tr >= trows) continue;
                FQ_UNROLL
                for (int e = 0; e < 8; ++e) {
                    const int m = 16 * t + home.y + (e >> 2) * 8, r = home.x + TF_COL(e);
                    if (m < nt) plane[(m - part * FQ_PLANE_ROWS) * 128 + 16 * tr + r] = s[t][i][e];
                }
            }
        }
        fq_tg_barrier();
#if FQ_MMA_WIDE
        if (ep != nullptr) {
            const int m0 = part * FQ_PLANE_ROWS, m1 = nt < m0 + FQ_PLANE_ROWS ? nt : m0 + FQ_PLANE_ROWS;
            fq_moe_epi(id, plane, ep->p, ep->s, ep->W, ep->first, m0, m1, ep->blk);
        }
#endif
    }
#if FQ_MMA_WIDE
    if (ep != nullptr) fq_tg_barrier();   // the plane is the next unit's
#endif
}
#endif

// Per code: whether the units decode tiles with compile-time window offsets (staged / from registers) rather than
template <class Dec> struct FqMoeStaged {
    enum { value = 0 };
};

// The unit of the build: M5's matrix units (MPP: fitq_rows.h's fq_unit_i8), or without them the integer unit for
template <class Dec, bool MPP> struct FqMoeUnit {
    static void run(fq_ids id, FQ_TG FqUnitSmem* us, FQ_DEV const fq_u32* w, int n, int kt, int blk,
                    FQ_DEV const fq_i8* xq, int ldx, FQ_DEV const int*, int nt, FQ_TG int* plane, int int_rows,
                    int stage) {
        const bool staged = (stage < 0 || stage == 3) ? bool(FqMoeStaged<Dec>::value) : stage == 1;
        if (nt <= int_rows) fq_unit_int<Dec>(id, w, n, kt, blk, xq, ldx, nt, plane, staged);
#if FQ_METAL && !FQ_MPP
        else if (nt > FQ_MOE_TILE || stage == 2 || (stage == 3 && nt >= 8)) fq_unit_mma<Dec>(id, us, w, n, kt, blk, xq, ldx, nt, plane, nullptr);
#endif
        else fq_unit_fma<Dec>(id, us, w, n, kt, blk, xq, ldx, nt, plane, staged);
    }
};
#if !FQ_METAL || FQ_MPP
// M5 on: items of at most FQ_SIMT_ROWS token rows go to the integer unit (decode + int32 dot on the ALU, no matrix
#ifndef FQ_SIMT_ROWS
#define FQ_SIMT_ROWS 0
#endif
#if !FQ_METAL
inline int fq_simt_rows = FQ_SIMT_ROWS;
#define FQ_SIMT_ROWS_NOW fq_simt_rows
#else
#define FQ_SIMT_ROWS_NOW FQ_SIMT_ROWS
#endif
template <class Dec> struct FqMoeUnit<Dec, true> {
    static void run(fq_ids id, FQ_TG FqUnitSmem* us, FQ_DEV const fq_u32* w, int n, int kt, int blk,
                    FQ_DEV const fq_i8* xq, int ldx, FQ_DEV const int* xsum, int nt, FQ_TG int* plane, int,
                    int stage) {
#if !FQ_METAL || FQ_SIMT_ROWS > 0
        if (nt <= FQ_SIMT_ROWS_NOW) {
            const bool staged = (stage < 0 || stage == 3) ? bool(FqMoeStaged<Dec>::value) : stage == 1;
            fq_unit_int<Dec>(id, w, n, kt, blk, xq, ldx, nt, plane, staged);
        } else
#else
        (void)stage;
#endif
        {
            fq_unit_i8<Dec>(id, us, w, n, kt, blk, xq, ldx, xsum, nt, plane);
        }
    }
};
#endif
template <class Dec, bool MPP>
FQ_FN void fq_moe_unit(fq_ids id, FQ_TG FqUnitSmem* us, FQ_DEV const fq_u32* w, int n, int kt, int blk,
                       FQ_DEV const fq_i8* xq, int ldx, FQ_DEV const int* xsum, int nt, FQ_TG int* plane, int int_rows,
                       int stage) {
    FqMoeUnit<Dec, MPP>::run(id, us, w, n, kt, blk, xq, ldx, xsum, nt, plane, int_rows, stage);
}

// ----------------------------------------------------------------------------------------- the grouped matrices

struct FqMoeSmem {
    int plane[FQ_PLANE_ROWS * 128];
    FqUnitSmem unit;
};

// Item `it`, block `blk` of one matrix kind: the code type's unit (uniform over the threadgroup), then the epilogue
template <bool MPP, bool WIDE = true>
FQ_FN void fq_moe_block(fq_ids id, FQ_TG FqMoeSmem* sm, FqMoePlan p, FqMoeSide s, int it, int blk) {
    const int e = p.items[3 * it], first = p.items[3 * it + 1], nt = p.items[3 * it + 2];
    const FqMoeW W = s.w[e];
    const FQ_DEV fq_i8* xq = s.xq + size_t(first) * s.ldx;
    const FQ_DEV int* xs = s.xsum + first;
#if FQ_METAL && !FQ_MPP && FQ_MMA_WIDE
    if (WIDE && nt > FQ_PLANE_ROWS) {
        const FqMmaEpi ep{p, s, W, first, blk};
#define FQ_MOE_WIDE(D) fq_unit_mma<D>(id, &sm->unit, W.w, s.n, s.kt, blk, xq, s.ldx, nt, sm->plane, &ep)
        switch (W.code) {
#if FQ_CODE_ON(FQ_CODE_T2)
        case FQ_CODE_T2: FQ_MOE_WIDE(Fq10T2); break;
#endif
#if FQ_CODE_ON(FQ_CODE_T3P5)
        case FQ_CODE_T3P5: FQ_MOE_WIDE(Fq10T3p5); break;
#endif
#if FQ_CODE_ON(FQ_CODE_T4)
        case FQ_CODE_T4: FQ_MOE_WIDE(Fq10T4); break;
#endif
#if FQ_CODE_ON(FQ_CODE_T5)
        case FQ_CODE_T5: FQ_MOE_WIDE(Fq10T5); break;
#endif
#if FQ_CODE_ON(FQ_CODE_T6)
        case FQ_CODE_T6: FQ_MOE_WIDE(Fq10T6); break;
#endif
#if FQ_CODE_ON(FQ_CODE_T2P5)
        case FQ_CODE_T2P5: FQ_MOE_WIDE(Fq10T2p5); break;
#endif
#if FQ_CODE_ON(FQ_CODE_T3)
        case FQ_CODE_T3: FQ_MOE_WIDE(Fq10T3); break;
#endif
#if FQ_CODE_ON(FQ_CODE_PLAIN8)
        case FQ_CODE_PLAIN8: FQ_MOE_WIDE(FqT8); break;
#endif
        default: break;
        }
#undef FQ_MOE_WIDE
        return;
    }
#endif
#if !FQ_METAL || FQ_MPP
    if (WIDE && MPP && nt > FQ_PLANE_ROWS) {   // M5: an item of up to FQ_I8_TOK rows (sorted plans), decoded once
        const FqMmaEpi ep{p, s, W, first, blk};
#define FQ_MOE_WIDE(D) fq_unit_i8_wide<D>(id, W.w, s.n, s.kt, blk, xq, s.ldx, xs, nt, sm->plane, &ep)
        switch (W.code) {
#if FQ_CODE_ON(FQ_CODE_T2)
        case FQ_CODE_T2: FQ_MOE_WIDE(Fq10T2); break;
#endif
#if FQ_CODE_ON(FQ_CODE_T3P5)
        case FQ_CODE_T3P5: FQ_MOE_WIDE(Fq10T3p5); break;
#endif
#if FQ_CODE_ON(FQ_CODE_T4)
        case FQ_CODE_T4: FQ_MOE_WIDE(Fq10T4); break;
#endif
#if FQ_CODE_ON(FQ_CODE_T5)
        case FQ_CODE_T5: FQ_MOE_WIDE(Fq10T5); break;
#endif
#if FQ_CODE_ON(FQ_CODE_T6)
        case FQ_CODE_T6: FQ_MOE_WIDE(Fq10T6); break;
#endif
#if FQ_CODE_ON(FQ_CODE_T2P5)
        case FQ_CODE_T2P5: FQ_MOE_WIDE(Fq10T2p5); break;
#endif
#if FQ_CODE_ON(FQ_CODE_T3)
        case FQ_CODE_T3: FQ_MOE_WIDE(Fq10T3); break;
#endif
#if FQ_CODE_ON(FQ_CODE_PLAIN8)
        case FQ_CODE_PLAIN8: FQ_MOE_WIDE(FqT8); break;
#endif
        default: break;
        }
#undef FQ_MOE_WIDE
        return;
    }
#endif
#define FQ_MOE_UNIT(D)                                                                                                 \
    fq_moe_unit<D, MPP>(id, &sm->unit, W.w, s.n, s.kt, blk, xq, s.ldx, xs, nt, sm->plane, s.int_rows, s.stage)
    switch (W.code) {
#if FQ_CODE_ON(FQ_CODE_T2)
    case FQ_CODE_T2: FQ_MOE_UNIT(Fq10T2); break;
#endif
#if FQ_CODE_ON(FQ_CODE_T3P5)
    case FQ_CODE_T3P5: FQ_MOE_UNIT(Fq10T3p5); break;
#endif
#if FQ_CODE_ON(FQ_CODE_T4)
    case FQ_CODE_T4: FQ_MOE_UNIT(Fq10T4); break;
#endif
#if FQ_CODE_ON(FQ_CODE_T5)
    case FQ_CODE_T5: FQ_MOE_UNIT(Fq10T5); break;
#endif
#if FQ_CODE_ON(FQ_CODE_T6)
    case FQ_CODE_T6: FQ_MOE_UNIT(Fq10T6); break;
#endif
#if FQ_CODE_ON(FQ_CODE_T2P5)
    case FQ_CODE_T2P5: FQ_MOE_UNIT(Fq10T2p5); break;
#endif
#if FQ_CODE_ON(FQ_CODE_T3)
    case FQ_CODE_T3: FQ_MOE_UNIT(Fq10T3); break;
#endif
#if FQ_CODE_ON(FQ_CODE_PLAIN8)
    case FQ_CODE_PLAIN8: FQ_MOE_UNIT(FqT8); break;
#endif
    default: break;   // the loader admits no other code
    }
#undef FQ_MOE_UNIT
    // the epilogue inline, as in the build the 2-row units were measured on (22 Nov 17:13); fq_moe_epi serves only
    const int n128 = (s.n + 127) / 128 * 128;
    FqEpi ep;
    ep.srow = W.srow;
    ep.osign = W.osign;
    ep.g = W.g;
    ep.c = W.c;
    ep.bo = W.bo;
    for (int m = int(id.sg); m < nt; m += int(id.nsg)) {
        const int sp = first + m, orow = s.out_by_pair ? p.sorted[sp] : sp;
        fq_epi_a8(id.lane, sm->plane + m * 128, blk, s.n, ep, s.xamax[sp], s.xsum[sp], s.out + size_t(orow) * s.ldo);
        if (s.acc != nullptr)
            for (int r = int(id.lane); r < 128 && blk * 128 + r < s.n; r += 32)
                s.acc[size_t(sp) * n128 + blk * 128 + r] = sm->plane[m * 128 + r];
    }
    fq_tg_barrier();   // the plane is the next unit's
}

#if !FQ_METAL || FQ_MPP
// A K-split unit (FqMoeSide::ksplit > 1): item `it`, block `blk`, split `ks` = tile columns [c0, c1) of the K in
FQ_FN void fq_moe_split_unit(fq_ids id, FQ_TG FqMoeSmem* sm, FqMoePlan p, FqMoeSide s, int it, int blk, int ks) {
    const int e = p.items[3 * it], first = p.items[3 * it + 1], nt = p.items[3 * it + 2];
    const FqMoeW W = s.w[e];
    const int run = 4 * ((s.kt + s.ksplit - 1) / s.ksplit), c0 = ks * run;
    const int c1 = c0 + run < 4 * s.kt ? c0 + run : 4 * s.kt;
    const FQ_DEV fq_i8* xq = s.xq + size_t(first) * s.ldx;
    const FQ_DEV int* xs = s.xsum + first;
#define FQ_MOE_SPLIT(D) fq_unit_i8_cols<D>(id, W.w, s.n, s.kt, blk, xq, s.ldx, xs, nt, sm->plane, c0, c1, ks == 0)
    switch (W.code) {
#if FQ_CODE_ON(FQ_CODE_T2)
    case FQ_CODE_T2: FQ_MOE_SPLIT(Fq10T2); break;
#endif
#if FQ_CODE_ON(FQ_CODE_T3P5)
    case FQ_CODE_T3P5: FQ_MOE_SPLIT(Fq10T3p5); break;
#endif
#if FQ_CODE_ON(FQ_CODE_T4)
    case FQ_CODE_T4: FQ_MOE_SPLIT(Fq10T4); break;
#endif
#if FQ_CODE_ON(FQ_CODE_T5)
    case FQ_CODE_T5: FQ_MOE_SPLIT(Fq10T5); break;
#endif
#if FQ_CODE_ON(FQ_CODE_T6)
    case FQ_CODE_T6: FQ_MOE_SPLIT(Fq10T6); break;
#endif
#if FQ_CODE_ON(FQ_CODE_T2P5)
    case FQ_CODE_T2P5: FQ_MOE_SPLIT(Fq10T2p5); break;
#endif
#if FQ_CODE_ON(FQ_CODE_T3)
    case FQ_CODE_T3: FQ_MOE_SPLIT(Fq10T3); break;
#endif
#if FQ_CODE_ON(FQ_CODE_PLAIN8)
    case FQ_CODE_PLAIN8: FQ_MOE_SPLIT(FqT8); break;
#endif
    default: break;   // the loader admits no other code
    }
#undef FQ_MOE_SPLIT
#if FQ_METAL && FQ_MPP && !defined(FQ_V1_FALLBACK)
    const int nblk = (s.n + 127) / 128;
    const size_t base = (size_t(first) * nblk + size_t(blk) * nt) * s.ksplit;
    for (int i = int(id.tid); i < nt * 128; i += int(id.ntid)) {
        const int m = i >> 7, r = i & 127;
        s.part[(base + size_t(m) * s.ksplit + ks) * 128 + r] = sm->plane[i];
    }
#else
    const int n128 = (s.n + 127) / 128 * 128, P = p.rows * p.topk;
    for (int i = int(id.tid); i < nt * 128; i += int(id.ntid)) {
        const int row = blk * 128 + i % 128;
        if (row < s.n) s.part[(size_t(ks) * P + first + i / 128) * n128 + row] = sm->plane[i];
    }
#endif
    fq_tg_barrier();   // the plane is the next unit's
}

// After a K-split launch (fitq_moe_reduce): persistent threadgroups walk units (item, block) as fq_moe_gemm's; the
FQ_FN void fq_moe_reduce(fq_ids id, FQ_TG int* plane, FqMoePlan p, FqMoeSide s) {
    const int nblk = (s.n + 127) / 128, total = p.head[0] * nblk, n128 = nblk * 128;
#if FQ_METAL && FQ_MPP && !defined(FQ_V1_FALLBACK)
    const int ks_n = s.ksplit, chunks = ((p.rows < 16 ? p.rows : 16) + 3) >> 2;
    for (int uc = int(id.tg); uc < total * chunks; uc += int(id.ntg)) {
        const int u = uc / chunks, ch = uc % chunks;
        const int it = u / nblk, blk = u % nblk, first = p.items[3 * it + 1], nt = p.items[3 * it + 2];
        const int m = ch * 4 + int(id.sg);
        if (m < nt) {
            const size_t base = (size_t(first) * nblk + size_t(blk) * nt + m) * ks_n;
            int4 acc = int4(0);
            const device int4* src = (const device int4*)(s.part + base * 128) + id.lane;
            for (int ks = 0; ks < ks_n; ++ks) acc += src[ks * 32];
            ((threadgroup int4*)(plane + int(id.sg) * 128))[id.lane] = acc;
            simdgroup_barrier(mem_flags::mem_threadgroup);
            const FqMoeW W = s.w[p.items[3 * it]];
            FqEpi ep;
            ep.srow = W.srow; ep.osign = W.osign; ep.g = W.g; ep.c = W.c; ep.bo = W.bo;
            const int sp = first + m, orow = s.out_by_pair ? p.sorted[sp] : sp;
            if (s.acc != nullptr)
                for (int r = int(id.lane); r < 128 && blk * 128 + r < s.n; r += 32)
                    s.acc[size_t(sp) * n128 + blk * 128 + r] = plane[int(id.sg) * 128 + r];
            fq_epi_a8(id.lane, plane + int(id.sg) * 128, blk, s.n, ep, s.xamax[sp], s.xsum[sp], s.out + size_t(orow) * s.ldo);
        }
    }
    return;
#endif
    const size_t split = size_t(p.rows) * p.topk * n128;   // part's stride a split
    for (int u = int(id.tg); u < total; u += int(id.ntg)) {
        const int it = u / nblk, blk = u % nblk, first = p.items[3 * it + 1], nt = p.items[3 * it + 2];
        for (int i = int(id.tid); i < nt * 128; i += int(id.ntid)) {
            const int row = blk * 128 + i % 128;
            int t = 0;
            if (row < s.n) {
                const FQ_DEV int* q = s.part + size_t(first + i / 128) * n128 + row;
                for (int ks = 0; ks < s.ksplit; ++ks) t += q[size_t(ks) * split];
            }
            plane[i] = t;
        }
        fq_tg_barrier();
        fq_moe_epi(id, plane, p, s, s.w[p.items[3 * it]], first, 0, nt, blk);
        fq_tg_barrier();   // the plane is the next unit's
    }
}
#endif

// One launch of a matrix kind: persistent threadgroups walk units u = tg, tg + ntg, ... < items x blocks; unit u is
template <bool MPP>
FQ_FN void fq_moe_gemm(fq_ids id, FQ_TG FqMoeSmem* sm, FqMoePlan p, FqMoeSide s) {
    const int nblk = (s.n + 127) / 128, total = p.head[0] * nblk;
#if !FQ_METAL || FQ_MPP
    if (MPP && s.ksplit > 1) {
        const int ks = s.ksplit;
        for (int u = int(id.tg); u < total * ks; u += int(id.ntg)) fq_moe_split_unit(id, sm, p, s, u / ks / nblk, u / ks % nblk, u % ks);
        return;
    }
#endif
    for (int u = int(id.tg); u < total; u += int(id.ntg)) fq_moe_block<MPP>(id, sm, p, s, u / nblk, u % nblk);
}

// gate_up, SiLU and the down producer in one launch: a threadgroup takes a whole item (every block of its gate_up
union FqMoeActSmem {
    FqMoeSmem moe;
    FqRotSmem rot;
};
template <bool MPP, int E, int BS>
FQ_FN void fq_moe_gemm_act(fq_ids id, FQ_TG FqMoeActSmem* sm, FqMoePlan p, FqMoeSide s, FqMoeActRot a) {
    const int nblk = (s.n + 127) / 128;
    for (int it = int(id.tg); it < p.head[0]; it += int(id.ntg)) {
        for (int blk = 0; blk < nblk; ++blk) fq_moe_block<MPP, false>(id, &sm->moe, p, s, it, blk);
        fq_tg_barrier_dev();   // this threadgroup's h rows, written to device memory, before it reads them back
        const int e = p.items[3 * it], first = p.items[3 * it + 1], nt = p.items[3 * it + 2];
        const FQ_DEV fq_u32* sg = a.signs != nullptr ? a.signs + size_t(e) * a.sstride : nullptr;
        for (int m = 0; m < nt; ++m) {
            const int sp = first + m;
            fq_act_rot_row<E, BS>(id, &sm->rot, a.h + size_t(sp) * a.ldh, a.I, a.act + size_t(sp) * a.lda, sg,
                                  a.xq + size_t(sp) * a.ldq, a.ldq, a.xamax + sp, a.xsum + sp);
        }
        fq_tg_barrier();   // the producer's memory is the next item's unit memory
    }
}

#if !FQ_METAL || FQ_MPP
// The prompt gemm on M5's matrix units (sorted plans: a prompt chunk's dense matrices and routed experts, items of
#ifndef FQ_PGEMM_PART
#define FQ_PGEMM_PART 32
#endif
#ifndef FQ_PGEMM_FILL
#define FQ_PGEMM_FILL 4
#endif
