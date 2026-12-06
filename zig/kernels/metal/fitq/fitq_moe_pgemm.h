// FITQ Metal MoE prompt GEMM B1/B2 and ABI check (split from fitq_moe.h).
struct FqPgemmSmem {
    int plane[FQ_PGEMM_PART * 128];
};
static_assert(FQ_PGEMM_PART % 16 == 0 && FQ_PGEMM_PART >= 16 && FQ_PGEMM_PART <= FQ_I8_TOK, "FQ_PGEMM_PART: 16, 32, 48 or 64");
#define FQ_PGEMM_STORE(G, D)                                                                                            \
    if (16 * (G) >= q0 && 16 * (G) < q1)                                                                                \
        for (int i = 0; i < int(D.get_capacity()); ++i) {                                                             \
            const auto ix = D.get_multidimensional_index(i);                                                            \
            const int m = 16 * (G) + int(ix[1]);                                                                        \
            const int row = 32 * p + (runs.mode == 4 ? fq_fill4_row(int(ix[0])) : int(ix[0]));                         \
            if (m < nt) plane[(m - q0) * 128 + row] = D[i] + (Dec::XOR8 != 0 ? 128 * xsum[m] : 0);                     \
        }
template <class Dec>
FQ_FN void fq_pgemm_tile(fq_ids id, FQ_TG int* plane, FqMoePlan pl, FqMoeSide s, FqMoeW W, int first, int nt, int blk) {
#if FQ_METAL && FQ_MPP && !defined(FQ_V1_FALLBACK)
    fq_moe_v2_pgemm<Dec>(id, plane, (FQ_TG fq_u32*)plane, pl, s, W, first, nt, blk, FQ_PGEMM_PART);
    return;
#endif
    const int n = s.n, kt = s.kt, K = 64 * kt, ldx = s.ldx, left = n / 16 - 8 * blk, trows = left < 8 ? left : 8;
    const FQ_DEV fq_u32* const w = W.w;
    const FQ_DEV fq_i8* const xq = s.xq + size_t(first) * ldx;
    const FQ_DEV int* const xsum = s.xsum + first;
    const fq_u32 x8 = fq_u32(Dec::XOR8) * 0x01010101u;
    constexpr auto desc = matmul2d_descriptor(16, 32, 16, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    auto lt = op.template get_left_input_cooperative_tensor<fq_mi8, fq_mi8, int>();
    auto rt = op.template get_right_input_cooperative_tensor<fq_mi8, fq_mi8, int>();
    constexpr bool FQ_CAN4 = (FQ_PGEMM_FILL == 4) && Dec::TURN && (Dec::QBITS % 4 == 0);
    constexpr bool FQ_CAN3 = false;
    constexpr bool FQ_CAN2 = (FQ_PGEMM_FILL == 2) && FqTileOf<Dec>::SHFL;
    constexpr bool FQ_CAN1 = (FQ_PGEMM_FILL != 0);
    FqRuns runs = fq_runs_of<Dec>(rt, FQ_PGEMM_FILL == 3 ? 1 : FQ_PGEMM_FILL);
    if (runs.mode == 3) runs.mode = 1;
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
    for (int q0 = 0; q0 < nt; q0 += FQ_PGEMM_PART) {
        const int q1 = nt < q0 + FQ_PGEMM_PART ? nt : q0 + FQ_PGEMM_PART;
        if (q0 > 0) fq_tg_barrier();   // the previous part's epilogue has read the plane
        if (live) {
            FQ_PGEMM_STORE(0, d0)
            FQ_PGEMM_STORE(1, d1)
            FQ_PGEMM_STORE(2, d2)
            FQ_PGEMM_STORE(3, d3)
        }
        fq_tg_barrier();
        fq_moe_epi(id, plane, pl, s, W, first, q0, q1, blk);
    }
}
#undef FQ_PGEMM_STORE

// One launch of a matrix kind: nblk x (an upper bound of the items) threadgroups of 128 threads.
FQ_FN void fq_moe_pgemm(fq_ids id, FQ_TG FqPgemmSmem* sm, FqMoePlan p, FqMoeSide s) {
    const int nblk = (s.n + 127) / 128, it = int(id.tg) / nblk, blk = int(id.tg) % nblk;
    if (it >= p.head[0]) return;   // uniform over the threadgroup
    const int e = p.items[3 * it], first = p.items[3 * it + 1], nt = p.items[3 * it + 2];
    const FqMoeW W = s.w[e];
#define FQ_PGEMM_CODE(D) fq_pgemm_tile<D>(id, sm->plane, p, s, W, first, nt, blk)
    switch (W.code) {   // each expert by its own code (mixed-code layers: items grouped by code, FqMoePlan.order)
#if FQ_CODE_ON(FQ_CODE_T2)
    case FQ_CODE_T2: FQ_PGEMM_CODE(Fq10T2); break;
#endif
#if FQ_CODE_ON(FQ_CODE_T3P5)
    case FQ_CODE_T3P5: FQ_PGEMM_CODE(Fq10T3p5); break;
#endif
#if FQ_CODE_ON(FQ_CODE_T4)
    case FQ_CODE_T4: FQ_PGEMM_CODE(Fq10T4); break;
#endif
#if FQ_CODE_ON(FQ_CODE_T5)
    case FQ_CODE_T5: FQ_PGEMM_CODE(Fq10T5); break;
#endif
#if FQ_CODE_ON(FQ_CODE_T6)
    case FQ_CODE_T6: FQ_PGEMM_CODE(Fq10T6); break;
#endif
#if FQ_CODE_ON(FQ_CODE_T2P5)
    case FQ_CODE_T2P5: FQ_PGEMM_CODE(Fq10T2p5); break;
#endif
#if FQ_CODE_ON(FQ_CODE_T3)
    case FQ_CODE_T3: FQ_PGEMM_CODE(Fq10T3); break;
#endif
#if FQ_CODE_ON(FQ_CODE_PLAIN8)
    case FQ_CODE_PLAIN8: FQ_PGEMM_CODE(FqT8); break;
#endif
    default: break;   // the loader admits no other code
    }
#undef FQ_PGEMM_CODE
}

// B2, the prompt gemm in MLX's NAX qmm form (prefill/qmmw_nax.metal tf_qmmw_t_nax: weights dequantized once per tile
enum { FQ_PG2_LDW = 80, FQ_PG2_LDX = 80, FQ_PG2_W = 128 * FQ_PG2_LDW, FQ_PG2_X = 64 * FQ_PG2_LDX };
struct FqPgemm2Smem {
#if FQ_METAL && FQ_MPP && !defined(FQ_V1_FALLBACK)
    fq_u32 raw[16 * 128];   // 8 KiB (matches w_tg0 + w_tg1 and 16x128 / 32x64 epilogue plane) -> 4 TGs/core on M5
#else
    fq_u32 raw[(2 * FQ_PG2_W + 2 * FQ_PG2_X) / 4];   // W tiles [2], X tiles [2]; the plane (16 KB) over the W tiles
#endif
};
// The block's 8 x 4 tiles of tile columns c0 .. c0 + 3 into wt [128][LDW] as int8 (XOR8 applied); rows past trows 0.
template <class Dec>
FQ_FN void fq_pg2_decode(fq_ids id, FQ_DEV const fq_u32* w, int K, int blk, int trows, int c0, FQ_TG fq_u32* wt) {
    const fq_u32 x8 = fq_u32(Dec::XOR8) * 0x01010101u;
    if (Dec::TURN) {   // 32 tiles x 64 / QCHUNK chunks; thread t chunks t CPL .. + CPL (16 quads)
        enum { CPL = 16 / Dec::QCHUNK, CPT = 64 / Dec::QCHUNK };
        FQ_UNROLL
        for (int j = 0; j < CPL; ++j) {
            const int g = int(id.tid) * CPL + j, tile = g / CPT, t = g % CPT, tr = tile >> 2, tc = tile & 3;
            const FqTurned<Dec::WORDS> v{w + (size_t(8 * blk + tr) * (K / 16) + c0 + tc) * Dec::WORDS, t * Dec::QCHUNK * Dec::QBITS / 32};
            FQ_UNROLL
            for (int i = 0; i < Dec::QCHUNK; ++i) {
                const int q = t * Dec::QCHUNK + i, n = 16 * tr + (q >> 2), k = 16 * tc + 4 * (q & 3);
                wt[(n * FQ_PG2_LDW + k) >> 2] = tr < trows ? Dec::quad(v, i) ^ x8 : 0u;
            }
        }
    } else {   // plain codes: their quads read directly
        for (int g = int(id.tid); g < 32 * 64; g += int(id.ntid)) {
            const int tile = g >> 6, q = g & 63, tr = tile >> 2, tc = tile & 3;
            const int n = 16 * tr + (q >> 2), k = 16 * tc + 4 * (q & 3);
            wt[(n * FQ_PG2_LDW + k) >> 2] = tr < trows ? Dec::quad(FqTileOf<Dec>::at(w, K, 8 * blk + tr, c0 + tc), q) ^ x8 : 0u;
        }
    }
}
// The item's token rows m < nt, columns k0 .. k0 + 63, into xt [64][LDX] (rows past nt 0): thread t row t / 2, half
FQ_FN void fq_pg2_tokens(fq_ids id, FQ_DEV const fq_i8* xq, int ldx, int nt, int k0, FQ_TG fq_u32* xt) {
    for (int e = int(id.tid); e < 128; e += int(id.ntid)) {
        const int m = e >> 1, h = e & 1;
        FQ_TG fq_u32* d = xt + (m * FQ_PG2_LDX + 32 * h) / 4;
        const FQ_DEV fq_u32* src = (const FQ_DEV fq_u32*)(xq + size_t(m) * ldx + k0 + 32 * h);
        FQ_UNROLL
        for (int i = 0; i < 8; ++i) d[i] = m < nt ? src[i] : 0u;
    }
}
template <class Dec>
FQ_FN void fq_pgemm2_tile(fq_ids id, FQ_TG FqPgemm2Smem* sm, FqMoePlan pl, FqMoeSide s, FqMoeW W, int first, int nt,
                          int blk) {
#if FQ_METAL && FQ_MPP && !defined(FQ_V1_FALLBACK)
    fq_moe_v2_pgemm<Dec>(id, (FQ_TG int*)sm->raw, sm->raw, pl, s, W, first, nt, blk, 16);
    return;
#endif
    const int kt = s.kt, K = 64 * kt, ldx = s.ldx, left = s.n / 16 - 8 * blk, trows = left < 8 ? left : 8;
    const FQ_DEV fq_i8* const xq = s.xq + size_t(first) * ldx;
    const FQ_DEV int* const xsum = s.xsum + first;
    FQ_TG fq_u32* const wt0 = sm->raw;
    FQ_TG fq_u32* const xt0 = sm->raw + 2 * FQ_PG2_W / 4;
    constexpr auto desc = matmul2d_descriptor(16, 32, 16, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    auto lt = op.template get_left_input_cooperative_tensor<fq_mi8, fq_mi8, int>();
    auto rt = op.template get_right_input_cooperative_tensor<fq_mi8, fq_mi8, int>();
    auto d00 = op.template get_destination_cooperative_tensor<FQ_NOAS(lt), FQ_NOAS(rt), int>();
    auto d01 = op.template get_destination_cooperative_tensor<FQ_NOAS(lt), FQ_NOAS(rt), int>();
    auto d10 = op.template get_destination_cooperative_tensor<FQ_NOAS(lt), FQ_NOAS(rt), int>();
    auto d11 = op.template get_destination_cooperative_tensor<FQ_NOAS(lt), FQ_NOAS(rt), int>();
    for (int i = 0; i < int(d00.get_capacity()); ++i) d00[i] = d01[i] = d10[i] = d11[i] = 0;
    // each lane's element offsets in the tiles: left {column, row} = (k, token row), right per FQ_RIGHT_KN
    int offl[16], offr[16];
    for (int i = 0; i < int(lt.get_capacity()) && i < 16; ++i) {
        const auto ix = lt.get_multidimensional_index(i);
        offl[i] = int(ix[1]) * FQ_PG2_LDX + int(ix[0]);
    }
    for (int i = 0; i < int(rt.get_capacity()) && i < 16; ++i) {
        const auto ix = rt.get_multidimensional_index(i);
        const int k = FQ_RIGHT_KN ? int(ix[0]) : int(ix[1]), n = FQ_RIGHT_KN ? int(ix[1]) : int(ix[0]);
        offr[i] = n * FQ_PG2_LDW + k;
    }
    const int tm = 32 * (int(id.sg) >> 1), tn = 64 * (int(id.sg) & 1);
    const bool g0 = tm < nt, g1 = tm + 16 < nt, h0 = tn < 16 * trows, h1 = tn + 32 < 16 * trows;
    fq_pg2_decode<Dec>(id, W.w, K, blk, trows, 0, wt0);
    fq_pg2_tokens(id, xq, ldx, nt, 0, xt0);
    for (int st = 0; st < kt; ++st) {
        fq_tg_barrier();   // step st's tiles written; step st - 1's readers done with the other buffers
        if (st + 1 < kt) {
            fq_pg2_decode<Dec>(id, W.w, K, blk, trows, 4 * (st + 1), wt0 + ((st + 1) & 1) * (FQ_PG2_W / 4));
            fq_pg2_tokens(id, xq, ldx, nt, 64 * (st + 1), xt0 + ((st + 1) & 1) * (FQ_PG2_X / 4));
        }
        FQ_TG const fq_i8* const wb = (FQ_TG const fq_i8*)(wt0 + (st & 1) * (FQ_PG2_W / 4));
        FQ_TG const fq_i8* const xb = (FQ_TG const fq_i8*)(xt0 + (st & 1) * (FQ_PG2_X / 4));
        FQ_UNROLL
        for (int kc = 0; kc < 4; ++kc) {
#define FQ_PG2_LEFT(G)                                                                                                  \
    for (int i = 0; i < int(lt.get_capacity()); ++i) lt[i] = fq_mi8(xb[(tm + 16 * (G)) * FQ_PG2_LDX + 16 * kc + offl[i]]);
#define FQ_PG2_RIGHT(H)                                                                                                 \
    for (int i = 0; i < int(rt.get_capacity()); ++i) rt[i] = fq_mi8(wb[(tn + 32 * (H)) * FQ_PG2_LDW + 16 * kc + offr[i]]);
            if (h0) {
                FQ_PG2_RIGHT(0)
                if (g0) { FQ_PG2_LEFT(0) op.run(lt, rt, d00); }
                if (g1) { FQ_PG2_LEFT(1) op.run(lt, rt, d10); }
            }
            if (h1) {
                FQ_PG2_RIGHT(1)
                if (g0) { FQ_PG2_LEFT(0) op.run(lt, rt, d01); }
                if (g1) { FQ_PG2_LEFT(1) op.run(lt, rt, d11); }
            }
#undef FQ_PG2_LEFT
#undef FQ_PG2_RIGHT
        }
    }
    // the epilogue, 32 token rows a part: part p's rows are simdgroups 2p and 2p + 1's
    FQ_TG int* const plane = (FQ_TG int*)sm->raw;
    for (int q0 = 0; q0 < nt; q0 += 32) {
        fq_tg_barrier();   // the tiles' (then the previous part's) readers are done
        if (tm == q0) {
#define FQ_PG2_STORE(D, G, H)                                                                                           \
    for (int i = 0; i < int(D.get_capacity()); ++i) {                                                                 \
        const auto ix = D.get_multidimensional_index(i);                                                                \
        const int m = 16 * (G) + int(ix[1]), row = tn + 32 * (H) + int(ix[0]);                                          \
        if (tm + m < nt) plane[m * 128 + row] = D[i] + (Dec::XOR8 != 0 ? 128 * xsum[tm + m] : 0);                       \
    }
            if (h0) { FQ_PG2_STORE(d00, 0, 0) FQ_PG2_STORE(d10, 1, 0) }
            if (h1) { FQ_PG2_STORE(d01, 0, 1) FQ_PG2_STORE(d11, 1, 1) }
#undef FQ_PG2_STORE
        }
        fq_tg_barrier();
        fq_moe_epi(id, plane, pl, s, W, first, q0, nt < q0 + 32 ? nt : q0 + 32, blk);
    }
}

// B2's launch: fq_moe_pgemm's grid and threadgroup; needs 4 simdgroups of 32.
FQ_FN void fq_moe_pgemm2(fq_ids id, FQ_TG FqPgemm2Smem* sm, FqMoePlan p, FqMoeSide s) {
    const int nblk = (s.n + 127) / 128, nit = p.head[0];
    int it, blk;
    if (p.experts == 1 && nit > 0) {
        // Dense multi-item prompt: N-major scheduling keeps each weight block hot in SLC across all token items.
        blk = int(id.tg) / nit;
        it = int(id.tg) % nit;
        if (blk >= nblk) return;
    } else {
        it = int(id.tg) / nblk;
        blk = int(id.tg) % nblk;
        if (it >= nit) return;   // uniform over the threadgroup
    }
    const int e = p.items[3 * it], first = p.items[3 * it + 1], nt = p.items[3 * it + 2];
    const FqMoeW W = s.w[e];
#define FQ_PGEMM_CODE(D) fq_pgemm2_tile<D>(id, sm, p, s, W, first, nt, blk)
    switch (W.code) {
#if FQ_CODE_ON(FQ_CODE_T2)
    case FQ_CODE_T2: FQ_PGEMM_CODE(Fq10T2); break;
#endif
#if FQ_CODE_ON(FQ_CODE_T3P5)
    case FQ_CODE_T3P5: FQ_PGEMM_CODE(Fq10T3p5); break;
#endif
#if FQ_CODE_ON(FQ_CODE_T4)
    case FQ_CODE_T4: FQ_PGEMM_CODE(Fq10T4); break;
#endif
#if FQ_CODE_ON(FQ_CODE_T5)
    case FQ_CODE_T5: FQ_PGEMM_CODE(Fq10T5); break;
#endif
#if FQ_CODE_ON(FQ_CODE_T6)
    case FQ_CODE_T6: FQ_PGEMM_CODE(Fq10T6); break;
#endif
#if FQ_CODE_ON(FQ_CODE_T2P5)
    case FQ_CODE_T2P5: FQ_PGEMM_CODE(Fq10T2p5); break;
#endif
#if FQ_CODE_ON(FQ_CODE_T3)
    case FQ_CODE_T3: FQ_PGEMM_CODE(Fq10T3); break;
#endif
#if FQ_CODE_ON(FQ_CODE_PLAIN8)
    case FQ_CODE_PLAIN8: FQ_PGEMM_CODE(FqT8); break;
#endif
    default: break;   // the loader admits no other code
    }
#undef FQ_PGEMM_CODE
}
#endif

// The launch structs as this compiler lays them out: sizes and the offsets after each padding gap. The host's extern
#define FQ_MOE_ABI_N 12
#define FQ_OFF(v, f) uint((FQ_TH char*)&v.f - (FQ_TH char*)&v)
FQ_FN void fq_moe_abi(FQ_DEV uint* out) {
    FqMoeW w;
    FqMoeSide s;
    FqMoePlan p;
    FqMoeRotIn r;
    FqMoeActRot a;
    out[0] = uint(sizeof(FqMoeW));
    out[1] = FQ_OFF(w, g);
    out[2] = uint(sizeof(FqMoeSide));
    out[3] = FQ_OFF(s, xamax);
    out[4] = FQ_OFF(s, acc);
    out[5] = uint(sizeof(FqMoePlan));
    out[6] = FQ_OFF(p, items);
    out[7] = uint(sizeof(FqMoeRotIn));
    out[8] = FQ_OFF(r, xamax);
    out[9] = uint(sizeof(FqMoeActRot));
    out[10] = FQ_OFF(a, xq);
    out[11] = FQ_OFF(s, ksplit);
}
#undef FQ_OFF
