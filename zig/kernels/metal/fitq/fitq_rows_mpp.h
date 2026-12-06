// FITQ Metal int8 matrix-unit right/left operand fills and column kernels (split from fitq_rows.h).
#ifndef FQ_FILL
#define FQ_FILL 0
#endif
enum { FQ_RUNS = 4 };   // the right input: 32 weight rows x 16 k over 32 lanes = 16 elements a lane
struct FqRuns {
    int t[FQ_RUNS], q[FQ_RUNS];   // run j: its tile of the pair (0, 1) and its quad in that tile
    int c[FQ_RUNS], h[FQ_RUNS];   // fill 4: its tile column in the group of 4 and its stored rows' pair (2 h, 2 h + 1)
    int mode;                     // the fill in use (uniform over the simdgroup)
};
// Fill 4: the stored row (of the pair's 32) that row slot n holds.
FQ_FN int fq_fill4_row(int n) { return (n & 16) + 2 * (n & 7) + ((n >> 3) & 1); }
// Fill 4's view of a packed tile's ring turned by `base` words: word i is the tile's word (base + i) mod WORDS
template <int WORDS> struct FqRowRing {
    FQ_DEV const fq_u32* w;
    int base;
    fq_u32 operator[](int i) const {
        const int j = i == WORDS - 1 ? base - 1 : base + i;
        return w[j < 0 ? j + WORDS : (j >= WORDS ? j - WORDS : j)];
    }
};
// A tile's words held one a lane (lane l: word l; FQ_FILL 2), read by simd_shuffle.
struct FqShflWords {
    fq_u32 v;
    fq_u32 operator[](int j) const { return fq_shfl(v, uint(j)); }
};
// This lane's runs of the right input rt for fill `fill` (every lane of the simdgroup calls it).
template <class Dec, class RT> FQ_FN FqRuns fq_runs_of(FQ_TH RT& rt, int fill) {
    FqRuns r;
    bool ok = fill != 0 && int(rt.get_capacity()) == 4 * FQ_RUNS, ok4 = true;
    FQ_UNROLL
    for (int j = 0; j < FQ_RUNS; ++j) {
        r.t[j] = 0;
        r.q[j] = 0;
        r.c[j] = 0;
        r.h[j] = 0;
        if (ok) {
            int k0 = 0, n0 = 0;
            for (int b = 0; b < 4; ++b) {
                const auto ix = rt.get_multidimensional_index(4 * j + b);
                const int k = FQ_RIGHT_KN ? int(ix[0]) : int(ix[1]), n = FQ_RIGHT_KN ? int(ix[1]) : int(ix[0]);
                if (b == 0) {
                    k0 = k;
                    n0 = n;
                }
                ok = ok && (b == 0 ? (k & 3) == 0 : k == k0 + b && n == n0);
            }
            r.t[j] = n0 >> 4;
            r.q[j] = 4 * (n0 & 15) + (k0 >> 2);
            r.c[j] = k0 >> 2;
            r.h[j] = n0 & 7;
            ok4 = ok4 && (n0 >> 4) == (j >> 1) && ((n0 >> 3) & 1) == (j & 1);
        }
    }
    r.mode = 0;
    if (fill == 0) return r;
    r.mode = fq_simd_sum(int(ok)) == 32 ? fill : 0;
    if (r.mode == 4 && !(Dec::TURN && Dec::QBITS % 4 == 0 && fq_simd_sum(int(ok && ok4)) == 32)) r.mode = 3;
    if (r.mode == 2 && !FqTileOf<Dec>::SHFL) r.mode = 1;
    if (r.mode == 3 && !Dec::TURN) r.mode = 1;
    FQ_UNROLL
    for (int j = 0; j < FQ_RUNS; ++j) {
        const int s = fq_simd_sum(r.t[j]);
        if (r.mode == 2 && s != 0 && s != 32) r.mode = 1;
    }
    return r;
}
// A decoded quad (4 int8 values, lowest byte first) into right elements i .. i + 3.
template <class RT> FQ_FN void fq_put4(FQ_TH RT& rt, int i, fq_u32 word) {
#if FQ_METAL
    const char4 c = as_type<char4>(word);
    rt[i] = c.x;
    rt[i + 1] = c.y;
    rt[i + 2] = c.z;
    rt[i + 3] = c.w;
#else
    for (int b = 0; b < 4; ++b) rt[i + b] = fq_byte_i8(word, b);
#endif
}

// Fill the right input with tile rows (r0, r0 + 1; trows of them exist from 8 blk) at tile column kc, pair P.
#define FQ_FILL_RIGHT(P)                                                                                                \
    if (runs.mode == 0) {                                                                                               \
        const int r0 = 8 * blk + 2 * (P);                                                                               \
        int prev = -1;                                                                                                  \
        fq_u32 word = 0;                                                                                                \
        for (int i = 0; i < int(rt.get_capacity()); ++i) {                                                             \
            const auto ix = rt.get_multidimensional_index(i);                                                           \
            const int k = FQ_RIGHT_KN ? int(ix[0]) : int(ix[1]), n = FQ_RIGHT_KN ? int(ix[1]) : int(ix[0]);             \
            const int t = n >> 4, qid = 64 * t + 4 * (n & 15) + (k >> 2);                                               \
            if (qid != prev) {                                                                                          \
                word = 2 * (P) + t < trows ? Dec::quad(FqTileOf<Dec>::at(w, K, r0 + t, kc), qid & 63) ^ x8 : x8;        \
                prev = qid;                                                                                             \
            }                                                                                                           \
            rt[i] = fq_byte_i8(word, k & 3);                                                                            \
        }                                                                                                               \
    } else if (FQ_CAN3 && runs.mode == 3) {                                                                             \
        FQ_UNROLL                                                                                                       \
        for (int j = 0; j < FQ_RUNS; ++j) {                                                                             \
            const int tr = 2 * (P) + runs.t[j];                                                                         \
            fq_put4(rt, 4 * j, tr < trows ? stage[64 * tr + runs.q[j]] ^ x8 : x8);                                      \
        }                                                                                                               \
    } else if (FQ_CAN2 && runs.mode == 2) {                                                                             \
        const int r0 = 8 * blk + 2 * (P);                                                                               \
        fq_u32 s0 = 0, s1 = 0;                                                                                          \
        if (int(id.lane) < Dec::WORDS) {                                                                                \
            if (2 * (P) < trows) s0 = FqTileOf<Dec>::at(w, K, r0, kc)[int(id.lane)];                                   \
            if (2 * (P) + 1 < trows) s1 = FqTileOf<Dec>::at(w, K, r0 + 1, kc)[int(id.lane)];                           \
        }                                                                                                               \
        FQ_UNROLL                                                                                                       \
        for (int j = 0; j < FQ_RUNS; ++j) {                                                                             \
            const int t = runs.t[j];                                                                                    \
            fq_u32 word = x8;                                                                                           \
            if (2 * (P) + t < trows) word ^= Dec::quad(FqShflWords{t ? s1 : s0}, runs.q[j]);                           \
            fq_put4(rt, 4 * j, word);                                                                                   \
        }                                                                                                               \
    } else if (FQ_CAN1) {                                                                                               \
        const int r0 = 8 * blk + 2 * (P);                                                                               \
        FQ_UNROLL                                                                                                       \
        for (int j = 0; j < FQ_RUNS; ++j) {                                                                             \
            const int t = runs.t[j];                                                                                    \
            fq_u32 word = x8;                                                                                           \
            if (2 * (P) + t < trows) word ^= Dec::quad(FqTileOf<Dec>::at(w, K, r0 + t, kc), runs.q[j]);                \
            fq_put4(rt, 4 * j, word);                                                                                   \
        }                                                                                                               \
    }
// Fill 4: the right input with op j of the column group from g0 (fitq_rows.h fill 4), pair P.
#define FQ_FILL_RIGHT4(P, J)                                                                                            \
    FQ_UNROLL                                                                                                           \
    for (int jr = 0; jr < FQ_RUNS; ++jr) {                                                                              \
        const int tr = 2 * (P) + (jr >> 1);                                                                             \
        fq_u32 word = x8;                                                                                               \
        if (tr < trows) {                                                                                               \
            const FqRowRing<Dec::WORDS> v{w + (size_t(8 * blk + tr) * (K / 16) + g0 + runs.c[jr]) * Dec::WORDS,        \
                                          runs.h[jr] * (Dec::QBITS / 4)};                                               \
            word ^= Dec::quad(v, 4 * (jr & 1) + (J));                                                                   \
        }                                                                                                               \
        fq_put4(rt, 4 * jr, word);                                                                                      \
    }
#define FQ_UNIT_PAIR4(D, P, J)                                                                                          \
    if (2 * (P) < trows) {                                                                                              \
        FQ_FILL_RIGHT4(P, J)                                                                                            \
        op.run(lt, rt, D);                                                                                              \
    }
// One simdgroup's share of one pair of tile rows at tile column kc into D.
#define FQ_UNIT_PAIR(D, P)                                                                                              \
    if (2 * (P) < trows) {                                                                                              \
        FQ_FILL_RIGHT(P)                                                                                                \
        op.run(lt, rt, D);                                                                                              \
    }
// The left input: token rows m0 + m (m < mt; others zero) of xq at tile column kc; rows_in maps them when given.
#define FQ_FILL_LEFT(M0, MT)                                                                                            \
    for (int i = 0; i < int(lt.get_capacity()); ++i) {                                                                 \
        const auto ix = lt.get_multidimensional_index(i);                                                               \
        const int m = int(ix[1]);                                                                                       \
        lt[i] = m < (MT) ? xq[size_t(rows_in ? rows_in[(M0) + m] : (M0) + m) * ldx + 16 * kc + int(ix[0])] : fq_i8(0);   \
    }
// Fill 4's left input: token rows m0 + m at op j of the column group from g0 (k slot s -> 16 (g0 + s / 4) + 4 j + s
#define FQ_FILL_LEFT4(M0, MT, J)                                                                                        \
    for (int i = 0; i < int(lt.get_capacity()); ++i) {                                                                 \
        const auto ix = lt.get_multidimensional_index(i);                                                               \
        const int m = int(ix[1]), s = int(ix[0]);                                                                       \
        lt[i] = m < (MT) ? xq[size_t(rows_in ? rows_in[(M0) + m] : (M0) + m) * ldx + 16 * (g0 + (s >> 2)) + 4 * (J) + (s & 3)] \
                         : fq_i8(0);                                                                                    \
    }

// Rows [128 blk, +128) of a matrix of n rows and K = 64 kt columns over tile columns [c0, c1), for nt <= 16 token
template <class Dec, int FILL = FQ_FILL>
FQ_FN void fq_unit_i8_cols(fq_ids id, FQ_DEV const fq_u32* w, int n, int kt, int blk, FQ_DEV const fq_i8* xq, int ldx,
                           FQ_DEV const int* xsum, int nt, FQ_TG int* plane, int c0, int c1, bool corr) {
#if FQ_METAL && FQ_MPP && !defined(FQ_V1_FALLBACK)
    fq_unit_i8_v2_cols<Dec>(id, w, n, kt, blk, xq, ldx, xsum, nt, plane, c0, c1, corr);
    return;
#endif
    const int K = 64 * kt, left = n / 16 - 8 * blk, trows = left < 8 ? left : 8;
    const fq_u32 x8 = fq_u32(Dec::XOR8) * 0x01010101u;
    constexpr auto desc = matmul2d_descriptor(16, 32, 16, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    auto lt = op.template get_left_input_cooperative_tensor<fq_mi8, fq_mi8, int>();
    auto rt = op.template get_right_input_cooperative_tensor<fq_mi8, fq_mi8, int>();
    constexpr bool FQ_CAN4 = (FILL == 4) && Dec::TURN && (Dec::QBITS % 4 == 0);
    constexpr bool FQ_CAN3 = (FILL == 3 || FILL == 4) && Dec::TURN;
    constexpr bool FQ_CAN2 = (FILL == 2) && FqTileOf<Dec>::SHFL;
    constexpr bool FQ_CAN1 = (FILL != 0);
    FqRuns runs = fq_runs_of<Dec>(rt, FILL);
    if (runs.mode == 4 && (((c0 | c1) & 3) != 0)) runs.mode = 3;   // fill 4 takes whole groups of 4 tile columns
    if (runs.mode == 3 && int(id.nsg) * FQ_STAGE_WORDS > FQ_UNIT_TOK * FQ_UNIT_ROWS) runs.mode = 1;   // plane too small
    FQ_TG fq_u32* const stage = (FQ_TG fq_u32*)plane + int(id.sg) * FQ_STAGE_WORDS;
    auto d0 = op.template get_destination_cooperative_tensor<FQ_NOAS(lt), FQ_NOAS(rt), int>();
    auto d1 = op.template get_destination_cooperative_tensor<FQ_NOAS(lt), FQ_NOAS(rt), int>();
    auto d2 = op.template get_destination_cooperative_tensor<FQ_NOAS(lt), FQ_NOAS(rt), int>();
    auto d3 = op.template get_destination_cooperative_tensor<FQ_NOAS(lt), FQ_NOAS(rt), int>();
    for (int i = 0; i < int(d0.get_capacity()); ++i) d0[i] = d1[i] = d2[i] = d3[i] = 0;
    const FQ_DEV int* const rows_in = (const FQ_DEV int*)0;   // FQ_FILL_LEFT4's row map: none here
    for (int g0 = c0 + 4 * int(id.sg); FQ_CAN4 && runs.mode == 4 && g0 < c1; g0 += 4 * int(id.nsg)) {
        FQ_UNROLL
        for (int j = 0; j < 4; ++j) {
            FQ_FILL_LEFT4(0, nt, j)
            FQ_UNIT_PAIR4(d0, 0, j)
            FQ_UNIT_PAIR4(d1, 1, j)
            FQ_UNIT_PAIR4(d2, 2, j)
            FQ_UNIT_PAIR4(d3, 3, j)
        }
    }
    for (int kc = c0 + int(id.sg); (!FQ_CAN4 || runs.mode != 4) && kc < c1; kc += int(id.nsg)) {
        if (FQ_CAN3 && runs.mode == 3) {   // the 8 tiles of column kc, 16 quads a lane in word-aligned chunks
            enum { CPL = 16 / Dec::QCHUNK };
            FQ_UNROLL
            for (int j = 0; j < CPL; ++j) {
                const int g = int(id.lane) * CPL + j, p = g * Dec::QCHUNK / 64, t = g % (64 / Dec::QCHUNK);
                if (p < trows) {
                    const FqTurned<Dec::WORDS> v{w + (size_t(8 * blk + p) * (K / 16) + kc) * Dec::WORDS, t * Dec::QCHUNK * Dec::QBITS / 32};
                    FQ_UNROLL
                    for (int i = 0; i < Dec::QCHUNK; ++i) stage[64 * p + t * Dec::QCHUNK + i] = Dec::quad(v, i);
                }
            }
            fq_sg_barrier();
        }
        for (int i = 0; i < int(lt.get_capacity()); ++i) {   // left: {column, row} = (k, token row)
            const auto ix = lt.get_multidimensional_index(i);
            const int m = int(ix[1]);
            lt[i] = m < nt ? xq[size_t(m) * ldx + 16 * kc + int(ix[0])] : fq_i8(0);
        }
        FQ_UNIT_PAIR(d0, 0)
        FQ_UNIT_PAIR(d1, 1)
        FQ_UNIT_PAIR(d2, 2)
        FQ_UNIT_PAIR(d3, 3)
        if (FQ_CAN3 && runs.mode == 3) fq_sg_barrier();   // the next column rewrites the staging
    }
    if (FQ_CAN3 && runs.mode == 3) fq_tg_barrier();   // every simdgroup done with its staging before the plane is
    // the simdgroups' sums into the plane in turn: destination {column, row} = (weight row in the pair, token row)
    for (int s = 0; s < int(id.nsg); ++s) {
        if (int(id.sg) == s) {
            for (int i = 0; i < int(d0.get_capacity()); ++i) {
                const auto ix = d0.get_multidimensional_index(i);
                FQ_TG int* p = plane + int(ix[1]) * FQ_UNIT_ROWS + (runs.mode == 4 ? fq_fill4_row(int(ix[0])) : int(ix[0]));
                if (s == 0) { p[0] = d0[i]; p[32] = d1[i]; p[64] = d2[i]; p[96] = d3[i]; }
                else { p[0] += d0[i]; p[32] += d1[i]; p[64] += d2[i]; p[96] += d3[i]; }
            }
        }
        fq_tg_barrier();
    }
    if (corr && Dec::XOR8 != 0) {
        for (int e = int(id.tid); e < nt * FQ_UNIT_ROWS; e += int(id.ntid)) plane[e] += 128 * xsum[e / FQ_UNIT_ROWS];
        fq_tg_barrier();
    }
}

// The grouped experts' unit: rows [128 blk, +128) of one matrix of n rows over its whole K = 64 kt; plane = the CUDA
template <class Dec, int FILL = FQ_FILL>
FQ_FN void fq_unit_i8(fq_ids id, FQ_TG FqUnitSmem* sm, FQ_DEV const fq_u32* w, int n, int kt, int blk,
                      FQ_DEV const fq_i8* xq, int ldx, FQ_DEV const int* xsum, int nt, FQ_TG int* plane) {
    (void)sm;
    fq_unit_i8_cols<Dec, FILL>(id, w, n, kt, blk, xq, ldx, xsum, nt, plane, 0, 4 * kt, true);
}

// The one-matrix driver's threadgroup (FqRowsArgs says the split): its plane's rows of the matrix into part.
template <class Dec, int FILL = FQ_FILL>
FQ_FN void fq_rows_sums(fq_ids id, FQ_TG int* plane, FQ_DEV const fq_u32* w, FQ_DEV const fq_i8* xq,
                        FQ_DEV const int* xsum, FQ_DEV int* part, FqRowsArgs a) {
    const int blk = int(id.tg) / a.nks, ks = int(id.tg) % a.nks, c0 = ks * a.cps;
    const int c1 = c0 + a.cps < 4 * a.kt ? c0 + a.cps : 4 * a.kt;
    fq_unit_i8_cols<Dec, FILL>(id, w, a.n, a.kt, blk, xq, a.ldx, xsum, a.nt, plane, c0, c1, ks == 0);
    for (int e = int(id.tid); e < a.nt * FQ_UNIT_ROWS; e += int(id.ntid)) {
        const int m = e / FQ_UNIT_ROWS, row = blk * FQ_UNIT_ROWS + e % FQ_UNIT_ROWS;
        if (row < a.n) part[(size_t(ks) * FQ_UNIT_TOK + m) * a.n128 + row] = plane[e];
    }
}

// Prompt rows (any count; for more than 16): one threadgroup = 128 weight rows x up to 64 token rows (m0 .. m0 +
#define FQ_PROMPT_OPS(G, D)                                                                                             \
    if (mt > 16 * (G)) {                                                                                                \
        FQ_FILL_LEFT(m0 + 16 * (G), mt - 16 * (G))                                                                      \
        op.run(lt, rt, D);                                                                                              \
    }
#define FQ_PROMPT_OPS4(G, D, J)                                                                                         \
    if (mt > 16 * (G)) {                                                                                                \
        FQ_FILL_LEFT4(m0 + 16 * (G), mt - 16 * (G), J)                                                                  \
        op.run(lt, rt, D);                                                                                              \
    }
#define FQ_PROMPT_STORE(G, D)                                                                                           \
    if (mt > 16 * (G))                                                                                                  \
        for (int i = 0; i < int(D.get_capacity()); ++i) {                                                             \
            const auto ix = D.get_multidimensional_index(i);                                                            \
            const int m = 16 * (G) + int(ix[1]);                                                                        \
            const int row = FQ_UNIT_ROWS * blk + 32 * p + (runs.mode == 4 ? fq_fill4_row(int(ix[0])) : int(ix[0]));    \
            if (m < mt && row < n) {                                                                                    \
                const int xr = rows_in ? rows_in[m0 + m] : m0 + m;                                                      \
                acc[size_t(m0 + m) * lda + row] = D[i] + (Dec::XOR8 != 0 ? 128 * xsum[xr] : 0);                         \
            }                                                                                                           \
        }
enum { FQ_PROMPT_TOK = 64 };
template <class Dec, int FILL = FQ_FILL>
FQ_FN void fq_prompt_tile(fq_ids id, FQ_DEV const fq_u32* w, int n, int kt, int blk, int m0, int mt, FQ_DEV const fq_i8* xq,
                          int ldx, FQ_DEV const int* rows_in, FQ_DEV const int* xsum, FQ_DEV int* acc, int lda) {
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
    FqRuns runs = fq_runs_of<Dec>(rt, FILL == 3 ? 1 : FILL);   // fill 3 stages per column: the 1-16 row driver's
    if (runs.mode == 3) runs.mode = 1;                          // (fill 4's fall-back here: fill 1)
    FQ_TG const fq_u32* const stage = (FQ_TG const fq_u32*)0;   // (never read here: runs.mode is never 3)
    auto d0 = op.template get_destination_cooperative_tensor<FQ_NOAS(lt), FQ_NOAS(rt), int>();
    auto d1 = op.template get_destination_cooperative_tensor<FQ_NOAS(lt), FQ_NOAS(rt), int>();
    auto d2 = op.template get_destination_cooperative_tensor<FQ_NOAS(lt), FQ_NOAS(rt), int>();
    auto d3 = op.template get_destination_cooperative_tensor<FQ_NOAS(lt), FQ_NOAS(rt), int>();
    for (int p = int(id.sg); p < 4 && 2 * p < trows; p += int(id.nsg)) {
        for (int i = 0; i < int(d0.get_capacity()); ++i) d0[i] = d1[i] = d2[i] = d3[i] = 0;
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
        FQ_PROMPT_STORE(0, d0)
        FQ_PROMPT_STORE(1, d1)
        FQ_PROMPT_STORE(2, d2)
        FQ_PROMPT_STORE(3, d3)
    }
}
// One matrix x m token rows (the prompt driver): threadgroup g = 128-row block g % nblk, 64-token tile g / nblk.
struct FqPromptArgs {
    int n, kt, ldx, m, lda;
};
template <class Dec, int FILL = FQ_FILL>
FQ_FN void fq_prompt_sums(fq_ids id, FQ_DEV const fq_u32* w, FQ_DEV const fq_i8* xq, FQ_DEV const int* xsum,
                          FQ_DEV int* acc, FqPromptArgs a) {
    const int nblk = (a.n + FQ_UNIT_ROWS - 1) / FQ_UNIT_ROWS, blk = int(id.tg) % nblk, m0 = int(id.tg) / nblk * FQ_PROMPT_TOK;
    const int mt = a.m - m0 < FQ_PROMPT_TOK ? a.m - m0 : FQ_PROMPT_TOK;
    fq_prompt_tile<Dec, FILL>(id, w, a.n, a.kt, blk, m0, mt, xq, a.ldx, (FQ_DEV const int*)0, xsum, acc, a.lda);
}
// The fill each simdgroup runs (stage 2b): out[tg nsg + sg] = FqRuns::mode for FILL on this GPU's lane layout.
template <class Dec, int FILL = FQ_FILL> FQ_FN void fq_rows_fill_mode(fq_ids id, FQ_DEV int* out) {
    constexpr auto desc = matmul2d_descriptor(16, 32, 16, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    auto rt = op.template get_right_input_cooperative_tensor<fq_mi8, fq_mi8, int>();
    const FqRuns runs = fq_runs_of<Dec>(rt, FILL);
    if (id.lane == 0) out[id.tg * id.nsg + id.sg] = runs.mode;
}
#endif  // !FQ_METAL || FQ_MPP

#endif  // FITQ_ROWS_H
