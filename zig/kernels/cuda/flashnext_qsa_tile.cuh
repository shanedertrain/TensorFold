// fn_qsa_scores' sums without shuffles: warp_sum's tree in the thread, leaves bit-reversed, R rows a block (same
namespace qsa_tile {
constexpr int DI = 128;
__device__ __forceinline__ float bf(float x) { return __bfloat162float(__float2bfloat16_rn(x)); }
__device__ __forceinline__ int rev5(int c) { return __brev(c) >> 27; }
// a binary counter of partial sums: level k holds a closed subtree of 2^k leaves until its sibling closes
struct Stack {
    float v[5];
    __device__ __forceinline__ void push(int c, float x) {
#pragma unroll
        for (int k = 0; k < 5; ++k) {
            if (((c >> k) & 1) == 0) { v[k] = x; return; }
            x = v[k] + x;
        }
        v[0] = x;                                         // c == 31: the root, kept in v[0]
    }
};
// PAGED: POOLED is the arena's slot in page 0, a block's row in its page (fn_attn's Pg): one lookup a thread.
constexpr int staged_row = DI * 2 + 16;
constexpr int staged_bytes = 256 * staged_row;
template <int R, int HI, bool PAGED, bool STAGED = false>
__device__ __forceinline__ void scores_body(const __nv_bfloat16* __restrict__ IQ,
                                            const __nv_bfloat16* __restrict__ POOLED, const int* __restrict__ POS0,
                                            float* __restrict__ SC, int NB, int RATIO, int TOP, int rows,
                                            const Pg& pg) {
    static_assert(!(PAGED && STAGED), "staged rows are a window's");
    extern __shared__ __align__(16) unsigned char staged[];
    __shared__ float4 qs[R][HI][DI / 4];
    const int r0 = blockIdx.x * R, b = blockIdx.y * 256 + threadIdx.x;
    const int pos0 = POS0[0];
    const int last = min(r0 + R, rows) - 1;
    const int cmax = (pos0 + last + 1) / RATIO;
    if (cmax <= TOP || blockIdx.y * 256 >= cmax) return;
    if constexpr (STAGED) {
        const int b0 = blockIdx.y * 256, have = min(256, cmax - b0);
        for (int e = threadIdx.x; e < 256 * (DI * 2 / 16); e += blockDim.x) {
            const int row = e / (DI * 2 / 16), v = e % (DI * 2 / 16);
            qmm_frag::cp16z(staged + row * staged_row + 16 * v, POOLED + static_cast<long long>(b0 + row) * DI + 8 * v, row < have);
        }
        qmm_frag::commit();
    }
    for (int e = threadIdx.x; e < R * HI * DI / 4; e += blockDim.x) {
        const int ri = e / (HI * DI / 4), rem = e % (HI * DI / 4), r = min(r0 + ri, rows - 1);
        const __nv_bfloat162* src = reinterpret_cast<const __nv_bfloat162*>(IQ + (static_cast<long long>(r) * HI * DI + rem * 4));
        const float2 a = __bfloat1622float2(src[0]), c = __bfloat1622float2(src[1]);
        reinterpret_cast<float4*>(qs)[e] = make_float4(a.x, a.y, c.x, c.y);
    }
    if constexpr (STAGED) qmm_frag::wait<0>();
    __syncthreads();
    if (b >= cmax) return;
    Stack st[R][HI];
    const __nv_bfloat16* kb = STAGED ? reinterpret_cast<const __nv_bfloat16*>(staged + threadIdx.x * staged_row)
                                     : POOLED + (PAGED ? page_row(pg, b, pg.ptok / RATIO, DI) : static_cast<long long>(b) * DI);
#pragma unroll
    for (int half = 0; half < 2; ++half) {
        float k[16][4];                                   // the 16 lanes l (bit 0 == half) a half's leaves read
#pragma unroll
        for (int c = 0; c < 16; ++c) {
            const int l = rev5(c + 16 * half);
            const uint2 raw = *reinterpret_cast<const uint2*>(kb + 4 * l);
            const __nv_bfloat16* p = reinterpret_cast<const __nv_bfloat16*>(&raw);
#pragma unroll
            for (int e = 0; e < 4; ++e) k[c][e] = __bfloat162float(p[e]);
        }
#pragma unroll
        for (int c = 0; c < 16; ++c) {
            const int cc = c + 16 * half, l = rev5(cc);
#pragma unroll
            for (int ri = 0; ri < R; ++ri)
#pragma unroll
                for (int h = 0; h < HI; ++h) {
                    const float4 q4 = qs[ri][h][l];
                    float part = 0.0f;
                    part = __fmaf_rn(k[c][0], q4.x, part);
                    part = __fmaf_rn(k[c][1], q4.y, part);
                    part = __fmaf_rn(k[c][2], q4.z, part);
                    part = __fmaf_rn(k[c][3], q4.w, part);
                    st[ri][h].push(cc, part);
                }
        }
    }
    const float scale = __fsqrt_rn(static_cast<float>(DI));
#pragma unroll
    for (int ri = 0; ri < R; ++ri) {
        const int r = r0 + ri;
        if (r >= rows) break;
        const int complete = (pos0 + r + 1) / RATIO;
        if (complete <= TOP || b >= complete) continue;
        float total = 0.0f;
#pragma unroll
        for (int h = 0; h < HI; ++h) total = __fadd_rn(total, fmaxf(st[ri][h].v[0], 0.0f));
        SC[static_cast<long long>(r) * NB + b] = __fdiv_rn(total, scale);
    }
}
template <int R, int HI>
__global__ void __launch_bounds__(256) scores(const __nv_bfloat16* __restrict__ IQ,
                                              const __nv_bfloat16* __restrict__ POOLED, const int* __restrict__ POS0,
                                              float* __restrict__ SC, int NB, int RATIO, int TOP, int rows) {
    scores_body<R, HI, false>(IQ, POOLED, POS0, SC, NB, RATIO, TOP, rows, Pg{});
}
}  // namespace qsa_tile

// scores<8, 4> for 1, 2 or 4 rows a block (decode rows), rows staged (qsa_tile::staged_bytes dynamic shared bytes)
#define FN_QSA_SCORES_R(R)                                                                                              \
    extern "C" __global__ void __launch_bounds__(256) fn_qsa_scores_r##R(                                              \
        const __nv_bfloat16* __restrict__ IQ, const __nv_bfloat16* __restrict__ POOLED, const int* __restrict__ POS0, \
        float* __restrict__ SC, int NB, int RATIO, int TOP, int rows) {                                               \
        qsa_tile::scores_body<R, 4, false, true>(IQ, POOLED, POS0, SC, NB, RATIO, TOP, rows, Pg{});                    \
    }
FN_QSA_SCORES_R(1)
FN_QSA_SCORES_R(2)
FN_QSA_SCORES_R(4)
#undef FN_QSA_SCORES_R

// BF16 Tensor-Core QSA indexer scores: 64 rows x 64 blocks on 4 warps (32 KiB static SMEM, XOR-swizzled).
namespace qsa_tile {
template <bool PAGED>
__device__ __forceinline__ void scores_tc_body(const __nv_bfloat16* __restrict__ IQ,
                                               const __nv_bfloat16* __restrict__ POOLED, const int* __restrict__ POS0,
                                               float* __restrict__ SC, int NB, int RATIO, int TOP, int rows,
                                               const Pg& pg) {
#if __CUDA_ARCH__ >= 800
    constexpr int BM = 64, BN = 64, HI = 4, THREADS = 128;
    constexpr int WM = 2, WN = 2, MT = BM / WM / 16, NT = BN / WN / 8;
    const int r0 = blockIdx.x * BM, b0 = blockIdx.y * BN;
    const int pos0 = POS0[0];
    const int last = min(r0 + BM, rows) - 1;
    const int cmax = (pos0 + last + 1) / RATIO;
    if (cmax <= TOP || b0 >= cmax) return;

    __shared__ __align__(16) __nv_bfloat16 s_k[BN * DI];
    __shared__ __align__(16) __nv_bfloat16 s_q[BM * DI];
    auto swz_ptr = [](__nv_bfloat16* base, int row, int c16) -> __nv_bfloat16* {
        return base + row * DI + ((c16 ^ (row & 7)) << 3);
    };

    const int have_k = min(BN, cmax - b0);
    for (int e = threadIdx.x; e < BN * (DI / 8); e += THREADS) {
        const int row = e >> 4, c16 = e & 15, live = row < have_k;
        const long long off = PAGED ? (live ? page_row(pg, b0 + row, pg.ptok / RATIO, DI) : 0LL)
                                    : static_cast<long long>(b0 + row) * DI;
        qmm_frag::cp16z(swz_ptr(s_k, row, c16), POOLED + off + (c16 << 3), live);
    }
    auto load_q = [&](int h) {
        for (int e = threadIdx.x; e < BM * (DI / 8); e += THREADS) {
            const int ri = e >> 4, c16 = e & 15, r = r0 + ri;
            qmm_frag::cp16z(swz_ptr(s_q, ri, c16),
                            IQ + (static_cast<long long>(min(r, rows - 1)) * HI + h) * DI + (c16 << 3), r < rows);
        }
    };
    load_q(0);
    qmm_frag::commit();

    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int wm = warp / WN, wn = warp % WN, g = lane >> 2, t = lane & 3;
    float total[MT][NT][4];
#pragma unroll
    for (int mt = 0; mt < MT; ++mt)
#pragma unroll
        for (int nt = 0; nt < NT; ++nt)
#pragma unroll
            for (int i = 0; i < 4; ++i) total[mt][nt][i] = 0.0f;

#pragma unroll 1
    for (int h = 0; h < HI; ++h) {
        if (h > 0) {
            __syncthreads();
            load_q(h);
            qmm_frag::commit();
        }
        qmm_frag::wait<0>();
        __syncthreads();

        float acc[MT][NT][4];
#pragma unroll
        for (int mt = 0; mt < MT; ++mt)
#pragma unroll
            for (int nt = 0; nt < NT; ++nt)
#pragma unroll
                for (int i = 0; i < 4; ++i) acc[mt][nt][i] = 0.0f;
#pragma unroll
        for (int ks = 0; ks < DI / 16; ks += 2) {
            uint32_t a0[MT][4], a1[MT][4];
#pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
                const int m_row = (wm * MT + mt) * 16 + (lane & 15);
                qmm_frag::ldmatrix4(a0[mt], swz_ptr(s_q, m_row, ks * 2 + (lane >> 4)));
                qmm_frag::ldmatrix4(a1[mt], swz_ptr(s_q, m_row, (ks + 1) * 2 + (lane >> 4)));
            }
#pragma unroll
            for (int nt = 0; nt < NT; ++nt) {
                const int n_row = (wn * NT + nt) * 8 + (lane & 7);
                uint32_t b[4];
                qmm_frag::ldmatrix4(b, swz_ptr(s_k, n_row, ks * 2 + (lane >> 3)));
#pragma unroll
                for (int mt = 0; mt < MT; ++mt) {
                    qmm_frag::mma(acc[mt][nt], a0[mt], b[0], b[1]);
                    qmm_frag::mma(acc[mt][nt], a1[mt], b[2], b[3]);
                }
            }
        }
#pragma unroll
        for (int mt = 0; mt < MT; ++mt)
#pragma unroll
            for (int nt = 0; nt < NT; ++nt)
#pragma unroll
                for (int i = 0; i < 4; ++i) total[mt][nt][i] = __fadd_rn(total[mt][nt][i], fmaxf(acc[mt][nt][i], 0.0f));
    }

    const float scale = __fsqrt_rn(static_cast<float>(DI));
    const bool aligned2 = (NB & 1) == 0;
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
#pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
            const int r = r0 + (wm * MT + mt) * 16 + g + 8 * sub;
            if (r >= rows) continue;
            const int complete = (pos0 + r + 1) / RATIO;
            if (complete <= TOP) continue;
            float* out_row = SC + static_cast<long long>(r) * NB;
#pragma unroll
            for (int nt = 0; nt < NT; ++nt) {
                const int b = b0 + (wn * NT + nt) * 8 + 2 * t;
                const float v0 = __fdiv_rn(total[mt][nt][2 * sub + 0], scale);
                const float v1 = __fdiv_rn(total[mt][nt][2 * sub + 1], scale);
                if (aligned2 && b + 1 < complete) {
                    *reinterpret_cast<float2*>(out_row + b) = make_float2(v0, v1);
                } else {
                    if (b < complete) out_row[b] = v0;
                    if (b + 1 < complete) out_row[b + 1] = v1;
                }
            }
        }
    }
#else
    (void)IQ; (void)POOLED; (void)POS0; (void)SC; (void)NB; (void)RATIO; (void)TOP; (void)rows; (void)pg;
#endif
}
}  // namespace qsa_tile

extern "C" __global__ void __launch_bounds__(128) fn_qsa_scores_tc(
    const __nv_bfloat16* __restrict__ IQ, const __nv_bfloat16* __restrict__ POOLED, const int* __restrict__ POS0,
    float* __restrict__ SC, int NB, int RATIO, int TOP, int rows) {
    qsa_tile::scores_tc_body<false>(IQ, POOLED, POS0, SC, NB, RATIO, TOP, rows, Pg{});
}

extern "C" __global__ void __launch_bounds__(128) fn_qsa_scores_tc_paged(
    const __nv_bfloat16* __restrict__ IQ, const __nv_bfloat16* __restrict__ POOLED, const int* __restrict__ POS0,
    float* __restrict__ SC, int NB, int RATIO, int TOP, int rows, Pg pg) {
    qsa_tile::scores_tc_body<true>(IQ, POOLED, POS0, SC, NB, RATIO, TOP, rows, pg);
}
