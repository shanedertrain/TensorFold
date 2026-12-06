// flashnext_attn.cu's sparse indexer pooling and scores kernels, included after its attention glue.

// attention._pool, a block a completed block of RATIO indexer keys: their mean, rounded, normed and roped at its start.
template <bool PAGED>
__device__ __forceinline__ void fn_qsa_pool_body(const __nv_bfloat16* __restrict__ IKC, __nv_bfloat16* __restrict__ POOLED,
                                                              const int* __restrict__ POS0, const float* __restrict__ W,
                                                              const float* __restrict__ INV, float eps, int R, int DI, int HALF,
                                                              int RATIO, const int* rope3, int n, int delta,
                                                              const Pg& pg) {
    __shared__ float scratch[32];
    __shared__ float xs[256];
    const int p0 = POS0[0];
    const int b = p0 / RATIO + blockIdx.x, d = threadIdx.x;
    if (RATIO * b + RATIO > p0 + R) return;
    // the block's keys: rows RATIO * b on, or (PAGED) the same rows of its one page (a page holds whole blocks)
    const __nv_bfloat16* keys = IKC + (PAGED ? page_row(pg, RATIO * b, pg.ptok, DI) : 0);
    const long long first = PAGED ? 0 : static_cast<long long>(RATIO) * b;
    float acc = bf(keys[first * DI + d]);
    for (int k = 1; k < RATIO; ++k) acc = __fadd_rn(acc, bf(keys[(first + k) * DI + d]));
    const float x = rbf(__fdiv_rn(acc, static_cast<float>(RATIO)));
    xs[d] = x;
    const float rinv = inv_rms(block_sum_serial(__fmul_rn(x, x), scratch), DI, eps);
    const int p = partner(d, HALF);
    const float xn = rbf(__fmul_rn(__fmul_rn(x, rinv), W[d]));
    const float xpn = rbf(__fmul_rn(__fmul_rn(xs[p], rinv), W[p]));
    const long long at = PAGED ? page_row(pg, b, pg.ptok / RATIO, DI) : static_cast<long long>(b) * DI;
    POOLED[at + d] = __float2bfloat16_rn(rope(xn, xpn, d, HALF, media_pos(RATIO * b, d, HALF, rope3, n, delta), INV));
}

extern "C" __global__ void __launch_bounds__(128) fn_qsa_pool(const __nv_bfloat16* __restrict__ IKC, __nv_bfloat16* __restrict__ POOLED,
                                                              const int* __restrict__ POS0, const float* __restrict__ W,
                                                              const float* __restrict__ INV, float eps, int R, int DI, int HALF,
                                                              int RATIO) {
    fn_qsa_pool_body<false>(IKC, POOLED, POS0, W, INV, eps, R, DI, HALF, RATIO, nullptr, 0, 0, Pg{});
}

extern "C" __global__ void __launch_bounds__(128) fn_qsa_pool_media(const __nv_bfloat16* __restrict__ IKC, __nv_bfloat16* __restrict__ POOLED,
                                                              const int* __restrict__ POS0, const float* __restrict__ W,
                                                              const float* __restrict__ INV, float eps, int R, int DI, int HALF,
                                                              int RATIO, const int* rope3, int n, int delta) {
    fn_qsa_pool_body<false>(IKC, POOLED, POS0, W, INV, eps, R, DI, HALF, RATIO, rope3, n, delta, Pg{});
}

// fn_qsa_pool through a stream's page table: IKC and POOLED are its arena's slot in page 0.
extern "C" __global__ void __launch_bounds__(128)
    fn_qsa_pool_paged(const __nv_bfloat16* __restrict__ IKC, __nv_bfloat16* __restrict__ POOLED,
                      const int* __restrict__ POS0, const float* __restrict__ W, const float* __restrict__ INV,
                      float eps, int R, int DI, int HALF, int RATIO, Pg pg) {
    fn_qsa_pool_body<true>(IKC, POOLED, POS0, W, INV, eps, R, DI, HALF, RATIO, nullptr, 0, 0, pg);
}

extern "C" __global__ void __launch_bounds__(128)
    fn_qsa_pool_media_paged(const __nv_bfloat16* __restrict__ IKC, __nv_bfloat16* __restrict__ POOLED,
                            const int* __restrict__ POS0, const float* __restrict__ W, const float* __restrict__ INV,
                            float eps, int R, int DI, int HALF, int RATIO, const int* rope3, int n, int delta,
                            Pg pg) {
    fn_qsa_pool_body<true>(IKC, POOLED, POS0, W, INV, eps, R, DI, HALF, RATIO, rope3, n, delta, pg);
}

// attention._scores, program (row, 64 blocks): the heads' sum of relu(q . k) / sqrt(DI), rows past TOP (DI 128).
extern "C" __global__ void __launch_bounds__(256) fn_qsa_scores(const __nv_bfloat16* __restrict__ IQ, const __nv_bfloat16* __restrict__ POOLED,
                                                                const int* __restrict__ POS0, float* __restrict__ SC, int NB, int HI,
                                                                int RATIO, int TOP) {
    constexpr int DI = 128;
    __shared__ float qs[8][DI];
    const int r = blockIdx.x, j = blockIdx.y;
    const int complete = (POS0[0] + r + 1) / RATIO;
    if (complete <= TOP || j * 64 >= complete) return;
    for (int e = threadIdx.x; e < HI * DI; e += blockDim.x) qs[e / DI][e % DI] = bf(IQ[static_cast<long long>(r) * HI * DI + e]);
    __syncthreads();
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const float scale = __fsqrt_rn(static_cast<float>(DI));
    uint2 raw[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int b = j * 64 + warp * 8 + i;
        raw[i] = b < complete ? *reinterpret_cast<const uint2*>(POOLED + static_cast<long long>(b) * DI + 4 * lane) : make_uint2(0, 0);
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int b = j * 64 + warp * 8 + i;
        if (b >= complete) break;
        const __nv_bfloat16* kb = reinterpret_cast<const __nv_bfloat16*>(&raw[i]);
        float total = 0.0f;
        for (int h = 0; h < HI; ++h) {
            float part = 0.0f;
#pragma unroll
            for (int e = 0; e < 4; ++e) part = __fmaf_rn(bf(kb[e]), qs[h][4 * lane + e], part);
            total = __fadd_rn(total, fmaxf(warp_sum(part), 0.0f));
        }
        if (lane == 0) SC[static_cast<long long>(r) * NB + b] = __fdiv_rn(total, scale);
    }
}
