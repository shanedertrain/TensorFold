// One-launch lanes: LP [lane][4] cache addresses; LI positions less first rows, positions, rows, first rows, row
#pragma once

namespace fn_lanes {
constexpr int MAX = 32;
__device__ __forceinline__ const int* shift(const int* LI, int l) { return LI + l; }
__device__ __forceinline__ const int* pos(const int* LI, int l) { return LI + MAX + l; }
__device__ __forceinline__ int rows(const int* LI, int l) { return LI[2 * MAX + l]; }
__device__ __forceinline__ int row0(const int* LI, int l) { return LI[3 * MAX + l]; }
__device__ __forceinline__ int lane(const int* LI, int r) { return LI[4 * MAX + r]; }
__device__ __forceinline__ __nv_bfloat16* at(const unsigned long long* LP, int l, int k) {
    return reinterpret_cast<__nv_bfloat16*>(LP[4 * l + k]);
}
}  // namespace fn_lanes

// fn_attn_prep over a shared round's rows: each row's caches and position from its lane.
extern "C" __global__ void __launch_bounds__(256)
    fn_attn_prep_lanes(const __nv_bfloat16* __restrict__ P, const unsigned long long* __restrict__ LP,
                       const int* __restrict__ LI, const float* __restrict__ QW, const float* __restrict__ KW,
                       const float* __restrict__ IW, const float* __restrict__ INV, __nv_bfloat16* __restrict__ Q,
                       __nv_bfloat16* __restrict__ IQ, float eps, int PW, int NQ, int NKV, int NI, int IHD, int HALF) {
    const int l = fn_lanes::lane(LI, blockIdx.x);
    if (l < 0) return;
    fn_attn_prep_body<false>(P, fn_lanes::shift(LI, l), QW, KW, IW, INV, Q, fn_lanes::at(LP, l, 0), fn_lanes::at(LP, l, 1),
                             IQ, fn_lanes::at(LP, l, 2), eps, PW, NQ, NKV, NI, IHD, HALF, nullptr, 0, 0, Pg{});
}

// fn_attn_prep_lanes into kv8 rows (--kv-cache fp8): each lane's KC and VC a window of kv8 rows.
extern "C" __global__ void __launch_bounds__(256)
    fn_attn_prep8_lanes(const __nv_bfloat16* __restrict__ P, const unsigned long long* __restrict__ LP,
                        const int* __restrict__ LI, const float* __restrict__ QW, const float* __restrict__ KW,
                        const float* __restrict__ IW, const float* __restrict__ INV, __nv_bfloat16* __restrict__ Q,
                        __nv_bfloat16* __restrict__ IQ, float eps, int PW, int NQ, int NKV, int NI, int IHD, int HALF) {
    const int l = fn_lanes::lane(LI, blockIdx.x);
    if (l < 0) return;
    fn_attn_prep_body<false, true>(P, fn_lanes::shift(LI, l), QW, KW, IW, INV, Q, fn_lanes::at(LP, l, 0), fn_lanes::at(LP, l, 1),
                                   IQ, fn_lanes::at(LP, l, 2), eps, PW, NQ, NKV, NI, IHD, HALF, nullptr, 0, 0, Pg{});
}

// fn_qsa_pool over a shared round's lanes, lane blockIdx.y: its rows' completed blocks of its own indexer keys.
extern "C" __global__ void __launch_bounds__(128)
    fn_qsa_pool_lanes(const unsigned long long* __restrict__ LP, const int* __restrict__ LI, const float* __restrict__ W,
                      const float* __restrict__ INV, float eps, int DI, int HALF, int RATIO) {
    const int l = blockIdx.y;
    const int rows = fn_lanes::rows(LI, l);
    if (rows <= 0) return;
    fn_qsa_pool_body<false>(fn_lanes::at(LP, l, 2), fn_lanes::at(LP, l, 3), fn_lanes::pos(LI, l), W, INV, eps,
                            rows, DI, HALF, RATIO, nullptr, 0, 0, Pg{});
}

// fn_attn_chunks_ahead over a shared round's rows: each row's keys and values from its lane.
extern "C" __global__ void __launch_bounds__(128)
    fn_attn_chunks_lanes(const __nv_bfloat16* __restrict__ Q, const unsigned long long* __restrict__ LP,
                         const int* __restrict__ LI, float* __restrict__ PO, float* __restrict__ PM, float* __restrict__ PL,
                         const int* __restrict__ IDS, const int* __restrict__ NKR, const int* __restrict__ SPR, int H,
                         int HK, int G, int CH, int NCH, float SCALE, int IDW, int QSA) {
    const int l = fn_lanes::lane(LI, blockIdx.x);
    if (l < 0) return;
    attn_chunks<2>(Q, fn_lanes::at(LP, l, 0), fn_lanes::at(LP, l, 1), fn_lanes::shift(LI, l), PO, PM, PL, IDS, NKR, SPR,
                   H, HK, G, CH, NCH, SCALE, IDW, QSA);
}

// fn_attn_merge over a shared round's rows: each row's position from its lane.
extern "C" __global__ void __launch_bounds__(256)
    fn_attn_merge_lanes(const float* __restrict__ PO, const float* __restrict__ PM, const float* __restrict__ PL,
                        const int* __restrict__ LI, __nv_bfloat16* __restrict__ OUT, const int* __restrict__ NKR,
                        const int* __restrict__ SPR, int H, int HK, int G, int CH, int NCH, int QSA) {
    const int l = fn_lanes::lane(LI, blockIdx.x);
    if (l < 0) {
        OUT[(static_cast<long long>(blockIdx.x) * H + blockIdx.y) * 256 + threadIdx.x] = __float2bfloat16_rn(0.0f);
        return;
    }
    fn_attn_merge_body(PO, PM, PL, fn_lanes::shift(LI, l), OUT, NKR, SPR, H, HK, G, CH, NCH, QSA);
}

// fn_attn_merge_gate over a shared round's rows: each row's position from its lane.
extern "C" __global__ void __launch_bounds__(256)
    fn_attn_merge_gate_lanes(const float* __restrict__ PO, const float* __restrict__ PM, const float* __restrict__ PL,
                             const int* __restrict__ LI, __nv_bfloat16* __restrict__ OUT, const int* __restrict__ NKR,
                             const int* __restrict__ SPR, int H, int HK, int G, int CH, int NCH, int QSA,
                             const __nv_bfloat16* __restrict__ P, __nv_bfloat16* __restrict__ GOUT, float* __restrict__ XS,
                             int PW) {
    const int l = fn_lanes::lane(LI, blockIdx.x);
    if (l < 0) {
        const long long off = (static_cast<long long>(blockIdx.x) * H + blockIdx.y) * 256 + threadIdx.x;
        GOUT[off] = __float2bfloat16_rn(0.0f);
        if ((threadIdx.x & 31) == 0) XS[off >> 5] = 0.0f;
        return;
    }
    fn_attn_merge_body<true>(PO, PM, PL, fn_lanes::shift(LI, l), OUT, NKR, SPR, H, HK, G, CH,
                             NCH, QSA, P, GOUT, XS, PW);
}

// qsa_tile::scores<R, 4> over a shared round's lanes, lane blockIdx.z, on that lane's rows and pooled keys; R < 8
template <int R>
__device__ __forceinline__ void fn_qsa_scores_lanes_body(const __nv_bfloat16* __restrict__ IQ,
                                                         const unsigned long long* __restrict__ LP,
                                                         const int* __restrict__ LI, float* __restrict__ SC, int NB,
                                                         int RATIO, int TOP) {
    const int l = blockIdx.z, rows = fn_lanes::rows(LI, l), r0 = fn_lanes::row0(LI, l);
    if (static_cast<int>(blockIdx.x) * R >= rows) return;
    qsa_tile::scores_body<R, 4, false, (R < 8)>(IQ + static_cast<long long>(r0) * 4 * 128, fn_lanes::at(LP, l, 3),
                                       fn_lanes::pos(LI, l), SC + static_cast<long long>(r0) * NB, NB, RATIO, TOP, rows,
                                       Pg{});
}

// 8 rows a block; _lanes1/2/4: 1, 2 or 4 (decode rounds: no sums for rows a lane does not have), the same bits.
#define FN_QSA_SCORES_LANES(NAME, R)                                                                                   \
    extern "C" __global__ void __launch_bounds__(256)                                                                 \
        NAME(const __nv_bfloat16* __restrict__ IQ, const unsigned long long* __restrict__ LP, const int* __restrict__ LI, \
             float* __restrict__ SC, int NB, int RATIO, int TOP) {                                                    \
        fn_qsa_scores_lanes_body<R>(IQ, LP, LI, SC, NB, RATIO, TOP);                                                  \
    }
FN_QSA_SCORES_LANES(fn_qsa_scores_lanes, 8)
FN_QSA_SCORES_LANES(fn_qsa_scores_lanes1, 1)
FN_QSA_SCORES_LANES(fn_qsa_scores_lanes2, 2)
FN_QSA_SCORES_LANES(fn_qsa_scores_lanes4, 4)
#undef FN_QSA_SCORES_LANES
