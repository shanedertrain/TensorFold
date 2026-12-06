// flashnext_hc.cu's FITQ read-out producers carried by its writeback rows, included after hc_writeback_norm.

// A FITQ read-out's producer carried by the row kernel before it (fitq_rot.cuh rot_row, Kernels.produce's bits).
struct HcFeed {
    const uint32_t* isign;
    int8_t* xq;
    int ldq;
    float* xamax;
    int* xsum;
};

// The final file's HC down producer: rot_in 2048 over 10,240 normed values, 16 a thread (640 threads), same bits.
constexpr int FEED_DOWN_E = 16, FEED_DOWN_BS = 2048, FEED_WIDE = 10 * 256 * 4;
constexpr int FEED_DOWN_NT = tf_fitq::rot_threads(FEED_WIDE, FEED_DOWN_E);

// hc_writeback_norm<MODE> on the first 256 threads, then the down's producer over the normed row on FEED_DOWN_NT.
template <int MODE>
__device__ __forceinline__ void hc_writeback_norm_feed(const __nv_bfloat16* H, __nv_bfloat16* HOUT, float* PSS, const float* BR,
                                                       const __nv_bfloat16* INJ, const float* Y, const float* WTS,
                                                       const float* SCALE, __nv_bfloat16* NORM, long long RS, float eps,
                                                       int TOPK, int SLOTS, int WORLD, const HcFeed& f) {
    hc_writeback_norm<MODE, 10, 4, true>(H, HOUT, PSS, BR, INJ, Y, WTS, SCALE, NORM, RS, eps, TOPK, SLOTS, WORLD);
    __syncthreads();
    if ((int)threadIdx.x >= FEED_DOWN_NT) return;
    tf_fitq::rot_row<FEED_DOWN_E, FEED_DOWN_BS>(blockIdx.x, threadIdx.x, FEED_DOWN_NT, reinterpret_cast<const uint16_t*>(NORM), FEED_WIDE,
                                                FEED_WIDE, f.isign, nullptr, 0, f.xq, f.ldq, f.xamax, f.xsum);
}

extern "C" __global__ void __launch_bounds__(FEED_DOWN_NT) fn_hc_writeback_norm0_feed(const __nv_bfloat16* H, float* PSS, const float* SCALE, __nv_bfloat16* NORM, float eps, HcFeed f) {
    hc_writeback_norm_feed<0>(H, nullptr, PSS, nullptr, nullptr, nullptr, nullptr, SCALE, NORM, 0, eps, 0, 1, 1, f);
}

extern "C" __global__ void __launch_bounds__(FEED_DOWN_NT) fn_hc_writeback_norm_moe_feed(const __nv_bfloat16* H, __nv_bfloat16* HOUT, float* PSS, const __nv_bfloat16* INJ,
    const float* Y, const float* WTS, const float* SCALE, __nv_bfloat16* NORM, float eps, int TOPK, int SLOTS, HcFeed f) {
    hc_writeback_norm_feed<2>(H, HOUT, PSS, nullptr, INJ, Y, WTS, SCALE, NORM, 0, eps, TOPK, SLOTS, 1, f);
}

extern "C" __global__ void __launch_bounds__(FEED_DOWN_NT) fn_hc_writeback_norm_slices_feed(const __nv_bfloat16* H, __nv_bfloat16* HOUT, float* PSS, const float* BR,
    const __nv_bfloat16* INJ, long long RS, const float* SCALE, __nv_bfloat16* NORM, float eps, int WORLD, HcFeed f) {
    hc_writeback_norm_feed<4>(H, HOUT, PSS, BR, INJ, nullptr, nullptr, SCALE, NORM, RS, eps, 0, 1, WORLD, f);
}

// The down's producer alone over normed rows (a block a row, FEED_DOWN_NT threads): Kernels.produce's bits.
extern "C" __global__ void __launch_bounds__(FEED_DOWN_NT) fn_hc_rot_down(const __nv_bfloat16* NORM, HcFeed f) {
    tf_fitq::rot_row<FEED_DOWN_E, FEED_DOWN_BS>(blockIdx.x, threadIdx.x, FEED_DOWN_NT, reinterpret_cast<const uint16_t*>(NORM), FEED_WIDE,
                                                FEED_WIDE, f.isign, nullptr, 0, f.xq, f.ldq, f.xamax, f.xsum);
}

// The down's producer over a decode row's five Hadamard blocks on five CTAs; the last to arrive writes the rows.
constexpr int FEED_SPREAD_E = 16, FEED_SPREAD_NT = FEED_DOWN_BS / FEED_SPREAD_E, FEED_SPREAD_NB = FEED_WIDE / FEED_DOWN_BS;

extern "C" __global__ void __launch_bounds__(FEED_SPREAD_NT) fn_hc_rot_down_spread(const __nv_bfloat16* NORM, HcFeed f, float* SPREAD,
                                                                             float* BMAX, unsigned* ARRIVE) {
    using namespace tf_fitq;
    constexpr int E = FEED_SPREAD_E, NT = FEED_SPREAD_NT, NB = FEED_SPREAD_NB, D = FEED_WIDE;
    extern __shared__ float4 spread_sm4[];
    __shared__ float w_mx[NT / 32];
    __shared__ int w_sum[NT / 32];
    __shared__ unsigned last;
    float* sm = reinterpret_cast<float*>(spread_sm4);
    const int row = blockIdx.x, blk = blockIdx.y, tid = threadIdx.x, lane = tid & 31, w = tid >> 5;
    const int base = blk * FEED_DOWN_BS + tid * E;
    float x[E];
    {
        const uint4* src = reinterpret_cast<const uint4*>(reinterpret_cast<const uint16_t*>(NORM) + size_t(row) * D + base);
#pragma unroll
        for (int k = 0; k < E / 8; ++k) {
            const uint4 u = src[k];
            const uint32_t ww[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
            for (int i = 0; i < 4; ++i) { x[8 * k + 2 * i] = bf2f_bits(uint16_t(ww[i])); x[8 * k + 2 * i + 1] = bf2f_bits(uint16_t(ww[i] >> 16)); }
        }
    }
    if (f.isign) {
#pragma unroll
        for (int j = 0; j < E; ++j) x[j] = fneg_if(x[j], (f.isign[(base + j) >> 5] >> ((base + j) & 31)) & 1u);
    }
    fwht_cta<E, FEED_DOWN_BS>(x, tid, NT, lane, sm);
    float m = 0.f;
#pragma unroll
    for (int j = 0; j < E; ++j) { const float a = fabsf(x[j]); m = fmaxf(m, a == a ? a : __int_as_float(0x7F800000)); }
    m = warp_max(m);
    if (lane == 0) w_mx[w] = m;
    float* out = SPREAD + size_t(row) * D + base;
#pragma unroll
    for (int j = 0; j < E; j += 4) *reinterpret_cast<float4*>(out + j) = make_float4(x[j], x[j + 1], x[j + 2], x[j + 3]);
    __syncthreads();
    if (tid == 0) {
        float bm = w_mx[0];
        for (int i = 1; i < NT / 32; ++i) bm = fmaxf(bm, w_mx[i]);
        BMAX[row * NB + blk] = bm;
        __threadfence();
        last = atomicAdd(ARRIVE + row, 1u) == unsigned(NB - 1) ? 1u : 0u;
    }
    __syncthreads();
    if (!last) return;
    __threadfence();
    float amax = __ldcg(BMAX + row * NB);
    for (int i = 1; i < NB; ++i) amax = fmaxf(amax, __ldcg(BMAX + row * NB + i));
    const bool bad = amax == __int_as_float(0x7F800000);
    const float s = amax > 0.f && !bad ? fdiv(127.f, amax) : 0.f;
    const float* rot = SPREAD + size_t(row) * D;
    int sum = 0;
    for (int i = tid * 4; i < D; i += NT * 4) {
        const float4 v = __ldcg(reinterpret_cast<const float4*>(rot + i));
        const float vv[4] = {bad ? 0.f : v.x, bad ? 0.f : v.y, bad ? 0.f : v.z, bad ? 0.f : v.w};
        uint32_t r[4];
#pragma unroll
        for (int q = 0; q < 4; ++q) { r[q] = f2u(fadd(fmul(vv[q], s), 12582912.f)); sum += int(int8_t(r[q] & 255u)); }
        if (i < f.ldq) *reinterpret_cast<uint32_t*>(f.xq + size_t(row) * f.ldq + i) = __byte_perm(__byte_perm(r[0], r[1], 0x0040), __byte_perm(r[2], r[3], 0x0040), 0x5410);
    }
    sum = warp_isum(sum);
    if (lane == 0) w_sum[w] = sum;
    __syncthreads();
    if (tid == 0) {
        int tot = 0;
        for (int i = 0; i < NT / 32; ++i) tot += w_sum[i];
        f.xamax[row] = bad ? __int_as_float(0x7FFFFFFF) : amax;
        f.xsum[row] = tot;
        ARRIVE[row] = 0u;
    }
}

#include "flashnext_hc_rows.cuh"
