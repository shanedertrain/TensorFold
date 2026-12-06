// Prompt rows' writeback, normalize and FITQ down producer in one launch, included by flashnext_hc_feed.cuh.

// hc_writeback_norm<MODE>'s bits (fn_hc_writeback_* then fn_hc_normalize_rows) and, FEED, fn_hc_rot_down's
constexpr int HCR_D = 2560, HCR_S = 4, HCR_NC = HCR_D / 256, HCR_NT = HCR_D / 8, HCR_WIDE = HCR_D * HCR_S;
constexpr int HCR_BS = FEED_DOWN_BS, HCR_ITEMS = HCR_WIDE / 8 / HCR_NT;  // 8-value items a thread after the exchange
static_assert(HCR_WIDE == FEED_WIDE && HCR_BS == 2048 && HCR_WIDE % (8 * HCR_NT) == 0, "Flash Next's read-out row");
// dynamic shared bytes with FEED: the signed rows' fp32 values for the exchange
constexpr int HCR_SHARED = HCR_WIDE * 4;

__device__ __forceinline__ void hcr_load8(const __nv_bfloat16* p, float (&x)[8]) {
    const uint4 u = *reinterpret_cast<const uint4*>(p);
    const uint32_t w[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        x[2 * i] = __uint_as_float(w[i] << 16);
        x[2 * i + 1] = __uint_as_float(w[i] & 0xFFFF0000u);
    }
}

__device__ __forceinline__ void hcr_store8(__nv_bfloat16* p, const float (&x)[8]) {
    uint32_t w[4];
#pragma unroll
    for (int i = 0; i < 4; ++i)
        w[i] = static_cast<uint32_t>(__bfloat16_as_ushort(__float2bfloat16_rn(x[2 * i]))) |
               (static_cast<uint32_t>(__bfloat16_as_ushort(__float2bfloat16_rn(x[2 * i + 1]))) << 16);
    *reinterpret_cast<uint4*>(p) = make_uint4(w[0], w[1], w[2], w[3]);
}

// warp_sum over a 256-column chunk's sub-warp of 32 columns (this lane's eight and three neighbours'), in its order.
__device__ __forceinline__ float hcr_subwarp_sum(const float (&q)[8]) {
    float b[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const float a = __fadd_rn(q[j], __shfl_xor_sync(0xffffffffu, q[j], 2));  // offset 16
        b[j] = __fadd_rn(a, __shfl_xor_sync(0xffffffffu, a, 1));                // offset 8
    }
    const float c0 = __fadd_rn(b[0], b[4]), c1 = __fadd_rn(b[1], b[5]), c2 = __fadd_rn(b[2], b[6]), c3 = __fadd_rn(b[3], b[7]);
    return __fadd_rn(__fadd_rn(c0, c2), __fadd_rn(c1, c3));  // offsets 4, 2, 1
}

template <int MODE, bool FEED>
__device__ __forceinline__ void hc_wbn_rows(const __nv_bfloat16* H, __nv_bfloat16* HOUT, float* __restrict__ PSS,
                                            const float* __restrict__ BR, const __nv_bfloat16* __restrict__ INJ,
                                            const float* __restrict__ Y, const float* __restrict__ WTS,
                                            const float* __restrict__ SCALE, __nv_bfloat16* __restrict__ NORM, long long RS,
                                            float eps, int TOPK, int SLOTS, int WORLD, const HcFeed& f) {
    using namespace tf_fitq;
    constexpr int D = HCR_D, S = HCR_S, NC = HCR_NC;
    __shared__ float pss_s[NC][S];
    __shared__ float r_mx[HCR_NT / 32];
    __shared__ int r_sum[HCR_NT / 32];
    extern __shared__ float4 hcr_sm4[];
    float* xs = reinterpret_cast<float*>(hcr_sm4);
    const int r = blockIdx.x, t = threadIdx.x, lane = t & 31, warp = t >> 5, d0 = 8 * t;
    float br[8];
    if constexpr (MODE == 2) {
        float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        for (int k = 0; k <= TOPK; ++k) {
            const long long at = static_cast<long long>(r) * SLOTS + k;
            const float w = WTS[at];
            const float4 y0 = *reinterpret_cast<const float4*>(Y + at * D + d0);
            const float4 y1 = *reinterpret_cast<const float4*>(Y + at * D + d0 + 4);
            const float y[8] = {y0.x, y0.y, y0.z, y0.w, y1.x, y1.y, y1.z, y1.w};
#pragma unroll
            for (int j = 0; j < 8; ++j) acc[j] = __fmaf_rn(y[j], w, acc[j]);
        }
#pragma unroll
        for (int j = 0; j < 8; ++j) br[j] = rbf(acc[j]);
    } else if constexpr (MODE == 4) {
        const float* b0 = BR + static_cast<long long>(r) * D + d0;
        float4 u0 = *reinterpret_cast<const float4*>(b0), u1 = *reinterpret_cast<const float4*>(b0 + 4);
        float acc[8] = {u0.x, u0.y, u0.z, u0.w, u1.x, u1.y, u1.z, u1.w};
        for (int k = 1; k < WORLD; ++k) {
            u0 = *reinterpret_cast<const float4*>(b0 + k * RS);
            u1 = *reinterpret_cast<const float4*>(b0 + k * RS + 4);
            const float v[8] = {u0.x, u0.y, u0.z, u0.w, u1.x, u1.y, u1.z, u1.w};
#pragma unroll
            for (int j = 0; j < 8; ++j) acc[j] = __fadd_rn(acc[j], v[j]);
        }
#pragma unroll
        for (int j = 0; j < 8; ++j) br[j] = rbf(acc[j]);
    } else if constexpr (MODE == 5) {
        hcr_load8(reinterpret_cast<const __nv_bfloat16*>(BR) + static_cast<long long>(r) * D + d0, br);
    }
    float hv[S][8];
#pragma unroll
    for (int s = 0; s < S; ++s) {
        const long long at = static_cast<long long>(r) * S * D + s * D + d0;
        hcr_load8(H + at, hv[s]);
        if constexpr (MODE != 0) {
            const float g = bf(INJ[r * S + s]);
#pragma unroll
            for (int j = 0; j < 8; ++j) hv[s][j] = rbf(__fmaf_rn(br[j], g, hv[s][j]));
            hcr_store8(HOUT + at, hv[s]);
        }
        float q[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) q[j] = __fmul_rn(hv[s][j], hv[s][j]);
        const float sub = hcr_subwarp_sum(q);
        float total = 0.0f;
#pragma unroll
        for (int w = 0; w < 8; ++w) total = __fadd_rn(total, __shfl_sync(0xffffffffu, sub, 4 * w));
        if (lane == 0) {
            PSS[(static_cast<long long>(r) * NC + warp) * S + s] = total;
            pss_s[warp][s] = total;
        }
    }
    __syncthreads();
#pragma unroll
    for (int s = 0; s < S; ++s) {
        float all = 0.0f;
#pragma unroll
        for (int c = 0; c < NC; ++c) all = __fadd_rn(all, pss_s[c][s]);
        const float rinv = tf_common::rms_scale(all, D, eps);
        const float4 c0 = *reinterpret_cast<const float4*>(SCALE + s * D + d0), c1 = *reinterpret_cast<const float4*>(SCALE + s * D + d0 + 4);
        const float sc[8] = {c0.x, c0.y, c0.z, c0.w, c1.x, c1.y, c1.z, c1.w};
#pragma unroll
        for (int j = 0; j < 8; ++j) hv[s][j] = rbf(__fmul_rn(__fmul_rn(hv[s][j], rinv), sc[j]));
        hcr_store8(NORM + static_cast<long long>(r) * S * D + s * D + d0, hv[s]);
    }
    if constexpr (!FEED) return;
    else {
    // the down's producer over the normed row: signs, stages 1-4 in-thread, 8-128 across the warp
#pragma unroll
    for (int s = 0; s < S; ++s) {
        float* x = hv[s];
        const int p0 = s * D + d0;
        if (f.isign) {
            const uint32_t bits = f.isign[p0 >> 5] >> (p0 & 31);
#pragma unroll
            for (int j = 0; j < 8; ++j) x[j] = fneg_if(x[j], (bits >> j) & 1u);
        }
#pragma unroll
        for (int h = 1; h < 8; h <<= 1)
#pragma unroll
            for (int j = 0; j < 8; ++j)
                if (!(j & h)) { const float a = x[j], b = x[j + h]; x[j] = fadd(a, b); x[j + h] = fsub(a, b); }
#pragma unroll
        for (int dl = 1; dl < 32; dl <<= 1) {
            const uint32_t up = (lane & dl) ? 1u : 0u;
#pragma unroll
            for (int j = 0; j < 8; ++j) { const float y = __shfl_xor_sync(0xffffffffu, x[j], dl); x[j] = fadd(y, fneg_if(x[j], up)); }
        }
#pragma unroll
        for (int j = 0; j < 8; j += 4) *reinterpret_cast<float4*>(xs + p0 + j) = make_float4(x[j], x[j + 1], x[j + 2], x[j + 3]);
    }
    __syncthreads();
    // stages 256, 512, 1024: item (block b, offset i) holds values 2048 b + 256 k + i, k < 8
    float v[HCR_ITEMS][8];
    float m = 0.f;
#pragma unroll
    for (int it = 0; it < HCR_ITEMS; ++it) {
        const int item = t + it * HCR_NT, base = (item >> 8) * HCR_BS + (item & 255);
        float* x = v[it];
#pragma unroll
        for (int k = 0; k < 8; ++k) x[k] = xs[base + 256 * k];
#pragma unroll
        for (int h = 1; h < 8; h <<= 1)
#pragma unroll
            for (int k = 0; k < 8; ++k)
                if (!(k & h)) { const float a = x[k], b = x[k + h]; x[k] = fadd(a, b); x[k + h] = fsub(a, b); }
#pragma unroll
        for (int k = 0; k < 8; ++k) { const float a = fabsf(x[k]); m = fmaxf(m, a == a ? a : __int_as_float(0x7F800000)); }
    }
    m = warp_max(m);
    if (lane == 0) r_mx[warp] = m;
    __syncthreads();
    float amax = r_mx[0];
#pragma unroll
    for (int i = 1; i < HCR_NT / 32; ++i) amax = fmaxf(amax, r_mx[i]);
    // a row holding a non-finite value (amax +inf) gives int8 zeros, sum 0 and amax NaN, as rot_row
    const bool bad = amax == __int_as_float(0x7F800000);
    const float sc = amax > 0.f && !bad ? fdiv(127.f, amax) : 0.f;
    int sum = 0;
    int8_t* row_q = f.xq + static_cast<size_t>(r) * f.ldq;
#pragma unroll
    for (int it = 0; it < HCR_ITEMS; ++it) {
        const int item = t + it * HCR_NT, base = (item >> 8) * HCR_BS + (item & 255);
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const uint32_t q = f2u(fadd(fmul(bad ? 0.f : v[it][k], sc), 12582912.f));
            sum += int(int8_t(q & 255u));
            if (base + 256 * k < f.ldq) row_q[base + 256 * k] = int8_t(q & 255u);
        }
    }
    sum = warp_isum(sum);
    if (lane == 0) r_sum[warp] = sum;
    __syncthreads();
    if (t == 0) {
        int tot = 0;
        for (int i = 0; i < HCR_NT / 32; ++i) tot += r_sum[i];
        f.xamax[r] = bad ? __int_as_float(0x7FFFFFFF) : amax;
        f.xsum[r] = tot;
    }
    }
}

extern "C" __global__ void __launch_bounds__(HCR_NT) fn_hc_wbn_rows0(const __nv_bfloat16* H, float* PSS, const float* SCALE, __nv_bfloat16* NORM, float eps, HcFeed f) {
    if (f.xq) hc_wbn_rows<0, true>(H, nullptr, PSS, nullptr, nullptr, nullptr, nullptr, SCALE, NORM, 0, eps, 0, 1, 1, f);
    else hc_wbn_rows<0, false>(H, nullptr, PSS, nullptr, nullptr, nullptr, nullptr, SCALE, NORM, 0, eps, 0, 1, 1, f);
}

extern "C" __global__ void __launch_bounds__(HCR_NT) fn_hc_wbn_rows_moe(const __nv_bfloat16* H, __nv_bfloat16* HOUT, float* PSS, const __nv_bfloat16* INJ,
    const float* Y, const float* WTS, const float* SCALE, __nv_bfloat16* NORM, float eps, int TOPK, int SLOTS, HcFeed f) {
    if (f.xq) hc_wbn_rows<2, true>(H, HOUT, PSS, nullptr, INJ, Y, WTS, SCALE, NORM, 0, eps, TOPK, SLOTS, 1, f);
    else hc_wbn_rows<2, false>(H, HOUT, PSS, nullptr, INJ, Y, WTS, SCALE, NORM, 0, eps, TOPK, SLOTS, 1, f);
}

extern "C" __global__ void __launch_bounds__(HCR_NT) fn_hc_wbn_rows_slices(const __nv_bfloat16* H, __nv_bfloat16* HOUT, float* PSS, const float* BR,
    const __nv_bfloat16* INJ, long long RS, const float* SCALE, __nv_bfloat16* NORM, float eps, int WORLD, HcFeed f) {
    if (f.xq) hc_wbn_rows<4, true>(H, HOUT, PSS, BR, INJ, nullptr, nullptr, SCALE, NORM, RS, eps, 0, 1, WORLD, f);
    else hc_wbn_rows<4, false>(H, HOUT, PSS, BR, INJ, nullptr, nullptr, SCALE, NORM, RS, eps, 0, 1, WORLD, f);
}

extern "C" __global__ void __launch_bounds__(HCR_NT) fn_hc_wbn_rows_bf16(const __nv_bfloat16* H, __nv_bfloat16* HOUT, float* PSS, const __nv_bfloat16* BR,
    const __nv_bfloat16* INJ, const float* SCALE, __nv_bfloat16* NORM, float eps, HcFeed f) {
    if (f.xq) hc_wbn_rows<5, true>(H, HOUT, PSS, reinterpret_cast<const float*>(BR), INJ, nullptr, nullptr, SCALE, NORM, 0, eps, 0, 1, 1, f);
    else hc_wbn_rows<5, false>(H, HOUT, PSS, reinterpret_cast<const float*>(BR), INJ, nullptr, nullptr, SCALE, NORM, 0, eps, 0, 1, 1, f);
}
