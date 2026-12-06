// Phase-5 DFlash2 fused conv+rmsnorm and conv/rmsnorm/swiglu+FITQ rot_512_8 kernels (bit-identical to separate passes).
#pragma once
#include "fitq_rot.cuh"

namespace df_p5 {

__device__ __forceinline__ void bar256() { asm volatile("bar.sync 2, 256;" ::: "memory"); }

// Shared post-load tail of tf_fitq::rot_row<8, 512> (sign flip, FWHT-512, absmax, int8 quant, int32 sum).
__device__ __forceinline__ void rot512_tail(size_t row, int tid, int nt, int D_in, float (&x)[8],
                                            const uint32_t* __restrict__ isign, int8_t* __restrict__ xq, int ldq,
                                            float* __restrict__ xamax, int* __restrict__ xsum) {
    using namespace tf_fitq;
    __shared__ float r_mx[32];
    __shared__ int r_sum[32];
    extern __shared__ float4 rot_sm4[];
    float* sm = reinterpret_cast<float*>(rot_sm4);
    const int lane = tid & 31, w = tid >> 5, NW = nt >> 5, base = tid * 8;
    if (isign) {
#pragma unroll
        for (int j = 0; j < 8; ++j)
            if (base + j < D_in) x[j] = fneg_if(x[j], (isign[(base + j) >> 5] >> ((base + j) & 31)) & 1u);
    }
    fwht_cta<8, 512>(x, tid, nt, lane, sm);
    float m = 0.f;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const float a = fabsf(x[j]);
        m = fmaxf(m, a == a ? a : __int_as_float(0x7F800000));
    }
    m = warp_max(m);
    if (lane == 0) r_mx[w] = m;
    rbar(nt);
    float amax = r_mx[0];
    for (int i = 1; i < NW; ++i) amax = fmaxf(amax, r_mx[i]);
    const bool bad = amax == __int_as_float(0x7F800000);
    if (bad) {
#pragma unroll
        for (int j = 0; j < 8; ++j) x[j] = 0.f;
    }
    const float sc = amax > 0.f && !bad ? fdiv(127.f, amax) : 0.f;
    int sum = 0;
    uint32_t* dst = reinterpret_cast<uint32_t*>(xq + row * ldq + base);
#pragma unroll
    for (int k = 0; k < 2; ++k) {
        uint32_t r[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            r[i] = f2u(fadd(fmul(x[4 * k + i], sc), 12582912.f));
            sum += int(int8_t(r[i] & 255u));
        }
        if (base + 4 * k < ldq)
            dst[k] = __byte_perm(__byte_perm(r[0], r[1], 0x0040), __byte_perm(r[2], r[3], 0x0040), 0x5410);
    }
    sum = warp_isum(sum);
    if (lane == 0) r_sum[w] = sum;
    rbar(nt);
    if (tid == 0) {
        int tot = 0;
        for (int i = 0; i < NW; ++i) tot += r_sum[i];
        xamax[row] = bad ? __int_as_float(0x7FFFFFFF) : amax;
        xsum[row] = tot;
    }
}

// 256-thread register-cached conv(add=true) + rmsnorm (exact same reduction order as df_conv + df_rmsnorm).
template <bool USE_BAR2>
__device__ __forceinline__ void conv_rmsnorm_256(const __nv_bfloat16* __restrict__ z,
                                                 const __nv_bfloat16* __restrict__ dyn, int which,
                                                 const __nv_bfloat16* __restrict__ base,
                                                 __nv_bfloat16* __restrict__ x_io,
                                                 const __nv_bfloat16* __restrict__ w,
                                                 __nv_bfloat16* __restrict__ out_y, float eps) {
    constexpr int NITER = (D + 255) / 256;
    __shared__ float red[8];
    __shared__ float total;
    const int r = blockIdx.x, t = r % BLOCK, tid = threadIdx.x;
    const __nv_bfloat16* dr = dyn + (long long)r * 4 * GROUPS + which * 2 * GROUPS;
    float xv[NITER];
    float s = 0.f;
#pragma unroll
    for (int k = 0; k < NITER; ++k) {
        const int c = tid + k * 256;
        if (c < D) {
            const int g = c / GROUP;
            float y = (bf(base[c]) + bf(dr[g])) * bf(z[(long long)r * D + c]);
            if (t > 0) y += (bf(base[D + c]) + bf(dr[GROUPS + g])) * bf(z[(long long)(r - 1) * D + c]);
            const __nv_bfloat16 nb = tobf(bf(x_io[(long long)r * D + c]) + bf(tobf(y)));
            x_io[(long long)r * D + c] = nb;
            const float v = bf(nb);
            xv[k] = v;
            s += v * v;
        }
    }
    for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
    if ((tid & 31) == 0) red[tid >> 5] = s;
    if constexpr (USE_BAR2) bar256(); else __syncthreads();
    if (tid == 0) {
        float tot = 0.f;
        for (int k = 0; k < 8; ++k) tot += red[k];
        total = tot;
    }
    if constexpr (USE_BAR2) bar256(); else __syncthreads();
    const float rinv = rsqrtf(total / D + eps);
#pragma unroll
    for (int k = 0; k < NITER; ++k) {
        const int c = tid + k * 256;
        if (c < D) out_y[(long long)r * D + c] = tobf(bf(w[c]) * bf(tobf(xv[k] * rinv)));
    }
}

struct ConvRotMulti {
    const uint32_t* isign[3];
    int8_t* xq[3];
    float* xamax[3];
    int* xsum[3];
    int n, ldq;
};

}  // namespace df_p5

// Fused conv(add=true, x_io += conv(z)) + rmsnorm(x_io -> out_y). grid=(R), block=256.
extern "C" __global__ void __launch_bounds__(256) df_conv_rmsnorm(
    const __nv_bfloat16* __restrict__ z, const __nv_bfloat16* __restrict__ dyn, int which,
    const __nv_bfloat16* __restrict__ base, __nv_bfloat16* __restrict__ x_io,
    const __nv_bfloat16* __restrict__ w, __nv_bfloat16* __restrict__ out_y, float eps) {
    glm_pdl::enter();
    df_p5::conv_rmsnorm_256<false>(z, dyn, which, base, x_io, w, out_y, eps);
}

// Fused conv(add=true) + rmsnorm + FITQ rot_512_8 producer. grid=(R), block=D/8, smem=D*4.
extern "C" __global__ void __launch_bounds__(512) df_conv_rmsnorm_rot512(
    const __nv_bfloat16* __restrict__ z, const __nv_bfloat16* __restrict__ dyn, int which,
    const __nv_bfloat16* __restrict__ base, __nv_bfloat16* __restrict__ x_io,
    const __nv_bfloat16* __restrict__ w, __nv_bfloat16* __restrict__ out_y, float eps,
    const uint32_t* __restrict__ isign, int8_t* __restrict__ xq, int ldq,
    float* __restrict__ xamax, int* __restrict__ xsum) {
    glm_pdl::enter();
    if (threadIdx.x < 256) df_p5::conv_rmsnorm_256<true>(z, dyn, which, base, x_io, w, out_y, eps);
    __syncthreads();
    tf_fitq::rot_row<8, 512>(blockIdx.x, threadIdx.x, blockDim.x, reinterpret_cast<const uint16_t*>(out_y),
                             D, D, isign, nullptr, 0, xq, ldq, xamax, xsum);
}

// Fused rmsnorm + FITQ rot_512_8 producer. grid=(R), block=D/8, smem=D*4.
extern "C" __global__ void __launch_bounds__(512) df_rmsnorm_rot512(
    const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ w,
    __nv_bfloat16* __restrict__ out_y, float eps, const uint32_t* __restrict__ isign,
    int8_t* __restrict__ xq, int ldq, float* __restrict__ xamax, int* __restrict__ xsum) {
    glm_pdl::enter();
    if (threadIdx.x < 256) {
        constexpr int NITER = (D + 255) / 256;
        __shared__ float red[8];
        __shared__ float total;
        const int r = blockIdx.x, tid = threadIdx.x;
        const __nv_bfloat16* xr = x + (long long)r * D;
        float xv[NITER];
        float s = 0.f;
#pragma unroll
        for (int k = 0; k < NITER; ++k) {
            const int c = tid + k * 256;
            if (c < D) { const float v = bf(xr[c]); xv[k] = v; s += v * v; }
        }
        for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
        if ((tid & 31) == 0) red[tid >> 5] = s;
        df_p5::bar256();
        if (tid == 0) {
            float tot = 0.f;
            for (int k = 0; k < 8; ++k) tot += red[k];
            total = tot;
        }
        df_p5::bar256();
        const float rinv = rsqrtf(total / D + eps);
#pragma unroll
        for (int k = 0; k < NITER; ++k) {
            const int c = tid + k * 256;
            if (c < D) out_y[(long long)r * D + c] = tobf(bf(w[c]) * bf(tobf(xv[k] * rinv)));
        }
    }
    __syncthreads();
    tf_fitq::rot_row<8, 512>(blockIdx.x, threadIdx.x, blockDim.x, reinterpret_cast<const uint16_t*>(out_y),
                             D, D, isign, nullptr, 0, xq, ldq, xamax, xsum);
}

// Fused conv(add=false) + 1..3 FITQ rot_512_8 slots in parallel. grid=(R, n_slots), block=D/8, smem=D*4.
extern "C" __global__ void __launch_bounds__(512) df_conv_rot512_multi(
    const __nv_bfloat16* __restrict__ z, const __nv_bfloat16* __restrict__ dyn, int which,
    const __nv_bfloat16* __restrict__ base, __nv_bfloat16* __restrict__ out_y2,
    const __grid_constant__ df_p5::ConvRotMulti m) {
    glm_pdl::enter();
    const int k = blockIdx.y;
    if (k >= m.n) return;
    const int r = blockIdx.x, t = r % BLOCK, tid = threadIdx.x, base_c = tid * 8;
    const __nv_bfloat16* dr = dyn + (long long)r * 4 * GROUPS + which * 2 * GROUPS;
    float x[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int c = base_c + j;
        if (c < D) {
            const int g = c / GROUP;
            float y = (bf(base[c]) + bf(dr[g])) * bf(z[(long long)r * D + c]);
            if (t > 0) y += (bf(base[D + c]) + bf(dr[GROUPS + g])) * bf(z[(long long)(r - 1) * D + c]);
            const __nv_bfloat16 yb = tobf(y);
            if (k == 0 && out_y2 != nullptr) out_y2[(long long)r * D + c] = yb;
            x[j] = tf_fitq::bf2f_bits(__bfloat16_as_ushort(yb));
        } else {
            x[j] = 0.f;
        }
    }
    df_p5::rot512_tail(r, tid, blockDim.x, D, x, m.isign[k], m.xq[k], m.ldq, m.xamax[k], m.xsum[k]);
}

// Fused SwiGLU(gu -> in-register) + FITQ rot_512_8 producer. grid=(R), block=F/8, smem=F*4.
extern "C" __global__ void __launch_bounds__(1024) df_swiglu_rot512(
    const __nv_bfloat16* __restrict__ gu, int F, const uint32_t* __restrict__ isign,
    int8_t* __restrict__ xq, int ldq, float* __restrict__ xamax, int* __restrict__ xsum) {
    glm_pdl::enter();
    const int r = blockIdx.x, tid = threadIdx.x, base_c = tid * 8;
    const __nv_bfloat16* g = gu + (long long)r * 2 * F;
    float x[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int c = base_c + j;
        if (c < F) {
            const float xv = bf(g[c]);
            const float s = bf(tobf(xv / (1.0f + expf(-xv))));
            const __nv_bfloat16 yb = tobf(s * bf(g[F + c]));
            x[j] = tf_fitq::bf2f_bits(__bfloat16_as_ushort(yb));
        } else {
            x[j] = 0.f;
        }
    }
    df_p5::rot512_tail(r, tid, blockDim.x, F, x, isign, xq, ldq, xamax, xsum);
}
