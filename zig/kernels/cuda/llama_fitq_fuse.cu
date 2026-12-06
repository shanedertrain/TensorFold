// Llama/Nanbeige FITQ 1.0 exact-rounding fused producers: RMSNorm+RHT(1024) and SwiGLU+RHT(512) (bit-identical).
#include <cuda_bf16.h>
#include <stdint.h>

#include "common/act.cuh"
#include "common/reduce.cuh"
#include "fitq_rot.cuh"
#include "norms_tail.cuh"

namespace {

constexpr int LLAMA_SPREAD_SLOTS = 64;  // supports up to 64 Hadamard blocks per row (e.g. D=22016, BS=512 -> 43)

}  // namespace

// Fused residual + RMSNorm (tail<MLX>) + RHT(1024, E=32) + int8 quant in SMEM (D <= 8192, D % 1024 == 0).
extern "C" __global__ void __launch_bounds__(256) tf_llama_norm_rot_1024_32(
    __nv_bfloat16* __restrict__ H, const __nv_bfloat16* __restrict__ R, const __nv_bfloat16* __restrict__ W,
    float eps, int D, const uint32_t* __restrict__ isign, int8_t* __restrict__ xq, int ldq,
    float* __restrict__ xamax, int* __restrict__ xsum) {
    using namespace tf_rms_tail;
    __shared__ __align__(16) uint16_t sX[8192];
    __shared__ float r_mx[8];
    __shared__ int r_sum[8];

    const size_t row = blockIdx.x;
    const int64_t at = static_cast<int64_t>(row) * D;
    const int chunks = D / 8;
    float v[MOST][8];
    uint4 xp[MOST], rp[MOST], wp[MOST];
#pragma unroll
    for (int j = 0; j < MOST; ++j) {
        const int c = threadIdx.x + j * NT;
        if (c < chunks) {
            xp[j] = reinterpret_cast<const uint4*>(H + at)[c];
            if (R != nullptr) rp[j] = reinterpret_cast<const uint4*>(R + at)[c];
            wp[j] = reinterpret_cast<const uint4*>(W)[c];
        } else {
            xp[j] = rp[j] = wp[j] = make_uint4(0u, 0u, 0u, 0u);
        }
    }
#pragma unroll
    for (int j = 0; j < MOST; ++j) unpack8(xp[j], v[j]);
    if (R != nullptr) {
#pragma unroll
        for (int j = 0; j < MOST; ++j) {
            const int c = threadIdx.x + j * NT;
            if (c < chunks) {
                float rv[8];
                unpack8(rp[j], rv);
#pragma unroll
                for (int i = 0; i < 8; ++i) v[j][i] = __fadd_rn(rv[i], v[j][i]);
                const uint4 hp = pack8(v[j]);
                reinterpret_cast<uint4*>(H + at)[c] = hp;
                unpack8(hp, v[j]);
            }
        }
    }
    float part = 0.f;
#pragma unroll
    for (int j = 0; j < MOST; ++j)
#pragma unroll
        for (int i = 0; i < 8; ++i) part = __fmaf_rn(v[j][i], v[j][i], part);
    const float inv = inv_rms<true>(part, D, eps);
#pragma unroll
    for (int j = 0; j < MOST; ++j) {
        const int c = threadIdx.x + j * NT;
        if (c < chunks) {
            float wv[8], o[8];
            unpack8(wp[j], wv);
#pragma unroll
            for (int i = 0; i < 8; ++i) o[i] = normed<MLX, ROW>(v[j][i], inv, wv[i]);
            reinterpret_cast<uint4*>(sX)[c] = pack8(o);
        }
    }
    __syncthreads();

    const int tid = threadIdx.x;
    const int nt = D / 32;  // D % 1024 == 0 -> nt is a multiple of 32 (<= 256)
    if (tid >= nt) return;
    const int lane = tid & 31, w = tid >> 5, nw = nt >> 5, base = tid * 32;
    float x[32];
    const uint4* src = reinterpret_cast<const uint4*>(sX + base);
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const uint4 u = src[k];
        const uint32_t ww[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            x[8 * k + 2 * i] = tf_fitq::bf2f_bits(uint16_t(ww[i]));
            x[8 * k + 2 * i + 1] = tf_fitq::bf2f_bits(uint16_t(ww[i] >> 16));
        }
    }
    if (isign) {
        const uint32_t sg = isign[base >> 5];
#pragma unroll
        for (int j = 0; j < 32; ++j) x[j] = tf_fitq::fneg_if(x[j], (sg >> j) & 1u);
    }
    tf_fitq::fwht_cta<32, 1024>(x, tid, nt, lane, nullptr);
    float m = 0.f;
#pragma unroll
    for (int j = 0; j < 32; ++j) {
        const float a = fabsf(x[j]);
        m = fmaxf(m, a == a ? a : __int_as_float(0x7F800000));
    }
    m = tf_fitq::warp_max(m);
    if (lane == 0) r_mx[w] = m;
    tf_fitq::rbar(nt);
    float amax = r_mx[0];
    for (int i = 1; i < nw; ++i) amax = fmaxf(amax, r_mx[i]);
    const bool bad = amax == __int_as_float(0x7F800000);
    const float s = amax > 0.f && !bad ? tf_fitq::fdiv(127.f, amax) : 0.f;
    int sum = 0;
    uint32_t* dst = reinterpret_cast<uint32_t*>(xq + row * ldq + base);
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        uint32_t q[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            q[i] = tf_fitq::f2u(tf_fitq::fadd(tf_fitq::fmul(bad ? 0.f : x[4 * k + i], s), 12582912.f));
            sum += int(int8_t(q[i] & 255u));
        }
        dst[k] = __byte_perm(__byte_perm(q[0], q[1], 0x0040), __byte_perm(q[2], q[3], 0x0040), 0x5410);
    }
    sum = tf_fitq::warp_isum(sum);
    if (lane == 0) r_sum[w] = sum;
    tf_fitq::rbar(nt);
    if (tid == 0) {
        int tot = 0;
        for (int i = 0; i < nw; ++i) tot += r_sum[i];
        xamax[row] = bad ? __int_as_float(0x7FFFFFFF) : amax;
        xsum[row] = tot;
    }
}

// Fused SwiGLU (sigmoid_rn + bf16) + RHT(512, E=32) + int8 quant (D <= 32768, D % 512 == 0; 1 half-warp/block).
extern "C" __global__ void __launch_bounds__(1024) tf_llama_swiglu_rot_512_32(
    const __nv_bfloat16* __restrict__ gate, const __nv_bfloat16* __restrict__ up, int D,
    const uint32_t* __restrict__ isign, int8_t* __restrict__ xq, int ldq,
    float* __restrict__ xamax, int* __restrict__ xsum) {
    __shared__ float r_mx[32];
    __shared__ int r_sum[32];

    const size_t row = blockIdx.x;
    const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5, nw = blockDim.x >> 5;
    const int base = tid * 32;
    const bool live = base < D;
    float x[32];
    if (live) {
        const uint4* gp = reinterpret_cast<const uint4*>(gate + row * D + base);
        const uint4* up_p = reinterpret_cast<const uint4*>(up + row * D + base);
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            float gv[8], uv[8];
            tf_common::unpack8(gp[k], gv);
            tf_common::unpack8(up_p[k], uv);
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const float y = __fmul_rn(__fmul_rn(gv[i], tf_common::sigmoid_rn(gv[i])), uv[i]);
                x[8 * k + i] = tf_fitq::bf2f_bits(__bfloat16_as_ushort(__float2bfloat16_rn(y)));
            }
        }
        if (isign) {
            const uint32_t sg = isign[base >> 5];
#pragma unroll
            for (int j = 0; j < 32; ++j) x[j] = tf_fitq::fneg_if(x[j], (sg >> j) & 1u);
        }
    } else {
#pragma unroll
        for (int j = 0; j < 32; ++j) x[j] = 0.f;
    }
    // BS=512 = 16 lanes x 32 values: butterflies stay strictly within each 16-lane half-warp.
    tf_fitq::fwht_cta<32, 512>(x, tid, blockDim.x, lane, nullptr);
    float m = 0.f;
    if (live) {
#pragma unroll
        for (int j = 0; j < 32; ++j) {
            const float a = fabsf(x[j]);
            m = fmaxf(m, a == a ? a : __int_as_float(0x7F800000));
        }
    }
    m = tf_fitq::warp_max(m);
    if (lane == 0) r_mx[w] = m;
    __syncthreads();
    float amax = r_mx[0];
    for (int i = 1; i < nw; ++i) amax = fmaxf(amax, r_mx[i]);
    const bool bad = amax == __int_as_float(0x7F800000);
    const float s = amax > 0.f && !bad ? tf_fitq::fdiv(127.f, amax) : 0.f;
    int sum = 0;
    if (live) {
        uint32_t* dst = reinterpret_cast<uint32_t*>(xq + row * ldq + base);
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            uint32_t q[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                q[i] = tf_fitq::f2u(tf_fitq::fadd(tf_fitq::fmul(bad ? 0.f : x[4 * k + i], s), 12582912.f));
                sum += int(int8_t(q[i] & 255u));
            }
            dst[k] = __byte_perm(__byte_perm(q[0], q[1], 0x0040), __byte_perm(q[2], q[3], 0x0040), 0x5410);
        }
    }
    sum = tf_fitq::warp_isum(sum);
    if (lane == 0) r_sum[w] = sum;
    __syncthreads();
    if (tid == 0) {
        int tot = 0;
        for (int i = 0; i < nw; ++i) tot += r_sum[i];
        xamax[row] = bad ? __int_as_float(0x7FFFFFFF) : amax;
        xsum[row] = tot;
    }
}

// Multi-CTA spread SwiGLU + RHT(512, E=8) + int8 quant for decode (rows <= 16, nb = D/512 <= 64, 64 threads/CTA).
extern "C" __global__ void __launch_bounds__(64) tf_llama_swiglu_rot_spread_512_8(
    const __nv_bfloat16* __restrict__ gate, const __nv_bfloat16* __restrict__ up, int nb,
    const uint32_t* __restrict__ isign, int8_t* __restrict__ xq, int ldq,
    float* __restrict__ xamax, int* __restrict__ xsum, unsigned* __restrict__ scr) {
    __shared__ float w_mx[2];
    __shared__ int w_sum[2];
    __shared__ float row_amax;
    __shared__ float sm[512];

    const int row = blockIdx.x / nb, blk = blockIdx.x % nb;
    const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5;
    const int D = nb * 512;
    const int base = blk * 512 + tid * 8;
    unsigned* mx = scr + size_t(row) * 2 * LLAMA_SPREAD_SLOTS;
    unsigned* sx = mx + LLAMA_SPREAD_SLOTS;

    float gv[8], uv[8], x[8];
    tf_common::unpack8(*reinterpret_cast<const uint4*>(gate + size_t(row) * D + base), gv);
    tf_common::unpack8(*reinterpret_cast<const uint4*>(up + size_t(row) * D + base), uv);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const float y = __fmul_rn(__fmul_rn(gv[i], tf_common::sigmoid_rn(gv[i])), uv[i]);
        x[i] = tf_fitq::bf2f_bits(__bfloat16_as_ushort(__float2bfloat16_rn(y)));
    }
    if (isign) {
        const uint32_t sg = isign[base >> 5];
        const int sh = base & 31;
#pragma unroll
        for (int j = 0; j < 8; ++j) x[j] = tf_fitq::fneg_if(x[j], (sg >> (sh + j)) & 1u);
    }
    tf_fitq::fwht_cta<8, 512>(x, tid, 64, lane, sm);
    float m = 0.f;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const float a = fabsf(x[j]);
        m = fmaxf(m, a == a ? a : __int_as_float(0x7F800000));
    }
    m = tf_fitq::warp_max(m);
    if (lane == 0) w_mx[w] = m;
    __syncthreads();
    if (w == 0) {
        float bm = lane < 2 ? w_mx[lane] : 0.f;
        bm = tf_fitq::warp_max(bm);
        if (lane == 0) tf_fitq::rot_st_rlx(mx + blk, __float_as_uint(bm) + 1u);
        float am = 0.f;
        if (lane < nb) {
            unsigned v;
            do v = tf_fitq::rot_ld_rlx(mx + lane); while (v == 0u);
            am = fmaxf(am, __uint_as_float(v - 1u));
        }
        if (lane + 32 < nb) {
            unsigned v;
            do v = tf_fitq::rot_ld_rlx(mx + lane + 32); while (v == 0u);
            am = fmaxf(am, __uint_as_float(v - 1u));
        }
        am = tf_fitq::warp_max(am);
        if (lane == 0) row_amax = am;
    }
    __syncthreads();
    const float amax = row_amax;
    const bool bad = amax == __int_as_float(0x7F800000);
    const float s = amax > 0.f && !bad ? tf_fitq::fdiv(127.f, amax) : 0.f;
    int sum = 0;
    uint32_t* dst = reinterpret_cast<uint32_t*>(xq + size_t(row) * ldq + base);
#pragma unroll
    for (int k = 0; k < 2; ++k) {
        uint32_t q[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            q[i] = tf_fitq::f2u(tf_fitq::fadd(tf_fitq::fmul(bad ? 0.f : x[4 * k + i], s), 12582912.f));
            sum += int(int8_t(q[i] & 255u));
        }
        dst[k] = __byte_perm(__byte_perm(q[0], q[1], 0x0040), __byte_perm(q[2], q[3], 0x0040), 0x5410);
    }
    sum = tf_fitq::warp_isum(sum);
    if (lane == 0) w_sum[w] = sum;
    __syncthreads();
    if (w == 0) {
        int tot = lane < 2 ? w_sum[lane] : 0;
        tot = tf_fitq::warp_isum(tot);
        if (lane == 0) tf_fitq::rot_st_rlx(sx + blk, (unsigned(tot) & 0x7FFFFFFFu) | 0x80000000u);
        if (blk == 0) {
            int part = 0;
            if (lane < nb) {
                unsigned v;
                do v = tf_fitq::rot_ld_rlx(sx + lane); while (v == 0u);
                part += int(v << 1) >> 1;
            }
            if (lane + 32 < nb) {
                unsigned v;
                do v = tf_fitq::rot_ld_rlx(sx + lane + 32); while (v == 0u);
                part += int(v << 1) >> 1;
            }
            const int all = tf_fitq::warp_isum(part);
            if (lane == 0) {
                xamax[row] = bad ? __int_as_float(0x7FFFFFFF) : amax;
                xsum[row] = all;
            }
            if (lane < nb) {
                tf_fitq::rot_st_rlx(mx + lane, 0u);
                tf_fitq::rot_st_rlx(sx + lane, 0u);
            }
            if (lane + 32 < nb) {
                tf_fitq::rot_st_rlx(mx + lane + 32, 0u);
                tf_fitq::rot_st_rlx(sx + lane + 32, 0u);
            }
        }
    }
}

// Multi-CTA spread RHT(1024, E=8) + int8 quant for decode (rows <= 16, nb = D/1024 <= 32, e.g. o_proj D=7168).
extern "C" __global__ void __launch_bounds__(128) tf_llama_rot_spread_1024_8(
    const __nv_bfloat16* __restrict__ in, int ldi, int nb, const uint32_t* __restrict__ isign,
    int8_t* __restrict__ xq, int ldq, float* __restrict__ xamax, int* __restrict__ xsum,
    unsigned* __restrict__ scr) {
    __shared__ float w_mx[4];
    __shared__ int w_sum[4];
    __shared__ float row_amax;
    __shared__ float sm[1024];

    const int row = blockIdx.x / nb, blk = blockIdx.x % nb;
    const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5;
    const int base = blk * 1024 + tid * 8;
    unsigned* mx = scr + size_t(row) * 2 * LLAMA_SPREAD_SLOTS;
    unsigned* sx = mx + LLAMA_SPREAD_SLOTS;

    float x[8];
    const uint4 u = *reinterpret_cast<const uint4*>(in + size_t(row) * ldi + base);
    const uint32_t ww[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        x[2 * i] = tf_fitq::bf2f_bits(uint16_t(ww[i]));
        x[2 * i + 1] = tf_fitq::bf2f_bits(uint16_t(ww[i] >> 16));
    }
    if (isign) {
        const uint32_t sg = isign[base >> 5];
        const int sh = base & 31;
#pragma unroll
        for (int j = 0; j < 8; ++j) x[j] = tf_fitq::fneg_if(x[j], (sg >> (sh + j)) & 1u);
    }
    tf_fitq::fwht_cta<8, 1024>(x, tid, 128, lane, sm);
    float m = 0.f;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const float a = fabsf(x[j]);
        m = fmaxf(m, a == a ? a : __int_as_float(0x7F800000));
    }
    m = tf_fitq::warp_max(m);
    if (lane == 0) w_mx[w] = m;
    __syncthreads();
    if (w == 0) {
        float bm = lane < 4 ? w_mx[lane] : 0.f;
        bm = tf_fitq::warp_max(bm);
        if (lane == 0) tf_fitq::rot_st_rlx(mx + blk, __float_as_uint(bm) + 1u);
        unsigned v = 1u;
        if (lane < nb) do v = tf_fitq::rot_ld_rlx(mx + lane); while (v == 0u);
        const float am = tf_fitq::warp_max(__uint_as_float(v - 1u));
        if (lane == 0) row_amax = am;
    }
    __syncthreads();
    const float amax = row_amax;
    const bool bad = amax == __int_as_float(0x7F800000);
    const float s = amax > 0.f && !bad ? tf_fitq::fdiv(127.f, amax) : 0.f;
    int sum = 0;
    uint32_t* dst = reinterpret_cast<uint32_t*>(xq + size_t(row) * ldq + base);
#pragma unroll
    for (int k = 0; k < 2; ++k) {
        uint32_t q[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            q[i] = tf_fitq::f2u(tf_fitq::fadd(tf_fitq::fmul(bad ? 0.f : x[4 * k + i], s), 12582912.f));
            sum += int(int8_t(q[i] & 255u));
        }
        dst[k] = __byte_perm(__byte_perm(q[0], q[1], 0x0040), __byte_perm(q[2], q[3], 0x0040), 0x5410);
    }
    sum = tf_fitq::warp_isum(sum);
    if (lane == 0) w_sum[w] = sum;
    __syncthreads();
    if (w == 0) {
        int tot = lane < 4 ? w_sum[lane] : 0;
        tot = tf_fitq::warp_isum(tot);
        if (lane == 0) tf_fitq::rot_st_rlx(sx + blk, (unsigned(tot) & 0x7FFFFFFFu) | 0x80000000u);
        if (blk == 0) {
            unsigned v = 0x80000000u;
            if (lane < nb) do v = tf_fitq::rot_ld_rlx(sx + lane); while (v == 0u);
            const int all = tf_fitq::warp_isum(int(v << 1) >> 1);
            if (lane == 0) {
                xamax[row] = bad ? __int_as_float(0x7FFFFFFF) : amax;
                xsum[row] = all;
            }
            if (lane < nb) {
                tf_fitq::rot_st_rlx(mx + lane, 0u);
                tf_fitq::rot_st_rlx(sx + lane, 0u);
            }
        }
    }
}
