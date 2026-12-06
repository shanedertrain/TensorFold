// Flash Next's dense hyper-connection normalize and mix, included in place by flashnext_hc.cu (one image).
#pragma once
#include "flashnext_hc_lut.cuh"

// Dense HC uses the same stored stream sums and FP32 gamma before one BF16 normalization rounding.
extern "C" __global__ void fn_hc_normalize(const __nv_bfloat16* H, const float* PSS, const float* SCALE,
                                            __nv_bfloat16* OUT, float eps, int D, int SS) {
    __shared__ float rinv;
    const int r = blockIdx.x, stream = blockIdx.y, nc = D / 256;
    if (threadIdx.x == 0) {
        const float total = tf_common::sum_rn(nc, [&](int c) { return PSS[(static_cast<long long>(r) * nc + c) * SS + stream]; });
        rinv = tf_common::rms_scale(total, D, eps);
    }
    __syncthreads();
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        const int col = stream * D + d;
        const long long at = static_cast<long long>(r) * SS * D + col;
        OUT[at] = __float2bfloat16_rn(__fmul_rn(__fmul_rn(bf(H[at]), rinv), SCALE[col]));
    }
}

// fn_hc_normalize a block a (row, stream, 256-column slice): each block sums the stream the same way, so the same
extern "C" __global__ void __launch_bounds__(256) fn_hc_normalize_cols(const __nv_bfloat16* H, const float* PSS, const float* SCALE,
                                                                       __nv_bfloat16* OUT, float eps, int D, int SS) {
    __shared__ float rinv;
    const int r = blockIdx.x, stream = blockIdx.y, nc = D / 256;
    if (threadIdx.x == 0) {
        const float total = tf_common::sum_rn(nc, [&](int c) { return PSS[(static_cast<long long>(r) * nc + c) * SS + stream]; });
        rinv = tf_common::rms_scale(total, D, eps);
    }
    __syncthreads();
    const int d = blockIdx.z * 256 + threadIdx.x;
    const int col = stream * D + d;
    const long long at = static_cast<long long>(r) * SS * D + col;
    OUT[at] = __float2bfloat16_rn(__fmul_rn(__fmul_rn(bf(H[at]), rinv), SCALE[col]));
}

// Dense up-projection values are already BF16: sigmoid, product and stream mean keep their original rounding seams.
extern "C" __global__ void fn_hc_dense_mix(const __nv_bfloat16* UP, const __nv_bfloat16* NORMED,
                                            __nv_bfloat16* MIXED, float* XSM, int D, int SS) {
    __shared__ float row[32];
    const int r = blockIdx.x, group = blockIdx.y, d = group * 32 + threadIdx.x;
    float total = 0.0f;
    for (int stream = 0; stream < SS; ++stream) {
        const long long at = (static_cast<long long>(r) * SS + stream) * D + d;
        const float value = rbf(__fmul_rn(bsig(bf(UP[at])), bf(NORMED[at])));
        total = __fadd_rn(total, value);
    }
    const float mixed = rbf(__fdiv_rn(total, static_cast<float>(SS)));
    MIXED[static_cast<long long>(r) * D + d] = __float2bfloat16_rn(mixed);
    row[threadIdx.x] = mixed;
    __syncthreads();
    if (threadIdx.x == 0) {
        float sum = 0.0f;
        for (int i = 0; i < 32; ++i) sum = __fadd_rn(sum, row[i]);
        XSM[static_cast<long long>(r) * (D / 32) + group] = sum;
    }
}

// fn_hc_dense_mix, a warp a 32-column group and eight a block: the same ops, lane 0 summing its group in order.
extern "C" __global__ void __launch_bounds__(256) fn_hc_dense_mix8(const __nv_bfloat16* UP, const __nv_bfloat16* NORMED,
                                                                   __nv_bfloat16* MIXED, float* XSM, int D, int SS) {
    __shared__ float row[8][32];
    const int r = blockIdx.x, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int group = blockIdx.y * 8 + warp, d = group * 32 + lane;
    if (group >= D / 32) return;
    float total = 0.0f;
    for (int stream = 0; stream < SS; ++stream) {
        const long long at = (static_cast<long long>(r) * SS + stream) * D + d;
        const float value = rbf(__fmul_rn(bsig(bf(UP[at])), bf(NORMED[at])));
        total = __fadd_rn(total, value);
    }
    const float mixed = rbf(__fdiv_rn(total, static_cast<float>(SS)));
    MIXED[static_cast<long long>(r) * D + d] = __float2bfloat16_rn(mixed);
    row[warp][lane] = mixed;
    __syncwarp();
    if (lane == 0) {
        float sum = 0.0f;
        for (int i = 0; i < 32; ++i) sum = __fadd_rn(sum, row[warp][i]);
        XSM[static_cast<long long>(r) * (D / 32) + group] = sum;
    }
}

// Prompt rows (more than 16 a launch): one block a row, 8 columns a thread step in 16-byte loads and stores. The
__device__ __forceinline__ void bf8_unpack(uint4 u, float (&x)[8]) {
    const uint32_t w[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        x[2 * i] = __uint_as_float(w[i] << 16);
        x[2 * i + 1] = __uint_as_float(w[i] & 0xFFFF0000u);
    }
}
__device__ __forceinline__ uint4 bf8_pack(const float (&x)[8]) {
    uint32_t w[4];
#pragma unroll
    for (int i = 0; i < 4; ++i)
        w[i] = static_cast<uint32_t>(__bfloat16_as_ushort(__float2bfloat16_rn(x[2 * i]))) |
               (static_cast<uint32_t>(__bfloat16_as_ushort(__float2bfloat16_rn(x[2 * i + 1]))) << 16);
    return make_uint4(w[0], w[1], w[2], w[3]);
}

// fn_hc_normalize_cols' bits, a block a row: each stream's sum once (its nc partials in order), then the row's SS D
extern "C" __global__ void __launch_bounds__(256) fn_hc_normalize_rows(const __nv_bfloat16* H, const float* PSS, const float* SCALE,
                                                                       __nv_bfloat16* OUT, float eps, int D, int SS) {
    __shared__ float rinv[8];
    const int r = blockIdx.x, nc = D / 256;
    if (threadIdx.x < SS) {
        const int stream = threadIdx.x;
        const float total = tf_common::sum_rn(nc, [&](int c) { return PSS[(static_cast<long long>(r) * nc + c) * SS + stream]; });
        rinv[stream] = tf_common::rms_scale(total, D, eps);
    }
    __syncthreads();
    const long long base = static_cast<long long>(r) * SS * D;
    const uint4* h8 = reinterpret_cast<const uint4*>(H + base);
    uint4* o8 = reinterpret_cast<uint4*>(OUT + base);
    for (int i = threadIdx.x; i < SS * D / 8; i += 256) {
        const int col = 8 * i;
        const float ri = rinv[col / D];
        const float4 s0 = *reinterpret_cast<const float4*>(SCALE + col), s1 = *reinterpret_cast<const float4*>(SCALE + col + 4);
        const float sc[8] = {s0.x, s0.y, s0.z, s0.w, s1.x, s1.y, s1.z, s1.w};
        float x[8];
        bf8_unpack(h8[i], x);
#pragma unroll
        for (int j = 0; j < 8; ++j) x[j] = __fmul_rn(__fmul_rn(x[j], ri), sc[j]);
        o8[i] = bf8_pack(x);
    }
}

// fn_hc_dense_mix8's bits, a block a row: 8 columns a thread step over the SS streams, then each 32-column group's
extern "C" __global__ void __launch_bounds__(256) fn_hc_dense_mix_rows(const __nv_bfloat16* UP, const __nv_bfloat16* NORMED,
                                                                       __nv_bfloat16* MIXED, float* XSM, int D, int SS) {
    extern __shared__ float mixed_row[];   // [D / 32][33]
    const int r = blockIdx.x;
    for (int i = threadIdx.x; i < D / 8; i += blockDim.x) {
        float total[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        for (int stream = 0; stream < SS; ++stream) {
            const long long at = (static_cast<long long>(r) * SS + stream) * D + 8 * i;
            float u[8], n[8];
            bf8_unpack(*reinterpret_cast<const uint4*>(UP + at), u);
            bf8_unpack(*reinterpret_cast<const uint4*>(NORMED + at), n);
#pragma unroll
            for (int j = 0; j < 8; ++j) total[j] = __fadd_rn(total[j], rbf(__fmul_rn(bsig(u[j]), n[j])));
        }
        float m[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            m[j] = rbf(__fdiv_rn(total[j], static_cast<float>(SS)));
            mixed_row[(8 * i + j) / 32 * 33 + (8 * i + j) % 32] = m[j];
        }
        *reinterpret_cast<uint4*>(MIXED + static_cast<long long>(r) * D + 8 * i) = bf8_pack(m);
    }
    __syncthreads();
    for (int group = threadIdx.x; group < D / 32; group += blockDim.x) {
        float sum = 0.0f;
        for (int i = 0; i < 32; ++i) sum = __fadd_rn(sum, mixed_row[group * 33 + i]);
        XSM[static_cast<long long>(r) * (D / 32) + group] = sum;
    }
}

#include "flashnext_hc_mix_opt.cuh"
