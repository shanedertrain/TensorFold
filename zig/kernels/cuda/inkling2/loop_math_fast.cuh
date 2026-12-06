// Phase-3 Inkling-2-Mini loop math: 2-sync bit-exact AR, 288t prefill AR, parallel messages, coalesced/TC gates.
#pragma once

namespace ink2lf {

using namespace ink2l;

__device__ __forceinline__ uint32_t pack2(uint16_t lo, uint16_t hi) { return static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16); }

__device__ __forceinline__ void unpack8(uint4 u, float (&dst)[8]) {
    const uint32_t ww[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        dst[2 * i] = bf(static_cast<uint16_t>(ww[i] & 0xffffu));
        dst[2 * i + 1] = bf(static_cast<uint16_t>(ww[i] >> 16));
    }
}

__device__ __forceinline__ void loadF8(const float* p, float (&dst)[8]) {
    const float4 f0 = __ldg(reinterpret_cast<const float4*>(p)), f1 = __ldg(reinterpret_cast<const float4*>(p + 4));
    dst[0] = f0.x; dst[1] = f0.y; dst[2] = f0.z; dst[3] = f0.w;
    dst[4] = f1.x; dst[5] = f1.y; dst[6] = f1.z; dst[7] = f1.w;
}

__device__ __forceinline__ void storeF8(float* p, const float (&src)[8]) {
    *reinterpret_cast<float4*>(p) = make_float4(src[0], src[1], src[2], src[3]);
    *reinterpret_cast<float4*>(p + 4) = make_float4(src[4], src[5], src[6], src[7]);
}

// Single-barrier block reduction (caller uses fresh sh slot per call, avoiding the leading __syncthreads).
template <int N>
__device__ __forceinline__ void bsum1(float (&v)[N], float* sh) {
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5, nw = blockDim.x >> 5;
#pragma unroll
    for (int i = 0; i < N; ++i) v[i] = warpSum(v[i]);
    if (lane == 0) {
#pragma unroll
        for (int i = 0; i < N; ++i) sh[i * 32 + w] = v[i];
    }
    __syncthreads();
#pragma unroll
    for (int i = 0; i < N; ++i) v[i] = __shfl_sync(0xffffffffu, warpSum(lane < nw ? sh[i * 32 + lane] : 0.0f), 0);
}

// Bit-exact 512-thread AR with only 2 __syncthreads() total (register rr & softmax, split sh1/sh2).
template <int MN, int NQ>
__device__ __forceinline__ void arFastLdg(const ArArgs& a, size_t row, int n, float* sh1, float* sh2) {
    float vals[MN][5], ss[MN] = {};
#pragma unroll
    for (int k = 0; k < 5; ++k) {
        const int c = static_cast<int>(threadIdx.x) + k * 512;
        if (c < a.C) {
#pragma unroll
            for (int j = 0; j < MN; ++j) if (j < n) {
                const float x = j < a.n_blocks ? bf(__ldg(a.blocks[j] + row * a.C + c))
                    : (a.partial_bf16 ? bf(__ldg(static_cast<const uint16_t*>(a.partial) + row * a.C + c))
                                      : __ldg(static_cast<const float*>(a.partial) + row * a.C + c));
                vals[j][k] = x;
                ss[j] = __fmaf_rn(x, x, ss[j]);
            }
        }
    }
    bsum1<MN>(ss, sh1);
    float rr[MN];
#pragma unroll
    for (int j = 0; j < MN; ++j) rr[j] = j < n ? rsqrtf(__fadd_rn(__fdiv_rn(ss[j], static_cast<float>(a.C)), a.eps)) : 0.0f;
    float dots[MN * NQ] = {};
#pragma unroll
    for (int k = 0; k < 5; ++k) {
        const int c = static_cast<int>(threadIdx.x) + k * 512;
        if (c < a.C) {
            float qv[NQ];
#pragma unroll
            for (int q = 0; q < NQ; ++q) qv[q] = __ldg(a.query + static_cast<size_t>(q) * a.C + c);
#pragma unroll
            for (int j = 0; j < MN; ++j) if (j < n) {
                const float nv = __fmul_rn(vals[j][k], rr[j]);
                vals[j][k] = nv;
#pragma unroll
                for (int q = 0; q < NQ; ++q) dots[j * NQ + q] = __fmaf_rn(qv[q], nv, dots[j * NQ + q]);
            }
        }
    }
    bsum1<MN * NQ>(dots, sh2);
    const float sc = queryScale(a.C);
    float wts[NQ][MN];
#pragma unroll
    for (int q = 0; q < NQ; ++q) {
        float m = -INFINITY, d = 0.0f;
#pragma unroll
        for (int j = 0; j < MN; ++j) if (j < n) { wts[q][j] = __fmul_rn(dots[j * NQ + q], sc); m = fmaxf(m, wts[q][j]); }
#pragma unroll
        for (int j = 0; j < MN; ++j) if (j < n) d = __fadd_rn(d, expf(wts[q][j] - m));
#pragma unroll
        for (int j = 0; j < MN; ++j) if (j < n) wts[q][j] = __fdiv_rn(expf(wts[q][j] - m), d);
    }
#pragma unroll
    for (int q = 0; q < NQ; ++q) {
        float* out = a.out + (static_cast<size_t>(q) * a.rows + row) * a.C;
#pragma unroll
        for (int k = 0; k < 5; ++k) {
            const int c = static_cast<int>(threadIdx.x) + k * 512;
            if (c < a.C) {
                float h = 0.0f;
#pragma unroll
                for (int j = 0; j < MN; ++j) if (j < n) h = __fmaf_rn(wts[q][j], vals[j][k], h);
                out[c] = h;
            }
        }
    }
}

// 288-thread uint4/float4 prefill AR (2 __syncthreads(), 5 CTAs/SM on prefill rows >= 64).
template <int MN, int NQ>
__device__ __forceinline__ void arVec288(const ArArgs& a, size_t row, int n, float* sh1, float* sh2) {
    const int C = a.C, base = static_cast<int>(threadIdx.x) * 8;
    float vals[MN][8], ss[MN] = {};
#pragma unroll
    for (int j = 0; j < MN; ++j) if (j < n) {
        if (j < a.n_blocks) unpack8(__ldg(reinterpret_cast<const uint4*>(a.blocks[j] + row * C + base)), vals[j]);
        else if (a.partial_bf16) unpack8(__ldg(reinterpret_cast<const uint4*>(static_cast<const uint16_t*>(a.partial) + row * C + base)), vals[j]);
        else loadF8(static_cast<const float*>(a.partial) + row * C + base, vals[j]);
#pragma unroll
        for (int k = 0; k < 8; ++k) ss[j] = __fmaf_rn(vals[j][k], vals[j][k], ss[j]);
    }
    bsum1<MN>(ss, sh1);
    float rr[MN], qv[NQ][8], dots[MN * NQ] = {};
#pragma unroll
    for (int j = 0; j < MN; ++j) rr[j] = j < n ? rsqrtf(__fadd_rn(__fdiv_rn(ss[j], static_cast<float>(C)), a.eps)) : 0.0f;
#pragma unroll
    for (int q = 0; q < NQ; ++q) loadF8(a.query + static_cast<size_t>(q) * C + base, qv[q]);
#pragma unroll
    for (int j = 0; j < MN; ++j) if (j < n) {
        const float rj = rr[j];
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const float nv = __fmul_rn(vals[j][k], rj);
            vals[j][k] = nv;
#pragma unroll
            for (int q = 0; q < NQ; ++q) dots[j * NQ + q] = __fmaf_rn(qv[q][k], nv, dots[j * NQ + q]);
        }
    }
    bsum1<MN * NQ>(dots, sh2);
    const float sc = queryScale(C);
    float wts[NQ][MN];
#pragma unroll
    for (int q = 0; q < NQ; ++q) {
        float m = -INFINITY, d = 0.0f;
#pragma unroll
        for (int j = 0; j < MN; ++j) if (j < n) { wts[q][j] = __fmul_rn(dots[j * NQ + q], sc); m = fmaxf(m, wts[q][j]); }
#pragma unroll
        for (int j = 0; j < MN; ++j) if (j < n) d = __fadd_rn(d, expf(wts[q][j] - m));
#pragma unroll
        for (int j = 0; j < MN; ++j) if (j < n) wts[q][j] = __fdiv_rn(expf(wts[q][j] - m), d);
    }
#pragma unroll
    for (int q = 0; q < NQ; ++q) {
        float out8[8];
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            float h = 0.0f;
#pragma unroll
            for (int j = 0; j < MN; ++j) if (j < n) h = __fmaf_rn(wts[q][j], vals[j][k], h);
            out8[k] = h;
        }
        storeF8(a.out + (static_cast<size_t>(q) * a.rows + row) * C + base, out8);
    }
}

struct GateJoinArgs {
    const float* h[3];
    const float* m[3];
    uint16_t* joined[3];
    int c;
    float eps;
};

struct GateDownMultiArgs {
    const uint16_t* joined[3];
    const uint16_t* down[3];
    uint16_t* zeta[3];
    int rows;
    int c;
};

template <int MAX_R>
__device__ __forceinline__ void gateDownMulti1(const GateDownMultiArgs& a) {
    __shared__ float sh[MAX_R][8];
    const int role = static_cast<int>(blockIdx.z), r = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x), lane = tid & 31, w = tid >> 5;
    const int C = a.c, k2 = 2 * C;
    const uint16_t* dp = a.down[role] + static_cast<size_t>(r) * k2;
    float dh[9], dm[9];
#pragma unroll
    for (int k = 0; k < 9; ++k) { const int i = tid + k * 256; dh[k] = bf(__ldg(dp + i)); dm[k] = bf(__ldg(dp + C + i)); }
    const uint16_t* jp = a.joined[role];
    float acc[MAX_R];
#pragma unroll
    for (int row = 0; row < MAX_R; ++row) acc[row] = 0.0f;
    for (int row = 0; row < a.rows; ++row) {
        const uint16_t* jr = jp + static_cast<size_t>(row) * k2;
        float s = 0.0f;
#pragma unroll
        for (int k = 0; k < 9; ++k) s = __fmaf_rn(dh[k], bf(__ldg(jr + tid + k * 256)), s);
#pragma unroll
        for (int k = 0; k < 9; ++k) s = __fmaf_rn(dm[k], bf(__ldg(jr + C + tid + k * 256)), s);
        acc[row] = warpSum(s);
    }
    if (lane == 0) for (int row = 0; row < a.rows; ++row) sh[row][w] = acc[row];
    __syncthreads();
    if (w == 0) {
        for (int row = 0; row < a.rows; ++row) {
            const float v = warpSum(lane < 8 ? sh[row][lane] : 0.0f);
            if (lane == 0) a.zeta[role][static_cast<size_t>(row) * kRank + r] = tobf(v);
        }
    }
}

template <int MAX_R>
__device__ __forceinline__ void gateDownMulti2(const GateDownMultiArgs& a) {
    __shared__ float sh0[MAX_R][8], sh1[MAX_R][8];
    const int role = static_cast<int>(blockIdx.z), r = 2 * static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x), lane = tid & 31, w = tid >> 5;
    const int C = a.c, k2 = 2 * C;
    const uint16_t* d0 = a.down[role] + static_cast<size_t>(r) * k2;
    const uint16_t* d1 = d0 + k2;
    float d0h[9], d0m[9], d1h[9], d1m[9];
#pragma unroll
    for (int k = 0; k < 9; ++k) {
        const int i = tid + k * 256;
        d0h[k] = bf(__ldg(d0 + i)); d1h[k] = bf(__ldg(d1 + i));
        d0m[k] = bf(__ldg(d0 + C + i)); d1m[k] = bf(__ldg(d1 + C + i));
    }
    const uint16_t* jp = a.joined[role];
    float acc0[MAX_R], acc1[MAX_R];
#pragma unroll
    for (int row = 0; row < MAX_R; ++row) { acc0[row] = 0.0f; acc1[row] = 0.0f; }
    for (int row = 0; row < a.rows; ++row) {
        const uint16_t* jr = jp + static_cast<size_t>(row) * k2;
        float s0 = 0.0f, s1 = 0.0f;
#pragma unroll
        for (int k = 0; k < 9; ++k) {
            const float jv = bf(__ldg(jr + tid + k * 256));
            s0 = __fmaf_rn(d0h[k], jv, s0); s1 = __fmaf_rn(d1h[k], jv, s1);
        }
#pragma unroll
        for (int k = 0; k < 9; ++k) {
            const float jv = bf(__ldg(jr + C + tid + k * 256));
            s0 = __fmaf_rn(d0m[k], jv, s0); s1 = __fmaf_rn(d1m[k], jv, s1);
        }
        acc0[row] = warpSum(s0); acc1[row] = warpSum(s1);
    }
    if (lane == 0) for (int row = 0; row < a.rows; ++row) { sh0[row][w] = acc0[row]; sh1[row][w] = acc1[row]; }
    __syncthreads();
    if (w == 0) {
        for (int row = 0; row < a.rows; ++row) {
            const float v0 = warpSum(lane < 8 ? sh0[row][lane] : 0.0f);
            const float v1 = warpSum(lane < 8 ? sh1[row][lane] : 0.0f);
            if (lane == 0) {
                a.zeta[role][static_cast<size_t>(row) * kRank + r] = tobf(v0);
                a.zeta[role][static_cast<size_t>(row) * kRank + r + 1] = tobf(v1);
            }
        }
    }
}

}  // namespace ink2lf

// Specialized 512-thread bit-exact AR for nq=1 (2 __syncthreads(), register softmax).
extern "C" __global__ void __launch_bounds__(512) tf_ink2_loop_ar_nq1(const ink2l::ArArgs a) {
    __shared__ float sh1[32 * 5], sh2[32 * 5];
    const size_t row = blockIdx.x;
    const int n = a.n_blocks + 1;
    if (n <= 2) ink2lf::arFastLdg<2, 1>(a, row, n, sh1, sh2);
    else if (n <= 4) ink2lf::arFastLdg<4, 1>(a, row, n, sh1, sh2);
    else ink2lf::arFastLdg<5, 1>(a, row, n, sh1, sh2);
}

// Specialized 512-thread bit-exact AR for nq=3 (2 __syncthreads(), global layers).
extern "C" __global__ void __launch_bounds__(512) tf_ink2_loop_ar_nq3(const ink2l::ArArgs a) {
    __shared__ float sh1[32 * 5], sh2[32 * 15];
    const size_t row = blockIdx.x;
    const int n = a.n_blocks + 1;
    if (n <= 2) ink2lf::arFastLdg<2, 3>(a, row, n, sh1, sh2);
    else if (n <= 4) ink2lf::arFastLdg<4, 3>(a, row, n, sh1, sh2);
    else ink2lf::arFastLdg<5, 3>(a, row, n, sh1, sh2);
}

// Prefill 288-thread uint4/float4 AR for nq=1 (rows >= 64, 2 __syncthreads(), 5 CTAs/SM).
extern "C" __global__ void __launch_bounds__(288) tf_ink2_loop_ar_nq1_pf(const ink2l::ArArgs a) {
    __shared__ float sh1[32 * 5], sh2[32 * 5];
    const size_t row = blockIdx.x;
    const int n = a.n_blocks + 1;
    if (n <= 2) ink2lf::arVec288<2, 1>(a, row, n, sh1, sh2);
    else if (n <= 4) ink2lf::arVec288<4, 1>(a, row, n, sh1, sh2);
    else ink2lf::arVec288<5, 1>(a, row, n, sh1, sh2);
}

// Prefill 288-thread uint4/float4 AR for nq=3 (rows >= 64, 2 __syncthreads()).
extern "C" __global__ void __launch_bounds__(288) tf_ink2_loop_ar_nq3_pf(const ink2l::ArArgs a) {
    __shared__ float sh1[32 * 5], sh2[32 * 15];
    const size_t row = blockIdx.x;
    const int n = a.n_blocks + 1;
    if (n <= 2) ink2lf::arVec288<2, 3>(a, row, n, sh1, sh2);
    else if (n <= 4) ink2lf::arVec288<4, 3>(a, row, n, sh1, sh2);
    else ink2lf::arVec288<5, 3>(a, row, n, sh1, sh2);
}

// Parallel 256-thread bit-exact messages: grid (rows, 4, core_layers), single register-cached bank read.
extern "C" __global__ void __launch_bounds__(256) tf_ink2_loop_messages_fast(
    const uint16_t* __restrict__ bank0, const uint16_t* __restrict__ bank1, const float* __restrict__ qm,
    const float* __restrict__ qkv, float* __restrict__ out, int rows, int core_layers, int c, float eps) {
    using namespace ink2lf;
    __shared__ float sh1[2 * 32], sh2[2 * 32];
    const size_t row = blockIdx.x;
    const int role = static_cast<int>(blockIdx.y), j = static_cast<int>(blockIdx.z);
    const int odd = (role == 2 || role == 3), tid = static_cast<int>(threadIdx.x);
    const uint16_t* bp0 = bank0 + row * c;
    const uint16_t* bp1 = bank1 + row * c;
    float b0[9], b1[9], ss[2] = {};
#pragma unroll
    for (int k = 0; k < 9; ++k) {
        const int i = tid + k * 256;
        b0[k] = bf(__ldg(bp0 + i)); b1[k] = bf(__ldg(bp1 + i));
        ss[0] = __fmaf_rn(b0[k], b0[k], ss[0]); ss[1] = __fmaf_rn(b1[k], b1[k], ss[1]);
    }
    bsum1<2>(ss, sh1);
    const float inv0 = rsqrtf(__fadd_rn(__fdiv_rn(ss[0], static_cast<float>(c)), eps));
    const float inv1 = rsqrtf(__fadd_rn(__fdiv_rn(ss[1], static_cast<float>(c)), eps));
    const float* rq = ((role == 0 || role == 3) ? qm : qkv) + static_cast<size_t>(2 * j + odd) * c;
    float dots[2] = {};
#pragma unroll
    for (int k = 0; k < 9; ++k) {
        const int i = tid + k * 256;
        const float qv = __ldg(rq + i);
        b0[k] = __fmul_rn(b0[k], inv0); b1[k] = __fmul_rn(b1[k], inv1);
        dots[0] = __fmaf_rn(qv, b0[k], dots[0]); dots[1] = __fmaf_rn(qv, b1[k], dots[1]);
    }
    bsum1<2>(dots, sh2);
    float w[2];
    softmax2(__fmul_rn(dots[0], queryScale(c)), __fmul_rn(dots[1], queryScale(c)), w);
    float* dst = out + ((static_cast<size_t>(j) * 4 + role) * rows + row) * static_cast<size_t>(c);
#pragma unroll
    for (int k = 0; k < 9; ++k) {
        const int i = tid + k * 256;
        dst[i] = __fadd_rn(__fmul_rn(w[0], b0[k]), __fmul_rn(w[1], b1[k]));
    }
}

// Batched 1..3-role 256-thread bit-exact norm+join into BF16 joined[role][rows][2*C].
extern "C" __global__ void __launch_bounds__(256) tf_ink2_loop_gate_norm_join_vec(const ink2lf::GateJoinArgs a) {
    using namespace ink2lf;
    __shared__ float sh[2 * 32];
    const size_t row = blockIdx.x;
    const int role = static_cast<int>(blockIdx.y), C = a.c, tid = static_cast<int>(threadIdx.x);
    const float* hr = a.h[role] + row * C;
    const float* mr = a.m[role] + row * C;
    float hv[9], mv[9], ss[2] = {};
#pragma unroll
    for (int k = 0; k < 9; ++k) {
        const int i = tid + k * 256;
        hv[k] = __ldg(hr + i); mv[k] = __ldg(mr + i);
        ss[0] = __fmaf_rn(hv[k], hv[k], ss[0]); ss[1] = __fmaf_rn(mv[k], mv[k], ss[1]);
    }
    bsum1<2>(ss, sh);
    const float ih = rsqrtf(__fadd_rn(__fdiv_rn(ss[0], static_cast<float>(C)), a.eps));
    const float im = rsqrtf(__fadd_rn(__fdiv_rn(ss[1], static_cast<float>(C)), a.eps));
    uint16_t* dst = a.joined[role] + row * (2 * C);
#pragma unroll
    for (int k = 0; k < 9; ++k) {
        const int i = tid + k * 256;
        dst[i] = tobf(__fmul_rn(hv[k], ih)); dst[C + i] = tobf(__fmul_rn(mv[k], im));
    }
}

// 1-row 256-thread bit-exact fused gate_down (grid: 64 ranks x 1 x roles, 2 __syncthreads(), zero norm_join).
extern "C" __global__ void __launch_bounds__(256) tf_ink2_loop_gate_down_vec1(const Gate3Args a) {
    using namespace ink2lf;
    __shared__ float sh1[64], sh2[32];
    const int role = static_cast<int>(blockIdx.z), r = static_cast<int>(blockIdx.x);
    const int C = a.c, tid = static_cast<int>(threadIdx.x);
    const float* hr = a.h[role];
    const float* mr = a.m[role];
    float hv[9], mv[9], ss[2] = {};
#pragma unroll
    for (int k = 0; k < 9; ++k) {
        const int i = tid + k * 256;
        hv[k] = __ldg(hr + i); mv[k] = __ldg(mr + i);
        ss[0] = __fmaf_rn(hv[k], hv[k], ss[0]); ss[1] = __fmaf_rn(mv[k], mv[k], ss[1]);
    }
    bsum1<2>(ss, sh1);
    const float ih = rsqrtf(__fadd_rn(__fdiv_rn(ss[0], static_cast<float>(C)), a.eps));
    const float im = rsqrtf(__fadd_rn(__fdiv_rn(ss[1], static_cast<float>(C)), a.eps));
    const uint16_t* dp = a.down[role] + static_cast<size_t>(r) * (2 * C);
    float acc[1] = {0.0f};
#pragma unroll
    for (int k = 0; k < 9; ++k) acc[0] = __fmaf_rn(bf(__ldg(dp + tid + k * 256)), bfr(__fmul_rn(hv[k], ih)), acc[0]);
#pragma unroll
    for (int k = 0; k < 9; ++k) acc[0] = __fmaf_rn(bf(__ldg(dp + C + tid + k * 256)), bfr(__fmul_rn(mv[k], im)), acc[0]);
    bsum1<1>(acc, sh2);
    if (tid == 0) a.zeta[role][r] = tobf(acc[0]);
}

// Multi-row (2..16) 256-thread bit-exact gate_down: grid.x=64 (1 rank/CTA) or 32 (2 ranks/CTA).
extern "C" __global__ void __launch_bounds__(256) tf_ink2_loop_gate_down_multi(const ink2lf::GateDownMultiArgs a) {
    if (gridDim.x == 32) {
        if (a.rows <= 8) ink2lf::gateDownMulti2<8>(a);
        else ink2lf::gateDownMulti2<16>(a);
    } else {
        if (a.rows <= 8) ink2lf::gateDownMulti1<8>(a);
        else ink2lf::gateDownMulti1<16>(a);
    }
}

// Bit-exact coalesced multi-row (1..16) gate_up: uint4-stages forget/gain into zero-conflict smem, ascending r=0..63.
extern "C" __global__ void __launch_bounds__(256) tf_ink2_loop_gate_up_multi(const Gate3Args a, int rows) {
    using namespace ink2lf;
    __shared__ uint16_t sf[32][66], sg[32][66];
    __shared__ float sz[16][kRank];
    const int role = static_cast<int>(blockIdx.z), tid = static_cast<int>(threadIdx.x);
    const int col0 = static_cast<int>(blockIdx.x) * 32, C = a.c;
    for (int e = tid; e < rows * kRank; e += 256) {
        const int r = e >> 6, k = e & 63;
        sz[r][k] = bf(__ldg(a.zeta[role] + static_cast<size_t>(r) * kRank + k));
    }
    const int n = tid >> 3, k8 = (tid & 7) * 8;
    if (col0 + n < C) {
        const uint4 fv = __ldg(reinterpret_cast<const uint4*>(a.forget[role] + static_cast<size_t>(col0 + n) * kRank + k8));
        const uint4 gv = __ldg(reinterpret_cast<const uint4*>(a.gain[role] + static_cast<size_t>(col0 + n) * kRank + k8));
        uint32_t* sfp = reinterpret_cast<uint32_t*>(&sf[n][k8]);
        uint32_t* sgp = reinterpret_cast<uint32_t*>(&sg[n][k8]);
        sfp[0] = fv.x; sfp[1] = fv.y; sfp[2] = fv.z; sfp[3] = fv.w;
        sgp[0] = gv.x; sgp[1] = gv.y; sgp[2] = gv.z; sgp[3] = gv.w;
    }
    __syncthreads();
    const int cl = tid & 31, col = col0 + cl, r_base = tid >> 5;
    if (col >= C) return;
    const uint32_t* f32 = reinterpret_cast<const uint32_t*>(&sf[cl][0]);
    const uint32_t* g32 = reinterpret_cast<const uint32_t*>(&sg[cl][0]);
    const float* hp = a.h[role];
    const float* mp = a.m[role];
    float* op = a.out[role];
    for (int row = r_base; row < rows; row += 8) {
        const float* zr = sz[row];
        float s_f = 0.0f, s_g = 0.0f;
#pragma unroll
        for (int p = 0; p < kRank / 2; ++p) {
            const uint32_t fw = f32[p], gw = g32[p];
            const float z0 = zr[2 * p], z1 = zr[2 * p + 1];
            s_f = __fmaf_rn(bf(static_cast<uint16_t>(fw & 0xffffu)), z0, s_f);
            s_g = __fmaf_rn(bf(static_cast<uint16_t>(gw & 0xffffu)), z0, s_g);
            s_f = __fmaf_rn(bf(static_cast<uint16_t>(fw >> 16)), z1, s_f);
            s_g = __fmaf_rn(bf(static_cast<uint16_t>(gw >> 16)), z1, s_g);
        }
        const size_t at = static_cast<size_t>(row) * C + col;
        const float keep = __fsub_rn(1.0f, tanhf(s_f));
        op[at] = __fadd_rn(__fmul_rn(keep, hp[at]), __fmul_rn(tanhf(s_g), mp[at]));
    }
}

// Prefill batched 1..3-role 32x32 2-stage cp.async BF16 TC gate_down: doubles CTAs (126/378) and hides K loads.
extern "C" __global__ void __launch_bounds__(128) tf_ink2_loop_gate_down_tc_fast(const ink2lf::GateDownMultiArgs a) {
    using namespace ink2lf;
    __shared__ __align__(16) uint16_t sa[2][32][40], sb[2][32][40];
    const int tid = static_cast<int>(threadIdx.x), w = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int wr = w >> 1, wc = w & 1, role = static_cast<int>(blockIdx.z);
    const int row0 = static_cast<int>(blockIdx.x) * 32, n0 = static_cast<int>(blockIdx.y) * 32, k2 = 2 * a.c;
    const uint16_t* joined = a.joined[role];
    const uint16_t* down = a.down[role];
    const int ar = tid >> 2, ac = (tid & 3) * 8;
    const bool a_ok = row0 + ar < a.rows;
    auto stage = [&](int st, int k0) {
        tf_common::cp16z(&sa[st][ar][ac], joined + static_cast<size_t>(a_ok ? row0 + ar : 0) * k2 + k0 + ac, a_ok);
        tf_common::cp16(&sb[st][ar][ac], down + static_cast<size_t>(n0 + ar) * k2 + k0 + ac);
        tf_common::cp_commit();
    };
    stage(0, 0);
    float acc[2][4] = {};
    int cur = 0;
    for (int k0 = 0; k0 < k2; k0 += 32) {
        if (k0 + 32 < k2) stage(cur ^ 1, k0 + 32);
        else tf_common::cp_commit();
        tf_common::cp_wait<1>();
        __syncthreads();
#pragma unroll
        for (int ks = 0; ks < 32; ks += 16) {
            const uint32_t av[4] = {
                *reinterpret_cast<const uint32_t*>(&sa[cur][wr * 16 + g][ks + 2 * t]),
                *reinterpret_cast<const uint32_t*>(&sa[cur][wr * 16 + g + 8][ks + 2 * t]),
                *reinterpret_cast<const uint32_t*>(&sa[cur][wr * 16 + g][ks + 2 * t + 8]),
                *reinterpret_cast<const uint32_t*>(&sa[cur][wr * 16 + g + 8][ks + 2 * t + 8]),
            };
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const int nr = wc * 16 + j * 8 + g;
                qmm_frag::mma(acc[j], av, *reinterpret_cast<const uint32_t*>(&sb[cur][nr][ks + 2 * t]),
                              *reinterpret_cast<const uint32_t*>(&sb[cur][nr][ks + 2 * t + 8]));
            }
        }
        __syncthreads();
        cur ^= 1;
    }
    uint16_t* zeta = a.zeta[role];
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        const int col = n0 + wc * 16 + j * 8 + 2 * t, r0 = row0 + wr * 16 + g, r1 = r0 + 8;
        if (r0 < a.rows) *reinterpret_cast<uint32_t*>(zeta + static_cast<size_t>(r0) * kRank + col) = pack2(tobf(acc[j][0]), tobf(acc[j][1]));
        if (r1 < a.rows) *reinterpret_cast<uint32_t*>(zeta + static_cast<size_t>(r1) * kRank + col) = pack2(tobf(acc[j][2]), tobf(acc[j][3]));
    }
}

// Prefill batched 1..3-role 64x64 BF16 TC gate_up: halves forget/gain reloads and vectorizes float2 h/m/out.
extern "C" __global__ void __launch_bounds__(128) tf_ink2_loop_gate_up_tc_fast(const Gate3Args a, int rows) {
    using namespace ink2lf;
    __shared__ __align__(16) uint16_t sz[32][72], sf[64][72], sg[64][72];
    const int tid = static_cast<int>(threadIdx.x), w = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int wr = w >> 1, wc = w & 1, role = static_cast<int>(blockIdx.z);
    const int row_base = static_cast<int>(blockIdx.x) * 64, col0 = static_cast<int>(blockIdx.y) * 64, c = a.c;
    const uint16_t* forget = a.forget[role];
    const uint16_t* gain = a.gain[role];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int idx = tid + 128 * i, n = idx >> 3, kc = (idx & 7) * 8;
        const bool ok = col0 + n < c;
        tf_common::cp16z(&sf[n][kc], forget + static_cast<size_t>(ok ? col0 + n : 0) * kRank + kc, ok);
        tf_common::cp16z(&sg[n][kc], gain + static_cast<size_t>(ok ? col0 + n : 0) * kRank + kc, ok);
    }
    tf_common::cp_commit();
    tf_common::cp_wait<0>();
    const float* hp = a.h[role];
    const float* mp = a.m[role];
    float* op = a.out[role];
    const uint16_t* zeta = a.zeta[role];
#pragma unroll
    for (int sub = 0; sub < 2; ++sub) {
        const int row0 = row_base + sub * 32;
        if (row0 >= rows) break;
        if (sub > 0) __syncthreads();
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int idx = tid + 128 * i, r = idx >> 3, kc = (idx & 7) * 8;
            const bool ok = row0 + r < rows;
            tf_common::cp16z(&sz[r][kc], zeta + static_cast<size_t>(ok ? row0 + r : 0) * kRank + kc, ok);
        }
        tf_common::cp_commit();
        tf_common::cp_wait<0>();
        __syncthreads();
        float af[4][4] = {}, ag[4][4] = {};
#pragma unroll
        for (int ks = 0; ks < kRank; ks += 16) {
            const uint32_t av[4] = {
                *reinterpret_cast<const uint32_t*>(&sz[wr * 16 + g][ks + 2 * t]),
                *reinterpret_cast<const uint32_t*>(&sz[wr * 16 + g + 8][ks + 2 * t]),
                *reinterpret_cast<const uint32_t*>(&sz[wr * 16 + g][ks + 2 * t + 8]),
                *reinterpret_cast<const uint32_t*>(&sz[wr * 16 + g + 8][ks + 2 * t + 8]),
            };
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int nr = wc * 32 + j * 8 + g;
                qmm_frag::mma(af[j], av, *reinterpret_cast<const uint32_t*>(&sf[nr][ks + 2 * t]),
                              *reinterpret_cast<const uint32_t*>(&sf[nr][ks + 2 * t + 8]));
                qmm_frag::mma(ag[j], av, *reinterpret_cast<const uint32_t*>(&sg[nr][ks + 2 * t]),
                              *reinterpret_cast<const uint32_t*>(&sg[nr][ks + 2 * t + 8]));
            }
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int col = col0 + wc * 32 + j * 8 + 2 * t;
            if (col + 1 < c) {
                const int r0 = row0 + wr * 16 + g, r1 = r0 + 8;
                if (r0 < rows) {
                    const size_t at = static_cast<size_t>(r0) * c + col;
                    const float2 hv = *reinterpret_cast<const float2*>(hp + at);
                    const float2 mv = __ldg(reinterpret_cast<const float2*>(mp + at));
                    *reinterpret_cast<float2*>(op + at) = make_float2(
                        __fadd_rn(__fmul_rn(__fsub_rn(1.0f, tanhf(af[j][0])), hv.x), __fmul_rn(tanhf(ag[j][0]), mv.x)),
                        __fadd_rn(__fmul_rn(__fsub_rn(1.0f, tanhf(af[j][1])), hv.y), __fmul_rn(tanhf(ag[j][1]), mv.y)));
                }
                if (r1 < rows) {
                    const size_t at = static_cast<size_t>(r1) * c + col;
                    const float2 hv = *reinterpret_cast<const float2*>(hp + at);
                    const float2 mv = __ldg(reinterpret_cast<const float2*>(mp + at));
                    *reinterpret_cast<float2*>(op + at) = make_float2(
                        __fadd_rn(__fmul_rn(__fsub_rn(1.0f, tanhf(af[j][2])), hv.x), __fmul_rn(tanhf(ag[j][2]), mv.x)),
                        __fadd_rn(__fmul_rn(__fsub_rn(1.0f, tanhf(af[j][3])), hv.y), __fmul_rn(tanhf(ag[j][3]), mv.y)));
                }
            }
        }
    }
}
