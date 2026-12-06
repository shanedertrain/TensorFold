// Phase-4 bit-exact loop math: 512t vec-load conv+AR & AR (non-FMA conv), and exact-seq 128t gate_up (C=2304).
#pragma once

namespace ink2lp4 {

using namespace ink2lf;

struct ConvArArgs {
    ink2l::ArArgs ar;
    const uint16_t* attn_out;
    float* state;
    const uint16_t* conv_w;
    const uint16_t* base_in;
    uint16_t* copy_dst;
    float* resid_out;
    const int4* segs;
    long long state_stride;
};

__device__ __forceinline__ void stageQuery(const float* qp, int tid, float* s_q) {
    if (tid >= 288) {
        for (int f = tid - 288; f < 576; f += 224) {
            *reinterpret_cast<float4*>(&s_q[f * 4]) = __ldg(reinterpret_cast<const float4*>(qp + f * 4));
        }
    }
}

// Bit-exact 512t AR (nq=1) from pre-staged smem s_blk[0..n_blocks-1], s_tv, and s_q (C=2304).
template <int MN>
__device__ __forceinline__ void ar512Nq1Smem(
    const ink2l::ArArgs& a, size_t row, int n, const uint16_t (*s_blk)[2304], const float* s_tv,
    const float* s_q, float* sh1, float* sh2) {
    const int C = a.C, tid = static_cast<int>(threadIdx.x);
    float vals[MN][5], ss[MN] = {};
#pragma unroll
    for (int k = 0; k < 5; ++k) {
        const int c = tid + k * 512;
        if (c < C) {
#pragma unroll
            for (int j = 0; j < MN; ++j) if (j < n) {
                const float x = j < a.n_blocks ? bf(s_blk[j][c]) : s_tv[c];
                vals[j][k] = x;
                ss[j] = __fmaf_rn(x, x, ss[j]);
            }
        }
    }
    bsum1<MN>(ss, sh1);
    float rr[MN];
#pragma unroll
    for (int j = 0; j < MN; ++j) rr[j] = j < n ? rsqrtf(__fadd_rn(__fdiv_rn(ss[j], static_cast<float>(C)), a.eps)) : 0.0f;
    float dots[MN] = {};
#pragma unroll
    for (int k = 0; k < 5; ++k) {
        const int c = tid + k * 512;
        if (c < C) {
            const float qv = s_q[c];
#pragma unroll
            for (int j = 0; j < MN; ++j) if (j < n) {
                const float nv = __fmul_rn(vals[j][k], rr[j]);
                vals[j][k] = nv;
                dots[j] = __fmaf_rn(qv, nv, dots[j]);
            }
        }
    }
    bsum1<MN>(dots, sh2);
    const float sc = queryScale(C);
    float wts[MN], m = -INFINITY, d = 0.0f;
#pragma unroll
    for (int j = 0; j < MN; ++j) if (j < n) { wts[j] = __fmul_rn(dots[j], sc); m = fmaxf(m, wts[j]); }
#pragma unroll
    for (int j = 0; j < MN; ++j) if (j < n) d = __fadd_rn(d, expf(wts[j] - m));
#pragma unroll
    for (int j = 0; j < MN; ++j) if (j < n) wts[j] = __fdiv_rn(expf(wts[j] - m), d);
    float* out = a.out + row * C;
#pragma unroll
    for (int k = 0; k < 5; ++k) {
        const int c = tid + k * 512;
        if (c < C) {
            float h = 0.0f;
#pragma unroll
            for (int j = 0; j < MN; ++j) if (j < n) h = __fmaf_rn(wts[j], vals[j][k], h);
            out[c] = h;
        }
    }
}

}  // namespace ink2lp4

// Bit-exact 512t fused optional boundary copy + attn_conv (mode=1, non-FMA) + AR (nq=1, n<=5, C=2304).
extern "C" __global__ void __launch_bounds__(512) tf_ink2_loop_conv_ar_nq1(const ink2lp4::ConvArArgs ca) {
    using namespace ink2lp4;
    __shared__ __align__(16) uint16_t s_blk[4][2304];
    __shared__ __align__(16) float s_tv[2304];
    __shared__ __align__(16) float s_q[2304];
    __shared__ float sh1[32 * 5], sh2[32 * 5];
    const size_t row = blockIdx.x;
    const int tid = static_cast<int>(threadIdx.x), C = ca.ar.C, n = ca.ar.n_blocks + 1;
    if (tid < 288) {
        const int base = tid * 8;
        const int slot = ca.segs ? ca.segs[row].z : 0;
        float* st = ca.state + static_cast<long long>(slot) * ca.state_stride;
        float ax[8], h0[8], h1[8], h2[8], bv[8];
        unpack8(__ldg(reinterpret_cast<const uint4*>(ca.attn_out + row * C + base)), ax);
        loadF8(st + base, h0); loadF8(st + C + base, h1); loadF8(st + 2 * C + base, h2);
        const uint4 pv = __ldg(reinterpret_cast<const uint4*>(ca.base_in + row * C + base));
        if (ca.copy_dst) *reinterpret_cast<uint4*>(ca.copy_dst + row * C + base) = pv;
        unpack8(pv, bv);
        float tv[8];
        const uint4* wp = reinterpret_cast<const uint4*>(ca.conv_w + static_cast<size_t>(base) * 4);
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            const uint4 w4 = __ldg(wp + p);
            const uint2 ws[2] = {make_uint2(w4.x, w4.y), make_uint2(w4.z, w4.w)};
#pragma unroll
            for (int q = 0; q < 2; ++q) {
                const int k = 2 * p + q;
                float y = __fadd_rn(__fmul_rn(bf(ws[q].x & 0xffffu), h0[k]), __fmul_rn(bf(ws[q].x >> 16), h1[k]));
                y = __fadd_rn(y, __fmul_rn(bf(ws[q].y & 0xffffu), h2[k]));
                y = __fadd_rn(y, __fmul_rn(bf(ws[q].y >> 16), ax[k]));
                y = __fdiv_rn(__fadd_rn(y, ax[k]), 2.2360679774997896f);
                tv[k] = __fadd_rn(ca.copy_dst ? 0.0f : bv[k], bfr(y));
            }
        }
        storeF8(ca.resid_out + row * C + base, tv);
        storeF8(st + base, h1); storeF8(st + C + base, h2); storeF8(st + 2 * C + base, ax);
        storeF8(&s_tv[base], tv);
        for (int j = 0; j < ca.ar.n_blocks; ++j) {
            if (ca.copy_dst && j == ca.ar.n_blocks - 1) {
                *reinterpret_cast<uint4*>(&s_blk[j][base]) = pv;
            } else {
                *reinterpret_cast<uint4*>(&s_blk[j][base]) =
                    __ldg(reinterpret_cast<const uint4*>(ca.ar.blocks[j] + row * C + base));
            }
        }
    } else {
        stageQuery(ca.ar.query, tid, s_q);
    }
    __syncthreads();
    if (n <= 2) ar512Nq1Smem<2>(ca.ar, row, n, s_blk, s_tv, s_q, sh1, sh2);
    else if (n <= 4) ar512Nq1Smem<4>(ca.ar, row, n, s_blk, s_tv, s_q, sh1, sh2);
    else ar512Nq1Smem<5>(ca.ar, row, n, s_blk, s_tv, s_q, sh1, sh2);
}

// Bit-exact 512t vectorized-load AR for nq=1 (n<=5, C=2304).
extern "C" __global__ void __launch_bounds__(512) tf_ink2_loop_ar_nq1_p4(const ink2l::ArArgs a) {
    using namespace ink2lp4;
    __shared__ __align__(16) uint16_t s_blk[4][2304];
    __shared__ __align__(16) float s_tv[2304];
    __shared__ __align__(16) float s_q[2304];
    __shared__ float sh1[32 * 5], sh2[32 * 5];
    const size_t row = blockIdx.x;
    const int tid = static_cast<int>(threadIdx.x), C = a.C, n = a.n_blocks + 1;
    if (tid < 288) {
        const int base = tid * 8;
        for (int j = 0; j < a.n_blocks; ++j) {
            *reinterpret_cast<uint4*>(&s_blk[j][base]) =
                __ldg(reinterpret_cast<const uint4*>(a.blocks[j] + row * C + base));
        }
        float tv[8];
        if (a.partial_bf16) {
            unpack8(__ldg(reinterpret_cast<const uint4*>(static_cast<const uint16_t*>(a.partial) + row * C + base)), tv);
        } else {
            loadF8(static_cast<const float*>(a.partial) + row * C + base, tv);
        }
        storeF8(&s_tv[base], tv);
    } else {
        stageQuery(a.query, tid, s_q);
    }
    __syncthreads();
    if (n <= 2) ar512Nq1Smem<2>(a, row, n, s_blk, s_tv, s_q, sh1, sh2);
    else if (n <= 4) ar512Nq1Smem<4>(a, row, n, s_blk, s_tv, s_q, sh1, sh2);
    else ar512Nq1Smem<5>(a, row, n, s_blk, s_tv, s_q, sh1, sh2);
}

// Bit-exact 1-row 128t coalesced gate_up: 144 CTAs/role load 16 cols via uint4 -> exact seq 0..63 FMA.
extern "C" __global__ void __launch_bounds__(128) tf_ink2_loop_gate_up_p4(const Gate3Args a) {
    using namespace ink2lf;
    __shared__ float sz[kRank];
    __shared__ __align__(16) uint16_t sf[16][kRank + 4], sg[16][kRank + 4];
    const int role = static_cast<int>(blockIdx.z), tid = static_cast<int>(threadIdx.x);
    const int col0 = static_cast<int>(blockIdx.x) * 16;
    if (tid < kRank) sz[tid] = bf(__ldg(a.zeta[role] + tid));
    const int n = tid >> 3, k8 = (tid & 7) * 8;
    if (col0 + n < a.c) {
        const uint4 fv = __ldg(reinterpret_cast<const uint4*>(a.forget[role] + static_cast<size_t>(col0 + n) * kRank + k8));
        const uint4 gv = __ldg(reinterpret_cast<const uint4*>(a.gain[role] + static_cast<size_t>(col0 + n) * kRank + k8));
        uint32_t* sfp = reinterpret_cast<uint32_t*>(&sf[n][k8]);
        uint32_t* sgp = reinterpret_cast<uint32_t*>(&sg[n][k8]);
        sfp[0] = fv.x; sfp[1] = fv.y; sfp[2] = fv.z; sfp[3] = fv.w;
        sgp[0] = gv.x; sgp[1] = gv.y; sgp[2] = gv.z; sgp[3] = gv.w;
    }
    __syncthreads();
    if (tid >= 16) return;
    const int col = col0 + tid;
    if (col >= a.c) return;
    const uint32_t* f32 = reinterpret_cast<const uint32_t*>(&sf[tid][0]);
    const uint32_t* g32 = reinterpret_cast<const uint32_t*>(&sg[tid][0]);
    float s_f = 0.0f, s_g = 0.0f;
#pragma unroll
    for (int p = 0; p < kRank / 2; ++p) {
        const uint32_t fw = f32[p], gw = g32[p];
        const float z0 = sz[2 * p], z1 = sz[2 * p + 1];
        s_f = __fmaf_rn(bf(static_cast<uint16_t>(fw & 0xffffu)), z0, s_f);
        s_g = __fmaf_rn(bf(static_cast<uint16_t>(gw & 0xffffu)), z0, s_g);
        s_f = __fmaf_rn(bf(static_cast<uint16_t>(fw >> 16)), z1, s_f);
        s_g = __fmaf_rn(bf(static_cast<uint16_t>(gw >> 16)), z1, s_g);
    }
    const float keep = __fsub_rn(1.0f, tanhf(s_f));
    a.out[role][col] = __fadd_rn(__fmul_rn(keep, a.h[role][col]), __fmul_rn(tanhf(s_g), a.m[role][col]));
}
