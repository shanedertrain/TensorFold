// Phase-5 loop math: 288t reg-direct AR+join, TC m16n8k16 split-K gate_down/up, 288t messages/join.
#pragma once

namespace ink2lp5 {

using namespace ink2lp4;

__device__ __forceinline__ float fastTanh(float x) {
    float r;
    asm("tanh.approx.f32 %0, %1;" : "=f"(r) : "f"(x));
    return r;
}

__device__ __forceinline__ void st_cg_f32(float* p, float v) {
    asm volatile("st.global.cg.f32 [%0], %1;" ::"l"(p), "f"(v) : "memory");
}

__device__ __forceinline__ float ld_cg_f32(const float* p) {
    float r;
    asm volatile("ld.global.cg.f32 %0, [%1];" : "=f"(r) : "l"(p) : "memory");
    return r;
}

__device__ __forceinline__ unsigned arrive_acq_rel(unsigned* p, unsigned v) {
    unsigned old;
    asm volatile("atom.add.acq_rel.gpu.global.u32 %0, [%1], %2;" : "=r"(old) : "l"(p), "r"(v) : "memory");
    return old;
}

__device__ __forceinline__ void st_release_u32(unsigned* p, unsigned v) {
    asm volatile("st.release.gpu.global.u32 [%0], %1;" ::"l"(p), "r"(v) : "memory");
}

__device__ __forceinline__ void storeBf8(uint16_t* dst, const float (&v)[8], float inv) {
    uint16_t b[8];
#pragma unroll
    for (int k = 0; k < 8; ++k) b[k] = tobf(__fmul_rn(v[k], inv));
    *reinterpret_cast<uint4*>(dst) = make_uint4(pack2(b[0], b[1]), pack2(b[2], b[3]), pack2(b[4], b[5]), pack2(b[6], b[7]));
}

struct ArJoinArgs {
    ink2l::ArArgs ar;
    const float* m[3];
    uint16_t* joined[3];
};

struct ConvArJoinArgs {
    ink2l::ArArgs ar;
    const uint16_t* attn_out;
    const float* state_in;
    float* state_out;
    const uint16_t* conv_w;
    const uint16_t* base_in;
    uint16_t* copy_dst;
    float* resid_out;
    const int4* segs;
    float* hist;
    const float* m;
    uint16_t* joined;
    long long state_stride;
    int multi_row_stream;
};

struct GateDownTc16Args {
    const uint16_t* joined[3];
    const uint16_t* down[3];
    uint16_t* zeta[3];
    float* part_buf;
    unsigned* done;
    int rows;
    int c;
};

// 288t reg-direct single-query AR (n<=5, C=2304) from regs tv[8] + blocks -> writes h[8] and fused norm_join(h, m).
template <int MN>
__device__ __forceinline__ void ar288OneQJoin(
    const ink2l::ArArgs& a, size_t row, int n, int q_idx, bool write_out, const float (&tv)[8],
    const float* m_ptr, uint16_t* joined_row, float* sh1, float* sh2, float* sh3,
    const uint16_t* extra_blk_val = nullptr, int extra_blk_idx = -1, const float* extra_blk_f = nullptr) {
    const int C = a.C, base = static_cast<int>(threadIdx.x) * 8;
    float vals[MN][8], ss[MN] = {};
#pragma unroll
    for (int j = 0; j < MN; ++j) if (j < n) {
        if (j < a.n_blocks) {
            if (extra_blk_f && j == extra_blk_idx) {
#pragma unroll
                for (int k = 0; k < 8; ++k) vals[j][k] = extra_blk_f[k];
            } else {
                unpack8(__ldg(reinterpret_cast<const uint4*>(a.blocks[j] + row * C + base)), vals[j]);
            }
        } else {
#pragma unroll
            for (int k = 0; k < 8; ++k) vals[j][k] = tv[k];
        }
#pragma unroll
        for (int k = 0; k < 8; ++k) ss[j] = __fmaf_rn(vals[j][k], vals[j][k], ss[j]);
    }
    bsum1<MN>(ss, sh1);
    float rr[MN], qv[8], dots[MN] = {};
#pragma unroll
    for (int j = 0; j < MN; ++j) rr[j] = j < n ? rsqrtf(__fadd_rn(__fdiv_rn(ss[j], static_cast<float>(C)), a.eps)) : 0.0f;
    loadF8(a.query + static_cast<size_t>(q_idx) * C + base, qv);
#pragma unroll
    for (int j = 0; j < MN; ++j) if (j < n) {
        const float rj = rr[j];
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const float nv = __fmul_rn(vals[j][k], rj);
            vals[j][k] = nv;
            dots[j] = __fmaf_rn(qv[k], nv, dots[j]);
        }
    }
    bsum1<MN>(dots, sh2);
    const float sc = queryScale(C);
    float wts[MN], mx = -INFINITY, d = 0.0f;
#pragma unroll
    for (int j = 0; j < MN; ++j) if (j < n) { wts[j] = __fmul_rn(dots[j], sc); mx = fmaxf(mx, wts[j]); }
#pragma unroll
    for (int j = 0; j < MN; ++j) if (j < n) d = __fadd_rn(d, expf(wts[j] - mx));
#pragma unroll
    for (int j = 0; j < MN; ++j) if (j < n) wts[j] = __fdiv_rn(expf(wts[j] - mx), d);

    float h[8], mv[8], hm_ss[2] = {0.0f, 0.0f};
    loadF8(m_ptr + row * C + base, mv);
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        float hv = 0.0f;
#pragma unroll
        for (int j = 0; j < MN; ++j) if (j < n) hv = __fmaf_rn(wts[j], vals[j][k], hv);
        h[k] = hv;
        hm_ss[0] = __fmaf_rn(hv, hv, hm_ss[0]);
        hm_ss[1] = __fmaf_rn(mv[k], mv[k], hm_ss[1]);
    }
    if (write_out) storeF8(a.out + (static_cast<size_t>(q_idx) * a.rows + row) * C + base, h);
    bsum1<2>(hm_ss, sh3);
    const float ih = rsqrtf(__fadd_rn(__fdiv_rn(hm_ss[0], static_cast<float>(C)), a.eps));
    const float im = rsqrtf(__fadd_rn(__fdiv_rn(hm_ss[1], static_cast<float>(C)), a.eps));
    storeBf8(joined_row + base, h, ih);
    storeBf8(joined_row + C + base, mv, im);
    (void)extra_blk_val;
}

__device__ __forceinline__ float4 ld_cg_f32x4(const float* p) {
    float4 r;
    asm volatile("ld.global.cg.v4.f32 {%0, %1, %2, %3}, [%4];"
                 : "=f"(r.x), "=f"(r.y), "=f"(r.z), "=f"(r.w)
                 : "l"(p)
                 : "memory");
    return r;
}

}  // namespace ink2lp5

// 288t register-direct AR (nq=1 or nq=3) + fused norm_join into joined[0..2] (grid: rows x 3).
extern "C" __global__ void __launch_bounds__(288) tf_ink2_loop_ar_join_p5(const ink2lp5::ArJoinArgs a) {
    using namespace ink2lp5;
    __shared__ float sh1[32 * 5], sh2[32 * 5], sh3[32 * 2];
    const size_t row = blockIdx.x;
    const int role = static_cast<int>(blockIdx.y);
    const int C = a.ar.C, base = static_cast<int>(threadIdx.x) * 8, n = a.ar.n_blocks + 1;
    const int q_idx = a.ar.nq == 1 ? 0 : role;
    const bool write_out = a.ar.nq == 1 ? (role == 0) : true;
    float tv[8];
    if (a.ar.partial_bf16) {
        unpack8(__ldg(reinterpret_cast<const uint4*>(static_cast<const uint16_t*>(a.ar.partial) + row * C + base)), tv);
    } else {
        loadF8(static_cast<const float*>(a.ar.partial) + row * C + base, tv);
    }
    uint16_t* jrow = a.joined[role] + row * (2 * C);
    if (n <= 2) ar288OneQJoin<2>(a.ar, row, n, q_idx, write_out, tv, a.m[role], jrow, sh1, sh2, sh3);
    else if (n <= 4) ar288OneQJoin<4>(a.ar, row, n, q_idx, write_out, tv, a.m[role], jrow, sh1, sh2, sh3);
    else ar288OneQJoin<5>(a.ar, row, n, q_idx, write_out, tv, a.m[role], jrow, sh1, sh2, sh3);
}

// 288t reg-direct fused copy + attn_conv (multi-stream or record/hist) + AR(nq=1) + norm_join.
extern "C" __global__ void __launch_bounds__(288) tf_ink2_loop_conv_ar_join_p5(const ink2lp5::ConvArJoinArgs ca) {
    using namespace ink2lp5;
    __shared__ float sh1[32 * 5], sh2[32 * 5], sh3[32 * 2];
    const int r = static_cast<int>(blockIdx.x);
    const size_t row = static_cast<size_t>(r);
    const int C = ca.ar.C, base = static_cast<int>(threadIdx.x) * 8, n = ca.ar.n_blocks + 1;
    const int slot = (!ca.multi_row_stream && ca.segs) ? ca.segs[r].z : 0;
    const float* st_in = ca.state_in + static_cast<long long>(slot) * ca.state_stride;
    float* st_out = ca.state_out + static_cast<long long>(slot) * ca.state_stride;
    float ax[8], h0[8], h1[8], h2[8], bv[8];
    unpack8(__ldg(reinterpret_cast<const uint4*>(ca.attn_out + row * C + base)), ax);
    if (ca.hist) storeF8(ca.hist + row * C + base, ax);
    if (ca.multi_row_stream) {
        if (r >= 3) unpack8(__ldg(reinterpret_cast<const uint4*>(ca.attn_out + static_cast<size_t>(r - 3) * C + base)), h0);
        else loadF8(st_in + static_cast<size_t>(r) * C + base, h0);
        if (r >= 2) unpack8(__ldg(reinterpret_cast<const uint4*>(ca.attn_out + static_cast<size_t>(r - 2) * C + base)), h1);
        else loadF8(st_in + static_cast<size_t>(r + 1) * C + base, h1);
        if (r >= 1) unpack8(__ldg(reinterpret_cast<const uint4*>(ca.attn_out + static_cast<size_t>(r - 1) * C + base)), h2);
        else loadF8(st_in + static_cast<size_t>(r + 2) * C + base, h2);
    } else {
        loadF8(st_in + base, h0);
        loadF8(st_in + C + base, h1);
        loadF8(st_in + 2 * C + base, h2);
    }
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
    if (!ca.multi_row_stream || r == ca.ar.rows - 1) {
        storeF8(st_out + base, h1);
        storeF8(st_out + C + base, h2);
        storeF8(st_out + 2 * C + base, ax);
    }
    const int extra_idx = ca.copy_dst ? (ca.ar.n_blocks - 1) : -1;
    const float* extra_f = ca.copy_dst ? bv : nullptr;
    uint16_t* jrow = ca.joined + row * (2 * C);
    if (n <= 2) ar288OneQJoin<2>(ca.ar, row, n, 0, true, tv, ca.m, jrow, sh1, sh2, sh3, nullptr, extra_idx, extra_f);
    else if (n <= 4) ar288OneQJoin<4>(ca.ar, row, n, 0, true, tv, ca.m, jrow, sh1, sh2, sh3, nullptr, extra_idx, extra_f);
    else ar288OneQJoin<5>(ca.ar, row, n, 0, true, tv, ca.m, jrow, sh1, sh2, sh3, nullptr, extra_idx, extra_f);
}

// Single-wave zero-atomic 288t register-W gate_down (N=64, K=4608, 1..16r; grid 32x1xroles=96 CTAs, 2 outs/CTA).
extern "C" __global__ void __launch_bounds__(288) tf_ink2_loop_gate_down_tc16(const ink2lp5::GateDownTc16Args a) {
    using namespace ink2lp5;
    __shared__ float sh[2][16][9];
    const int tid = static_cast<int>(threadIdx.x), lane = tid & 31, w = tid >> 5, base = tid * 8;
    const int n0 = static_cast<int>(blockIdx.x) * 2, role = static_cast<int>(blockIdx.z);
    const int C = a.c, k2 = 2 * C;
    const uint16_t* joined = a.joined[role];
    const uint16_t* down = a.down[role];
    float wa0[8], wa1[8], wb0[8], wb1[8];
    unpack8(__ldg(reinterpret_cast<const uint4*>(down + static_cast<size_t>(n0) * k2 + base)), wa0);
    unpack8(__ldg(reinterpret_cast<const uint4*>(down + static_cast<size_t>(n0) * k2 + C + base)), wa1);
    unpack8(__ldg(reinterpret_cast<const uint4*>(down + static_cast<size_t>(n0 + 1) * k2 + base)), wb0);
    unpack8(__ldg(reinterpret_cast<const uint4*>(down + static_cast<size_t>(n0 + 1) * k2 + C + base)), wb1);
    for (int r = 0; r < a.rows; ++r) {
        float x0[8], x1[8];
        unpack8(__ldg(reinterpret_cast<const uint4*>(joined + static_cast<size_t>(r) * k2 + base)), x0);
        unpack8(__ldg(reinterpret_cast<const uint4*>(joined + static_cast<size_t>(r) * k2 + C + base)), x1);
        float s0 = 0.0f, s1 = 0.0f;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            s0 = __fadd_rn(s0, __fmul_rn(x0[k], wa0[k]));
            s0 = __fadd_rn(s0, __fmul_rn(x1[k], wa1[k]));
            s1 = __fadd_rn(s1, __fmul_rn(x0[k], wb0[k]));
            s1 = __fadd_rn(s1, __fmul_rn(x1[k], wb1[k]));
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            s0 = __fadd_rn(s0, __shfl_xor_sync(0xffffffffu, s0, o));
            s1 = __fadd_rn(s1, __shfl_xor_sync(0xffffffffu, s1, o));
        }
        if (lane == 0) {
            sh[0][r][w] = s0;
            sh[1][r][w] = s1;
        }
    }
    __syncthreads();
    if (w < 2) {
        uint16_t* zeta = a.zeta[role];
        for (int r = 0; r < a.rows; ++r) {
            float v = lane < 9 ? sh[w][r][lane] : 0.0f;
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, o));
            if (lane == 0) zeta[static_cast<size_t>(r) * kRank + n0 + w] = tobf(v);
        }
    }
}

// Bit-identical across rows=1..16 TC m16n8k16 gate_up (N=2304, K=64) with fastTanh (grid: 72 x 1 x roles, 128t).
extern "C" __global__ void __launch_bounds__(128) tf_ink2_loop_gate_up_tc16(const Gate3Args a, int rows) {
    using namespace ink2lp5;
    __shared__ __align__(16) uint16_t sz[16][72], sf[32][72], sg[32][72];
    const int tid = static_cast<int>(threadIdx.x), w = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int role = static_cast<int>(blockIdx.z), col0 = static_cast<int>(blockIdx.x) * 32, C = a.c;
    const uint16_t* zeta = a.zeta[role];
    const uint16_t* forget = a.forget[role];
    const uint16_t* gain = a.gain[role];
    const int zr = tid >> 3, zc = (tid & 7) * 8;
    *reinterpret_cast<uint4*>(&sz[zr][zc]) = (zr < rows)
        ? __ldg(reinterpret_cast<const uint4*>(zeta + static_cast<size_t>(zr) * kRank + zc))
        : make_uint4(0u, 0u, 0u, 0u);
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int idx = tid + i * 128, n = idx >> 3, kc = (idx & 7) * 8;
        *reinterpret_cast<uint4*>(&sf[n][kc]) =
            __ldg(reinterpret_cast<const uint4*>(forget + static_cast<size_t>(col0 + n) * kRank + kc));
        *reinterpret_cast<uint4*>(&sg[n][kc]) =
            __ldg(reinterpret_cast<const uint4*>(gain + static_cast<size_t>(col0 + n) * kRank + kc));
    }
    __syncthreads();

    float af[4] = {}, ag[4] = {};
    const int nr = w * 8 + g;
#pragma unroll
    for (int ks = 0; ks < kRank; ks += 16) {
        const uint32_t av[4] = {
            *reinterpret_cast<const uint32_t*>(&sz[g][ks + 2 * t]),
            *reinterpret_cast<const uint32_t*>(&sz[g + 8][ks + 2 * t]),
            *reinterpret_cast<const uint32_t*>(&sz[g][ks + 2 * t + 8]),
            *reinterpret_cast<const uint32_t*>(&sz[g + 8][ks + 2 * t + 8]),
        };
        qmm_frag::mma(af, av, *reinterpret_cast<const uint32_t*>(&sf[nr][ks + 2 * t]),
                      *reinterpret_cast<const uint32_t*>(&sf[nr][ks + 2 * t + 8]));
        qmm_frag::mma(ag, av, *reinterpret_cast<const uint32_t*>(&sg[nr][ks + 2 * t]),
                      *reinterpret_cast<const uint32_t*>(&sg[nr][ks + 2 * t + 8]));
    }
    const int col = col0 + w * 8 + 2 * t;
    const float* hp = a.h[role];
    const float* mp = a.m[role];
    float* op = a.out[role];
    if (g < rows) {
        const size_t at = static_cast<size_t>(g) * C + col;
        const float2 hv = *reinterpret_cast<const float2*>(hp + at);
        const float2 mv = __ldg(reinterpret_cast<const float2*>(mp + at));
        *reinterpret_cast<float2*>(op + at) = make_float2(
            __fadd_rn(__fmul_rn(__fsub_rn(1.0f, fastTanh(af[0])), hv.x), __fmul_rn(fastTanh(ag[0]), mv.x)),
            __fadd_rn(__fmul_rn(__fsub_rn(1.0f, fastTanh(af[1])), hv.y), __fmul_rn(fastTanh(ag[1]), mv.y)));
    }
    if (g + 8 < rows) {
        const size_t at = static_cast<size_t>(g + 8) * C + col;
        const float2 hv = *reinterpret_cast<const float2*>(hp + at);
        const float2 mv = __ldg(reinterpret_cast<const float2*>(mp + at));
        *reinterpret_cast<float2*>(op + at) = make_float2(
            __fadd_rn(__fmul_rn(__fsub_rn(1.0f, fastTanh(af[2])), hv.x), __fmul_rn(fastTanh(ag[2]), mv.x)),
            __fadd_rn(__fmul_rn(__fsub_rn(1.0f, fastTanh(af[3])), hv.y), __fmul_rn(fastTanh(ag[3]), mv.y)));
    }
}

// Prefill 288t float4->uint4 vectorized norm_join (grid: rows x roles).
extern "C" __global__ void __launch_bounds__(288) tf_ink2_loop_gate_norm_join_p5(const ink2lf::GateJoinArgs a) {
    using namespace ink2lp5;
    __shared__ float sh[2 * 32];
    const size_t row = blockIdx.x;
    const int role = static_cast<int>(blockIdx.y), C = a.c, base = static_cast<int>(threadIdx.x) * 8;
    float hv[8], mv[8], ss[2] = {};
    loadF8(a.h[role] + row * C + base, hv);
    loadF8(a.m[role] + row * C + base, mv);
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        ss[0] = __fmaf_rn(hv[k], hv[k], ss[0]);
        ss[1] = __fmaf_rn(mv[k], mv[k], ss[1]);
    }
    bsum1<2>(ss, sh);
    const float ih = rsqrtf(__fadd_rn(__fdiv_rn(ss[0], static_cast<float>(C)), a.eps));
    const float im = rsqrtf(__fadd_rn(__fdiv_rn(ss[1], static_cast<float>(C)), a.eps));
    uint16_t* dst = a.joined[role] + row * (2 * C);
    storeBf8(dst + base, hv, ih);
    storeBf8(dst + C + base, mv, im);
}

// Prefill 64x64 single-wave-N 2-stage cp.async TC gate_down (grid: ceil(rows/64) x 1 x roles, 256t).
extern "C" __global__ void __launch_bounds__(256) tf_ink2_loop_gate_down_tc_p5(const ink2lf::GateDownMultiArgs a) {
    using namespace ink2lp5;
    __shared__ __align__(16) uint16_t sa[2][64][40], sb[2][64][40];
    const int tid = static_cast<int>(threadIdx.x), w = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int wr = w >> 1, wc = w & 1, role = static_cast<int>(blockIdx.z);
    const int row0 = static_cast<int>(blockIdx.x) * 64, k2 = 2 * a.c;
    const uint16_t* joined = a.joined[role];
    const uint16_t* down = a.down[role];
    const int r_load = tid >> 2, c_load = (tid & 3) * 8;
    const bool a_ok = row0 + r_load < a.rows;
    auto stage = [&](int st, int k0) {
        tf_common::cp16z(&sa[st][r_load][c_load], joined + static_cast<size_t>(a_ok ? row0 + r_load : 0) * k2 + k0 + c_load, a_ok);
        tf_common::cp16(&sb[st][r_load][c_load], down + static_cast<size_t>(r_load) * k2 + k0 + c_load);
        tf_common::cp_commit();
    };
    stage(0, 0);
    float acc[4][4] = {};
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
            for (int j = 0; j < 4; ++j) {
                const int nr = wc * 32 + j * 8 + g;
                qmm_frag::mma(acc[j], av, *reinterpret_cast<const uint32_t*>(&sb[cur][nr][ks + 2 * t]),
                              *reinterpret_cast<const uint32_t*>(&sb[cur][nr][ks + 2 * t + 8]));
            }
        }
        __syncthreads();
        cur ^= 1;
    }
    uint16_t* zeta = a.zeta[role];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int col = wc * 32 + j * 8 + 2 * t, r0 = row0 + wr * 16 + g, r1 = r0 + 8;
        if (r0 < a.rows) *reinterpret_cast<uint32_t*>(zeta + static_cast<size_t>(r0) * kRank + col) = pack2(tobf(acc[j][0]), tobf(acc[j][1]));
        if (r1 < a.rows) *reinterpret_cast<uint32_t*>(zeta + static_cast<size_t>(r1) * kRank + col) = pack2(tobf(acc[j][2]), tobf(acc[j][3]));
    }
}

// Prefill 64x64 BF16 TC gate_up with fastTanh (grid: ceil(rows/64) x ceil(C/64) x roles, 128t).
extern "C" __global__ void __launch_bounds__(128) tf_ink2_loop_gate_up_tc_p5(const Gate3Args a, int rows) {
    using namespace ink2lp5;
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
                        __fadd_rn(__fmul_rn(__fsub_rn(1.0f, fastTanh(af[j][0])), hv.x), __fmul_rn(fastTanh(ag[j][0]), mv.x)),
                        __fadd_rn(__fmul_rn(__fsub_rn(1.0f, fastTanh(af[j][1])), hv.y), __fmul_rn(fastTanh(ag[j][1]), mv.y)));
                }
                if (r1 < rows) {
                    const size_t at = static_cast<size_t>(r1) * c + col;
                    const float2 hv = *reinterpret_cast<const float2*>(hp + at);
                    const float2 mv = __ldg(reinterpret_cast<const float2*>(mp + at));
                    *reinterpret_cast<float2*>(op + at) = make_float2(
                        __fadd_rn(__fmul_rn(__fsub_rn(1.0f, fastTanh(af[j][2])), hv.x), __fmul_rn(fastTanh(ag[j][2]), mv.x)),
                        __fadd_rn(__fmul_rn(__fsub_rn(1.0f, fastTanh(af[j][3])), hv.y), __fmul_rn(fastTanh(ag[j][3]), mv.y)));
                }
            }
        }
    }
}

// 288t uint4/float4 vectorized messages: grid (rows, core_layers), 1 CTA computes all 4 roles sharing bank0/bank1 read!
extern "C" __global__ void __launch_bounds__(288) tf_ink2_loop_messages_p5(
    const uint16_t* __restrict__ bank0, const uint16_t* __restrict__ bank1, const float* __restrict__ qm,
    const float* __restrict__ qkv, float* __restrict__ out, int rows, int core_layers, int c, float eps) {
    using namespace ink2lp5;
    __shared__ float sh1[2 * 32], sh2[8 * 32];
    const size_t row = blockIdx.x;
    const int j = static_cast<int>(blockIdx.y), base = static_cast<int>(threadIdx.x) * 8;
    float b0[8], b1[8], ss[2] = {};
    unpack8(__ldg(reinterpret_cast<const uint4*>(bank0 + row * c + base)), b0);
    unpack8(__ldg(reinterpret_cast<const uint4*>(bank1 + row * c + base)), b1);
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        ss[0] = __fmaf_rn(b0[k], b0[k], ss[0]);
        ss[1] = __fmaf_rn(b1[k], b1[k], ss[1]);
    }
    bsum1<2>(ss, sh1);
    const float inv0 = rsqrtf(__fadd_rn(__fdiv_rn(ss[0], static_cast<float>(c)), eps));
    const float inv1 = rsqrtf(__fadd_rn(__fdiv_rn(ss[1], static_cast<float>(c)), eps));
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        b0[k] = __fmul_rn(b0[k], inv0);
        b1[k] = __fmul_rn(b1[k], inv1);
    }
    float q[4][8], dots[8] = {};
    loadF8(qm + static_cast<size_t>(2 * j) * c + base, q[0]);
    loadF8(qkv + static_cast<size_t>(2 * j) * c + base, q[1]);
    loadF8(qkv + static_cast<size_t>(2 * j + 1) * c + base, q[2]);
    loadF8(qm + static_cast<size_t>(2 * j + 1) * c + base, q[3]);
#pragma unroll
    for (int r = 0; r < 4; ++r) {
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            dots[2 * r] = __fmaf_rn(q[r][k], b0[k], dots[2 * r]);
            dots[2 * r + 1] = __fmaf_rn(q[r][k], b1[k], dots[2 * r + 1]);
        }
    }
    bsum1<8>(dots, sh2);
    const float sc = queryScale(c);
#pragma unroll
    for (int r = 0; r < 4; ++r) {
        float w[2], out8[8];
        softmax2(__fmul_rn(dots[2 * r], sc), __fmul_rn(dots[2 * r + 1], sc), w);
#pragma unroll
        for (int k = 0; k < 8; ++k) out8[k] = __fadd_rn(__fmul_rn(w[0], b0[k]), __fmul_rn(w[1], b1[k]));
        storeF8(out + ((static_cast<size_t>(j) * 4 + r) * rows + row) * static_cast<size_t>(c) + base, out8);
    }
    (void)core_layers;
}

// Mid-prefill (32..511r) 16x8 4-warp intra-CTA split-K TC gate_down (grid: ceil(rows/16) x 8 x roles, 128t).
extern "C" __global__ void __launch_bounds__(128) tf_ink2_loop_gate_down_tc_mid(const ink2lf::GateDownMultiArgs a) {
    using namespace ink2lp5;
    __shared__ __align__(16) uint16_t sa[2][16][72], sb[2][8][72];
    __shared__ float red[4][16][8];
    const int tid = static_cast<int>(threadIdx.x), w = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int r0 = static_cast<int>(blockIdx.x) * 16, n0 = static_cast<int>(blockIdx.y) * 8;
    const int role = static_cast<int>(blockIdx.z), k2 = 2 * a.c;
    const uint16_t* joined = a.joined[role];
    const uint16_t* down = a.down[role];
    const int ar = tid >> 3, ac = (tid & 7) * 8;
    const bool a_ok = r0 + ar < a.rows;
    auto stage = [&](int st, int k0) {
        tf_common::cp16z(&sa[st][ar][ac], joined + static_cast<size_t>(a_ok ? r0 + ar : 0) * k2 + k0 + ac, a_ok);
        if (tid < 64) tf_common::cp16(&sb[st][ar][ac], down + static_cast<size_t>(n0 + ar) * k2 + k0 + ac);
        tf_common::cp_commit();
    };
    stage(0, 0);
    float acc[4] = {};
    int cur = 0;
    const int ks = w * 16;
    for (int k0 = 0; k0 < k2; k0 += 64) {
        if (k0 + 64 < k2) stage(cur ^ 1, k0 + 64);
        else tf_common::cp_commit();
        tf_common::cp_wait<1>();
        __syncthreads();
        const uint32_t av[4] = {
            *reinterpret_cast<const uint32_t*>(&sa[cur][g][ks + 2 * t]),
            *reinterpret_cast<const uint32_t*>(&sa[cur][g + 8][ks + 2 * t]),
            *reinterpret_cast<const uint32_t*>(&sa[cur][g][ks + 2 * t + 8]),
            *reinterpret_cast<const uint32_t*>(&sa[cur][g + 8][ks + 2 * t + 8]),
        };
        qmm_frag::mma(acc, av, *reinterpret_cast<const uint32_t*>(&sb[cur][g][ks + 2 * t]),
                      *reinterpret_cast<const uint32_t*>(&sb[cur][g][ks + 2 * t + 8]));
        __syncthreads();
        cur ^= 1;
    }
    red[w][g][2 * t] = acc[0];
    red[w][g][2 * t + 1] = acc[1];
    red[w][g + 8][2 * t] = acc[2];
    red[w][g + 8][2 * t + 1] = acc[3];
    __syncthreads();
    const int rr = tid >> 3, cc = tid & 7, r = r0 + rr;
    if (r < a.rows) {
        const float v = red[0][rr][cc] + red[1][rr][cc] + red[2][rr][cc] + red[3][rr][cc];
        a.zeta[role][static_cast<size_t>(r) * kRank + n0 + cc] = tobf(v);
    }
}
