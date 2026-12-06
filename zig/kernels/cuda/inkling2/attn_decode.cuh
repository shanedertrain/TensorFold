// Fast 4-warp-parallel cooperative-smem decode attention (rel + MMA + sink/gate) and fused conv_kv + prep.
#pragma once

namespace ink2 {

constexpr int kDecMaxGrp = 4;

__device__ __forceinline__ void decEmit4(
    const float (&O)[4][2], float M, float L, const uint16_t* __restrict__ sink,
    const uint16_t* __restrict__ gate, uint16_t* __restrict__ out, size_t prow, int n_base, int t) {
    const float sk = bf(__ldg(sink + prow)) * kLog2e;
    const float mf = fmaxf(M, sk);
    const float a = exp2f(M - mf);
    const float denom = L * a + exp2f(sk - mf);
    const uint16_t* gp = gate + prow * kDim + 8 * n_base + 2 * t;
    uint16_t* op = out + prow * kDim + 8 * n_base + 2 * t;
#pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
        const uint32_t g2 = __ldg(reinterpret_cast<const uint32_t*>(gp + 8 * ni));
        const float gv0 = bf(static_cast<uint16_t>(g2 & 0xffffu));
        const float gv1 = bf(static_cast<uint16_t>(g2 >> 16));
        const float y0 = O[ni][0] * a / denom;
        const float y1 = O[ni][1] * a / denom;
        const uint16_t r0 = tobf(y0 * (1.0f / (1.0f + expf(-gv0))));
        const uint16_t r1 = tobf(y1 * (1.0f / (1.0f + expf(-gv1))));
        *reinterpret_cast<uint32_t*>(op + 8 * ni) = pack(r0, r1);
    }
}

struct PrepConvArgs {
    const uint16_t* q_raw;
    const uint16_t* k_raw;
    const uint16_t* v_raw;
    const uint16_t* rel_raw;
    const uint16_t* q_scale;
    const uint16_t* rel_scale;
    const uint16_t* k_w;
    const uint16_t* v_w;
    const float* k_dyn;
    const float* v_dyn;
    float* k_state;
    float* v_state;
    const int* rpos;
    const int* rseg;
    const Seg* segs;
    const int4* conv_segs;
    uint16_t* q_out;
    uint16_t* rel_out;
    uint16_t* kc;
    uint16_t* vc;
    long long state_stride;
    int heads;
    int kv_heads;
    int ring;
    int global;
    float qk_clip;
    float rel_clip;
    float floor_pos;
    float alpha;
    float eps;
};

}  // namespace ink2

// 4-warp-parallel decode attention: cooperative live-only K/V & rel bias, warp 0 Q*K^T, all 4 warps P*V & sink/gate.
extern "C" __global__ void __launch_bounds__(128) tf_ink2_attn_decode(
    const uint16_t* __restrict__ q, const uint16_t* __restrict__ kc, const uint16_t* __restrict__ vc,
    const uint16_t* __restrict__ rel, const uint16_t* __restrict__ proj, const uint16_t* __restrict__ sink,
    const uint16_t* __restrict__ gate, const ink2::Seg* __restrict__ segs, uint16_t* __restrict__ out,
    int heads, int kv_heads, int ring, int window, int chunk, float scale) {
    using namespace ink2;
    __shared__ __align__(16) uint16_t ks[kKeys * kPad];
    __shared__ __align__(16) uint16_t vs[kKeys * kPad];
    __shared__ float sh_rel[kDecMaxGrp][kRel];
    __shared__ uint16_t sh_tab[kDecMaxGrp][kKeys];
    __shared__ uint16_t sh_p[kDecMaxGrp][kKeys];
    __shared__ float sh_alpha[kDecMaxGrp];
    __shared__ float2 sh_ml[kDecMaxGrp];
    const Seg s = segs[blockIdx.x];
    const int kvh = static_cast<int>(blockIdx.y);
    const int group = heads / kv_heads;
    const int pos = s.p0;
    const int lo = window > 0 ? max(0, pos - window + 1) : 0;
    const int step = window > 0 ? chunk : kSub;
    const int c_first = lo / step, c_last = pos / step;
    const int tid = static_cast<int>(threadIdx.x), warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int n_base = warp * 4;
    const bool ok = g < group;
    const size_t prow0 = static_cast<size_t>(s.row0) * heads + kvh * group;
    const size_t prow = prow0 + (ok ? g : 0);
    const size_t head_base = s.off + static_cast<size_t>(kvh) * ring * kDim;

    if (tid < group * kRel) {
        const int h = tid >> 4, rj = tid & 15;
        sh_rel[h][rj] = bf(__ldg(rel + (prow0 + h) * kRel + rj));
    }
    uint32_t qa[8][2];
    if (warp == 0) {
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const uint32_t* src = reinterpret_cast<const uint32_t*>(q + prow * kDim + 16 * k + 2 * t);
            qa[k][0] = ok ? __ldg(src) : 0u;
            qa[k][1] = ok ? __ldg(src + 4) : 0u;
        }
    }
    float O[4][2];
    float M = -INFINITY, L = 0.0f;
    if (c_first < c_last) {
#pragma unroll
        for (int ni = 0; ni < 4; ++ni) { O[ni][0] = 0.0f; O[ni][1] = 0.0f; }
    }
    __syncthreads();

    for (int c = c_first; c <= c_last; ++c) {
        const int s_lo = c * step, s_hi = s_lo + step - 1;
        const int k_lo = max(s_lo, lo), k_hi = min(s_hi, pos);
        float acc[4][2];
#pragma unroll
        for (int ni = 0; ni < 4; ++ni) { acc[ni][0] = 0.0f; acc[ni][1] = 0.0f; }
        float m = -INFINITY, l = 0.0f;
        for (int kt = k_lo & ~(kKeys - 1); kt <= k_hi; kt += kKeys) {
            const int n_live = min(kKeys, k_hi - kt + 1);
            const int n_pad16 = (n_live + 15) & ~15;
            const int n_u = n_pad16 >> 4;
            __syncthreads();
            const size_t slot0 = static_cast<size_t>(kt % ring);
            for (int e = tid; e < n_pad16 * (kDim / 8); e += 128) {
                const int key = e >> 4, col = (e & 15) * 8;
                const int kp = kt + key;
                uint4 kv = make_uint4(0u, 0u, 0u, 0u), vv = make_uint4(0u, 0u, 0u, 0u);
                if (kp >= k_lo && kp <= k_hi) {
                    const size_t at = head_base + (slot0 + key) * kDim + col;
                    kv = __ldg(reinterpret_cast<const uint4*>(kc + at));
                    vv = __ldg(reinterpret_cast<const uint4*>(vc + at));
                }
                *reinterpret_cast<uint4*>(ks + key * kPad + col) = kv;
                *reinterpret_cast<uint4*>(vs + key * kPad + col) = vv;
            }
            for (int e = tid; e < group * n_live; e += 128) {
                const int h = e / n_live, k_idx = e - h * n_live;
                const int kp = kt + k_idx, d = pos - kp;
                uint16_t bv = 0u;
                if (kp >= k_lo && kp <= k_hi && d < kExtent) {
                    float ar = 0.0f;
#pragma unroll
                    for (int rj = 0; rj < kRel; ++rj)
                        ar += sh_rel[h][rj] * bf(__ldg(proj + static_cast<size_t>(rj) * kExtent + d));
                    bv = tobf(ar);
                }
                sh_tab[h][k_idx] = bv;
            }
            __syncthreads();
            if (warp == 0) {
                float sc[8][2];
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    if (8 * j < n_live) {
                        float sc4[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                        const uint16_t* krow = ks + (8 * j + g) * kPad + 2 * t;
#pragma unroll
                        for (int k = 0; k < 8; ++k) {
                            const uint32_t b0 = *reinterpret_cast<const uint32_t*>(krow + 16 * k);
                            const uint32_t b1 = *reinterpret_cast<const uint32_t*>(krow + 16 * k + 8);
                            qmm_frag::mma(sc4, qa[k][0], 0u, qa[k][1], 0u, b0, b1);
                        }
                        sc[j][0] = sc4[0];
                        sc[j][1] = sc4[1];
                    } else {
                        sc[j][0] = 0.0f;
                        sc[j][1] = 0.0f;
                    }
                }
                float mx = -INFINITY;
#pragma unroll
                for (int j = 0; j < 8; ++j) {
#pragma unroll
                    for (int e = 0; e < 2; ++e) {
                        const int k_idx = 8 * j + 2 * t + e;
                        const int kp = kt + k_idx;
                        const bool live = ok && kp >= k_lo && kp <= k_hi;
                        const float bias = (live && pos - kp < kExtent) ? bf(sh_tab[g][k_idx]) : 0.0f;
                        sc[j][e] = live ? (sc[j][e] * scale + bias) * kLog2e : -INFINITY;
                        mx = fmaxf(mx, sc[j][e]);
                    }
                }
                mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
                mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
                const float mn = fmaxf(m, mx);
                const float mu = mn == -INFINITY ? 0.0f : mn;
                const float alpha = exp2f(m - mu);
                m = mn;
                l *= alpha;
                if (t == 0 && ok) sh_alpha[g] = alpha;
#pragma unroll
                for (int j = 0; j < 8; ++j) {
#pragma unroll
                    for (int e = 0; e < 2; ++e) {
                        const uint16_t pv = tobf(exp2f(sc[j][e] - mu));
                        l += bf(pv);
                        if (ok) sh_p[g][8 * j + 2 * t + e] = pv;
                    }
                }
            }
            __syncthreads();
            const float al = ok ? sh_alpha[g] : 0.0f;
#pragma unroll
            for (int ni = 0; ni < 4; ++ni) { acc[ni][0] *= al; acc[ni][1] *= al; }
            for (int u = 0; u < n_u; ++u) {
                const uint32_t a0 = ok ? pack(sh_p[g][16 * u + 2 * t], sh_p[g][16 * u + 2 * t + 1]) : 0u;
                const uint32_t a2 = ok ? pack(sh_p[g][16 * u + 8 + 2 * t], sh_p[g][16 * u + 8 + 2 * t + 1]) : 0u;
                const uint16_t* v0 = vs + (16 * u + 2 * t) * kPad + g + 8 * n_base;
#pragma unroll
                for (int ni = 0; ni < 4; ++ni) {
                    const uint16_t* vp = v0 + 8 * ni;
                    const uint32_t b0 = pack(vp[0], vp[kPad]);
                    const uint32_t b1 = pack(vp[8 * kPad], vp[9 * kPad]);
                    float a4[4] = {acc[ni][0], acc[ni][1], 0.0f, 0.0f};
                    qmm_frag::mma(a4, a0, 0u, a2, 0u, b0, b1);
                    acc[ni][0] = a4[0];
                    acc[ni][1] = a4[1];
                }
            }
        }
        if (warp == 0) {
            l += __shfl_xor_sync(0xffffffffu, l, 1);
            l += __shfl_xor_sync(0xffffffffu, l, 2);
            if (t == 0 && ok) sh_ml[g] = make_float2(m, l);
        }
        __syncthreads();
        if (ok) {
            const float2 ml = sh_ml[g];
            if (c_first == c_last) {
                decEmit4(acc, ml.x, ml.y, sink, gate, out, prow, n_base, t);
            } else if (window == 0) {
                float a, b;
                fold(M, L, ml.x, ml.y, a, b);
#pragma unroll
                for (int ni = 0; ni < 4; ++ni) {
                    O[ni][0] = scaled(O[ni][0], a, acc[ni][0], b);
                    O[ni][1] = scaled(O[ni][1], a, acc[ni][1], b);
                }
            } else {
                const float mn = fmaxf(M, ml.x);
                const float a = exp2f(M - mn), b = exp2f(ml.x - mn);
                L = L * a + ml.y * b;
#pragma unroll
                for (int ni = 0; ni < 4; ++ni) {
                    O[ni][0] = O[ni][0] * a + acc[ni][0] * b;
                    O[ni][1] = O[ni][1] * a + acc[ni][1] * b;
                }
                M = mn;
            }
        }
    }
    if (c_first < c_last && ok) decEmit4(O, M, L, sink, gate, out, prow, n_base, t);
}

namespace ink2 {

__device__ __forceinline__ void prepConvKvBody(const PrepConvArgs& a, int row, int y, int lane) {
    const int pos = a.rpos[row];
    const float tau = a.global ? 1.0f + a.alpha * logf(fmaxf(static_cast<float>(pos + 1) / a.floor_pos, 1.0f)) : 1.0f;
    float x[4];
    if (y < a.heads) {
        const uint2 qv = __ldg(reinterpret_cast<const uint2*>(a.q_raw + (static_cast<size_t>(row) * a.heads + y) * kDim + lane * 4));
        const uint2 sv = __ldg(reinterpret_cast<const uint2*>(a.q_scale + y * kDim + lane * 4));
        x[0] = bf(static_cast<uint16_t>(qv.x & 0xffffu)) * bf(static_cast<uint16_t>(sv.x & 0xffffu));
        x[1] = bf(static_cast<uint16_t>(qv.x >> 16)) * bf(static_cast<uint16_t>(sv.x >> 16));
        x[2] = bf(static_cast<uint16_t>(qv.y & 0xffffu)) * bf(static_cast<uint16_t>(sv.y & 0xffffu));
        x[3] = bf(static_cast<uint16_t>(qv.y >> 16)) * bf(static_cast<uint16_t>(sv.y >> 16));
        clip(x, a.qk_clip);
        uint16_t qd[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) qd[i] = a.global ? tobf(bf(tobf(x[i])) * tau) : tobf(x[i]);
        *reinterpret_cast<uint2*>(a.q_out + (static_cast<size_t>(row) * a.heads + y) * kDim + lane * 4) =
            make_uint2(pack(qd[0], qd[1]), pack(qd[2], qd[3]));
        float r = lane < kRel ? bf(a.rel_raw[(static_cast<size_t>(row) * a.heads + y) * kRel + lane]) *
                                    bf(a.rel_scale[y * kRel + lane])
                              : 0.0f;
        const float norm = sqrtf(warpSum(r * r));
        r *= fminf(a.rel_clip / (norm + 1e-6f), 1.0f);
        if (lane < kRel) {
            const uint16_t v = a.global ? tobf(bf(tobf(r)) * tau) : tobf(r);
            a.rel_out[(static_cast<size_t>(row) * a.heads + y) * kRel + lane] = v;
        }
        return;
    }
    const bool key = y < a.heads + a.kv_heads;
    const int h = key ? y - a.heads : y - a.heads - a.kv_heads;
    const int kv_c = a.kv_heads * kDim, c0 = h * kDim + lane * 4;
    const uint2 raw4 = __ldg(reinterpret_cast<const uint2*>((key ? a.k_raw : a.v_raw) + static_cast<size_t>(row) * kv_c + c0));
    const float rx[4] = {
        bf(static_cast<uint16_t>(raw4.x & 0xffffu)), bf(static_cast<uint16_t>(raw4.x >> 16)),
        bf(static_cast<uint16_t>(raw4.y & 0xffffu)), bf(static_cast<uint16_t>(raw4.y >> 16)),
    };
    const int seg_id = a.rseg[row];
    const int slot = a.conv_segs ? a.conv_segs[seg_id].z : 0;
    float* st = (key ? a.k_state : a.v_state) + static_cast<long long>(slot) * a.state_stride;
    const float4 s0 = *reinterpret_cast<const float4*>(st + c0);
    const float4 s1 = *reinterpret_cast<const float4*>(st + kv_c + c0);
    const float4 s2 = *reinterpret_cast<const float4*>(st + 2 * kv_c + c0);
    const float h0[4] = {s0.x, s0.y, s0.z, s0.w};
    const float h1[4] = {s1.x, s1.y, s1.z, s1.w};
    const float h2[4] = {s2.x, s2.y, s2.z, s2.w};
    const uint16_t* cw = key ? a.k_w : a.v_w;
    const float* dyn = key ? a.k_dyn : a.v_dyn;
    if (dyn) {
        const float4 dv = __ldg(reinterpret_cast<const float4*>(dyn + (static_cast<size_t>(row) * a.kv_heads + h) * 4));
        const uint2 w0v = __ldg(reinterpret_cast<const uint2*>(cw + c0));
        const uint2 w1v = __ldg(reinterpret_cast<const uint2*>(cw + kv_c + c0));
        const uint2 w2v = __ldg(reinterpret_cast<const uint2*>(cw + 2 * kv_c + c0));
        const uint2 w3v = __ldg(reinterpret_cast<const uint2*>(cw + 3 * kv_c + c0));
        const float wa[4] = {bf(w0v.x & 0xffffu), bf(w0v.x >> 16), bf(w0v.y & 0xffffu), bf(w0v.y >> 16)};
        const float wb[4] = {bf(w1v.x & 0xffffu), bf(w1v.x >> 16), bf(w1v.y & 0xffffu), bf(w1v.y >> 16)};
        const float wc[4] = {bf(w2v.x & 0xffffu), bf(w2v.x >> 16), bf(w2v.y & 0xffffu), bf(w2v.y >> 16)};
        const float wd[4] = {bf(w3v.x & 0xffffu), bf(w3v.x >> 16), bf(w3v.y & 0xffffu), bf(w3v.y >> 16)};
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            float cy = __fadd_rn(__fmul_rn(__fadd_rn(wa[i], dv.x), rx[i]), __fmul_rn(__fadd_rn(wb[i], dv.y), h2[i]));
            cy = __fadd_rn(cy, __fmul_rn(__fadd_rn(wc[i], dv.z), h1[i]));
            cy = __fadd_rn(cy, __fmul_rn(__fadd_rn(wd[i], dv.w), h0[i]));
            x[i] = bf(tobf(__fdiv_rn(__fadd_rn(cy, rx[i]), 3.0f)));
        }
    } else {
        const uint4 w01 = __ldg(reinterpret_cast<const uint4*>(cw + static_cast<size_t>(c0) * 4));
        const uint4 w23 = __ldg(reinterpret_cast<const uint4*>(cw + static_cast<size_t>(c0 + 2) * 4));
        const uint2 ws[4] = {make_uint2(w01.x, w01.y), make_uint2(w01.z, w01.w), make_uint2(w23.x, w23.y), make_uint2(w23.z, w23.w)};
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            float cy = __fadd_rn(__fmul_rn(bf(ws[i].x & 0xffffu), h0[i]), __fmul_rn(bf(ws[i].x >> 16), h1[i]));
            cy = __fadd_rn(cy, __fmul_rn(bf(ws[i].y & 0xffffu), h2[i]));
            cy = __fadd_rn(cy, __fmul_rn(bf(ws[i].y >> 16), rx[i]));
            x[i] = bf(tobf(__fdiv_rn(__fadd_rn(cy, rx[i]), 2.2360679774997896f)));
        }
    }
    *reinterpret_cast<float4*>(st + c0) = s1;
    *reinterpret_cast<float4*>(st + kv_c + c0) = s2;
    *reinterpret_cast<float4*>(st + 2 * kv_c + c0) = make_float4(rx[0], rx[1], rx[2], rx[3]);
    if (key) {
        clip(x, a.qk_clip);
    } else {
        const float r = rsqrtf(warpSum(x[0] * x[0] + x[1] * x[1] + x[2] * x[2] + x[3] * x[3]) / kDim + a.eps);
        for (int i = 0; i < 4; ++i) x[i] *= r;
    }
    const Seg s = a.segs[seg_id];
    uint16_t* dst = (key ? a.kc : a.vc) + s.off + (static_cast<size_t>(h) * a.ring + pos % a.ring) * kDim;
    *reinterpret_cast<uint2*>(dst + lane * 4) = make_uint2(pack(tobf(x[0]), tobf(x[1])), pack(tobf(x[2]), tobf(x[3])));
}

}  // namespace ink2

// Fused K/V short causal conv (static or dynamic) + Q/K/V/rel prep for single-row-per-stream decode (bit-exact).
extern "C" __global__ void __launch_bounds__(32) tf_ink2_prep_conv_kv(const ink2::PrepConvArgs a) {
    ink2::prepConvKvBody(a, static_cast<int>(blockIdx.x), static_cast<int>(blockIdx.y), static_cast<int>(threadIdx.x));
}

// Phase-4 fused prep_conv_kv (40 CTAs) + bit-exact 288t sink rowdot (24 CTAs) in 1 wave for 1u (C=2304).
extern "C" __global__ void __launch_bounds__(288) tf_ink2_prep_conv_kv_sink(
    const ink2::PrepConvArgs a, const uint16_t* __restrict__ sink_x, const uint16_t* __restrict__ sink_w,
    uint16_t* __restrict__ sink_out) {
    using namespace ink2;
    const int tid = static_cast<int>(threadIdx.x), y = static_cast<int>(blockIdx.y);
    const int n_pkv = a.heads + 2 * a.kv_heads;
    if (y < n_pkv) {
        if (tid < 32) prepConvKvBody(a, static_cast<int>(blockIdx.x), y, tid);
        return;
    }
    __shared__ __align__(16) float sp[2304];
    const int j = y - n_pkv, lane = tid & 31, w = tid >> 5, base = tid * 8;
    const uint4 xu = __ldg(reinterpret_cast<const uint4*>(sink_x + base));
    const uint4 wu = __ldg(reinterpret_cast<const uint4*>(sink_w + static_cast<size_t>(j) * 2304 + base));
    const uint32_t xa[4] = {xu.x, xu.y, xu.z, xu.w}, wa[4] = {wu.x, wu.y, wu.z, wu.w};
    float p[8];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        p[2 * i] = __fmul_rn(bf(static_cast<uint16_t>(xa[i] & 0xffffu)), bf(static_cast<uint16_t>(wa[i] & 0xffffu)));
        p[2 * i + 1] = __fmul_rn(bf(static_cast<uint16_t>(xa[i] >> 16)), bf(static_cast<uint16_t>(wa[i] >> 16)));
    }
    *reinterpret_cast<float4*>(sp + base) = make_float4(p[0], p[1], p[2], p[3]);
    *reinterpret_cast<float4*>(sp + base + 4) = make_float4(p[4], p[5], p[6], p[7]);
    __syncthreads();
    if (w == 0) {
        float s = 0.0f;
#pragma unroll
        for (int c0 = 0; c0 < 2304; c0 += 256) {
#pragma unroll
            for (int m = 0; m < 8; ++m) s = __fadd_rn(s, sp[c0 + m * 32 + lane]);
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) s = __fadd_rn(s, __shfl_xor_sync(0xffffffffu, s, o));
        if (lane == 0) sink_out[j] = tobf(s);
    }
}

// Phase-4 4-warp-parallel decode attention: all 4 warps share Q*K^T (2 j-tiles/warp) & exp2f + P*V.
extern "C" __global__ void __launch_bounds__(128) tf_ink2_attn_decode_p4(
    const uint16_t* __restrict__ q, const uint16_t* __restrict__ kc, const uint16_t* __restrict__ vc,
    const uint16_t* __restrict__ rel, const uint16_t* __restrict__ proj, const uint16_t* __restrict__ sink,
    const uint16_t* __restrict__ gate, const ink2::Seg* __restrict__ segs, uint16_t* __restrict__ out,
    int heads, int kv_heads, int ring, int window, int chunk, float scale) {
    using namespace ink2;
    __shared__ __align__(16) uint16_t ks[kKeys * kPad];
    __shared__ __align__(16) uint16_t vs[kKeys * kPad];
    __shared__ float sh_rel[kDecMaxGrp][kRel];
    __shared__ uint16_t sh_tab[kDecMaxGrp][kKeys];
    __shared__ uint16_t sh_p[kDecMaxGrp][kKeys];
    __shared__ float sh_mx[kDecMaxGrp][4];
    const Seg s = segs[blockIdx.x];
    const int kvh = static_cast<int>(blockIdx.y);
    const int group = heads / kv_heads;
    const int pos = s.p0;
    const int lo = window > 0 ? max(0, pos - window + 1) : 0;
    const int step = window > 0 ? chunk : kSub;
    const int c_first = lo / step, c_last = pos / step;
    const int tid = static_cast<int>(threadIdx.x), warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int n_base = warp * 4;
    const bool ok = g < group;
    const size_t prow0 = static_cast<size_t>(s.row0) * heads + kvh * group;
    const size_t prow = prow0 + (ok ? g : 0);
    const size_t head_base = s.off + static_cast<size_t>(kvh) * ring * kDim;

    if (tid < group * kRel) {
        const int h = tid >> 4, rj = tid & 15;
        sh_rel[h][rj] = bf(__ldg(rel + (prow0 + h) * kRel + rj));
    }
    uint32_t qa[8][2];
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        const uint32_t* src = reinterpret_cast<const uint32_t*>(q + prow * kDim + 16 * k + 2 * t);
        qa[k][0] = ok ? __ldg(src) : 0u;
        qa[k][1] = ok ? __ldg(src + 4) : 0u;
    }
    float O[4][2];
    float M = -INFINITY, L = 0.0f;
    if (c_first < c_last) {
#pragma unroll
        for (int ni = 0; ni < 4; ++ni) { O[ni][0] = 0.0f; O[ni][1] = 0.0f; }
    }
    __syncthreads();

    for (int c = c_first; c <= c_last; ++c) {
        const int s_lo = c * step, s_hi = s_lo + step - 1;
        const int k_lo = max(s_lo, lo), k_hi = min(s_hi, pos);
        float acc[4][2];
#pragma unroll
        for (int ni = 0; ni < 4; ++ni) { acc[ni][0] = 0.0f; acc[ni][1] = 0.0f; }
        float m = -INFINITY, l = 0.0f;
        for (int kt = k_lo & ~(kKeys - 1); kt <= k_hi; kt += kKeys) {
            const int n_live = min(kKeys, k_hi - kt + 1);
            const int n_pad16 = (n_live + 15) & ~15;
            const int n_u = n_pad16 >> 4;
            __syncthreads();
            const size_t slot0 = static_cast<size_t>(kt % ring);
            for (int e = tid; e < n_pad16 * (kDim / 8); e += 128) {
                const int key = e >> 4, col = (e & 15) * 8;
                const int kp = kt + key;
                const bool ok_k = kp >= k_lo && kp <= k_hi;
                const size_t at = head_base + (slot0 + (ok_k ? key : 0)) * kDim + col;
                qmm_frag::cp16z(ks + key * kPad + col, kc + at, ok_k);
                qmm_frag::cp16z(vs + key * kPad + col, vc + at, ok_k);
            }
            qmm_frag::commit();
            for (int e = tid; e < group * n_live; e += 128) {
                const int h = e / n_live, k_idx = e - h * n_live;
                const int kp = kt + k_idx, d = pos - kp;
                uint16_t bv = 0u;
                if (kp >= k_lo && kp <= k_hi && d < kExtent) {
                    float ar = 0.0f;
#pragma unroll
                    for (int rj = 0; rj < kRel; ++rj)
                        ar += sh_rel[h][rj] * bf(__ldg(proj + static_cast<size_t>(rj) * kExtent + d));
                    bv = tobf(ar);
                }
                sh_tab[h][k_idx] = bv;
            }
            qmm_frag::wait<0>();
            __syncthreads();
            float sc[2][2];
            float mx_w = -INFINITY;
#pragma unroll
            for (int jj = 0; jj < 2; ++jj) {
                const int j = 2 * warp + jj;
                if (8 * j < n_live) {
                    float sc4[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                    const uint16_t* krow = ks + (8 * j + g) * kPad + 2 * t;
#pragma unroll
                    for (int k = 0; k < 8; ++k) {
                        const uint32_t b0 = *reinterpret_cast<const uint32_t*>(krow + 16 * k);
                        const uint32_t b1 = *reinterpret_cast<const uint32_t*>(krow + 16 * k + 8);
                        qmm_frag::mma(sc4, qa[k][0], 0u, qa[k][1], 0u, b0, b1);
                    }
                    sc[jj][0] = sc4[0];
                    sc[jj][1] = sc4[1];
                } else {
                    sc[jj][0] = 0.0f;
                    sc[jj][1] = 0.0f;
                }
#pragma unroll
                for (int e = 0; e < 2; ++e) {
                    const int k_idx = 8 * j + 2 * t + e;
                    const int kp = kt + k_idx;
                    const bool live = ok && kp >= k_lo && kp <= k_hi;
                    const float bias = (live && pos - kp < kExtent) ? bf(sh_tab[g][k_idx]) : 0.0f;
                    sc[jj][e] = live ? (sc[jj][e] * scale + bias) * kLog2e : -INFINITY;
                    mx_w = fmaxf(mx_w, sc[jj][e]);
                }
            }
            mx_w = fmaxf(mx_w, __shfl_xor_sync(0xffffffffu, mx_w, 1));
            mx_w = fmaxf(mx_w, __shfl_xor_sync(0xffffffffu, mx_w, 2));
            if (t == 0 && ok) sh_mx[g][warp] = mx_w;
            __syncthreads();
            const float mx = ok ? fmaxf(fmaxf(sh_mx[g][0], sh_mx[g][1]), fmaxf(sh_mx[g][2], sh_mx[g][3])) : -INFINITY;
            const float mn = fmaxf(m, mx);
            const float mu = mn == -INFINITY ? 0.0f : mn;
            const float alpha = exp2f(m - mu);
            m = mn;
#pragma unroll
            for (int jj = 0; jj < 2; ++jj) {
                const int j = 2 * warp + jj;
#pragma unroll
                for (int e = 0; e < 2; ++e) {
                    const uint16_t pv = tobf(exp2f(sc[jj][e] - mu));
                    if (ok) sh_p[g][8 * j + 2 * t + e] = pv;
                }
            }
            __syncthreads();
            if (ok) {
                l = __fmaf_rn(l, alpha, bf(sh_p[g][2 * t]));
                l += bf(sh_p[g][2 * t + 1]);
#pragma unroll
                for (int j = 1; j < 8; ++j) {
#pragma unroll
                    for (int e = 0; e < 2; ++e) l += bf(sh_p[g][8 * j + 2 * t + e]);
                }
            }
#pragma unroll
            for (int ni = 0; ni < 4; ++ni) { acc[ni][0] *= alpha; acc[ni][1] *= alpha; }
            for (int u = 0; u < n_u; ++u) {
                const uint32_t a0 = ok ? pack(sh_p[g][16 * u + 2 * t], sh_p[g][16 * u + 2 * t + 1]) : 0u;
                const uint32_t a2 = ok ? pack(sh_p[g][16 * u + 8 + 2 * t], sh_p[g][16 * u + 8 + 2 * t + 1]) : 0u;
                const uint16_t* v0 = vs + (16 * u + 2 * t) * kPad + g + 8 * n_base;
#pragma unroll
                for (int ni = 0; ni < 4; ++ni) {
                    const uint16_t* vp = v0 + 8 * ni;
                    const uint32_t b0 = pack(vp[0], vp[kPad]);
                    const uint32_t b1 = pack(vp[8 * kPad], vp[9 * kPad]);
                    float a4[4] = {acc[ni][0], acc[ni][1], 0.0f, 0.0f};
                    qmm_frag::mma(a4, a0, 0u, a2, 0u, b0, b1);
                    acc[ni][0] = a4[0];
                    acc[ni][1] = a4[1];
                }
            }
        }
        l += __shfl_xor_sync(0xffffffffu, l, 1);
        l += __shfl_xor_sync(0xffffffffu, l, 2);
        if (ok) {
            if (c_first == c_last) {
                decEmit4(acc, m, l, sink, gate, out, prow, n_base, t);
            } else if (window == 0) {
                float a, b;
                fold(M, L, m, l, a, b);
#pragma unroll
                for (int ni = 0; ni < 4; ++ni) {
                    O[ni][0] = scaled(O[ni][0], a, acc[ni][0], b);
                    O[ni][1] = scaled(O[ni][1], a, acc[ni][1], b);
                }
            } else {
                const float mn = fmaxf(M, m);
                const float a = exp2f(M - mn), b = exp2f(m - mn);
                L = L * a + l * b;
#pragma unroll
                for (int ni = 0; ni < 4; ++ni) {
                    O[ni][0] = O[ni][0] * a + acc[ni][0] * b;
                    O[ni][1] = O[ni][1] * a + acc[ni][1] * b;
                }
                M = mn;
            }
        }
    }
    if (c_first < c_last && ok) decEmit4(O, M, L, sink, gate, out, prow, n_base, t);
}
