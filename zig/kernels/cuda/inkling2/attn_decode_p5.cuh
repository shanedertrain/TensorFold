// Phase-5 decode attention: multi-row prep_conv_kv_sink (1..16r, record/hist) and fused window decode attention.
#pragma once

namespace ink2p5a {

using namespace ink2;

__device__ __forceinline__ float fastTanh(float x) {
    float r;
    asm("tanh.approx.f32 %0, %1;" : "=f"(r) : "f"(x));
    return r;
}

__device__ __forceinline__ float fastSigmoid(float x) {
    return __fmaf_rn(0.5f, fastTanh(__fmul_rn(0.5f, x)), 0.5f);
}

__device__ __forceinline__ void decEmit4P5(
    const float (&O)[4][2], float M, float L, const uint16_t* __restrict__ sink,
    const uint16_t* __restrict__ gate, uint16_t* __restrict__ out, size_t prow, int n_base, int t) {
    const float sk = bf(__ldg(sink + prow)) * kLog2e;
    const float mf = fmaxf(M, sk);
    const float a = exp2f(M - mf);
    const float inv_denom = 1.0f / (L * a + exp2f(sk - mf));
    const float scale_o = a * inv_denom;
    const uint16_t* gp = gate + prow * kDim + 8 * n_base + 2 * t;
    uint16_t* op = out + prow * kDim + 8 * n_base + 2 * t;
#pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
        const uint32_t g2 = __ldg(reinterpret_cast<const uint32_t*>(gp + 8 * ni));
        const float gv0 = bf(static_cast<uint16_t>(g2 & 0xffffu));
        const float gv1 = bf(static_cast<uint16_t>(g2 >> 16));
        const uint16_t r0 = tobf((O[ni][0] * scale_o) * fastSigmoid(gv0));
        const uint16_t r1 = tobf((O[ni][1] * scale_o) * fastSigmoid(gv1));
        *reinterpret_cast<uint32_t*>(op + 8 * ni) = pack(r0, r1);
    }
}

struct PrepConvP5Args {
    PrepConvArgs base;
    const float* k_state_in;
    const float* v_state_in;
    float* k_hist;
    float* v_hist;
    const uint16_t* sink_x;
    const uint16_t* sink_w;
    uint16_t* sink_out;
    int rows;
    int multi_row_stream;
};

template <bool UPDATE_STATE = true, bool KV_I8 = false>
__device__ __forceinline__ void prepConvKvP5Body(const PrepConvP5Args& pa, int row, int y, int lane) {
    const PrepConvArgs& a = pa.base;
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
    const uint16_t* raw_ptr = key ? a.k_raw : a.v_raw;
    const uint2 raw4 = __ldg(reinterpret_cast<const uint2*>(raw_ptr + static_cast<size_t>(row) * kv_c + c0));
    const float rx[4] = {
        bf(static_cast<uint16_t>(raw4.x & 0xffffu)), bf(static_cast<uint16_t>(raw4.x >> 16)),
        bf(static_cast<uint16_t>(raw4.y & 0xffffu)), bf(static_cast<uint16_t>(raw4.y >> 16)),
    };
    float* hist_ptr = key ? pa.k_hist : pa.v_hist;
    if (hist_ptr) {
        *reinterpret_cast<float4*>(hist_ptr + static_cast<size_t>(row) * kv_c + c0) = make_float4(rx[0], rx[1], rx[2], rx[3]);
    }
    const int seg_id = a.rseg[row];
    const int slot = (!pa.multi_row_stream && a.conv_segs) ? a.conv_segs[seg_id].z : 0;
    const float* st_in = (key ? pa.k_state_in : pa.v_state_in) + static_cast<long long>(slot) * a.state_stride;
    float* st_out = (key ? a.k_state : a.v_state) + static_cast<long long>(slot) * a.state_stride;
    float4 s0, s1, s2;
    if (pa.multi_row_stream) {
        auto ldRaw = [&](int rr) -> float4 {
            const uint2 u = __ldg(reinterpret_cast<const uint2*>(raw_ptr + static_cast<size_t>(rr) * kv_c + c0));
            return make_float4(bf(u.x & 0xffffu), bf(u.x >> 16), bf(u.y & 0xffffu), bf(u.y >> 16));
        };
        s0 = (row >= 3) ? ldRaw(row - 3) : *reinterpret_cast<const float4*>(st_in + static_cast<size_t>(row) * kv_c + c0);
        s1 = (row >= 2) ? ldRaw(row - 2) : *reinterpret_cast<const float4*>(st_in + static_cast<size_t>(row + 1) * kv_c + c0);
        s2 = (row >= 1) ? ldRaw(row - 1) : *reinterpret_cast<const float4*>(st_in + static_cast<size_t>(row + 2) * kv_c + c0);
    } else {
        s0 = *reinterpret_cast<const float4*>(st_in + c0);
        s1 = *reinterpret_cast<const float4*>(st_in + kv_c + c0);
        s2 = *reinterpret_cast<const float4*>(st_in + 2 * kv_c + c0);
    }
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
    if constexpr (UPDATE_STATE) {
        if (!pa.multi_row_stream || row == pa.rows - 1) {
            *reinterpret_cast<float4*>(st_out + c0) = s1;
            *reinterpret_cast<float4*>(st_out + kv_c + c0) = s2;
            *reinterpret_cast<float4*>(st_out + 2 * kv_c + c0) = make_float4(rx[0], rx[1], rx[2], rx[3]);
        }
    }
    if (key) {
        clip(x, a.qk_clip);
    } else {
        const float r = rsqrtf(warpSum(x[0] * x[0] + x[1] * x[1] + x[2] * x[2] + x[3] * x[3]) / kDim + a.eps);
        for (int i = 0; i < 4; ++i) x[i] *= r;
    }
    const Seg s = a.segs[seg_id];
    if constexpr (KV_I8) {
        ink2kv8::storeHeadI8(key ? a.kc : a.vc, s.off, a.kv_heads, a.ring, h, pos % a.ring, x, lane);
    } else {
        uint16_t* dst = (key ? a.kc : a.vc) + s.off + (static_cast<size_t>(h) * a.ring + pos % a.ring) * kDim;
        *reinterpret_cast<uint2*>(dst + lane * 4) = make_uint2(pack(tobf(x[0]), tobf(x[1])), pack(tobf(x[2]), tobf(x[3])));
    }
}

template <bool KV_I8>
__device__ __forceinline__ void prepConvKvSinkP5Impl(const PrepConvP5Args& pa) {
    const int tid = static_cast<int>(threadIdx.x), by = static_cast<int>(blockIdx.y);
    const int n_pkv = pa.base.heads + 2 * pa.base.kv_heads;
    const int pkv_total = pa.rows * n_pkv;
    const int pkv_ctas = (pkv_total + 8) / 9;
    if (by < pkv_ctas) {
        const int task = by * 9 + (tid >> 5);
        if (task < pkv_total) {
            const int row = task / n_pkv;
            const int y = task - row * n_pkv;
            prepConvKvP5Body<true, KV_I8>(pa, row, y, tid & 31);
        }
        return;
    }
    __shared__ float sh[16][9];
    const int j = by - pkv_ctas, lane = tid & 31, w = tid >> 5, base = tid * 8;
    const uint4 wu = __ldg(reinterpret_cast<const uint4*>(pa.sink_w + static_cast<size_t>(j) * 2304 + base));
    const uint32_t wa[4] = {wu.x, wu.y, wu.z, wu.w};
    float wf[8];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        wf[2 * i] = bf(static_cast<uint16_t>(wa[i] & 0xffffu));
        wf[2 * i + 1] = bf(static_cast<uint16_t>(wa[i] >> 16));
    }
    for (int r = 0; r < pa.rows; ++r) {
        const uint4 xu = __ldg(reinterpret_cast<const uint4*>(pa.sink_x + static_cast<size_t>(r) * 2304 + base));
        const uint32_t xa[4] = {xu.x, xu.y, xu.z, xu.w};
        float s = 0.0f;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            s = __fadd_rn(s, __fmul_rn(bf(static_cast<uint16_t>(xa[i] & 0xffffu)), wf[2 * i]));
            s = __fadd_rn(s, __fmul_rn(bf(static_cast<uint16_t>(xa[i] >> 16)), wf[2 * i + 1]));
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) s = __fadd_rn(s, __shfl_xor_sync(0xffffffffu, s, o));
        if (lane == 0) sh[r][w] = s;
    }
    __syncthreads();
    if (w == 0) {
        for (int r = 0; r < pa.rows; ++r) {
            float v = lane < 9 ? sh[r][lane] : 0.0f;
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, o));
            if (lane == 0) pa.sink_out[static_cast<size_t>(r) * pa.base.heads + j] = tobf(v);
        }
    }
}

template <bool KV_I8>
__device__ __forceinline__ void attnDecodeP5Impl(
    const uint16_t* __restrict__ q, const uint16_t* __restrict__ kc, const uint16_t* __restrict__ vc,
    const uint16_t* __restrict__ rel, const uint16_t* __restrict__ proj, const uint16_t* __restrict__ sink,
    const uint16_t* __restrict__ gate, const int* __restrict__ rpos, const int* __restrict__ rseg,
    const ink2::Seg* __restrict__ segs, uint16_t* __restrict__ out,
    int heads, int kv_heads, int ring, int window, int chunk, float scale) {
    __shared__ __align__(16) uint16_t ks[kKeys * kPad];
    __shared__ __align__(16) uint16_t vs[kKeys * kPad];
    __shared__ float sh_rel[kDecMaxGrp][kRel];
    __shared__ uint16_t sh_tab[kDecMaxGrp][kKeys];
    __shared__ uint16_t sh_p[kDecMaxGrp][kKeys];
    __shared__ float sh_mx[kDecMaxGrp][4];
    __shared__ float sh_l[kDecMaxGrp][4];
    const int row = static_cast<int>(blockIdx.x);
    const Seg s = segs[rseg[row]];
    const int kvh = static_cast<int>(blockIdx.y);
    const int group = heads / kv_heads;
    const int pos = rpos[row];
    const int lo = window > 0 ? max(0, pos - window + 1) : 0;
    const int step = window > 0 ? chunk : kSub;
    const int c_first = lo / step, c_last = pos / step;
    const int tid = static_cast<int>(threadIdx.x), warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int n_base = warp * 4;
    const bool ok = g < group;
    const size_t prow0 = static_cast<size_t>(row) * heads + kvh * group;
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
                if constexpr (KV_I8) {
                    *reinterpret_cast<uint4*>(ks + key * kPad + col) =
                        ink2kv8::loadDeq8(kc, s.off, kv_heads, ring, kvh, slot0 + (ok_k ? key : 0), col, ok_k);
                    *reinterpret_cast<uint4*>(vs + key * kPad + col) =
                        ink2kv8::loadDeq8(vc, s.off, kv_heads, ring, kvh, slot0 + (ok_k ? key : 0), col, ok_k);
                } else {
                    const size_t at = head_base + (slot0 + (ok_k ? key : 0)) * kDim + col;
                    qmm_frag::cp16z(ks + key * kPad + col, kc + at, ok_k);
                    qmm_frag::cp16z(vs + key * kPad + col, vc + at, ok_k);
                }
            }
            if constexpr (!KV_I8) qmm_frag::commit();
            const bool need_rel = (pos - (kt + n_live - 1)) < kExtent;
            if (need_rel) {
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
            }
            if constexpr (!KV_I8) qmm_frag::wait<0>();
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
                    const float bias = (live && need_rel && pos - kp < kExtent) ? bf(sh_tab[g][k_idx]) : 0.0f;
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
            float lw = 0.0f;
#pragma unroll
            for (int jj = 0; jj < 2; ++jj) {
                const int j = 2 * warp + jj;
#pragma unroll
                for (int e = 0; e < 2; ++e) {
                    const uint16_t pv = tobf(exp2f(sc[jj][e] - mu));
                    if (ok) {
                        sh_p[g][8 * j + 2 * t + e] = pv;
                        lw += bf(pv);
                    }
                }
            }
            lw += __shfl_xor_sync(0xffffffffu, lw, 1);
            lw += __shfl_xor_sync(0xffffffffu, lw, 2);
            if (t == 0 && ok) sh_l[g][warp] = lw;
            __syncthreads();
            if (ok) {
                const float tile_l = ((sh_l[g][0] + sh_l[g][1]) + sh_l[g][2]) + sh_l[g][3];
                l = __fmaf_rn(l, alpha, tile_l);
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
        if (ok) {
            if (c_first == c_last) {
                decEmit4P5(acc, m, l, sink, gate, out, prow, n_base, t);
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
    if (c_first < c_last && ok) decEmit4P5(O, M, L, sink, gate, out, prow, n_base, t);
}

template <bool KV_I8>
__device__ __forceinline__ void prepConvKvPfP5Impl(const PrepConvP5Args& pa) {
    const int warp = static_cast<int>(threadIdx.x) >> 5, lane = static_cast<int>(threadIdx.x) & 31;
    const int row = static_cast<int>(blockIdx.x) * 8 + warp;
    const int y = static_cast<int>(blockIdx.y);
    if (row < pa.rows) prepConvKvP5Body<false, KV_I8>(pa, row, y, lane);
    if (blockIdx.x == 0 && y >= pa.base.heads) {
        __syncthreads();
        if (warp == 0) {
            const PrepConvArgs& a = pa.base;
            const bool key = y < a.heads + a.kv_heads;
            const int h = key ? y - a.heads : y - a.heads - a.kv_heads;
            const int kv_c = a.kv_heads * kDim, c0 = h * kDim + lane * 4;
            const uint16_t* raw_ptr = key ? a.k_raw : a.v_raw;
            float* st_out = key ? a.k_state : a.v_state;
#pragma unroll
            for (int k = 0; k < 3; ++k) {
                const uint2 u = __ldg(reinterpret_cast<const uint2*>(raw_ptr + static_cast<size_t>(pa.rows - 3 + k) * kv_c + c0));
                *reinterpret_cast<float4*>(st_out + static_cast<size_t>(k) * kv_c + c0) =
                    make_float4(bf(u.x & 0xffffu), bf(u.x >> 16), bf(u.y & 0xffffu), bf(u.y >> 16));
            }
        }
    }
}

}  // namespace ink2p5a

#define TF_INK2_DEC_P5_ARGS                                                                                        \
    const uint16_t *__restrict__ q, const uint16_t *__restrict__ kc, const uint16_t *__restrict__ vc,              \
        const uint16_t *__restrict__ rel, const uint16_t *__restrict__ proj, const uint16_t *__restrict__ sink,    \
        const uint16_t *__restrict__ gate, const int *__restrict__ rpos, const int *__restrict__ rseg,             \
        const ink2::Seg *__restrict__ segs, uint16_t *__restrict__ out, int heads, int kv_heads, int ring,         \
        int window, int chunk, float scale
#define TF_INK2_DEC_P5_PASS q, kc, vc, rel, proj, sink, gate, rpos, rseg, segs, out, heads, kv_heads, ring, window, chunk, scale

extern "C" __global__ void __launch_bounds__(288) tf_ink2_prep_conv_kv_sink_p5(const ink2p5a::PrepConvP5Args pa) {
    ink2p5a::prepConvKvSinkP5Impl<false>(pa);
}

extern "C" __global__ void __launch_bounds__(288) tf_ink2_prep_conv_kv_sink_p5_i8(const ink2p5a::PrepConvP5Args pa) {
    ink2p5a::prepConvKvSinkP5Impl<true>(pa);
}

extern "C" __global__ void __launch_bounds__(128) tf_ink2_attn_decode_p5(TF_INK2_DEC_P5_ARGS) {
    ink2p5a::attnDecodeP5Impl<false>(TF_INK2_DEC_P5_PASS);
}

extern "C" __global__ void __launch_bounds__(128) tf_ink2_attn_decode_p5_i8(TF_INK2_DEC_P5_ARGS) {
    ink2p5a::attnDecodeP5Impl<true>(TF_INK2_DEC_P5_PASS);
}

extern "C" __global__ void __launch_bounds__(256) tf_ink2_prep_conv_kv_pf_p5(const ink2p5a::PrepConvP5Args pa) {
    ink2p5a::prepConvKvPfP5Impl<false>(pa);
}

extern "C" __global__ void __launch_bounds__(256) tf_ink2_prep_conv_kv_pf_p5_i8(const ink2p5a::PrepConvP5Args pa) {
    ink2p5a::prepConvKvPfP5Impl<true>(pa);
}
