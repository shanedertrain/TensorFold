// Inkling 2's DSpark drafter, every stream of a pass in one launch a step (Mini's batched pass; dspark_many.zig).
#pragma once

// One stream of a batched pass (dspark_many.zig's Stream): its slot's caches by layer, f_rnn, anchor, keys, race.
struct DspStream {
    uint16_t* kc[8];
    uint16_t* vc[8];
    const uint16_t* frnn;
    unsigned long long seed;
    int p, race;
    float inv_t;
    int lo[8];
    int pad;
};

namespace ink2m {

__device__ __forceinline__ bool better(float v, int i, float bv, int bi) { return v > bv || (v == bv && i < bi); }

// sample.cu's keys (as ops.cu's tf_ink2_race1)
__device__ __forceinline__ unsigned long long mix(unsigned long long x) {
    x ^= x >> 30;
    x *= 0xBF58476D1CE4E5B9ull;
    x ^= x >> 27;
    x *= 0x94D049BB133111EBull;
    return x ^ (x >> 31);
}

__device__ __forceinline__ float race_uniform(unsigned long long seed, unsigned pos, unsigned id) {
    unsigned long long x = mix(seed + 0x9E3779B97F4A7C15ull);
    x = mix(x ^ (static_cast<unsigned long long>(pos) * 0xD1B54A32D192ED03ull));
    x = mix(x ^ static_cast<unsigned long long>(id));
    const float u = (static_cast<float>(static_cast<unsigned>(x >> 40)) + 0.5f) * (1.0f / 16777216.0f);
    return fminf(u, __uint_as_float(0x3F7FFFFFu));
}

}  // namespace ink2m

// tf_ink2_dsp_qk over every stream's rows: row r is stream at[2r]'s position at[2r + 1], into that slot's caches.
extern "C" __global__ void __launch_bounds__(64) tf_ink2_dsp_qk_many(QkArgs a, const DspStream* __restrict__ st,
                                                                     const int* __restrict__ at, int layer) {
    using namespace ink2d;
    __shared__ float sh[32];
    const int row = blockIdx.x, h = blockIdx.y, i = threadIdx.x;
    const bool isq = h < a.hq;
    const uint16_t* x = a.x + row * a.ld + static_cast<long long>(h) * kD;
    const float x0 = bf(x[i]), x1 = bf(x[i + 64]);
    const float inv = 1.0f / sqrtf(blockSum(x0 * x0 + x1 * x1, sh) / kD + a.eps);
    const uint16_t* w = isq ? a.qw : a.kw;
    const float y0 = bfr(x0 * inv * bf(w[i])), y1 = bfr(x1 * inv * bf(w[i + 64]));
    const int pos = at[2 * row + 1];
    const float f = static_cast<float>(pos) * (1.0f / powf(a.theta, static_cast<float>(2 * i) / kD));
    const float co = cosf(f), si = sinf(f);
    const uint16_t o0 = tobf(y0 * co - y1 * si), o1 = tobf(y1 * co + y0 * si);
    if (isq) {
        uint16_t* q = a.q + (static_cast<size_t>(row) * a.hq + h) * kD;
        q[i] = o0;
        q[i + 64] = o1;
        return;
    }
    const DspStream& s = st[at[2 * row]];
    uint16_t* kc = s.kc[layer];
    uint16_t* vc = s.vc[layer];
    const int j = h - a.hq;
    const size_t o = (static_cast<size_t>(pos % a.ring) * a.hk + j) * kD;
    kc[o + i] = o0;
    kc[o + i + 64] = o1;
    const uint16_t* v = a.x + row * a.ld + static_cast<long long>(a.hq + a.hk + j) * kD;
    vc[o + i] = v[i];
    vc[o + i + 64] = v[i + 64];
}

// Same as tf_ink2_dsp_qk_many, writing K/V to symmetric int8 + fp16 scale caches [hk][ring][128] + [hk][ring].
extern "C" __global__ void __launch_bounds__(64) tf_ink2_dsp_qk_many_i8(QkArgs a, const DspStream* __restrict__ st,
                                                                        const int* __restrict__ at, int layer) {
    using namespace ink2d;
    __shared__ float sh[32];
    const int row = blockIdx.x, h = blockIdx.y, i = threadIdx.x;
    const bool isq = h < a.hq;
    const uint16_t* x = a.x + row * a.ld + static_cast<long long>(h) * kD;
    const float x0 = bf(x[i]), x1 = bf(x[i + 64]);
    const float inv = 1.0f / sqrtf(blockSum(x0 * x0 + x1 * x1, sh) / kD + a.eps);
    const uint16_t* w = isq ? a.qw : a.kw;
    const float y0 = bfr(x0 * inv * bf(w[i])), y1 = bfr(x1 * inv * bf(w[i + 64]));
    const int pos = at[2 * row + 1];
    const float f = static_cast<float>(pos) * (1.0f / powf(a.theta, static_cast<float>(2 * i) / kD));
    const float co = cosf(f), si = sinf(f);
    const uint16_t o0 = tobf(y0 * co - y1 * si), o1 = tobf(y1 * co + y0 * si);
    if (isq) {
        uint16_t* q = a.q + (static_cast<size_t>(row) * a.hq + h) * kD;
        q[i] = o0;
        q[i + 64] = o1;
        return;
    }
    const DspStream& s = st[at[2 * row]];
    uint16_t* kc = s.kc[layer];
    uint16_t* vc = s.vc[layer];
    const int j = h - a.hq;
    const int slot = pos % a.ring;
    storeHeadI8_64(kc, a.hk, a.ring, j, slot, bf(o0), bf(o1), i, sh);
    const uint16_t* v = a.x + row * a.ld + static_cast<long long>(a.hq + a.hk + j) * kD;
    storeHeadI8_64(vc, a.hk, a.ring, j, slot, bf(v[i]), bf(v[i + 64]), i, sh);
}

// tf_ink2_dsp_attn for every stream block (blockIdx.z), split across (kv_head, q_row) in blockIdx.y.
// Tensor-Core m16n8k16 (bf16 -> f32) with cp.async BF16 or dequantized INT8 K/V tiles (kKeys=64, 128 threads, g <= 8).
template <bool kInt8>
__device__ __forceinline__ void tf_ink2_dsp_attn_many_impl(AttnArgs a, const DspStream* __restrict__ st, int layer,
                                                           int maxc) {
    using namespace ink2d;
    constexpr int kKeys = 64;
    constexpr int kPad = kD + 8;  // 136
    constexpr float kLog2e = 1.4426950408889634f;
    constexpr float kLn2 = 0.6931471805599453f;
    __shared__ __align__(16) uint16_t ks[kKeys * kPad];
    __shared__ __align__(16) uint16_t vs[kKeys * kPad];
    __shared__ uint16_t sh_p[8][kKeys];
    __shared__ float sh_mx[8][4];

    const DspStream& S = st[blockIdx.z];
    const int lo = S.lo[layer], hi = S.p + a.T - 1;
    if (static_cast<int>(blockIdx.x) > hi / kChunk - lo / kChunk) return;

    const int j = blockIdx.y / a.T, qrow = blockIdx.y % a.T;
    const int c = lo / kChunk + blockIdx.x;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5, lane = tid & 31, grp = lane >> 2, t = lane & 3;
    const int g = a.hq / a.hk, nqt = a.T * a.hq;
    const bool ok = grp < g;
    const int n_base = 4 * warp;

    const uint16_t* aq = a.q + static_cast<size_t>(blockIdx.z) * nqt * kD;
    const uint16_t* kc = S.kc[layer];
    const uint16_t* vc = S.vc[layer];
    float* po = a.po + static_cast<size_t>(blockIdx.z) * maxc * nqt * kD;
    float* pml = a.pml + static_cast<size_t>(blockIdx.z) * maxc * nqt * 2;
    const int k0 = max(lo, c * kChunk), k1 = min(hi + 1, (c + 1) * kChunk);

    auto pack2 = [](uint16_t lo16, uint16_t hi16) -> uint32_t {
        return static_cast<uint32_t>(lo16) | (static_cast<uint32_t>(hi16) << 16);
    };

    const uint16_t* q_ptr = aq + (static_cast<size_t>(qrow) * a.hq + j * g + (ok ? grp : 0)) * kD;
    uint32_t qa[8][2];
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        const uint32_t* src = reinterpret_cast<const uint32_t*>(q_ptr + 16 * k + 2 * t);
        qa[k][0] = ok ? __ldg(src) : 0u;
        qa[k][1] = ok ? __ldg(src + 4) : 0u;
    }

    float acc[4][2];
#pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
        acc[ni][0] = 0.0f;
        acc[ni][1] = 0.0f;
    }
    float m = -INFINITY, l = 0.0f;
    const float scale_l2e = a.scale * kLog2e;

    const uint8_t* kq_head = kInt8 ? ink2kv8::qHeadPtr(kc, 0, a.ring, j) : nullptr;
    const uint16_t* ks_head = kInt8 ? ink2kv8::sHeadPtr(kc, 0, a.hk, a.ring, j) : nullptr;
    const uint8_t* vq_head = kInt8 ? ink2kv8::qHeadPtr(vc, 0, a.ring, j) : nullptr;
    const uint16_t* vs_head = kInt8 ? ink2kv8::sHeadPtr(vc, 0, a.hk, a.ring, j) : nullptr;

    for (int kt = k0; kt < k1; kt += kKeys) {
        const int nk = min(kKeys, k1 - kt);
        const int n_pad16 = (nk + 15) & ~15;
        const int n_u = n_pad16 >> 4;
        if constexpr (kInt8) {
            for (int e = tid; e < n_pad16 * (kD / 8); e += 128) {
                const int key = e >> 4, col = (e & 15) * 8;
                const bool ok_k = key < nk;
                uint4 kb = make_uint4(0u, 0u, 0u, 0u);
                uint4 vb = make_uint4(0u, 0u, 0u, 0u);
                if (ok_k) {
                    const size_t slot = static_cast<size_t>((kt + key) % a.ring);
                    const float ksc = __half2float(__ushort_as_half(__ldg(ks_head + slot)));
                    const float vsc = __half2float(__ushort_as_half(__ldg(vs_head + slot)));
                    const uint2 kq8 = __ldg(reinterpret_cast<const uint2*>(kq_head + slot * kD + col));
                    const uint2 vq8 = __ldg(reinterpret_cast<const uint2*>(vq_head + slot * kD + col));
                    kb = ink2kv8::deq8ToBf16(kq8, ksc);
                    vb = ink2kv8::deq8ToBf16(vq8, vsc);
                }
                *reinterpret_cast<uint4*>(ks + key * kPad + col) = kb;
                *reinterpret_cast<uint4*>(vs + key * kPad + col) = vb;
            }
            __syncthreads();
        } else {
            for (int e = tid; e < n_pad16 * (kD / 8); e += 128) {
                const int key = e >> 4, col = (e & 15) * 8;
                const bool ok_k = key < nk;
                const size_t at = (static_cast<size_t>((kt + (ok_k ? key : 0)) % a.ring) * a.hk + j) * kD + col;
                qmm_frag::cp16z(ks + key * kPad + col, kc + at, ok_k);
                qmm_frag::cp16z(vs + key * kPad + col, vc + at, ok_k);
            }
            qmm_frag::commit();
            qmm_frag::wait<0>();
            __syncthreads();
        }

        float sc[2][2];
        float mx_w = -INFINITY;
#pragma unroll
        for (int jj = 0; jj < 2; ++jj) {
            const int kj = 2 * warp + jj;
            if (8 * kj < nk) {
                float sc4[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                const uint16_t* krow = ks + (8 * kj + grp) * kPad + 2 * t;
#pragma unroll
                for (int k = 0; k < 8; ++k) {
                    const uint32_t b0 = *reinterpret_cast<const uint32_t*>(krow + 16 * k);
                    const uint32_t b1 = *reinterpret_cast<const uint32_t*>(krow + 16 * k + 8);
                    const uint32_t qa4[4] = {qa[k][0], 0u, qa[k][1], 0u};
                    qmm_frag::mma(sc4, qa4, b0, b1);
                }
                sc[jj][0] = sc4[0];
                sc[jj][1] = sc4[1];
            } else {
                sc[jj][0] = 0.0f;
                sc[jj][1] = 0.0f;
            }
#pragma unroll
            for (int e = 0; e < 2; ++e) {
                const int k_idx = 8 * kj + 2 * t + e;
                const bool live = ok && k_idx < nk;
                sc[jj][e] = live ? (sc[jj][e] * scale_l2e) : -INFINITY;
                mx_w = fmaxf(mx_w, sc[jj][e]);
            }
        }
        mx_w = fmaxf(mx_w, __shfl_xor_sync(0xffffffffu, mx_w, 1));
        mx_w = fmaxf(mx_w, __shfl_xor_sync(0xffffffffu, mx_w, 2));
        if (t == 0 && ok) sh_mx[grp][warp] = mx_w;
        __syncthreads();

        const float mx = ok ? fmaxf(fmaxf(sh_mx[grp][0], sh_mx[grp][1]), fmaxf(sh_mx[grp][2], sh_mx[grp][3])) : -INFINITY;
        const float mn = fmaxf(m, mx);
        const float mu = mn == -INFINITY ? 0.0f : mn;
        const float alpha = exp2f(m - mu);
        m = mn;

#pragma unroll
        for (int jj = 0; jj < 2; ++jj) {
            const int kj = 2 * warp + jj;
#pragma unroll
            for (int e = 0; e < 2; ++e) {
                const uint16_t pv = tobf(exp2f(sc[jj][e] - mu));
                if (ok) sh_p[grp][8 * kj + 2 * t + e] = pv;
            }
        }
        __syncthreads();

        if (ok) {
            l = __fmaf_rn(l, alpha, bf(sh_p[grp][2 * t]));
            l += bf(sh_p[grp][2 * t + 1]);
#pragma unroll
            for (int kj = 1; kj < 8; ++kj) {
#pragma unroll
                for (int e = 0; e < 2; ++e) l += bf(sh_p[grp][8 * kj + 2 * t + e]);
            }
        }
#pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            acc[ni][0] *= alpha;
            acc[ni][1] *= alpha;
        }
        for (int u = 0; u < n_u; ++u) {
            const uint32_t a0 = ok ? pack2(sh_p[grp][16 * u + 2 * t], sh_p[grp][16 * u + 2 * t + 1]) : 0u;
            const uint32_t a2 = ok ? pack2(sh_p[grp][16 * u + 8 + 2 * t], sh_p[grp][16 * u + 8 + 2 * t + 1]) : 0u;
            const uint32_t pa4[4] = {a0, 0u, a2, 0u};
            const uint16_t* v0 = vs + (16 * u + 2 * t) * kPad + grp + 8 * n_base;
#pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                const uint16_t* vp = v0 + 8 * ni;
                const uint32_t b0 = pack2(vp[0], vp[kPad]);
                const uint32_t b1 = pack2(vp[8 * kPad], vp[9 * kPad]);
                float a4[4] = {acc[ni][0], acc[ni][1], 0.0f, 0.0f};
                qmm_frag::mma(a4, pa4, b0, b1);
                acc[ni][0] = a4[0];
                acc[ni][1] = a4[1];
            }
        }
        __syncthreads();
    }

    l += __shfl_xor_sync(0xffffffffu, l, 1);
    l += __shfl_xor_sync(0xffffffffu, l, 2);
    if (ok) {
        const size_t rh = static_cast<size_t>(blockIdx.x) * nqt + static_cast<size_t>(qrow) * a.hq + j * g + grp;
#pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            const int d0 = 8 * (n_base + ni) + 2 * t;
            po[rh * kD + d0] = acc[ni][0];
            po[rh * kD + d0 + 1] = acc[ni][1];
        }
        if (warp == 0 && t == 0) {
            pml[rh * 2] = (m == -INFINITY) ? -INFINITY : (m * kLn2);
            pml[rh * 2 + 1] = l;
        }
    }
}

extern "C" __global__ void __launch_bounds__(128) tf_ink2_dsp_attn_many(AttnArgs a, const DspStream* __restrict__ st, int layer,
                                                                        int maxc) {
    tf_ink2_dsp_attn_many_impl<false>(a, st, layer, maxc);
}

extern "C" __global__ void __launch_bounds__(128) tf_ink2_dsp_attn_many_i8(AttnArgs a, const DspStream* __restrict__ st, int layer,
                                                                           int maxc) {
    tf_ink2_dsp_attn_many_impl<true>(a, st, layer, maxc);
}

// tf_ink2_dsp_merge for every stream (blockIdx.y): its chunks folded in order into its block's rows of out.
extern "C" __global__ void __launch_bounds__(128) tf_ink2_dsp_merge_many(const float* __restrict__ po, const float* __restrict__ pml,
                                                                         const DspStream* __restrict__ st, int layer, int T,
                                                                         int maxc, int nqt, uint16_t* __restrict__ out) {
    using namespace ink2d;
    const DspStream& S = st[blockIdx.y];
    const int chunks = (S.p + T - 1) / kChunk - S.lo[layer] / kChunk + 1;
    po += static_cast<size_t>(blockIdx.y) * maxc * nqt * kD;
    pml += static_cast<size_t>(blockIdx.y) * maxc * nqt * 2;
    out += static_cast<size_t>(blockIdx.y) * nqt * kD;
    const size_t rh = blockIdx.x;
    const int d = threadIdx.x;
    float mx = -INFINITY;
    for (int c = 0; c < chunks; ++c) mx = fmaxf(mx, pml[(c * nqt + rh) * 2]);
    float l = 0.0f, acc = 0.0f;
    for (int c = 0; c < chunks; ++c) {
        const float m = pml[(c * nqt + rh) * 2];
        const float wt = m == -INFINITY ? 0.0f : expf(m - mx);
        l += pml[(c * nqt + rh) * 2 + 1] * wt;
        acc += po[(c * nqt + rh) * kD + d] * wt;
    }
    out[rh * kD + d] = tobf(acc / l);
}

// tf_ink2_dsp_ctx for every stream (blockIdx.y): its hidden rows hstride elements apart, its slot's f_rnn.
extern "C" __global__ void __launch_bounds__(256) tf_ink2_dsp_ctx_many(const uint16_t* __restrict__ hidden, long long hstride,
                                                                       const DspStream* __restrict__ st, const uint16_t* __restrict__ W,
                                                                       const uint16_t* __restrict__ bias, float* __restrict__ out,
                                                                       int rows, int C, int R) {
    using namespace ink2d;
    const int o = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (o >= 3 * R) return;
    hidden += blockIdx.y * hstride;
    out += static_cast<size_t>(blockIdx.y) * rows * 3 * R;
    const uint16_t* frnn = st[blockIdx.y].frnn;
    const uint16_t* w = W + static_cast<size_t>(o) * (2 * R + 2 * C) + 2 * R;
    float acc[kMaxRows];
    for (int r = 0; r < kMaxRows; ++r) acc[r] = 0.0f;
    float f_acc = 0.0f;
    if ((C & 7) == 0) {
        for (int k = lane * 8; k < C; k += 256) {
            const uint4 wv = __ldg(reinterpret_cast<const uint4*>(w + k));
            const uint32_t wa[4] = {wv.x, wv.y, wv.z, wv.w};
            float wf[8];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                wf[2 * i] = bf(static_cast<uint16_t>(wa[i] & 0xffffu));
                wf[2 * i + 1] = bf(static_cast<uint16_t>(wa[i] >> 16));
            }
            for (int r = 0; r < rows; ++r) {
                const uint4 hv = __ldg(reinterpret_cast<const uint4*>(hidden + static_cast<size_t>(r) * C + k));
                const uint32_t ha[4] = {hv.x, hv.y, hv.z, hv.w};
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    acc[r] += wf[2 * i] * bf(static_cast<uint16_t>(ha[i] & 0xffffu));
                    acc[r] += wf[2 * i + 1] * bf(static_cast<uint16_t>(ha[i] >> 16));
                }
            }
        }
        for (int k = lane * 8; k < C; k += 256) {
            const uint4 wv = __ldg(reinterpret_cast<const uint4*>(w + C + k));
            const uint4 fv = __ldg(reinterpret_cast<const uint4*>(frnn + k));
            const uint32_t wa[4] = {wv.x, wv.y, wv.z, wv.w};
            const uint32_t fa[4] = {fv.x, fv.y, fv.z, fv.w};
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                f_acc += bf(static_cast<uint16_t>(wa[i] & 0xffffu)) * bf(static_cast<uint16_t>(fa[i] & 0xffffu));
                f_acc += bf(static_cast<uint16_t>(wa[i] >> 16)) * bf(static_cast<uint16_t>(fa[i] >> 16));
            }
        }
    } else {
        for (int k = lane; k < C; k += 32) {
            const float wk = bf(w[k]);
            for (int r = 0; r < rows; ++r) acc[r] += wk * bf(hidden[static_cast<size_t>(r) * C + k]);
        }
        for (int k = lane; k < C; k += 32) f_acc += bf(w[C + k]) * bf(frnn[k]);
    }
    const float f_sum = tf_common::warp_sum(f_acc);
    const float b_val = bf(bias[o]);
    for (int r = 0; r < rows; ++r) {
        const float s = tf_common::warp_sum(acc[r]);
        if (lane == 0) out[static_cast<size_t>(r) * 3 * R + o] = s + f_sum + b_val;
    }
}

// tf_ink2_dsp_rnn for every stream (a block each): ctx rows cstride apart, walks T apart, states and latents R apart.
extern "C" __global__ void __launch_bounds__(256) tf_ink2_dsp_rnn_many(const float* __restrict__ ctx, long long cstride,
                                                                       const uint16_t* __restrict__ W, const uint16_t* __restrict__ w1,
                                                                       const int* __restrict__ walk, int T, int j,
                                                                       uint16_t* __restrict__ state, uint16_t* __restrict__ latent,
                                                                       int R, int C) {
    using namespace ink2d;
    __shared__ float in[512];
    __shared__ float raw[768];
    const int c = threadIdx.x, lane = c & 31, wp = c >> 5, nw = blockDim.x >> 5;
    ctx += blockIdx.x * cstride;
    walk += blockIdx.x * T;
    state += blockIdx.x * R;
    latent += blockIdx.x * R;
    const size_t prev = static_cast<size_t>(walk[j]);
    in[c] = bf(state[c]);
    in[R + c] = bf(w1[prev * R + c]);
    __syncthreads();
    const int ld = 2 * R + 2 * C;
    for (int o = wp; o < 3 * R; o += nw) {
        float s = 0.0f;
        for (int k = lane; k < 2 * R; k += 32) s += bf(W[static_cast<size_t>(o) * ld + k]) * in[k];
        s = tf_common::warp_sum(s);
        if (lane == 0) raw[o] = s + ctx[o];
    }
    __syncthreads();
    const float gate = bfr(1.0f / (1.0f + expf(-bfr(raw[c]))));
    const float cand = bfr(tanhf(bfr(raw[R + c])));
    const float keep = bfr(gate * in[c]);
    const float upd = bfr(bfr(1.0f - gate) * cand);
    state[c] = tobf(keep + upd);
    latent[c] = tobf(tanhf(bfr(raw[2 * R + c])));
}

// Each stream's step pick (a block each): greedy over nv columns or its keyed race over valid, into picks 16 B apart.
extern "C" __global__ void __launch_bounds__(1024) tf_ink2_dsp_pick_many(const float* __restrict__ scores, int nv, int valid,
                                                                         int base, const DspStream* __restrict__ st, int step,
                                                                         float* __restrict__ picks) {
    using namespace ink2d;
    using ink2m::better;
    __shared__ float sv[32];
    __shared__ int si[32];
    const DspStream& S = st[blockIdx.x];
    const float* r = scores + static_cast<size_t>(blockIdx.x) * nv;
    float bv = -INFINITY;
    int bi = 0x7fffffff;
    if (S.race) {
        const unsigned pos = static_cast<unsigned>(S.p + 1 + step);
        for (int i = threadIdx.x; i < valid; i += blockDim.x) {
            const float v = bfr(r[i]) * S.inv_t - logf(-logf(ink2m::race_uniform(S.seed, pos, static_cast<unsigned>(base + i))));
            if (better(v, i, bv, bi)) {
                bv = v;
                bi = i;
            }
        }
    } else {
        for (int i = threadIdx.x; i < nv; i += blockDim.x) {
            if (better(r[i], i, bv, bi)) {
                bv = r[i];
                bi = i;
            }
        }
    }
    for (int o = 16; o > 0; o >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
        const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
        if (better(ov, oi, bv, bi)) {
            bv = ov;
            bi = oi;
        }
    }
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if (lane == 0) {
        sv[warp] = bv;
        si[warp] = bi;
    }
    __syncthreads();
    if (warp != 0) return;
    const int nw = blockDim.x >> 5;
    bv = lane < nw ? sv[lane] : -INFINITY;
    bi = lane < nw ? si[lane] : 0x7fffffff;
    for (int o = 16; o > 0; o >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
        const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
        if (better(ov, oi, bv, bi)) {
            bv = ov;
            bi = oi;
        }
    }
    if (lane == 0) {
        picks[blockIdx.x * 4] = bv;
        reinterpret_cast<int*>(picks)[blockIdx.x * 4 + 1] = (bi == 0x7fffffff ? 0 : bi) + base;
    }
}


// Split-output-row RNN GEMV: grid=(24, n), block=256 (8 warps x 4 rows = 32 rows/CTA, 24*32 = 768 = 3*R).
extern "C" __global__ void __launch_bounds__(256) tf_ink2_dsp_rnn_gemv_many(
    const float* __restrict__ ctx, long long cstride, const uint16_t* __restrict__ W,
    const uint16_t* __restrict__ w1, const int* __restrict__ walk, int T, int j,
    const uint16_t* __restrict__ state, float* __restrict__ raw_out, int R, int C) {
    using namespace ink2d;
    __shared__ float in[512];
    const int c = threadIdx.x, lane = c & 31, wp = c >> 5;
    const int st_id = blockIdx.y;
    ctx += static_cast<size_t>(st_id) * cstride;
    walk += static_cast<size_t>(st_id) * T;
    state += static_cast<size_t>(st_id) * R;
    raw_out += static_cast<size_t>(st_id) * 3 * R;
    const size_t prev = static_cast<size_t>(walk[j]);
    in[c] = bf(state[c]);
    in[R + c] = bf(w1[prev * R + c]);
    __syncthreads();
    const int ld = 2 * R + 2 * C;
    const int o0 = static_cast<int>(blockIdx.x) * 32 + wp * 4;
    if ((ld & 7) == 0) {
        const int k0 = lane * 8, k1 = k0 + 256;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int o = o0 + i;
            if (o < 3 * R) {
                const uint16_t* wr = W + static_cast<size_t>(o) * ld;
                const uint4 v0 = __ldg(reinterpret_cast<const uint4*>(wr + k0));
                const uint4 v1 = __ldg(reinterpret_cast<const uint4*>(wr + k1));
                const uint32_t a0[4] = {v0.x, v0.y, v0.z, v0.w};
                const uint32_t a1[4] = {v1.x, v1.y, v1.z, v1.w};
                float s = 0.0f;
#pragma unroll
                for (int u = 0; u < 4; ++u) {
                    s += bf(static_cast<uint16_t>(a0[u] & 0xffffu)) * in[k0 + 2 * u];
                    s += bf(static_cast<uint16_t>(a0[u] >> 16)) * in[k0 + 2 * u + 1];
                    s += bf(static_cast<uint16_t>(a1[u] & 0xffffu)) * in[k1 + 2 * u];
                    s += bf(static_cast<uint16_t>(a1[u] >> 16)) * in[k1 + 2 * u + 1];
                }
                s = tf_common::warp_sum(s);
                if (lane == 0) raw_out[o] = s + ctx[o];
            }
        }
    } else {
        for (int i = 0; i < 4; ++i) {
            const int o = o0 + i;
            if (o < 3 * R) {
                float s = 0.0f;
                for (int k = lane; k < 2 * R; k += 32) s += bf(W[static_cast<size_t>(o) * ld + k]) * in[k];
                s = tf_common::warp_sum(s);
                if (lane == 0) raw_out[o] = s + ctx[o];
            }
        }
    }
}

// RNN GRU activation epilogue: grid=(n, 1), block=256 (R=256).
extern "C" __global__ void __launch_bounds__(256) tf_ink2_dsp_rnn_act_many(
    const float* __restrict__ raw_in, uint16_t* __restrict__ state, uint16_t* __restrict__ latent, int R) {
    using namespace ink2d;
    const int c = threadIdx.x;
    const int st_id = blockIdx.x;
    raw_in += static_cast<size_t>(st_id) * 3 * R;
    state += static_cast<size_t>(st_id) * R;
    latent += static_cast<size_t>(st_id) * R;
    const float prev_s = bf(state[c]);
    const float gate = bfr(1.0f / (1.0f + expf(-bfr(raw_in[c]))));
    const float cand = bfr(tanhf(bfr(raw_in[R + c])));
    const float keep = bfr(gate * prev_s);
    const float upd = bfr(bfr(1.0f - gate) * cand);
    state[c] = tobf(keep + upd);
    latent[c] = tobf(tanhf(bfr(raw_in[2 * R + c])));
}

// Direct BF16 split-vocab argmax/race stage 1: grid=(32, n), block=256.
// Writes (bv, bi) into part[(st_id * 32 + blockIdx.x) * 2] (8 bytes per partial).
extern "C" __global__ void __launch_bounds__(256) tf_ink2_dsp_pick_bf16_part(
    const uint16_t* __restrict__ scores, int ld, int nv, int valid, int base,
    const DspStream* __restrict__ st, int step, float* __restrict__ part) {
    using namespace ink2d;
    using ink2m::better;
    __shared__ float sv[8];
    __shared__ int si[8];
    const int st_id = blockIdx.y;
    const int chunk = blockIdx.x;
    const int nchunks = gridDim.x;
    const DspStream& S = st[st_id];
    const uint16_t* r = scores + static_cast<size_t>(st_id) * ld;
    const int lim = S.race ? valid : nv;
    const int per = (lim + nchunks - 1) / nchunks;
    const int lo = chunk * per;
    const int hi = min(lim, lo + per);
    float bv = -INFINITY;
    int bi = 0x7fffffff;
    if (S.race) {
        const unsigned pos = static_cast<unsigned>(S.p + 1 + step);
        for (int i = lo + threadIdx.x; i < hi; i += blockDim.x) {
            const float v = bf(r[i]) * S.inv_t - logf(-logf(ink2m::race_uniform(S.seed, pos, static_cast<unsigned>(base + i))));
            if (better(v, i, bv, bi)) { bv = v; bi = i; }
        }
    } else {
        for (int i = lo + threadIdx.x; i < hi; i += blockDim.x) {
            const float v = bf(r[i]);
            if (better(v, i, bv, bi)) { bv = v; bi = i; }
        }
    }
    for (int o = 16; o > 0; o >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
        const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
        if (better(ov, oi, bv, bi)) { bv = ov; bi = oi; }
    }
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if (lane == 0) { sv[warp] = bv; si[warp] = bi; }
    __syncthreads();
    if (warp != 0) return;
    bv = lane < 8 ? sv[lane] : -INFINITY;
    bi = lane < 8 ? si[lane] : 0x7fffffff;
    for (int o = 4; o > 0; o >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
        const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
        if (better(ov, oi, bv, bi)) { bv = ov; bi = oi; }
    }
    if (lane == 0) {
        const size_t idx = (static_cast<size_t>(st_id) * nchunks + chunk) * 2;
        part[idx] = bv;
        reinterpret_cast<int*>(part)[idx + 1] = bi;
    }
}

// Stage 2 merge of 32 partials into picks[st_id * 4]: grid=(n, 1), block=32.
extern "C" __global__ void __launch_bounds__(32) tf_ink2_dsp_pick_part_merge(
    const float* __restrict__ part, int nchunks, int base, float* __restrict__ picks) {
    using ink2m::better;
    const int st_id = blockIdx.x;
    const int lane = threadIdx.x;
    float bv = -INFINITY;
    int bi = 0x7fffffff;
    if (lane < nchunks) {
        const size_t idx = (static_cast<size_t>(st_id) * nchunks + lane) * 2;
        bv = part[idx];
        bi = reinterpret_cast<const int*>(part)[idx + 1];
    }
    for (int o = 16; o > 0; o >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
        const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
        if (better(ov, oi, bv, bi)) { bv = ov; bi = oi; }
    }
    if (lane == 0) {
        picks[st_id * 4] = bv;
        reinterpret_cast<int*>(picks)[st_id * 4 + 1] = (bi == 0x7fffffff ? 0 : bi) + base;
    }
}
