// Target-Anchored PHOTON (C=8, W_loc=128, R=4) kernels for Inkling-2 DSpark global layer.
#pragma once

// Per-stream PHOTON Layer-2 state for batched draft attention (dspark_ops.zig's PhotonStream).
struct DspPhotonStream {
    uint16_t* kc_coarse;  // symmetric int8 + fp16 scale [hk][coarse_ring][128] + [hk][coarse_ring]
    uint16_t* vc_coarse;
    uint16_t* kc_loc;     // exact bf16 local tail [loc_ring][hk][128]
    uint16_t* vc_loc;
    int c_lo, c_hi;       // coarse chunk range [c_lo, c_hi) (empty when c_hi <= c_lo)
    int l_lo, p;          // local exact BF16 range [l_lo, p + T - 1]
};

// ChunkPooler stage 1 (C=8): attention-weighted mean over 8 fused vectors + RMSNorm before bottleneck MLP.
// grid=(n_chunks, 1), block=256.
extern "C" __global__ void __launch_bounds__(256) tf_ink2_dsp_photon_pool(
    const uint16_t* __restrict__ x_chunks,   // bf16 [n_chunks][8][H]
    const uint16_t* __restrict__ pool_gate,  // bf16 [8][H]
    const float* __restrict__ pool_bias,     // fp32 [8]
    const uint16_t* __restrict__ pool_norm,  // bf16 [H]
    float* __restrict__ m_out,               // fp32 [n_chunks][H]
    uint16_t* __restrict__ mn_out,           // bf16 [n_chunks][H]
    int H, float eps) {
    using namespace ink2d;
    __shared__ float sh[32];
    __shared__ float sw[8];
    const size_t c = blockIdx.x;
    const int tid = static_cast<int>(threadIdx.x);
    const uint16_t* x = x_chunks + c * 8 * H;

    float scores[8];
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        const uint16_t* xk = x + static_cast<size_t>(k) * H;
        const uint16_t* gk = pool_gate + static_cast<size_t>(k) * H;
        float dot = 0.0f;
        for (int d = tid; d < H; d += 256) dot += bf(xk[d]) * bf(gk[d]);
        scores[k] = blockSum(dot, sh) + pool_bias[k];
    }
    if (tid == 0) {
        float mx = scores[0];
#pragma unroll
        for (int k = 1; k < 8; ++k) mx = fmaxf(mx, scores[k]);
        float sum = 0.0f;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            sw[k] = expf(scores[k] - mx);
            sum += sw[k];
        }
        const float inv_s = 1.0f / sum;
#pragma unroll
        for (int k = 0; k < 8; ++k) sw[k] *= inv_s;
    }
    __syncthreads();

    float ss = 0.0f;
    float* mo = m_out + c * H;
    for (int d = tid; d < H; d += 256) {
        float m = 0.0f;
#pragma unroll
        for (int k = 0; k < 8; ++k) m += sw[k] * bf(x[static_cast<size_t>(k) * H + d]);
        mo[d] = m;
        ss += m * m;
    }
    const float inv = rsqrtf(blockSum(ss, sh) / H + eps);
    uint16_t* mno = mn_out + c * H;
    for (int d = tid; d < H; d += 256) {
        mno[d] = tobf(mo[d] * inv * bf(pool_norm[d]));
    }
}

// In-place BF16 SiLU activation for ChunkPooler bottleneck hidden states.
extern "C" __global__ void __launch_bounds__(256) tf_ink2_dsp_silu_bf16(uint16_t* __restrict__ x, int n) {
    using namespace ink2d;
    const int i = blockIdx.x * 256 + threadIdx.x;
    if (i >= n) return;
    const float v = bf(x[i]);
    x[i] = tobf(v / (1.0f + expf(-v)));
}

// Residual add + ContextConverter (R=4 causal depthwise conv across chunks) updating per-stream hist[3][H].
// grid=((H + 255) / 256, 1), block=256.
extern "C" __global__ void __launch_bounds__(256) tf_ink2_dsp_photon_conv(
    const float* __restrict__ m_out,      // fp32 [n_chunks][H]
    const float* __restrict__ up_f32,     // fp32 [n_chunks][H]
    const uint16_t* __restrict__ conv_w,  // bf16 [4][H]
    float* __restrict__ hist,             // fp32 [3][H] (h1=u_{c-1}, h2=u_{c-2}, h3=u_{c-3})
    uint16_t* __restrict__ y_out,         // bf16 [n_chunks][H]
    int n_chunks, int H) {
    using namespace ink2d;
    const int d = blockIdx.x * 256 + threadIdx.x;
    if (d >= H) return;
    float h1 = hist[static_cast<size_t>(0) * H + d];
    float h2 = hist[static_cast<size_t>(1) * H + d];
    float h3 = hist[static_cast<size_t>(2) * H + d];
    const float w0 = bf(conv_w[static_cast<size_t>(0) * H + d]);
    const float w1 = bf(conv_w[static_cast<size_t>(1) * H + d]);
    const float w2 = bf(conv_w[static_cast<size_t>(2) * H + d]);
    const float w3 = bf(conv_w[static_cast<size_t>(3) * H + d]);
    for (int c = 0; c < n_chunks; ++c) {
        const size_t idx = static_cast<size_t>(c) * H + d;
        const float u = m_out[idx] + up_f32[idx];
        const float y = w0 * u + w1 * h1 + w2 * h2 + w3 * h3;
        y_out[idx] = tobf(y);
        h3 = h2;
        h2 = h1;
        h1 = u;
    }
    hist[static_cast<size_t>(0) * H + d] = h1;
    hist[static_cast<size_t>(1) * H + d] = h2;
    hist[static_cast<size_t>(2) * H + d] = h3;
}

// Coarse C=8 K/V commit: k_norm_coarse + NeoX RoPE at chunk midpoint pos = 8*(pos0 + row) + 4 -> INT8 ring.
// grid=(n_chunks, hk), block=64 (a.hq must be 0).
extern "C" __global__ void __launch_bounds__(64) tf_ink2_dsp_qk_coarse_i8(QkArgs a) {
    using namespace ink2d;
    __shared__ float sh[32];
    const int row = blockIdx.x, j = blockIdx.y, i = threadIdx.x;
    const uint16_t* x = a.x + row * a.ld + static_cast<long long>(j) * kD;
    const float x0 = bf(x[i]), x1 = bf(x[i + 64]);
    const float inv = 1.0f / sqrtf(blockSum(x0 * x0 + x1 * x1, sh) / kD + a.eps);
    const float y0 = bfr(x0 * inv * bf(a.kw[i])), y1 = bfr(x1 * inv * bf(a.kw[i + 64]));
    const int chunk_idx = a.pos0 + row;
    const int pos = chunk_idx * 8 + 4;
    const float f = static_cast<float>(pos) * (1.0f / powf(a.theta, static_cast<float>(2 * i) / kD));
    const float co = cosf(f), si = sinf(f);
    const uint16_t o0 = tobf(y0 * co - y1 * si), o1 = tobf(y1 * co + y0 * si);
    const int slot = chunk_idx % a.ring;
    storeHeadI8_64(a.kc, a.hk, a.ring, j, slot, bf(o0), bf(o1), i, sh);
    const uint16_t* v = a.x + row * a.ld + static_cast<long long>(a.hk + j) * kD;
    storeHeadI8_64(a.vc, a.hk, a.ring, j, slot, bf(v[i]), bf(v[i + 64]), i, sh);
}

// PHOTON coarse INT8 attention with per-Q-head beta_coarse bias, writing partial slots 0..c_chunks-1.
extern "C" __global__ void __launch_bounds__(128) tf_ink2_dsp_attn_many_photon_coarse(
    AttnArgs a, const DspPhotonStream* __restrict__ pst, const float* __restrict__ beta_coarse, int maxc) {
    using namespace ink2d;
    constexpr int kKeys = 64;
    constexpr int kPad = kD + 8;
    constexpr float kLog2e = 1.4426950408889634f;
    constexpr float kLn2 = 0.6931471805599453f;
    __shared__ __align__(16) uint16_t ks[kKeys * kPad];
    __shared__ __align__(16) uint16_t vs[kKeys * kPad];
    __shared__ uint16_t sh_p[8][kKeys];
    __shared__ float sh_mx[8][4];

    const DspPhotonStream& S = pst[blockIdx.z];
    if (S.c_hi <= S.c_lo) return;
    const int lo = S.c_lo, hi = S.c_hi - 1;
    if (static_cast<int>(blockIdx.x) > hi / kChunk - lo / kChunk) return;

    const int j = blockIdx.y / a.T, qrow = blockIdx.y % a.T;
    const int c = lo / kChunk + blockIdx.x;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5, lane = tid & 31, grp = lane >> 2, t = lane & 3;
    const int g = a.hq / a.hk, nqt = a.T * a.hq;
    const bool ok = grp < g;
    const int n_base = 4 * warp;

    const uint16_t* aq = a.q + static_cast<size_t>(blockIdx.z) * nqt * kD;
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
    const float beta_l2e = ok ? (__ldg(beta_coarse + j * g + grp) * kLog2e) : 0.0f;

    const uint8_t* kq_head = ink2kv8::qHeadPtr(S.kc_coarse, 0, a.ring, j);
    const uint16_t* ks_head = ink2kv8::sHeadPtr(S.kc_coarse, 0, a.hk, a.ring, j);
    const uint8_t* vq_head = ink2kv8::qHeadPtr(S.vc_coarse, 0, a.ring, j);
    const uint16_t* vs_head = ink2kv8::sHeadPtr(S.vc_coarse, 0, a.hk, a.ring, j);

    for (int kt = k0; kt < k1; kt += kKeys) {
        const int nk = min(kKeys, k1 - kt);
        const int n_pad16 = (nk + 15) & ~15;
        const int n_u = n_pad16 >> 4;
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
                sc[jj][e] = live ? (sc[jj][e] * scale_l2e + beta_l2e) : -INFINITY;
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

// PHOTON exact BF16 local tail attention ([l_lo, p + T - 1] in loc_ring=144), writing partial slot c_chunks.
extern "C" __global__ void __launch_bounds__(128) tf_ink2_dsp_attn_many_photon_local(
    AttnArgs a, const DspPhotonStream* __restrict__ pst, int loc_ring, int maxc) {
    using namespace ink2d;
    constexpr int kKeys = 64;
    constexpr int kPad = kD + 8;
    constexpr float kLog2e = 1.4426950408889634f;
    constexpr float kLn2 = 0.6931471805599453f;
    __shared__ __align__(16) uint16_t ks[kKeys * kPad];
    __shared__ __align__(16) uint16_t vs[kKeys * kPad];
    __shared__ uint16_t sh_p[8][kKeys];
    __shared__ float sh_mx[8][4];

    const DspPhotonStream& S = pst[blockIdx.z];
    const int c_chunks = (S.c_hi > S.c_lo) ? ((S.c_hi - 1) / kChunk - S.c_lo / kChunk + 1) : 0;
    const int k0 = S.l_lo, k1 = S.p + a.T;

    const int j = blockIdx.y / a.T, qrow = blockIdx.y % a.T;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5, lane = tid & 31, grp = lane >> 2, t = lane & 3;
    const int g = a.hq / a.hk, nqt = a.T * a.hq;
    const bool ok = grp < g;
    const int n_base = 4 * warp;

    const uint16_t* aq = a.q + static_cast<size_t>(blockIdx.z) * nqt * kD;
    const uint16_t* kc = S.kc_loc;
    const uint16_t* vc = S.vc_loc;
    float* po = a.po + static_cast<size_t>(blockIdx.z) * maxc * nqt * kD;
    float* pml = a.pml + static_cast<size_t>(blockIdx.z) * maxc * nqt * 2;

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

    for (int kt = k0; kt < k1; kt += kKeys) {
        const int nk = min(kKeys, k1 - kt);
        const int n_pad16 = (nk + 15) & ~15;
        const int n_u = n_pad16 >> 4;
        for (int e = tid; e < n_pad16 * (kD / 8); e += 128) {
            const int key = e >> 4, col = (e & 15) * 8;
            const bool ok_k = key < nk;
            const size_t at = (static_cast<size_t>((kt + (ok_k ? key : 0)) % loc_ring) * a.hk + j) * kD + col;
            qmm_frag::cp16z(ks + key * kPad + col, kc + at, ok_k);
            qmm_frag::cp16z(vs + key * kPad + col, vc + at, ok_k);
        }
        qmm_frag::commit();
        qmm_frag::wait<0>();
        __syncthreads();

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
        const size_t rh = static_cast<size_t>(c_chunks) * nqt + static_cast<size_t>(qrow) * a.hq + j * g + grp;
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

// Merge c_chunks coarse partials + 1 local partial into out[n][T][hq][128].
extern "C" __global__ void __launch_bounds__(128) tf_ink2_dsp_merge_many_photon(
    const float* __restrict__ po, const float* __restrict__ pml,
    const DspPhotonStream* __restrict__ pst, int maxc, int nqt, uint16_t* __restrict__ out) {
    using namespace ink2d;
    const DspPhotonStream& S = pst[blockIdx.y];
    const int c_chunks = (S.c_hi > S.c_lo) ? ((S.c_hi - 1) / kChunk - S.c_lo / kChunk + 1) : 0;
    const int chunks = c_chunks + 1;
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
