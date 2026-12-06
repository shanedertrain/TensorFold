// DFlash2 block attention kernels (df_attn_part, df_attn_fused, df_attn_mma, df_attn_merge), included by glm_dflash.cu.
#pragma once

// One key's step of the online softmax for a warp's 4 heads (a lane's 4 dims of each).
__device__ __forceinline__ void attnKey(const float (&qv)[4][4], float (&m)[4], float (&l)[4], float (&acc)[4][4],
                                        const float (&kf)[4], const float (&vf)[4]) {
    for (int h = 0; h < 4; ++h) {
        float d = qv[h][0] * kf[0] + qv[h][1] * kf[1] + qv[h][2] * kf[2] + qv[h][3] * kf[3];
        for (int off = 16; off > 0; off >>= 1) d += __shfl_xor_sync(0xffffffffu, d, off);
        const float mn = fmaxf(m[h], d);
        const float corr = __expf(m[h] - mn), pe = __expf(d - mn);
        l[h] = l[h] * corr + pe;
        for (int i = 0; i < 4; ++i) acc[h][i] = acc[h][i] * corr + pe * vf[i];
        m[h] = mn;
    }
}

// Key n of a block row's keys: ring slot (lo + n) % WIN below n_ctx, else block row n - n_ctx of stream s.
__device__ __forceinline__ long long attnKeyAt(long long n, long long n_ctx, long long lo, int s, bool& ring) {
    ring = n < n_ctx;
    return ring ? (long long)(int)((lo + n) % WIN) : (long long)s * BLOCK + (n - n_ctx);
}

// A chunked attention's setup: block row j of stream s, its key range [lo, ...), n_ctx and chunk c's keys [n0, n1).
struct AttnChunk {
    int r, lane;
    long long lo, n_ctx, n0, n1;
};
__device__ __forceinline__ AttnChunk attnChunkAt(const long long* __restrict__ starts, const long long* __restrict__ froms, int s, int j, int c) {
    AttnChunk a;
    a.lane = threadIdx.x & 31;
    a.r = s * BLOCK + j;
    const long long start = starts[s], p = start + j;
    long long lo = p - (WIN - 1);
    if (lo < froms[s]) lo = froms[s];
    if (lo < 0) lo = 0;
    a.lo = lo;
    a.n_ctx = start > lo ? start - lo : 0;
    const long long T = a.n_ctx + BLOCK, L = (T + CH - 1) / CH;
    a.n0 = (long long)c * L;
    a.n1 = a.n0 + L < T ? a.n0 + L : T;
    return a;
}
__device__ __forceinline__ AttnChunk attnChunk(const long long* __restrict__ starts, const long long* __restrict__ froms, int s, int c) {
    return attnChunkAt(starts, froms, s, threadIdx.x >> 5, c);
}

__device__ __forceinline__ void attnInit(const __nv_bfloat16* __restrict__ q, int r, int kh, int lane, float scale, float (&qv)[4][4],
                                         float (&m)[4], float (&l)[4], float (&acc)[4][4]) {
    for (int h = 0; h < 4; ++h) {
        const __nv_bfloat16* qh = q + (long long)r * QH * HD + (kh * 4 + h) * HD + lane * 4;
        for (int i = 0; i < 4; ++i) qv[h][i] = bf(qh[i]) * scale;
        m[h] = -INFINITY;
        l[h] = 0.f;
        for (int i = 0; i < 4; ++i) acc[h][i] = 0.f;
    }
}

__device__ __forceinline__ void attnStore(int r, int kh, int c, int lane, const float (&m)[4], const float (&l)[4], const float (&acc)[4][4],
                                          float* __restrict__ pm, float* __restrict__ pl, float* __restrict__ pacc) {
    for (int h = 0; h < 4; ++h) {
        const long long at = ((long long)r * QH + kh * 4 + h) * CH + c;
        float* pa = pacc + at * HD + lane * 4;
        for (int i = 0; i < 4; ++i) pa[i] = acc[h][i];
        if (lane == 0) {
            pm[at] = m[h];
            pl[at] = l[h];
        }
    }
}

// A chunk's keys with ATTN_AHEAD keys' loads in flight (8-byte loads, held as bf16 pairs) before their steps.
constexpr int ATTN_AHEAD = 8;
__device__ __forceinline__ void attnAhead(const AttnChunk& a, int s, int kh, const __nv_bfloat16* __restrict__ K,
                                          const __nv_bfloat16* __restrict__ V, const __nv_bfloat16* __restrict__ kb,
                                          const __nv_bfloat16* __restrict__ vb, const float (&qv)[4][4], float (&m)[4], float (&l)[4],
                                          float (&acc)[4][4]) {
    for (long long n = a.n0; n < a.n1; n += ATTN_AHEAD) {
        uint2 kw[ATTN_AHEAD], vw[ATTN_AHEAD];
#pragma unroll
        for (int u = 0; u < ATTN_AHEAD; ++u) {
            if (n + u >= a.n1) break;
            bool ring;
            const long long at = attnKeyAt(n + u, a.n_ctx, a.lo, s, ring);
            kw[u] = *reinterpret_cast<const uint2*>((ring ? K : kb) + at * KVW + kh * HD + a.lane * 4);
            vw[u] = *reinterpret_cast<const uint2*>((ring ? V : vb) + at * KVW + kh * HD + a.lane * 4);
        }
#pragma unroll
        for (int u = 0; u < ATTN_AHEAD; ++u) {
            if (n + u >= a.n1) break;
            const __nv_bfloat16* kh2 = reinterpret_cast<const __nv_bfloat16*>(&kw[u]);
            const __nv_bfloat16* vh2 = reinterpret_cast<const __nv_bfloat16*>(&vw[u]);
            float kf[4], vf[4];
            for (int i = 0; i < 4; ++i) {
                kf[i] = bf(kh2[i]);
                vf[i] = bf(vh2[i]);
            }
            attnKey(qv, m, l, acc, kf, vf);
        }
    }
}

// df_attn split over CH key chunks with attnAhead's loads in flight.
extern "C" __global__ void __launch_bounds__(256, 2) df_attn_part(const __nv_bfloat16* __restrict__ q, const __nv_bfloat16* __restrict__ kb,
        const __nv_bfloat16* __restrict__ vb, const uint64_t* __restrict__ rings, const long long* __restrict__ starts,
        const long long* __restrict__ froms, int layer, float scale, float* __restrict__ pm, float* __restrict__ pl,
        float* __restrict__ pacc) {
    glm_pdl::enter();
    const int s = blockIdx.x, kh = blockIdx.y, c = blockIdx.z;
    const AttnChunk a = attnChunk(starts, froms, s, c);
    float qv[4][4], m[4], l[4], acc[4][4];
    attnInit(q, a.r, kh, a.lane, scale, qv, m, l, acc);
    attnAhead(a, s, kh, ringK(rings[s], layer), ringV(rings[s], layer), kb, vb, qv, m, l, acc);
    attnStore(a.r, kh, c, a.lane, m, l, acc, pm, pl, pacc);
}

// df_attn_part then df_attn_merge in one launch, partials in shared memory; grid (S, 8, BLOCK), 512 threads.
extern "C" __global__ void __launch_bounds__(512, 1) df_attn_fused(const __nv_bfloat16* __restrict__ q, const __nv_bfloat16* __restrict__ kb,
        const __nv_bfloat16* __restrict__ vb, const uint64_t* __restrict__ rings, const long long* __restrict__ starts,
        const long long* __restrict__ froms, int layer, float scale, __nv_bfloat16* __restrict__ o) {
    glm_pdl::enter();
    __shared__ float sm[CH][4], sl[CH][4];
    __shared__ float sa[CH][4][HD];
    const int s = blockIdx.x, kh = blockIdx.y, j = blockIdx.z, c = threadIdx.x >> 5;
    const AttnChunk a = attnChunkAt(starts, froms, s, j, c);
    float qv[4][4], m[4], l[4], acc[4][4];
    attnInit(q, a.r, kh, a.lane, scale, qv, m, l, acc);
    attnAhead(a, s, kh, ringK(rings[s], layer), ringV(rings[s], layer), kb, vb, qv, m, l, acc);
    for (int h = 0; h < 4; ++h) {
        for (int i = 0; i < 4; ++i) sa[c][h][a.lane * 4 + i] = acc[h][i];
        if (a.lane == 0) {
            sm[c][h] = m[h];
            sl[c][h] = l[h];
        }
    }
    __syncthreads();
    const int h = threadIdx.x / HD, d = threadIdx.x % HD;
    float mx = -INFINITY;
    for (int cc = 0; cc < CH; ++cc) mx = fmaxf(mx, sm[cc][h]);
    float lw = 0.f, aw = 0.f;
    for (int cc = 0; cc < CH; ++cc) {
        const float w = __expf(sm[cc][h] - mx);
        lw += sl[cc][h] * w;
        aw += sa[cc][h][d] * w;
    }
    o[(long long)a.r * QH * HD + (kh * 4 + h) * HD + d] = tobf(aw / lw);
}

// df_attn_part on tensor cores: block (stream, kv head, chunk), 128 threads, 32-key cp.async K/V tiles.
namespace df_tc {
constexpr int C = HD / 8, K16 = HD / 16, NB = HD / 8, KT = 32;

__device__ __forceinline__ uint32_t pack(float lo, float hi) {
    __nv_bfloat162 v = __floats2bfloat162_rn(lo, hi);
    return *reinterpret_cast<uint32_t*>(&v);
}

__device__ __forceinline__ int sw(int r, int c) { return r * C + (c ^ (r & 7)); }
}  // namespace df_tc

extern "C" __global__ void __launch_bounds__(128) df_attn_mma(const __nv_bfloat16* __restrict__ q, const __nv_bfloat16* __restrict__ kb,
        const __nv_bfloat16* __restrict__ vb, const uint64_t* __restrict__ rings, const long long* __restrict__ starts,
        const long long* __restrict__ froms, int layer, float scale, float* __restrict__ pm, float* __restrict__ pl,
        float* __restrict__ pacc) {
    glm_pdl::enter();
    using namespace df_tc;
    __shared__ uint4 ks[KT * C], vs[KT * C];
    const int s = blockIdx.x, kh = blockIdx.y, c = blockIdx.z;
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32, g8 = lane / 4, qd = lane % 4;
    const int head = kh * 4 + warp;
    const long long start = starts[s];
    auto first = [&](int j) {
        long long lo = start + j - (WIN - 1);
        if (lo < froms[s]) lo = froms[s];
        return lo < 0 ? 0LL : lo;
    };
    const long long lo0 = first(0);
    const long long n_ctx = start > lo0 ? start - lo0 : 0;
    const long long T = n_ctx + BLOCK, L = (T + CH - 1) / CH;
    const long long n0 = (long long)c * L, n1 = n0 + L < T ? n0 + L : T;
    const long long my_lo = first(g8);
    uint32_t qa[K16][4];
    {
        const uint32_t* q0 = reinterpret_cast<const uint32_t*>(q + ((long long)(s * BLOCK + g8) * QH + head) * HD);
#pragma unroll
        for (int k = 0; k < K16; ++k) {
            qa[k][0] = q0[8 * k + qd];
            qa[k][1] = 0u;
            qa[k][2] = q0[8 * k + qd + 4];
            qa[k][3] = 0u;
        }
    }
    const __nv_bfloat16* K = ringK(rings[s], layer);
    const __nv_bfloat16* V = ringV(rings[s], layer);
    float o[NB][4];
#pragma unroll
    for (int i = 0; i < NB; ++i) o[i][0] = o[i][1] = o[i][2] = o[i][3] = 0.f;
    float m0 = -INFINITY, l0 = 0.f;
    for (long long k0 = n0; k0 < n1; k0 += KT) {
        for (int i = threadIdx.x; i < KT * C; i += blockDim.x) {
            const long long n = k0 + i / C;
            const bool in = n < n1;
            const __nv_bfloat16 *kr, *vr;
            if (!in || n < n_ctx) {
                const long long slot = in ? (lo0 + n) % WIN : 0;
                kr = K + slot * KVW + kh * HD + (i % C) * 8;
                vr = V + slot * KVW + kh * HD + (i % C) * 8;
            } else {
                const long long rb = (long long)s * BLOCK + (n - n_ctx);
                kr = kb + rb * KVW + kh * HD + (i % C) * 8;
                vr = vb + rb * KVW + kh * HD + (i % C) * 8;
            }
            qmm_frag::cp16z(ks + sw(i / C, i % C), kr, in);
            qmm_frag::cp16z(vs + sw(i / C, i % C), vr, in);
        }
        qmm_frag::commit();
        qmm_frag::wait<0>();
        __syncthreads();
        const int mt = lane / 8;
        float sc[4][4];
#pragma unroll
        for (int k = 0; k < K16; ++k)
#pragma unroll
            for (int n = 0; n < 4; n += 2) {
                uint32_t b[4];
                qmm_frag::ldmatrix4(b, ks + sw(8 * (n + mt / 2) + lane % 8, 2 * k + mt % 2));
                if (k == 0) {
                    qmm_frag::mma0(sc[n], qa[k], b[0], b[1]);
                    qmm_frag::mma0(sc[n + 1], qa[k], b[2], b[3]);
                } else {
                    qmm_frag::mma(sc[n], qa[k], b[0], b[1]);
                    qmm_frag::mma(sc[n + 1], qa[k], b[2], b[3]);
                }
            }
        auto vis = [&](long long n) { return n < n1 && (n >= n_ctx || lo0 + n >= my_lo); };
        float tm = -INFINITY;
#pragma unroll
        for (int n = 0; n < 4; ++n) {
            const long long key = k0 + 8 * n + 2 * qd;
            sc[n][0] = vis(key) ? __fmul_rn(sc[n][0], scale) : -INFINITY;
            sc[n][1] = vis(key + 1) ? __fmul_rn(sc[n][1], scale) : -INFINITY;
            sc[n][2] = sc[n][3] = -INFINITY;
            tm = fmaxf(tm, fmaxf(sc[n][0], sc[n][1]));
        }
        for (int x = 1; x <= 2; x *= 2) tm = fmaxf(tm, __shfl_xor_sync(0xffffffffu, tm, x));
        const float mn = fmaxf(m0, tm);
        const float a0 = tm == -INFINITY ? 1.f : (m0 == -INFINITY ? 0.f : __expf(m0 - mn));
        float cs = 0.f;
#pragma unroll
        for (int n = 0; n < 4; ++n) {
            sc[n][0] = sc[n][0] != -INFINITY ? __expf(sc[n][0] - mn) : 0.f;
            sc[n][1] = sc[n][1] != -INFINITY ? __expf(sc[n][1] - mn) : 0.f;
            sc[n][2] = sc[n][3] = 0.f;
            cs += sc[n][0] + sc[n][1];
        }
        for (int x = 1; x <= 2; x *= 2) cs += __shfl_xor_sync(0xffffffffu, cs, x);
        l0 = l0 * a0 + cs;
        m0 = mn;
#pragma unroll
        for (int i = 0; i < NB; ++i) {
            o[i][0] *= a0;
            o[i][1] *= a0;
        }
        uint32_t pa[2][4];
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            pa[j][0] = pack(sc[2 * j][0], sc[2 * j][1]);
            pa[j][1] = 0u;
            pa[j][2] = pack(sc[2 * j + 1][0], sc[2 * j + 1][1]);
            pa[j][3] = 0u;
        }
#pragma unroll
        for (int j = 0; j < 2; ++j)
#pragma unroll
            for (int i = 0; i < NB; i += 2) {
                uint32_t b[4];
                qmm_frag::ldmatrix4t(b, vs + sw(16 * j + 8 * (mt % 2) + lane % 8, i + mt / 2));
                qmm_frag::mma(o[i], pa[j], b[0], b[1]);
                qmm_frag::mma(o[i + 1], pa[j], b[2], b[3]);
            }
        __syncthreads();
    }
    const long long at = ((long long)(s * BLOCK + g8) * QH + head) * CH + c;
#pragma unroll
    for (int i = 0; i < NB; ++i) {
        pacc[at * HD + 8 * i + 2 * qd] = o[i][0];
        pacc[at * HD + 8 * i + 2 * qd + 1] = o[i][1];
    }
    if (qd == 0) {
        pm[at] = m0;
        pl[at] = l0;
    }
}

// The chunks' partials of row r, head h into o[r][h] (bf16). grid (R, QH), 128 threads.
extern "C" __global__ void df_attn_merge(const float* __restrict__ pm, const float* __restrict__ pl, const float* __restrict__ pacc,
                                         __nv_bfloat16* __restrict__ o) {
    glm_pdl::enter();
    const int r = blockIdx.x, h = blockIdx.y, d = threadIdx.x;
    const long long base = ((long long)r * QH + h) * CH;
    float m = -INFINITY;
    for (int c = 0; c < CH; ++c) m = fmaxf(m, pm[base + c]);
    float l = 0.f, a = 0.f;
    for (int c = 0; c < CH; ++c) {
        const float w = __expf(pm[base + c] - m);
        l += pl[base + c] * w;
        a += pacc[(base + c) * HD + d] * w;
    }
    o[(long long)r * QH * HD + h * HD + d] = tobf(a / l);
}
