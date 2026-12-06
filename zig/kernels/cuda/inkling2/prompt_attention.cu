// Inkling 2 global-layer prompt attention: 128 (row, head) pairs share each K/V tile, with the split path's bits.
#include <cstdint>
#include <cuda_bf16.h>

#include "common/qmm_frag.cuh"
#include "kv_int8_p5.cuh"

namespace ink2p {

constexpr int kDim = 128;
constexpr int kExtent = 1024;
constexpr int kKeys = 64;
constexpr int kSub = 1024;
constexpr int kWarps = 8;
constexpr int kPairs = kWarps * 16;
constexpr int kThreads = kWarps * 32;
constexpr int kStages = 3;
constexpr int kTile = kKeys * kDim;  // halves in a K or V tile: [key][128], 16-byte pieces swizzled by key
constexpr int kStage = 2 * kTile;    // a stage: its K tile, then its V tile
constexpr float kLog2e = 1.4426950408889634f;

struct Seg {
    int row0;
    int n;
    int p0;
    int pad;
    long long off;
};

__device__ __forceinline__ float bf(uint16_t u) { return __uint_as_float(static_cast<uint32_t>(u) << 16); }

__device__ __forceinline__ uint16_t tobf(float f) { return __bfloat16_as_ushort(__float2bfloat16_rn(f)); }

__device__ __forceinline__ uint32_t pack(uint16_t lo, uint16_t hi) {
    return static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
}

__device__ __forceinline__ void fold(float& mm, float& ll, float m, float l, float& a, float& b) {
    const float mn = fmaxf(mm, m);
    a = exp2f(mm - mn);
    b = exp2f(m - mn);
    ll = __fadd_rn(__fmul_rn(ll, a), __fmul_rn(l, b));
    mm = mn;
}

__device__ __forceinline__ float scaled(float o, float a, float p, float b) {
    return __fadd_rn(__fmul_rn(o, a), __fmul_rn(p, b));
}

// The half offset of a tile's 16-byte piece `c` (dims 8c..8c+7) of key `key`: pieces XOR-swizzled by key & 7.
__device__ __forceinline__ int piece(int key, int c) { return key * kDim + ((c ^ (key & 7)) << 3); }

// The K/V tile load: keys kt..kt+63 of a key head into the stage's bf16 tiles, zeros outside [k_lo, k_hi] (async).
__device__ __forceinline__ void loadTile(uint16_t* ks, uint16_t* vs, const uint16_t* __restrict__ kc,
                                         const uint16_t* __restrict__ vc, size_t head_base, int ring, int kt,
                                         int k_lo, int k_hi) {
    const size_t slot0 = static_cast<size_t>(kt % ring);
    for (int e = threadIdx.x; e < kKeys * (kDim / 8); e += kThreads) {
        const int key = e >> 4, col = (e & 15) * 8;
        const int kp = kt + key;
        const bool in = kp >= k_lo && kp <= k_hi;
        const size_t at = in ? head_base + (slot0 + key) * kDim + col : head_base;
        tf_common::cp16z(ks + piece(key, e & 15), kc + at, in);
        tf_common::cp16z(vs + piece(key, e & 15), vc + at, in);
    }
    tf_common::cp_commit();
}

// A block's prompt pairs (tile of kPairs pairs, key head, chunk); SLIDING handles 1024-window layers in 1 pass.
template <bool SLIDING, bool FUSE_OUT, bool KV_I8 = false>
__device__ __forceinline__ void promptTile(const uint16_t* __restrict__ q, const uint16_t* __restrict__ kc,
                                           const uint16_t* __restrict__ vc, const uint16_t* __restrict__ tab,
                                           const Seg* __restrict__ segs, float* __restrict__ part_o,
                                           float2* __restrict__ part_ml, const uint16_t* __restrict__ sink,
                                           const uint16_t* __restrict__ gate, uint16_t* __restrict__ out,
                                           int heads, int kv_heads, int ring, int window, int chunk, int c0,
                                           int chunks, float scale, uint16_t* smem) {
    constexpr int kSubUse = SLIDING ? 256 : kSub;
    const Seg s = segs[0];
    const int group = heads / kv_heads;
    const int total = s.n * group;
    const int bx = FUSE_OUT ? static_cast<int>(gridDim.x) - 1 - static_cast<int>(blockIdx.x) : static_cast<int>(blockIdx.x);
    const int m0 = bx * kPairs;
    if (m0 >= total) return;
    const int tile_hi = s.p0 + min(m0 + kPairs - 1, total - 1) / group;
    const int tile_lo = SLIDING ? max(0, s.p0 + m0 / group - window + 1) : 0;
    const int kvh = blockIdx.y;
    const int c = SLIDING ? 0 : (c0 + static_cast<int>(blockIdx.z));
    const int b_lo = SLIDING ? (tile_lo & ~(kSubUse - 1)) : (c * chunk);
    const int b_hi = SLIDING ? tile_hi : (b_lo + chunk - 1);
    if (b_lo > tile_hi) return;
    const int k_lo = SLIDING ? tile_lo : b_lo;
    const int k_hi = min(b_hi, tile_hi);
    const int n_tiles = (k_hi - b_lo) / kKeys + 1;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
    const int w0 = m0 + warp * 16;
    const bool busy = w0 < total;
    const bool full = w0 + 15 < total;
    const int w_first = s.p0 + w0 / group, w_last = s.p0 + min(w0 + 15, total - 1) / group;
    const int w_lo = SLIDING ? max(0, w_first - window + 1) : 0;
    int pos[2], lo[2];
    bool ok[2];
    size_t prow[2];
    uint32_t qa[8][4];
    for (int i = 0; i < 2; ++i) {
        const int mr = w0 + g + i * 8;
        ok[i] = mr < total;
        const int lr = ok[i] ? mr / group : 0;
        pos[i] = ok[i] ? s.p0 + lr : -1;
        lo[i] = SLIDING ? max(0, pos[i] - window + 1) : 0;
        prow[i] = static_cast<size_t>(s.row0 + lr) * heads + kvh * group + (ok[i] ? mr % group : 0);
    }
    for (int k = 0; k < 8; ++k) {
        for (int i = 0; i < 2; ++i) {
            const uint32_t* src = reinterpret_cast<const uint32_t*>(q + prow[i] * kDim + 16 * k + 2 * t);
            qa[k][i] = ok[i] ? src[0] : 0u;
            qa[k][i + 2] = ok[i] ? src[4] : 0u;
        }
    }
    float acc[16][4];
    float m[2], l[2];
    float O[16][4];
    float M[2] = {-INFINITY, -INFINITY}, L[2] = {0.0f, 0.0f};
    for (int n = 0; n < 16; ++n) O[n][0] = O[n][1] = O[n][2] = O[n][3] = 0.0f;
    const size_t head_base = s.off + static_cast<size_t>(kvh) * ring * kDim;
    // ldmatrix lanes: K rows 8j + (lane & 7), pieces 2k + lane / 8; V rows 16u + lane % 16, pieces n + lane / 16
    const int k_row = lane & 7, k_pc = lane >> 3;
    const int v_row = lane & 15, v_pc = lane >> 4;
    const uint16_t* k16 = kc;
    const uint16_t* v16 = vc;
    const uint8_t* kq = KV_I8 ? ink2kv8::qHeadPtr(kc, s.off, ring, kvh) : nullptr;
    const uint16_t* ks_p = KV_I8 ? ink2kv8::sHeadPtr(kc, s.off, kv_heads, ring, kvh) : nullptr;
    const uint8_t* vq = KV_I8 ? ink2kv8::qHeadPtr(vc, s.off, ring, kvh) : nullptr;
    const uint16_t* vs_p = KV_I8 ? ink2kv8::sHeadPtr(vc, s.off, kv_heads, ring, kvh) : nullptr;
    uint8_t* qst = reinterpret_cast<uint8_t*>(smem + kStage);
    uint16_t* sst = reinterpret_cast<uint16_t*>(qst + 2 * 2 * kKeys * kDim);
    constexpr int kQStage = 2 * kKeys * kDim;
    if constexpr (KV_I8) {
        if (n_tiles > 0) {
            ink2kv8::cpRowsI8<kKeys, kThreads>(qst, sst, kq, ks_p, ring, b_lo, k_lo, k_hi);
            ink2kv8::cpRowsI8<kKeys, kThreads>(qst + kKeys * kDim, sst + kKeys, vq, vs_p, ring, b_lo, k_lo, k_hi);
            tf_common::cp_commit();
        }
    } else {
        for (int st = 0; st < kStages - 1; ++st) {
            if (st < n_tiles) loadTile(smem + st * kStage, smem + st * kStage + kTile, k16, v16, head_base, ring,
                                       b_lo + st * kKeys, k_lo, k_hi);
            else tf_common::cp_commit();
        }
    }
    for (int it = 0; it < n_tiles; ++it) {
        const int kt = b_lo + it * kKeys;
        const int s_lo = b_lo + (it / (kSubUse / kKeys)) * kSubUse, s_hi = s_lo + kSubUse - 1;
        if (it % (kSubUse / kKeys) == 0) {
            for (int n = 0; n < 16; ++n) acc[n][0] = acc[n][1] = acc[n][2] = acc[n][3] = 0.0f;
            m[0] = m[1] = -INFINITY;
            l[0] = l[1] = 0.0f;
        }
        const uint16_t* ks;
        const uint16_t* vs;
        if constexpr (KV_I8) {
            tf_common::cp_wait<0>();
            __syncthreads();
            if (it + 1 < n_tiles) {
                const int nxt = (it + 1) & 1, nkt = kt + kKeys;
                ink2kv8::cpRowsI8<kKeys, kThreads>(qst + nxt * kQStage, sst + nxt * (2 * kKeys), kq, ks_p, ring, nkt, k_lo, k_hi);
                ink2kv8::cpRowsI8<kKeys, kThreads>(qst + nxt * kQStage + kKeys * kDim, sst + nxt * (2 * kKeys) + kKeys, vq, vs_p, ring, nkt, k_lo, k_hi);
                tf_common::cp_commit();
            }
            const int cur = it & 1;
            ink2kv8::unpackSwizI8<kKeys, kThreads>(smem, qst + cur * kQStage, sst + cur * (2 * kKeys), kt, k_lo, k_hi);
            ink2kv8::unpackSwizI8<kKeys, kThreads>(smem + kTile, qst + cur * kQStage + kKeys * kDim, sst + cur * (2 * kKeys) + kKeys, kt, k_lo, k_hi);
            __syncthreads();
            ks = smem;
            vs = smem + kTile;
        } else {
            tf_common::cp_wait<kStages - 2>();
            __syncthreads();  // tile `it` is in; every warp is past tile it-1, whose stage the next load takes
            if (it + kStages - 1 < n_tiles) {
                uint16_t* nx = smem + ((it + kStages - 1) % kStages) * kStage;
                loadTile(nx, nx + kTile, k16, v16, head_base, ring, kt + (kStages - 1) * kKeys, k_lo, k_hi);
            } else {
                tf_common::cp_commit();
            }
            ks = smem + (it % kStages) * kStage;
            vs = ks + kTile;
        }
        if (busy && kt <= w_last && (!SLIDING || kt + kKeys - 1 >= w_lo)) {  // a tile outside all of a warp's rows is a no-op
            float sc[8][4];
            for (int j = 0; j < 8; ++j) {
                sc[j][0] = sc[j][1] = sc[j][2] = sc[j][3] = 0.0f;
                for (int k = 0; k < 8; k += 2) {
                    uint32_t b[4];
                    qmm_frag::ldmatrix4(b, tf_common::smem(ks + piece(8 * j + k_row, 2 * k + k_pc)));
                    qmm_frag::mma(sc[j], qa[k][0], qa[k][1], qa[k][2], qa[k][3], b[0], b[1]);
                    qmm_frag::mma(sc[j], qa[k + 1][0], qa[k + 1][1], qa[k + 1][2], qa[k + 1][3], b[2], b[3]);
                }
            }
            float mx[2] = {-INFINITY, -INFINITY};
            if (!SLIDING && full && kt + kKeys - 1 + kExtent <= w_first) {  // every key live, every bias 0
                for (int j = 0; j < 8; ++j) {
                    for (int e = 0; e < 4; ++e) {
                        const int i = e >> 1;
                        sc[j][e] = (sc[j][e] * scale) * kLog2e;
                        mx[i] = fmaxf(mx[i], sc[j][e]);
                    }
                }
            } else if (SLIDING && full && window <= kExtent && kt >= max(0, w_last - window + 1) && kt + kKeys - 1 <= w_first) {
                const uint16_t* tb0 = tab + prow[0] * kExtent;
                const uint16_t* tb1 = tab + prow[1] * kExtent;
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const int kp0 = kt + 8 * j + 2 * t;
                    const float b0 = bf(__ldg(tb0 + (pos[0] - kp0)));
                    const float b1 = bf(__ldg(tb0 + (pos[0] - kp0 - 1)));
                    const float b2 = bf(__ldg(tb1 + (pos[1] - kp0)));
                    const float b3 = bf(__ldg(tb1 + (pos[1] - kp0 - 1)));
                    sc[j][0] = (sc[j][0] * scale + b0) * kLog2e;
                    sc[j][1] = (sc[j][1] * scale + b1) * kLog2e;
                    sc[j][2] = (sc[j][2] * scale + b2) * kLog2e;
                    sc[j][3] = (sc[j][3] * scale + b3) * kLog2e;
                    mx[0] = fmaxf(mx[0], fmaxf(sc[j][0], sc[j][1]));
                    mx[1] = fmaxf(mx[1], fmaxf(sc[j][2], sc[j][3]));
                }
            } else {
                const uint16_t* tb[2] = {tab + prow[0] * kExtent, tab + prow[1] * kExtent};
                for (int j = 0; j < 8; ++j) {
                    for (int e = 0; e < 4; ++e) {
                        const int i = e >> 1;
                        const int kp = kt + 8 * j + 2 * t + (e & 1);
                        const bool live = ok[i] && kp >= lo[i] && kp <= pos[i] && kp >= s_lo && kp <= s_hi;
                        const int d = pos[i] - kp;
                        const float bias = live && d < kExtent ? bf(__ldg(tb[i] + d)) : 0.0f;
                        sc[j][e] = live ? (sc[j][e] * scale + bias) * kLog2e : -INFINITY;
                        mx[i] = fmaxf(mx[i], sc[j][e]);
                    }
                }
            }
            float alpha[2], mu[2];
            for (int i = 0; i < 2; ++i) {
                mx[i] = fmaxf(mx[i], __shfl_xor_sync(0xffffffffu, mx[i], 1));
                mx[i] = fmaxf(mx[i], __shfl_xor_sync(0xffffffffu, mx[i], 2));
                const float mn = fmaxf(m[i], mx[i]);
                mu[i] = mn == -INFINITY ? 0.0f : mn;
                alpha[i] = exp2f(m[i] - mu[i]);
                m[i] = mn;
                l[i] *= alpha[i];
            }
            uint32_t pk[8][2];  // P as the A fragments: pk[j][i] packs keys 8j+2t, +1 of row g + 8i
            for (int j = 0; j < 8; ++j) {
                uint16_t p[4];
                for (int e = 0; e < 4; ++e) {
                    const int i = e >> 1;
                    p[e] = tobf(exp2f(sc[j][e] - mu[i]));
                    l[i] += bf(p[e]);
                }
                pk[j][0] = pack(p[0], p[1]);
                pk[j][1] = pack(p[2], p[3]);
            }
            for (int n = 0; n < 16; ++n) {
                acc[n][0] *= alpha[0];
                acc[n][1] *= alpha[0];
                acc[n][2] *= alpha[1];
                acc[n][3] *= alpha[1];
            }
            for (int u = 0; u < 4; ++u) {
                const uint32_t a0 = pk[2 * u][0], a1 = pk[2 * u][1], a2 = pk[2 * u + 1][0], a3 = pk[2 * u + 1][1];
                for (int n = 0; n < 16; n += 2) {
                    uint32_t b[4];
                    qmm_frag::ldmatrix4t(b, tf_common::smem(vs + piece(16 * u + v_row, n + v_pc)));
                    qmm_frag::mma(acc[n], a0, a1, a2, a3, b[0], b[1]);
                    qmm_frag::mma(acc[n + 1], a0, a1, a2, a3, b[2], b[3]);
                }
            }
        }
        if (busy && (it % (kSubUse / kKeys) == kSubUse / kKeys - 1 || it == n_tiles - 1)) {
            for (int i = 0; i < 2; ++i) {
                l[i] += __shfl_xor_sync(0xffffffffu, l[i], 1);
                l[i] += __shfl_xor_sync(0xffffffffu, l[i], 2);
            }
            for (int i = 0; i < 2; ++i) {
                if (!ok[i] || s_lo > pos[i] || (SLIDING && s_hi < lo[i])) continue;
                float a, b;
                fold(M[i], L[i], m[i], l[i], a, b);
                for (int n = 0; n < 16; ++n) {
                    O[n][2 * i] = scaled(O[n][2 * i], a, acc[n][2 * i], b);
                    O[n][2 * i + 1] = scaled(O[n][2 * i + 1], a, acc[n][2 * i + 1], b);
                }
            }
        }
    }
    for (int i = 0; i < 2; ++i) {
        if (!ok[i] || b_lo > pos[i]) continue;  // the merge reads chunks up to the row's own
        if constexpr (FUSE_OUT) {
            const float sk = bf(__ldg(sink + prow[i])) * kLog2e;
            const float mf = fmaxf(M[i], sk);
            const float a = exp2f(M[i] - mf);
            const float denom = L[i] * a + exp2f(sk - mf);
            const uint16_t* gp = gate + prow[i] * kDim + 2 * t;
            uint16_t* op = out + prow[i] * kDim + 2 * t;
#pragma unroll
            for (int n = 0; n < 16; ++n) {
                const uint32_t g2 = __ldg(reinterpret_cast<const uint32_t*>(gp + 8 * n));
                const float gv0 = bf(static_cast<uint16_t>(g2 & 0xffffu));
                const float gv1 = bf(static_cast<uint16_t>(g2 >> 16));
                const float y0 = O[n][2 * i] * a / denom;
                const float y1 = O[n][2 * i + 1] * a / denom;
                const uint16_t r0 = tobf(y0 * (1.0f / (1.0f + expf(-gv0))));
                const uint16_t r1 = tobf(y1 * (1.0f / (1.0f + expf(-gv1))));
                *reinterpret_cast<uint32_t*>(op + 8 * n) = pack(r0, r1);
            }
        } else {
            const size_t at = SLIDING ? prow[i] : (prow[i] * chunks + (c - c0));
            if (t == 0) part_ml[at] = make_float2(M[i], L[i]);
            float* o = part_o + at * kDim + 2 * t;
            for (int n = 0; n < 16; ++n) *reinterpret_cast<float2*>(o + 8 * n) = make_float2(O[n][2 * i], O[n][2 * i + 1]);
        }
    }
}

}  // namespace ink2p

#include "prompt_attn_fast.cuh"

#define TF_INK2_PROMPT_ARGS                                                                                       \
    const uint16_t *__restrict__ q, const uint16_t *__restrict__ kc, const uint16_t *__restrict__ vc,             \
        const uint16_t *__restrict__ tab, const ink2p::Seg *__restrict__ segs, float *__restrict__ part_o,      \
        float2 *__restrict__ part_ml, int heads, int kv_heads, int ring, int chunk, int c0, int chunks, float scale

// One stream's prompt rows on a global layer with bf16 caches.
extern "C" __global__ void __launch_bounds__(ink2p::kThreads, 1) tf_ink2_attn_prompt(TF_INK2_PROMPT_ARGS) {
    extern __shared__ __align__(16) uint16_t smem[];
    ink2p::promptTile<false, false>(q, kc, vc, tab, segs, part_o, part_ml, nullptr, nullptr, nullptr, heads, kv_heads, ring, 0, chunk, c0, chunks, scale, smem);
}

// Sliding-window prompt rows: 128 pairs share K/V via cp.async + ldmatrix in one folded pass.
extern "C" __global__ void __launch_bounds__(ink2p::kThreads, 1) tf_ink2_attn_prompt_sliding(
    const uint16_t* __restrict__ q, const uint16_t* __restrict__ kc, const uint16_t* __restrict__ vc,
    const uint16_t* __restrict__ tab, const ink2p::Seg* __restrict__ segs, float* __restrict__ part_o,
    float2* __restrict__ part_ml, int heads, int kv_heads, int ring, int window, float scale) {
    extern __shared__ __align__(16) uint16_t smem[];
    ink2p::promptTile<true, false>(q, kc, vc, tab, segs, part_o, part_ml, nullptr, nullptr, nullptr, heads, kv_heads, ring, window, 256, 0, 1, scale, smem);
}

// Single-chunk global prompt attention (4w, 32k, 48 KiB, 0-spill, occ86=2) with fused sink/gate epilogue.
extern "C" __global__ void __launch_bounds__(128, 2) tf_ink2_attn_prompt_fused(
    const uint16_t* __restrict__ q, const uint16_t* __restrict__ kc, const uint16_t* __restrict__ vc,
    const uint16_t* __restrict__ tab, const ink2p::Seg* __restrict__ segs, const uint16_t* __restrict__ sink,
    const uint16_t* __restrict__ gate, uint16_t* __restrict__ out, int heads, int kv_heads, int ring, int chunk,
    float scale) {
    extern __shared__ __align__(16) uint16_t smem[];
    ink2p::promptTileFast<false, false>(q, kc, vc, tab, segs, sink, gate, out, heads, kv_heads, ring, 0, chunk, scale, smem);
}

// Per-head symmetric INT8 global KV variants of prompt attention.
extern "C" __global__ void __launch_bounds__(ink2p::kThreads, 1) tf_ink2_attn_prompt_i8(TF_INK2_PROMPT_ARGS) {
    extern __shared__ __align__(16) uint16_t smem[];
    ink2p::promptTile<false, false, true>(q, kc, vc, tab, segs, part_o, part_ml, nullptr, nullptr, nullptr, heads, kv_heads, ring, 0, chunk, c0, chunks, scale, smem);
}

extern "C" __global__ void __launch_bounds__(128, 2) tf_ink2_attn_prompt_fused_i8(
    const uint16_t* __restrict__ q, const uint16_t* __restrict__ kc, const uint16_t* __restrict__ vc,
    const uint16_t* __restrict__ tab, const ink2p::Seg* __restrict__ segs, const uint16_t* __restrict__ sink,
    const uint16_t* __restrict__ gate, uint16_t* __restrict__ out, int heads, int kv_heads, int ring, int chunk,
    float scale) {
    extern __shared__ __align__(16) uint16_t smem[];
    ink2p::promptTileFast<false, true>(q, kc, vc, tab, segs, sink, gate, out, heads, kv_heads, ring, 0, chunk, scale, smem);
}

// Sliding-window prompt attention (4w, 32k, 48 KiB, 0-spill, occ86=2) with fused sink/gate epilogue.
extern "C" __global__ void __launch_bounds__(128, 2) tf_ink2_attn_prompt_sliding_fused(
    const uint16_t* __restrict__ q, const uint16_t* __restrict__ kc, const uint16_t* __restrict__ vc,
    const uint16_t* __restrict__ tab, const ink2p::Seg* __restrict__ segs, const uint16_t* __restrict__ sink,
    const uint16_t* __restrict__ gate, uint16_t* __restrict__ out, int heads, int kv_heads, int ring, int window,
    float scale) {
    extern __shared__ __align__(16) uint16_t smem[];
    ink2p::promptTileFast<true, false>(q, kc, vc, tab, segs, sink, gate, out, heads, kv_heads, ring, window, 256, scale, smem);
}

#include "prompt_attn_p5.cuh"
#include "prompt_attn_w3.cuh"
