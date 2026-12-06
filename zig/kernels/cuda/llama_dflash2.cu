// Llama/Nanbeige4.3-33B DFlash2 CUDA kernels: RMSNorm, grouped dynamic conv2, QK norm+RoPE, full GQA, top-32, walk.

#include <cuda_bf16.h>
#include <math_constants.h>
#include <stdint.h>

namespace {

constexpr int HD = 128;
constexpr int MAX_G = 8;
constexpr int TOPK = 32;
constexpr int CHUNK_COLS = 4096;

__device__ __forceinline__ float bf(__nv_bfloat16 x) { return __bfloat162float(x); }
__device__ __forceinline__ __nv_bfloat16 tobf(float x) { return __float2bfloat16_rn(x); }

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

// Qwen3 per-head RMSNorm (128-wide) + NeoX rotate-half RoPE using precomputed fp32 inverse frequencies.
__device__ __forceinline__ void head_norm_rope(const __nv_bfloat16* x, const __nv_bfloat16* w, const float* inv,
                                               float eps, int pos, __nv_bfloat16* out, float* red) {
    const int d = threadIdx.x;  // 0..63
    const float a = bf(x[d]), b = bf(x[d + 64]);
    float s = a * a + b * b;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
    if ((d & 31) == 0) red[d >> 5] = s;
    __syncthreads();
    const float rinv = rsqrtf((red[0] + red[1]) / float(HD) + eps);
    __syncthreads();
    const float na = bf(tobf(bf(w[d]) * bf(tobf(a * rinv))));
    const float nb = bf(tobf(bf(w[d + 64]) * bf(tobf(b * rinv))));
    const float ang = float(pos) * inv[d];
    const float c = cosf(ang), sn = sinf(ang);
    out[d] = tobf(na * c - nb * sn);
    out[d + 64] = tobf(nb * c + na * sn);
}

// Order-preserving 64-bit key: higher finite float first, ties to lower token id; 0 = empty/NaN.
__device__ __forceinline__ unsigned long long top_key(float v, int id) {
    if (v != v) return 0ull;
    unsigned u = __float_as_uint(v == 0.f ? 0.f : v);
    u = (u & 0x80000000u) ? ~u : (u | 0x80000000u);
    return ((unsigned long long)u << 32) | (unsigned)(~id);
}

__device__ __forceinline__ int key_id(unsigned long long k) { return (int)(~(unsigned)k); }

// Warp bitonic sort of 32 (key, val_bits) pairs in strictly descending key order.
__device__ __forceinline__ void sort_down_32(unsigned long long& k, unsigned& v, int lane) {
#pragma unroll
    for (int s = 2; s <= 32; s <<= 1) {
#pragma unroll
        for (int j = s >> 1; j > 0; j >>= 1) {
            const unsigned long long ok = __shfl_xor_sync(0xffffffffu, k, j);
            const unsigned ov = __shfl_xor_sync(0xffffffffu, v, j);
            const bool down = (lane & s) == 0, lower = (lane & j) == 0;
            if ((lower == down) ? (ok > k) : (ok < k)) {
                k = ok;
                v = ov;
            }
        }
    }
}

// Exact bitonic top-32 merge: A (already descending) U B (unsorted) -> exact descending top-32 in A.
__device__ __forceinline__ void merge_top32(unsigned long long& ak, unsigned& av, unsigned long long bk,
                                            unsigned bv, int lane) {
    sort_down_32(bk, bv, lane);
    const unsigned long long rk = __shfl_sync(0xffffffffu, bk, 31 - lane);
    const unsigned rv = __shfl_sync(0xffffffffu, bv, 31 - lane);
    if (rk > ak) {
        ak = rk;
        av = rv;
    }
    sort_down_32(ak, av, lane);
}

// Merge two already-descending 32-element warp vectors into exact descending top-32 in A.
__device__ __forceinline__ void merge_sorted32(unsigned long long& ak, unsigned& av, unsigned long long bk,
                                               unsigned bv, int lane) {
    const unsigned long long rk = __shfl_sync(0xffffffffu, bk, 31 - lane);
    const unsigned rv = __shfl_sync(0xffffffffu, bv, 31 - lane);
    if (rk > ak) {
        ak = rk;
        av = rv;
    }
    sort_down_32(ak, av, lane);
}

}  // namespace

// Qwen3 RMSNorm over BF16 rows, with optional BF16 residual add (H = bf16(H + R) when R != nullptr).
extern "C" __global__ void __launch_bounds__(256) ll_df2_rms(__nv_bfloat16* __restrict__ H,
                                                             const __nv_bfloat16* __restrict__ R,
                                                             const __nv_bfloat16* __restrict__ W,
                                                             __nv_bfloat16* __restrict__ out, int D, float eps) {
    __shared__ float red[8];
    const int64_t row = blockIdx.x;
    __nv_bfloat16* h = H + row * D;
    const __nv_bfloat16* r = R ? R + row * D : nullptr;
    __nv_bfloat16* o = out + row * D;
    float s = 0.f;
    for (int c = threadIdx.x; c < D; c += 256) {
        float v = bf(h[c]);
        if (r) {
            const __nv_bfloat16 sum = tobf(v + bf(r[c]));
            h[c] = sum;
            v = bf(sum);
        }
        s += v * v;
    }
    s = warp_sum(s);
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = s;
    __syncthreads();
    if (threadIdx.x == 0) {
        float tot = 0.f;
        for (int i = 0; i < 8; ++i) tot += red[i];
        red[0] = rsqrtf(tot / float(D) + eps);
    }
    __syncthreads();
    const float rinv = red[0];
    for (int c = threadIdx.x; c < D; c += 256) o[c] = tobf(bf(W[c]) * bf(tobf(bf(h[c]) * rinv)));
}

// Two-tap grouped dynamic causal conv over B-row blocks: side 0 prepare (add=0), side 1 finish (add=1 into resid).
extern "C" __global__ void __launch_bounds__(256) ll_df2_conv(const __nv_bfloat16* __restrict__ x,
                                                              const __nv_bfloat16* __restrict__ dyn,
                                                              const __nv_bfloat16* __restrict__ base,
                                                              __nv_bfloat16* __restrict__ out, int B, int D,
                                                              int gs, int side, int add) {
    const int r = blockIdx.x, t = r % B, G = D / gs;
    const __nv_bfloat16* dr = dyn + (int64_t)r * 4 * G + side * 2 * G;
    const __nv_bfloat16* b0 = base + (int64_t)(side * 2) * D;
    const __nv_bfloat16* b1 = b0 + D;
    const int c_end = min((int)(blockIdx.y + 1) * 1024, D);
    for (int c = (int)blockIdx.y * 1024 + threadIdx.x; c < c_end; c += 256) {
        const int g = c / gs;
        float y = (bf(b0[c]) + bf(dr[g])) * bf(x[(int64_t)r * D + c]);
        if (t > 0) y += (bf(b1[c]) + bf(dr[G + g])) * bf(x[(int64_t)(r - 1) * D + c]);
        __nv_bfloat16* o = out + (int64_t)r * D + c;
        *o = add ? tobf(bf(*o) + bf(tobf(y))) : tobf(y);
    }
}

// Normalize + RoPE context K_raw and copy V_raw into [cap, kv_heads, 128] caches at positions p0 + r.
extern "C" __global__ void __launch_bounds__(64) ll_df2_ctx_kv(const __nv_bfloat16* __restrict__ k_raw,
                                                               const __nv_bfloat16* __restrict__ v_raw,
                                                               const __nv_bfloat16* __restrict__ kn,
                                                               const float* __restrict__ inv,
                                                               __nv_bfloat16* __restrict__ k_cache,
                                                               __nv_bfloat16* __restrict__ v_cache, int p0,
                                                               int kv_heads, int cap, int win, float eps) {
    __shared__ float red[2];
    const int r = blockIdx.x, kh = blockIdx.y;
    const int pos = p0 + r;
    const int slot = win > 0 ? (pos % win) : pos;
    if (slot < 0 || slot >= cap) return;
    const int64_t src = ((int64_t)r * kv_heads + kh) * HD;
    const int64_t dst = ((int64_t)slot * kv_heads + kh) * HD;
    head_norm_rope(k_raw + src, kn, inv, eps, pos, k_cache + dst, red);
    v_cache[dst + threadIdx.x] = v_raw[src + threadIdx.x];
    v_cache[dst + threadIdx.x + 64] = v_raw[src + threadIdx.x + 64];
}

// Normalize + RoPE block Q_raw and K_raw at pos[r], and copy V_raw into block KV buffers.
extern "C" __global__ void __launch_bounds__(64) ll_df2_block_qkv(const __nv_bfloat16* __restrict__ q_raw,
                                                                  const __nv_bfloat16* __restrict__ k_raw,
                                                                  const __nv_bfloat16* __restrict__ v_raw,
                                                                  const __nv_bfloat16* __restrict__ qn,
                                                                  const __nv_bfloat16* __restrict__ kn,
                                                                  const float* __restrict__ inv,
                                                                  const int* __restrict__ pos,
                                                                  __nv_bfloat16* __restrict__ q_out,
                                                                  __nv_bfloat16* __restrict__ kb_out,
                                                                  __nv_bfloat16* __restrict__ vb_out,
                                                                  int q_heads, int kv_heads, float eps) {
    __shared__ float red[2];
    const int r = blockIdx.x, h = blockIdx.y;
    if (h < q_heads) {
        const int64_t off = ((int64_t)r * q_heads + h) * HD;
        head_norm_rope(q_raw + off, qn, inv, eps, pos[r], q_out + off, red);
    } else {
        const int kh = h - q_heads;
        const int64_t off = ((int64_t)r * kv_heads + kh) * HD;
        head_norm_rope(k_raw + off, kn, inv, eps, pos[r], kb_out + off, red);
        vb_out[off + threadIdx.x] = v_raw[off + threadIdx.x];
        vb_out[off + threadIdx.x + 64] = v_raw[off + threadIdx.x + 64];
    }
}

// Full bidirectional GQA over context + block split into Z chunks; direct BF16 at Z==1 else fp32 partials.
extern "C" __global__ void __launch_bounds__(256) ll_df2_attn_part(const __nv_bfloat16* __restrict__ Q,
                                                                   const __nv_bfloat16* __restrict__ KB,
                                                                   const __nv_bfloat16* __restrict__ VB,
                                                                   const uint64_t* __restrict__ k_ptrs,
                                                                   const uint64_t* __restrict__ v_ptrs,
                                                                   const int* __restrict__ ctx_lens, int B,
                                                                   int q_heads, int kv_heads, int Z, int win,
                                                                   float scale, __nv_bfloat16* __restrict__ out,
                                                                   float* __restrict__ po, float* __restrict__ pm,
                                                                   float* __restrict__ pl) {
    const int s = blockIdx.x / Z, z = blockIdx.x % Z, kh = blockIdx.y;
    const int j = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if (j >= B) return;
    const int G = q_heads / kv_heads;
    const int r = s * B + j;
    const int ctx_len = ctx_lens[s];
    const int lo = (win > 0 && ctx_len + j + 1 > win) ? (ctx_len + j + 1 - win) : 0;
    const int n_ctx = ctx_len > lo ? (ctx_len - lo) : 0;
    const int total = n_ctx + B;
    const int step = (total + Z - 1) / Z;
    const int k0 = z * step;
    const int k1 = min(total, k0 + step);

    float qv[MAX_G][4], m[MAX_G], l[MAX_G], acc[MAX_G][4];
    for (int g = 0; g < G; ++g) {
        const __nv_bfloat16* qh = Q + ((int64_t)r * q_heads + kh * G + g) * HD + lane * 4;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            qv[g][i] = bf(qh[i]) * scale;
            acc[g][i] = 0.f;
        }
        m[g] = -CUDART_INF_F;
        l[g] = 0.f;
    }

    const __nv_bfloat16* KC = reinterpret_cast<const __nv_bfloat16*>(k_ptrs[s]);
    const __nv_bfloat16* VC = reinterpret_cast<const __nv_bfloat16*>(v_ptrs[s]);
    for (int n = k0; n < k1; ++n) {
        const __nv_bfloat16 *kr, *vr;
        if (n < n_ctx) {
            const int pos = lo + n;
            const int slot = win > 0 ? (pos % win) : pos;
            const int64_t off = ((int64_t)slot * kv_heads + kh) * HD + lane * 4;
            kr = KC + off;
            vr = VC + off;
        } else {
            const int rb = s * B + (n - n_ctx);
            const int64_t off = ((int64_t)rb * kv_heads + kh) * HD + lane * 4;
            kr = KB + off;
            vr = VB + off;
        }
        float kf[4], vf[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            kf[i] = bf(kr[i]);
            vf[i] = bf(vr[i]);
        }
        for (int g = 0; g < G; ++g) {
            float dot = qv[g][0] * kf[0] + qv[g][1] * kf[1] + qv[g][2] * kf[2] + qv[g][3] * kf[3];
            dot = warp_sum(dot);
            const float mn = fmaxf(m[g], dot);
            const float corr = (m[g] == -CUDART_INF_F) ? 0.f : expf(m[g] - mn);
            const float pe = expf(dot - mn);
            l[g] = l[g] * corr + pe;
#pragma unroll
            for (int i = 0; i < 4; ++i) acc[g][i] = acc[g][i] * corr + pe * vf[i];
            m[g] = mn;
        }
    }

    for (int g = 0; g < G; ++g) {
        const int h = kh * G + g;
        if (Z == 1) {
            __nv_bfloat16* oh = out + ((int64_t)r * q_heads + h) * HD + lane * 4;
            const float inv = l[g] > 0.f ? (1.f / l[g]) : 0.f;
#pragma unroll
            for (int i = 0; i < 4; ++i) oh[i] = tobf(acc[g][i] * inv);
        } else {
            const int64_t pidx = ((int64_t)r * q_heads + h) * Z + z;
            float* dst = po + pidx * HD + lane * 4;
#pragma unroll
            for (int i = 0; i < 4; ++i) dst[i] = acc[g][i];
            if (lane == 0) {
                pm[pidx] = m[g];
                pl[pidx] = l[g];
            }
        }
    }
}

// Merge Z attention split partials into BF16 output [rows, q_heads, 128]. Grid: (rows, q_heads), Block: 32.
extern "C" __global__ void __launch_bounds__(32) ll_df2_attn_merge(const float* __restrict__ po,
                                                                   const float* __restrict__ pm,
                                                                   const float* __restrict__ pl, int q_heads,
                                                                   int Z, __nv_bfloat16* __restrict__ out) {
    const int r = blockIdx.x, h = blockIdx.y, lane = threadIdx.x;
    const int64_t base = ((int64_t)r * q_heads + h) * Z;
    float top = -CUDART_INF_F;
    for (int z = 0; z < Z; ++z) top = fmaxf(top, pm[base + z]);
    float acc[4] = {0.f, 0.f, 0.f, 0.f};
    float tot = 0.f;
    for (int z = 0; z < Z; ++z) {
        const float mz = pm[base + z];
        if (mz == -CUDART_INF_F) continue;
        const float w = expf(mz - top);
        tot += pl[base + z] * w;
        const float* src = po + (base + z) * HD + lane * 4;
#pragma unroll
        for (int i = 0; i < 4; ++i) acc[i] += src[i] * w;
    }
    const float inv = tot > 0.f ? (1.f / tot) : 0.f;
    __nv_bfloat16* oh = out + ((int64_t)r * q_heads + h) * HD + lane * 4;
#pragma unroll
    for (int i = 0; i < 4; ++i) oh[i] = tobf(acc[i] * inv);
}

// Qwen3 SwiGLU over separate BF16 gate and up projections: bf16(bf16(silu(g)) * u).
extern "C" __global__ void __launch_bounds__(256) ll_df2_swiglu(const __nv_bfloat16* __restrict__ gate,
                                                                const __nv_bfloat16* __restrict__ up,
                                                                __nv_bfloat16* __restrict__ out, int64_t n) {
    for (int64_t i = blockIdx.x * 256ll + threadIdx.x; i < n; i += gridDim.x * 256ll) {
        const float g = bf(gate[i]);
        const float s = bf(tobf(g / (1.f + expf(-g))));
        out[i] = tobf(s * bf(up[i]));
    }
}

// Exact bitonic-warp top-32 over one 4096-col chunk of BF16 logits, with optional hot-to-full ID remap.
extern "C" __global__ void __launch_bounds__(256) ll_df2_topk32_part(const __nv_bfloat16* __restrict__ logits,
                                                                     int cols, const uint32_t* __restrict__ hot_to_full,
                                                                     float* __restrict__ pv, int* __restrict__ pi) {
    __shared__ unsigned long long sk[8 * TOPK];
    __shared__ unsigned sv[8 * TOPK];
    const int r = blockIdx.x, c0 = blockIdx.y * CHUNK_COLS;
    const int n = min(CHUNK_COLS, cols - c0);
    const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5;
    const __nv_bfloat16* row = logits + (int64_t)r * cols + c0;

    unsigned long long ak = 0ull;
    unsigned av = 0u;
    for (int base = w * 32; base < n; base += 256) {
        const int j = base + lane;
        unsigned long long bk = 0ull;
        unsigned bv = 0u;
        if (j < n) {
            const float x = bf(row[j]);
            const int tok_id = hot_to_full ? (int)hot_to_full[c0 + j] : (c0 + j);
            bk = top_key(x, tok_id);
            bv = __float_as_uint(x);
        }
        merge_top32(ak, av, bk, bv, lane);
    }
    sk[w * TOPK + lane] = ak;
    sv[w * TOPK + lane] = av;
    __syncthreads();
    for (int step = 4; step >= 1; step >>= 1) {
        if (w < step) {
            merge_sorted32(ak, av, sk[(w + step) * TOPK + lane], sv[(w + step) * TOPK + lane], lane);
            sk[w * TOPK + lane] = ak;
            sv[w * TOPK + lane] = av;
        }
        __syncthreads();
    }
    if (w == 0) {
        const int64_t out_at = ((int64_t)r * gridDim.y + blockIdx.y) * TOPK + lane;
        pv[out_at] = ak != 0ull ? __uint_as_float(av) : -CUDART_INF_F;
        pi[out_at] = ak != 0ull ? key_id(ak) : -1;
    }
}

// Merge all chunk top-32s into each row's exact top-32. Grid: (rows, 1), Block: 256 (8 warps).
extern "C" __global__ void __launch_bounds__(256) ll_df2_topk32_merge(const float* __restrict__ pv,
                                                                      const int* __restrict__ pi, int chunks,
                                                                      float* __restrict__ out_v,
                                                                      int* __restrict__ out_i) {
    __shared__ unsigned long long sk[8 * TOPK];
    __shared__ unsigned sv[8 * TOPK];
    const int r = blockIdx.x, tid = threadIdx.x, lane = tid & 31, w = tid >> 5;
    unsigned long long ak = 0ull;
    unsigned av = 0u;
    for (int c = w; c < chunks; c += 8) {
        const int64_t at = ((int64_t)r * chunks + c) * TOPK + lane;
        const int id = pi[at];
        const float val = pv[at];
        const unsigned long long bk = id >= 0 ? top_key(val, id) : 0ull;
        const unsigned bv = id >= 0 ? __float_as_uint(val) : 0u;
        merge_sorted32(ak, av, bk, bv, lane);
    }
    sk[w * TOPK + lane] = ak;
    sv[w * TOPK + lane] = av;
    __syncthreads();
    for (int step = 4; step >= 1; step >>= 1) {
        if (w < step) {
            merge_sorted32(ak, av, sk[(w + step) * TOPK + lane], sv[(w + step) * TOPK + lane], lane);
            sk[w * TOPK + lane] = ak;
            sv[w * TOPK + lane] = av;
        }
        __syncthreads();
    }
    if (w == 0) {
        const int64_t dst = (int64_t)r * TOPK + lane;
        out_v[dst] = ak != 0ull ? __uint_as_float(av) : -CUDART_INF_F;
        out_i[dst] = ak != 0ull ? key_id(ak) : -1;
    }
}

// CandidateSelector greedy walk for top_k <= 32, rank multiple of 32. Grid: (S, 1), Block: 128 (4 warps).
extern "C" __global__ void __launch_bounds__(128) ll_df2_walk32(const float* __restrict__ top_v,
                                                                const int* __restrict__ top_i,
                                                                const __nv_bfloat16* __restrict__ hid,
                                                                const __nv_bfloat16* __restrict__ pred_cb,
                                                                const __nv_bfloat16* __restrict__ succ_cb,
                                                                const int* __restrict__ anchors,
                                                                int* __restrict__ out, int slots, int rank,
                                                                int top_k, int vocab, float out_mult) {
    __shared__ float wsum[4];
    __shared__ float sc[TOPK];
    __shared__ int prev;
    const int s = blockIdx.x, t = threadIdx.x, lane = t & 31, w = t >> 5;
    if (t == 0) prev = anchors[s];
    __syncthreads();
    for (int e = 0; e < slots; ++e) {
        const int row = s * slots + e;
        const int p = prev;
        if (p < 0 || p >= vocab) {
            if (t == 0) {
                prev = -1;
                out[row] = -1;
            }
            __syncthreads();
            continue;
        }
        const __nv_bfloat16* hr = hid + (int64_t)row * rank;
        const __nv_bfloat16* pr = pred_cb + (int64_t)p * rank;
        for (int c = 0; c < top_k; ++c) {
            const int cand = top_i[(int64_t)row * TOPK + c];
            float dot = 0.f;
            if (cand >= 0 && cand < vocab) {
                const __nv_bfloat16* sr = succ_cb + (int64_t)cand * rank;
                for (int k = t; k < rank; k += 128) dot += (bf(pr[k]) * bf(hr[k])) * bf(sr[k]);
            }
            dot = warp_sum(dot);
            if (lane == 0) wsum[w] = dot;
            __syncthreads();
            if (t == 0) {
                const float total = (wsum[0] + wsum[1]) + (wsum[2] + wsum[3]);
                const float v = top_v[(int64_t)row * TOPK + c];
                sc[c] = (cand >= 0 && cand < vocab && v == v) ? (v * out_mult + total) : -CUDART_INF_F;
            }
            __syncthreads();
        }
        if (t == 0) {
            int best = -1;
            float best_sc = -CUDART_INF_F;
            for (int c = 0; c < top_k; ++c) {
                const int cand = top_i[(int64_t)row * TOPK + c];
                if (cand < 0 || cand >= vocab) continue;
                const float v = sc[c];
                if (v == v && (best < 0 || v > best_sc)) {
                    best = c;
                    best_sc = v;
                }
            }
            prev = best >= 0 ? top_i[(int64_t)row * TOPK + best] : -1;
            out[row] = prev;
        }
        __syncthreads();
    }
}
