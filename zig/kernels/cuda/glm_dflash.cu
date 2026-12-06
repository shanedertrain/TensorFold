// DFlash2 drafter kernels (ours, after z-lab/dflash, MIT): taps, norms+rope, convs, SwiGLU, ring and block

#include <cuda_bf16.h>
#include <stdint.h>

#include "common/qmm_frag.cuh"
#include "glm_pdl.cuh"

#ifndef DF_D
#define DF_D 4096
#endif

namespace {
constexpr int D = DF_D;
constexpr int HD = 128;
constexpr int KVH = 8;
constexpr int QH = 32;
constexpr int KVW = KVH * HD;  // 1024
constexpr int WIN = 2048;      // the sliding window (and the ring's slots)
constexpr int BLOCK = 8;
constexpr int GROUP = 16;  // channels sharing one dynamic tap weight
constexpr int GROUPS = D / GROUP;
constexpr int CH = 16;  // key chunks of the chunked attention (df_attn_part: a block a kv head and chunk)

// The end of column block y (1024 columns a block): D when D is not a multiple of 1024, folded away when it is.
__device__ __forceinline__ unsigned colEnd(unsigned y) { return D % 1024 == 0 ? (y + 1) * 1024 : min((y + 1) * 1024, (unsigned)D); }

__device__ __forceinline__ float bf(__nv_bfloat16 x) { return __bfloat162float(x); }
__device__ __forceinline__ __nv_bfloat16 tobf(float x) { return __float2bfloat16_rn(x); }

// The ring of one layer: K then V, [WIN][KVW] each, layers one after another.
__device__ __forceinline__ __nv_bfloat16* ringK(uint64_t base, int layer) {
    return reinterpret_cast<__nv_bfloat16*>(base) + (long long)layer * 2 * WIN * KVW;
}
__device__ __forceinline__ __nv_bfloat16* ringV(uint64_t base, int layer) { return ringK(base, layer) + (long long)WIN * KVW; }

// Qwen3's per-head RMSNorm then rotate-half RoPE of one head (64 threads: dims d and d + 64), in place or to out.
__device__ __forceinline__ void normRope(const __nv_bfloat16* x, const __nv_bfloat16* w, float eps, long long pos, float theta,
                                         __nv_bfloat16* out, float* red) {
    const int d = threadIdx.x;  // 0..63
    const float a = bf(x[d]), b = bf(x[d + 64]);
    float s = a * a + b * b;
    for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
    if ((d & 31) == 0) red[d >> 5] = s;
    __syncthreads();
    const float rinv = rsqrtf((red[0] + red[1]) / HD + eps);
    __syncthreads();
    const float na = bf(tobf(bf(w[d]) * bf(tobf(a * rinv))));
    const float nb = bf(tobf(bf(w[d + 64]) * bf(tobf(b * rinv))));
    const float inv = powf(theta, -(float)(2 * d) / HD);
    const float ang = (float)pos * inv;
    const float c = cosf(ang), sn = sinf(ang);
    out[d] = tobf(na * c - nb * sn);
    out[d + 64] = tobf(nb * c + na * sn);
}
}  // namespace

// A target layer's residual, its 4 streams' mean (mode 1: stream 0), into column block slot.
extern "C" __global__ void df_tap(const __nv_bfloat16* __restrict__ x, __nv_bfloat16* __restrict__ out, int slot, int mode) {
    glm_pdl::enter();
    const int r = blockIdx.x;
    const __nv_bfloat16* xr = x + (long long)r * 4 * D;
    __nv_bfloat16* o = out + (long long)r * 5 * D + (long long)slot * D;
    for (int d = blockIdx.y * 1024 + threadIdx.x; d < colEnd(blockIdx.y); d += blockDim.x) {
        if (mode == 1) {
            o[d] = xr[d];
            continue;
        }
        const float a = ((bf(xr[d]) + bf(xr[D + d])) + bf(xr[2 * D + d])) + bf(xr[3 * D + d]);
        o[d] = tobf(a / 4.0f);
    }
}

// The block's queries (fused qkv, stride ldq) normed and rotated at pos[r] into q, keys into kb, values into vb.
extern "C" __global__ void df_block_qkv(const __nv_bfloat16* __restrict__ qkv, int ldq, const __nv_bfloat16* __restrict__ qn,
                                        const __nv_bfloat16* __restrict__ kn, const int* __restrict__ pos, float eps, float theta,
                                        __nv_bfloat16* __restrict__ q, __nv_bfloat16* __restrict__ kb, __nv_bfloat16* __restrict__ vb) {
    glm_pdl::enter();
    __shared__ float red[2];
    const int r = blockIdx.x, h = blockIdx.y;
    const __nv_bfloat16* row = qkv + (long long)r * ldq;
    if (h < QH) {
        normRope(row + h * HD, qn, eps, pos[r], theta, q + (long long)r * QH * HD + h * HD, red);
    } else {
        const int kh = h - QH;
        normRope(row + QH * HD + kh * HD, kn, eps, pos[r], theta, kb + (long long)r * KVW + kh * HD, red);
        const __nv_bfloat16* v = row + QH * HD + KVW + kh * HD;
        __nv_bfloat16* vo = vb + (long long)r * KVW + kh * HD;
        vo[threadIdx.x] = v[threadIdx.x];
        vo[threadIdx.x + 64] = v[threadIdx.x + 64];
    }
}

// Context rows' keys and values (k | v) normed, rotated at pos[r], into rings[r] at slot pos % WIN of layer.
extern "C" __global__ void df_ctx_kv(const __nv_bfloat16* __restrict__ kv, const __nv_bfloat16* __restrict__ kn,
                                     const long long* __restrict__ pos, const uint64_t* __restrict__ rings, int layer, float eps,
                                     float theta) {
    glm_pdl::enter();
    __shared__ float red[2];
    const int r = blockIdx.x, kh = blockIdx.y;
    const long long p = pos[r];
    const int slot = (int)(p % WIN);
    const __nv_bfloat16* row = kv + (long long)r * 2 * KVW;
    normRope(row + kh * HD, kn, eps, p, theta, ringK(rings[r], layer) + (long long)slot * KVW + kh * HD, red);
    __nv_bfloat16* vo = ringV(rings[r], layer) + (long long)slot * KVW + kh * HD;
    vo[threadIdx.x] = row[KVW + kh * HD + threadIdx.x];
    vo[threadIdx.x + 64] = row[KVW + kh * HD + threadIdx.x + 64];
}

// Two-tap dynamic causal conv over a block: y[t] = sum_o (base[o] + dyn[t][o][c / 16]) * z[t - o]; add or store.
extern "C" __global__ void df_conv(const __nv_bfloat16* __restrict__ z, const __nv_bfloat16* __restrict__ dyn, int which,
                                   const __nv_bfloat16* __restrict__ base, __nv_bfloat16* __restrict__ out, int add) {
    glm_pdl::enter();
    const int r = blockIdx.x, t = r % BLOCK;
    const __nv_bfloat16* dr = dyn + (long long)r * 4 * GROUPS + which * 2 * GROUPS;
    for (int c = blockIdx.y * 1024 + threadIdx.x; c < colEnd(blockIdx.y); c += blockDim.x) {
        const int g = c / GROUP;
        float y = (bf(base[c]) + bf(dr[g])) * bf(z[(long long)r * D + c]);
        if (t > 0) y += (bf(base[D + c]) + bf(dr[GROUPS + g])) * bf(z[(long long)(r - 1) * D + c]);
        __nv_bfloat16* o = out + (long long)r * D + c;
        *o = add ? tobf(bf(*o) + bf(tobf(y))) : tobf(y);
    }
}

// SwiGLU over [gate | up] rows (width F each): bf16(bf16(silu(g)) * u). grid (R, ceil(F / 1024)), 256 threads.
extern "C" __global__ void df_swiglu(const __nv_bfloat16* __restrict__ gu, __nv_bfloat16* __restrict__ out, int F) {
    glm_pdl::enter();
    const int r = blockIdx.x;
    const __nv_bfloat16* g = gu + (long long)r * 2 * F;
    for (int c = blockIdx.y * 1024 + threadIdx.x; c < (blockIdx.y + 1) * 1024 && c < F; c += blockDim.x) {
        const float x = bf(g[c]);
        const float s = bf(tobf(x / (1.0f + expf(-x))));
        out[(long long)r * F + c] = tobf(s * bf(g[F + c]));
    }
}

// Each block's 8 rows attend to their ring's window (max(from, p - 2047) .. start - 1) and all 8 block keys.
extern "C" __global__ void __launch_bounds__(256) df_attn(const __nv_bfloat16* q, const __nv_bfloat16* kb,
                                                          const __nv_bfloat16* vb, const uint64_t* rings,
                                                          const long long* starts, const long long* froms,
                                                          int layer, float scale, __nv_bfloat16* __restrict__ o) {
    glm_pdl::enter();
    const int s = blockIdx.x, kh = blockIdx.y;
    const int j = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int r = s * BLOCK + j;
    const long long start = starts[s], p = start + j;
    long long lo = p - (WIN - 1);
    if (lo < froms[s]) lo = froms[s];
    if (lo < 0) lo = 0;
    float qv[4][4], m[4], l[4], acc[4][4];
    for (int h = 0; h < 4; ++h) {
        const __nv_bfloat16* qh = q + (long long)r * QH * HD + (kh * 4 + h) * HD + lane * 4;
        for (int i = 0; i < 4; ++i) qv[h][i] = bf(qh[i]) * scale;
        m[h] = -INFINITY;
        l[h] = 0.f;
        for (int i = 0; i < 4; ++i) acc[h][i] = 0.f;
    }
    const __nv_bfloat16* K = ringK(rings[s], layer);
    const __nv_bfloat16* V = ringV(rings[s], layer);
    const long long n_ctx = start > lo ? start - lo : 0;
    for (long long n = 0; n < n_ctx + BLOCK; ++n) {
        const __nv_bfloat16 *kr, *vr;
        if (n < n_ctx) {
            const int slot = (int)((lo + n) % WIN);
            kr = K + (long long)slot * KVW + kh * HD + lane * 4;
            vr = V + (long long)slot * KVW + kh * HD + lane * 4;
        } else {
            const long long rb = (long long)s * BLOCK + (n - n_ctx);
            kr = kb + rb * KVW + kh * HD + lane * 4;
            vr = vb + rb * KVW + kh * HD + lane * 4;
        }
        float kf[4], vf[4];
        for (int i = 0; i < 4; ++i) {
            kf[i] = bf(kr[i]);
            vf[i] = bf(vr[i]);
        }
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
    for (int h = 0; h < 4; ++h) {
        __nv_bfloat16* oh = o + (long long)r * QH * HD + (kh * 4 + h) * HD + lane * 4;
        const float inv = 1.0f / l[h];
        for (int i = 0; i < 4; ++i) oh[i] = tobf(acc[h][i] * inv);
    }
}

#include "glm_dflash_attn.cuh"

// x += y (bf16 rows of D). grid (R, D / 1024), 256 threads.
extern "C" __global__ void df_add(__nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ y) {
    glm_pdl::enter();
    const long long r = blockIdx.x;
    for (int c = blockIdx.y * 1024 + threadIdx.x; c < colEnd(blockIdx.y); c += blockDim.x)
        x[r * D + c] = tobf(bf(x[r * D + c]) + bf(y[r * D + c]));
}

// The split down's fp32 partials g[world][R][D] summed in rank order into bf16 out[R][D] (grid (R, D / 1024)).
extern "C" __global__ void df_sumn(const float* __restrict__ g, __nv_bfloat16* __restrict__ out, int R, int world) {
    glm_pdl::enter();
    const long long r = blockIdx.x;
    for (int c = blockIdx.y * 1024 + threadIdx.x; c < colEnd(blockIdx.y); c += blockDim.x) {
        const long long i = r * D + c;
        float s = g[i];
        for (int k = 1; k < world; ++k) s += g[(long long)k * R * D + i];
        out[i] = tobf(s);
    }
}

// A rank's 16 largest logits a head row as global ids and fp32 values: per-chunk part, then merge; ties keep low id.
namespace {
constexpr int CHUNK_COLS = 4096;
constexpr int TOP = 16;

__device__ __forceinline__ bool better(float a, int ia, float b, int ib) { return a > b || (a == b && ia < ib); }

// The block's best (value, index) of sv/si [n] (256 threads), the winner's slot cleared to -inf.
__device__ void takeBest(float* sv, int* si, int n, float* rv, int* ri, float* outv, int* outi) {
    float bv = -INFINITY;
    int bi = 0x7fffffff, bs = -1;
    for (int j = threadIdx.x; j < n; j += blockDim.x)
        if (better(sv[j], si[j], bv, bi)) { bv = sv[j]; bi = si[j]; bs = j; }
    for (int o = 16; o > 0; o >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
        const int oi = __shfl_xor_sync(0xffffffffu, bi, o), os = __shfl_xor_sync(0xffffffffu, bs, o);
        if (better(ov, oi, bv, bi)) { bv = ov; bi = oi; bs = os; }
    }
    const int w = threadIdx.x >> 5;
    if ((threadIdx.x & 31) == 0) { rv[w] = bv; ri[w] = bi; ri[8 + w] = bs; }
    __syncthreads();
    if (threadIdx.x == 0) {
        int best = 0;
        for (int k = 1; k < (int)(blockDim.x >> 5); ++k)
            if (better(rv[k], ri[k], rv[best], ri[best])) best = k;
        *outv = rv[best];
        *outi = ri[best];
        if (ri[8 + best] >= 0) sv[ri[8 + best]] = -INFINITY;
    }
    __syncthreads();
}

// A taken value's order key: better()'s order (value down, then id up) as one unsigned compare.
__device__ __forceinline__ unsigned long long topKey(float v, int id) {
    unsigned u = __float_as_uint(v == 0.f ? 0.f : v);
    u = (u & 0x80000000u) ? ~u : (u | 0x80000000u);
    return ((unsigned long long)u << 32) | (unsigned)~id;
}

__device__ __forceinline__ int keyId(unsigned long long k) { return (int)~(unsigned)k; }

// The warp's 32 keys in descending order (bitonic, by shuffles), a value's bits carried with each.
__device__ __forceinline__ void sortDown32(unsigned long long& k, unsigned& v, int lane) {
    for (int s = 2; s <= 32; s <<= 1)
        for (int j = s >> 1; j > 0; j >>= 1) {
            const unsigned long long ok = __shfl_xor_sync(0xffffffffu, k, j);
            const unsigned ov = __shfl_xor_sync(0xffffffffu, v, j);
            const bool down = (lane & s) == 0, lower = (lane & j) == 0;
            if ((lower == down) ? ok > k : ok < k) {
                k = ok;
                v = ov;
            }
        }
}
}  // namespace

// The chunk's 16 best (value, id) in takeBest's order using per-warp bitonic sort + rank-15 threshold.
extern "C" __global__ void __launch_bounds__(256) df_top16_part(const __nv_bfloat16* __restrict__ logits, int cols, int offset,
                                                                float* __restrict__ pv, int* __restrict__ pi) {
    glm_pdl::enter();
    constexpr int PER = CHUNK_COLS / 256, NW = 8, CAP = 256;
    __shared__ unsigned long long wk[NW * TOP];
    __shared__ unsigned long long ck[CAP];
    __shared__ unsigned cv[CAP];
    __shared__ unsigned long long tau;
    __shared__ int count;
    __shared__ int low[NW];
    const int r = blockIdx.x, c0 = blockIdx.y * CHUNK_COLS;
    const int n = min(CHUNK_COLS, cols - c0);
    const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5;
    if (tid == 0) {
        tau = 0;
        count = 0;
    }
    const __nv_bfloat16* row = logits + (long long)r * cols + c0;
    unsigned long long k[PER];
    unsigned vb[PER];
    int mn = 0x7fffffff;
#pragma unroll
    for (int i = 0; i < PER; ++i) {
        const int j = i * 256 + tid;
        k[i] = 0;
        vb[i] = 0;
        if (j < n) {
            const float x = bf(row[j]);
            const int id = offset + c0 + j;
            if (x == x) mn = min(mn, id);
            if (x == x && x > -INFINITY) {
                k[i] = topKey(x, id);
                vb[i] = __float_as_uint(x);
            }
        }
    }
    unsigned long long tb = 0;
#pragma unroll
    for (int i = 0; i < PER; ++i) tb = max(tb, k[i]);
    unsigned none = 0;
    sortDown32(tb, none, lane);
    if (lane < TOP) wk[w * TOP + lane] = tb;
    for (int o = 16; o > 0; o >>= 1) mn = min(mn, __shfl_xor_sync(0xffffffffu, mn, o));
    if (lane == 0) low[w] = mn;
    __syncthreads();
    if (tid < NW * TOP) {
        const unsigned long long me = wk[tid];
        if (me != 0) {
            const int mine = tid / TOP;
            int rank = tid % TOP;
            for (int o = 0; o < NW; ++o) {
                if (o == mine) continue;
                const unsigned long long* l = wk + o * TOP;
                int lo = 0, hi = TOP;
                while (lo < hi) {
                    const int mid = (lo + hi) >> 1;
                    if (l[mid] > me) lo = mid + 1;
                    else hi = mid;
                }
                rank += lo;
            }
            if (rank == TOP - 1) tau = me;
        }
    }
    __syncthreads();
    const unsigned long long t = tau;
#pragma unroll
    for (int i = 0; i < PER; ++i)
        if (k[i] != 0 && k[i] >= t) {
            const int at = atomicAdd(&count, 1);
            ck[at] = k[i];
            cv[at] = vb[i];
        }
    __syncthreads();
    if (w != 0) return;
    const int C = count;
    int lw = low[0];
    for (int o = 1; o < NW; ++o) lw = min(lw, low[o]);
    const long long base = ((long long)r * gridDim.y + blockIdx.y) * TOP;
    if (C <= 32) {
        unsigned long long key = lane < C ? ck[lane] : 0;
        unsigned v = lane < C ? cv[lane] : 0;
        sortDown32(key, v, lane);
        if (lane < TOP) {
            pv[base + lane] = key != 0 ? __uint_as_float(v) : -INFINITY;
            pi[base + lane] = key != 0 ? keyId(key) : lw;
        }
        return;
    }
    for (int s = 0; s < TOP; ++s) {
        unsigned long long best = 0;
        int at = -1;
        for (int i = lane; i < C; i += 32)
            if (ck[i] > best) {
                best = ck[i];
                at = i;
            }
        unsigned long long m = best;
        for (int o = 16; o > 0; o >>= 1) m = max(m, __shfl_xor_sync(0xffffffffu, m, o));
        if (m != 0 && best == m) {
            pv[base + s] = __uint_as_float(cv[at]);
            pi[base + s] = keyId(m);
            ck[at] = 0;
        }
        if (m == 0 && lane == 0) {
            pv[base + s] = -INFINITY;
            pi[base + s] = lw;
        }
        __syncwarp();
    }
}

extern "C" __global__ void __launch_bounds__(256) df_top16_merge(const float* __restrict__ pv, const int* __restrict__ pi, int chunks,
                                                                 int* __restrict__ out) {
    glm_pdl::enter();
    __shared__ float sv[64 * TOP];
    __shared__ int si[64 * TOP];
    __shared__ float rv[8];
    __shared__ int ri[16];
    __shared__ float ov[TOP];
    __shared__ int oi[TOP];
    const int r = blockIdx.x, n = chunks * TOP;
    for (int j = threadIdx.x; j < n; j += blockDim.x) {
        sv[j] = pv[(long long)r * n + j];
        si[j] = pi[(long long)r * n + j];
    }
    __syncthreads();
    for (int t = 0; t < TOP; ++t) takeBest(sv, si, n, rv, ri, ov + t, oi + t);
    if (threadIdx.x < TOP) {
        out[r * 2 * TOP + threadIdx.x] = oi[threadIdx.x];
        out[r * 2 * TOP + TOP + threadIdx.x] = __float_as_int(ov[threadIdx.x]);
    }
}

// A row's sums over each 64-column group (qmm's xs for a 4-bit linear's input), fp32 [rows][k / 64].
extern "C" __global__ void df_gsum(const __nv_bfloat16* __restrict__ x, int ldx, int k, float* __restrict__ xs) {
    glm_pdl::enter();
    const int r = blockIdx.x, groups = k / 64;
    const __nv_bfloat16* xr = x + (long long)r * ldx;
    for (int g = threadIdx.x; g < groups; g += blockDim.x) {
        float s = 0.f;
        for (int i = 0; i < 64; ++i) s += bf(xr[g * 64 + i]);
        xs[(long long)r * groups + g] = s;
    }
}

// Qwen3's RMSNorm of one row of D: bf16(w * bf16(xr / rms)) into orow; with xs, each 32 outputs' fp32 sum.
__device__ __forceinline__ void rmsnormRow(const __nv_bfloat16* __restrict__ xr, const __nv_bfloat16* __restrict__ w,
                                           __nv_bfloat16* __restrict__ orow, float* __restrict__ xs_row, float eps) {
    constexpr int NITER = (D + 255) / 256;
    __shared__ float red[8];
    __shared__ float total;
    float xv[NITER];
    float s = 0.f;
#pragma unroll
    for (int k = 0; k < NITER; ++k) {
        const int c = threadIdx.x + k * 256;
        if (c < D) { const float v = bf(xr[c]); xv[k] = v; s += v * v; }
    }
    for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = s;
    __syncthreads();
    if (threadIdx.x == 0) {
        float t = 0.f;
        for (int k = 0; k < 8; ++k) t += red[k];
        total = t;
    }
    __syncthreads();
    const float rinv = rsqrtf(total / D + eps);
#pragma unroll
    for (int k = 0; k < NITER; ++k) {
        const int c = threadIdx.x + k * 256;
        if (c < D) orow[c] = tobf(bf(w[c]) * bf(tobf(xv[k] * rinv)));
    }
    if (xs_row == nullptr) return;
    __syncthreads();
    for (int g = threadIdx.x; g < D / 32; g += blockDim.x) {
        float a = 0.f;
        for (int i = 0; i < 32; ++i) a += bf(orow[g * 32 + i]);
        xs_row[g] = a;
    }
}

// Qwen3's RMSNorm of rows of D (x ldx apart) with a bf16 weight; one block of 256 threads a row.
extern "C" __global__ void __launch_bounds__(256) df_rmsnorm(const __nv_bfloat16* __restrict__ x, long long ldx,
                                                             const __nv_bfloat16* __restrict__ w, __nv_bfloat16* __restrict__ out,
                                                             float* __restrict__ xs, float eps) {
    glm_pdl::enter();
    const long long r = blockIdx.x;
    rmsnormRow(x + r * ldx, w, out + r * D, xs != nullptr ? xs + r * (D / 32) : nullptr, eps);
}

// Compacting RMSNorm for DFlash2 prediction slots t = 1..BLOCK-1, skipping anchor slot 0.
extern "C" __global__ void __launch_bounds__(256) df_rmsnorm_pred(const __nv_bfloat16* __restrict__ x, long long ldx,
                                                                  const __nv_bfloat16* __restrict__ w, __nv_bfloat16* __restrict__ out,
                                                                  float* __restrict__ xs, float eps) {
    glm_pdl::enter();
    const long long r = blockIdx.x;
    const long long sr = (r / (BLOCK - 1)) * BLOCK + (r % (BLOCK - 1)) + 1;
    rmsnormRow(x + sr * ldx, w, out + r * D, xs != nullptr ? xs + r * (D / 32) : nullptr, eps);
}

// Compacting RMSNorm for variable-K DFlash2 prediction slots t = 1..P (1 <= P <= BLOCK-1), skipping anchor slot 0.
extern "C" __global__ void __launch_bounds__(256) df_rmsnorm_pred_k(const __nv_bfloat16* __restrict__ x, long long ldx,
                                                                    const __nv_bfloat16* __restrict__ w, __nv_bfloat16* __restrict__ out,
                                                                    float* __restrict__ xs, float eps, int P) {
    glm_pdl::enter();
    const long long r = blockIdx.x;
    const long long sr = (r / P) * BLOCK + (r % P) + 1;
    rmsnormRow(x + sr * ldx, w, out + r * D, xs != nullptr ? xs + r * (D / 32) : nullptr, eps);
}

// Stream 0 of rows [rows][4][D] into out [rows][D].
extern "C" __global__ void df_stream0(const __nv_bfloat16* __restrict__ x, __nv_bfloat16* __restrict__ out) {
    glm_pdl::enter();
    const long long r = blockIdx.x;
    for (int c = blockIdx.y * 1024 + threadIdx.x; c < colEnd(blockIdx.y); c += blockDim.x) out[r * D + c] = x[r * 4 * D + c];
}

#include "glm_dflash_p5.cuh"
