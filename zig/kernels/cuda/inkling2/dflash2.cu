// Inkling 2 Mini DFlash 2 drafter CUDA kernels (incoai/Inkling-2-Mini-DFlash2, Qwen3 + dynamic conv + selector).
#include <cmath>
#include <cstdint>
#include <cuda_bf16.h>
#include <math_constants.h>

namespace ink2_df2 {

constexpr int kQH = 32;
constexpr int kKVH = 8;
constexpr int kG = 4;
constexpr int kD = 128;
constexpr int kChunk = 128;
constexpr int kPart = 132;
constexpr int kTopK = 16;

struct StreamDesc {
    const uint16_t* k_ring[5];
    const uint16_t* v_ring[5];
    uint32_t anchor;
    uint32_t from;
    uint32_t lo;
    uint32_t retained;
};

__device__ __forceinline__ float bf(uint16_t u) {
    return __uint_as_float(static_cast<uint32_t>(u) << 16);
}

__device__ __forceinline__ uint16_t tobf(float f) {
    return __bfloat16_as_ushort(__float2bfloat16_rn(f));
}

__device__ __forceinline__ float bfr(float f) { return bf(tobf(f)); }

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}

__device__ __forceinline__ float block_sum_256(float v, float* sh) {
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
    v = warp_sum(v);
    if (lane == 0) sh[w] = v;
    __syncthreads();
    float tot = 0.0f;
#pragma unroll
    for (int s = 0; s < 8; ++s) tot += sh[s];
    return tot;
}

__device__ __forceinline__ void head_norm_rope(const uint16_t* src, const uint16_t* w, uint32_t pos, float eps,
                                               float theta, uint16_t* dst, float* nrm, int lane) {
    float v[4];
    float sum = 0.0f;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        v[j] = bf(src[lane + 32 * j]);
        sum = fmaf(v[j], v[j], sum);
    }
    const float inv = rsqrtf(warp_sum(sum) / 128.0f + eps);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int d = lane + 32 * j;
        nrm[d] = bfr(bf(w[d]) * bfr(v[j] * inv));
    }
    __syncwarp();
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int d = lane + 32 * j;
        const int i = d & 63;
        const float angle = static_cast<float>(pos) * (1.0f / powf(theta, static_cast<float>(2 * i) / 128.0f));
        const float c = bfr(cosf(angle));
        const float s = bfr(sinf(angle));
        const float rot = d < 64 ? -nrm[d + 64] : nrm[d - 64];
        dst[d] = tobf(bfr(nrm[d] * c) + bfr(rot * s));
    }
}

__device__ __forceinline__ bool beats(float va, uint32_t ia, float vb, uint32_t ib) {
    return va > vb || (va == vb && ia < ib);
}

}  // namespace ink2_df2

// Copy one BF16 [rows, H] target hidden state into channel `channel` of BF16 [rows, 4, H] taps.
extern "C" __global__ void __launch_bounds__(256) tf_ink2_df2_mini_tap(
    const uint16_t* __restrict__ src, uint16_t* __restrict__ dst, int rows, int channel, int H) {
    const int row = blockIdx.x;
    if (row >= rows) return;
    const uint16_t* s = src + static_cast<size_t>(row) * H;
    uint16_t* d = dst + (static_cast<size_t>(row) * 4 + channel) * H;
    for (int c = threadIdx.x; c < H; c += blockDim.x) d[c] = s[c];
}

// Widen BF16 [count] to FP32 [count].
extern "C" __global__ void __launch_bounds__(256) tf_ink2_df2_widen_bf16(
    const uint16_t* __restrict__ src, float* __restrict__ dst, int count) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) dst[i] = ink2_df2::bf(src[i]);
}

// Qwen3 RMSNorm over FP32 residual rows, with optional BF16-rounded residual addition into R.
extern "C" __global__ void __launch_bounds__(256) tf_ink2_df2_norm(
    float* __restrict__ R, const uint16_t* __restrict__ X, const uint16_t* __restrict__ w,
    uint16_t* __restrict__ out, int rows, int width, float eps, int add) {
    using namespace ink2_df2;
    const int row = blockIdx.x, t = threadIdx.x;
    if (row >= rows) return;
    __shared__ float sh[8];
    float* r = R + static_cast<size_t>(row) * width;
    const uint16_t* x = X + static_cast<size_t>(row) * width;
    float sum = 0.0f;
    for (int i = t; i < width; i += 256) {
        float v = r[i];
        if (add) {
            v = bfr(v + bf(x[i]));
            r[i] = v;
        }
        sum = fmaf(v, v, sum);
    }
    const float inv = rsqrtf(block_sum_256(sum, sh) / static_cast<float>(width) + eps);
    uint16_t* y = out + static_cast<size_t>(row) * width;
    for (int i = t; i < width; i += 256) y[i] = tobf(bf(w[i]) * bfr(r[i] * inv));
}

// Qwen3 RMSNorm over BF16 rows (fc output into hidden_norm).
extern "C" __global__ void __launch_bounds__(256) tf_ink2_df2_norm16(
    const uint16_t* __restrict__ X, const uint16_t* __restrict__ w, uint16_t* __restrict__ out,
    int rows, int width, float eps) {
    using namespace ink2_df2;
    const int row = blockIdx.x, t = threadIdx.x;
    if (row >= rows) return;
    __shared__ float sh[8];
    const uint16_t* x = X + static_cast<size_t>(row) * width;
    float sum = 0.0f;
    for (int i = t; i < width; i += 256) {
        const float v = bf(x[i]);
        sum = fmaf(v, v, sum);
    }
    const float inv = rsqrtf(block_sum_256(sum, sh) / static_cast<float>(width) + eps);
    uint16_t* y = out + static_cast<size_t>(row) * width;
    for (int i = t; i < width; i += 256) y[i] = tobf(bf(w[i]) * bfr(bf(x[i]) * inv));
}

// Two-tap grouped dynamic block convolution: side 0 prepare, side 1 finish.
extern "C" __global__ void __launch_bounds__(256) tf_ink2_df2_conv(
    const uint16_t* __restrict__ X, const uint16_t* __restrict__ D, const uint16_t* __restrict__ base,
    uint16_t* __restrict__ Y, int rows, int width, int block, int groups, int side) {
    using namespace ink2_df2;
    const int ch = blockIdx.x * blockDim.x + threadIdx.x;
    const int r = blockIdx.y;
    if (ch >= width || r >= rows) return;
    const int g = ch / (width / groups);
    const uint16_t* d = D + static_cast<size_t>(r) * 4 * groups + side * 2 * groups;
    const float c0 = bfr(bf(base[(side * 2) * width + ch]) + bf(d[g]));
    const float c1 = bfr(bf(base[(side * 2 + 1) * width + ch]) + bf(d[groups + g]));
    float y = bfr(c0 * bf(X[static_cast<size_t>(r) * width + ch]));
    if (r % block >= 1) y = bfr(y + bfr(c1 * bf(X[static_cast<size_t>(r - 1) * width + ch])));
    Y[static_cast<size_t>(r) * width + ch] = tobf(y);
}

// Normalize and rotate context keys from fused KV_raw [rows, 2048] into K_ring, copying V into V_ring.
extern "C" __global__ void __launch_bounds__(32) tf_ink2_df2_ctx_kv(
    const uint16_t* __restrict__ KV_raw, const uint16_t* __restrict__ kw,
    uint16_t* __restrict__ K_ring, uint16_t* __restrict__ V_ring,
    int rows, uint32_t pos0, uint32_t ring, float eps, float theta) {
    using namespace ink2_df2;
    __shared__ float nrm[kD];
    const int head = blockIdx.x, row = blockIdx.y, lane = threadIdx.x;
    if (head >= kKVH || row >= rows) return;
    const uint32_t pos = pos0 + static_cast<uint32_t>(row);
    const size_t slot = pos % ring;
    const uint16_t* rbase = KV_raw + static_cast<size_t>(row) * (2 * kKVH * kD);
    const uint16_t* ks = rbase + head * kD;
    uint16_t* kd = K_ring + (slot * kKVH + head) * kD;
    head_norm_rope(ks, kw, pos, eps, theta, kd, nrm, lane);
    const uint16_t* vs = rbase + (kKVH + head) * kD;
    uint16_t* vd = V_ring + (slot * kKVH + head) * kD;
#pragma unroll
    for (int j = 0; j < 4; ++j) vd[lane + 32 * j] = vs[lane + 32 * j];
}

// Normalize and rotate block Q (32 heads) and K (8 heads) from fused QKV_raw [rows, 6144], copying V (8 heads).
extern "C" __global__ void __launch_bounds__(32) tf_ink2_df2_block_qkv(
    const uint16_t* __restrict__ QKV_raw, const uint16_t* __restrict__ qw, const uint16_t* __restrict__ kw,
    const uint32_t* __restrict__ pos0_arr, uint16_t* __restrict__ Q, uint16_t* __restrict__ KB,
    uint16_t* __restrict__ VB, int rows, int block, float eps, float theta) {
    using namespace ink2_df2;
    __shared__ float nrm[kD];
    const int unit = blockIdx.x, row = blockIdx.y, lane = threadIdx.x;
    if (unit >= kQH + kKVH || row >= rows) return;
    const int s = row / block, b = row % block;
    const uint32_t pos = pos0_arr[s] + static_cast<uint32_t>(b);
    const uint16_t* rbase = QKV_raw + static_cast<size_t>(row) * ((kQH + 2 * kKVH) * kD);
    if (unit < kQH) {
        const size_t out_off = (static_cast<size_t>(row) * kQH + unit) * kD;
        head_norm_rope(rbase + unit * kD, qw, pos, eps, theta, Q + out_off, nrm, lane);
        return;
    }
    const int head = unit - kQH;
    const size_t out_off = (static_cast<size_t>(row) * kKVH + head) * kD;
    head_norm_rope(rbase + (kQH + head) * kD, kw, pos, eps, theta, KB + out_off, nrm, lane);
    const uint16_t* vs = rbase + (kQH + kKVH + head) * kD;
    uint16_t* vd = VB + out_off;
#pragma unroll
    for (int j = 0; j < 4; ++j) vd[lane + 32 * j] = vs[lane + 32 * j];
}

// Multi-stream sliding-window bidirectional GQA 4:1 attention over per-stream context rings + block keys.
extern "C" __global__ void __launch_bounds__(32) tf_ink2_df2_attend(
    const uint16_t* __restrict__ Q, const uint16_t* __restrict__ KB, const uint16_t* __restrict__ VB,
    const ink2_df2::StreamDesc* __restrict__ streams, float* __restrict__ part,
    int layer, int rows, int block, uint32_t window, uint32_t ring, int part_chunks, float scale) {
    using namespace ink2_df2;
    const int kh = blockIdx.x, row = blockIdx.y, chunk = blockIdx.z, lane = threadIdx.x;
    if (kh >= kKVH || row >= rows) return;
    const int s = row / block, b = row % block;
    const StreamDesc st = streams[s];
    const uint32_t keys = st.retained + static_cast<uint32_t>(block);
    const uint32_t first = static_cast<uint32_t>(chunk * kChunk);
    if (first >= keys) return;
    const uint32_t last = min(keys, first + static_cast<uint32_t>(kChunk));
    const uint32_t reach = st.anchor + static_cast<uint32_t>(b) + 1u;
    const uint32_t row_lo = max(st.from, reach > window ? reach - window : 0u);
    const uint16_t* K_ring = st.k_ring[layer];
    const uint16_t* V_ring = st.v_ring[layer];
    __shared__ float qs[kG][kD];
    const uint16_t* q_src = Q + (static_cast<size_t>(row) * kQH + kh * kG) * kD;
    for (int g = 0; g < kG; ++g) {
#pragma unroll
        for (int j = 0; j < 4; ++j) qs[g][lane * 4 + j] = bf(q_src[g * kD + lane * 4 + j]);
    }
    __syncwarp();
    float out[kG][4];
    float maximum[kG], total[kG];
#pragma unroll
    for (int g = 0; g < kG; ++g) {
        maximum[g] = -CUDART_INF_F;
        total[g] = 0.0f;
#pragma unroll
        for (int j = 0; j < 4; ++j) out[g][j] = 0.0f;
    }
    for (uint32_t base = first; base < last; base += 32u) {
        const uint32_t key = base + static_cast<uint32_t>(lane);
        const bool in_range = key < last;
        const bool is_ctx = key < st.retained;
        const bool live = in_range && (!is_ctx || (st.lo + key) >= row_lo);
        float dot[kG] = {0.0f, 0.0f, 0.0f, 0.0f};
        uint32_t row_off = 0u;
        if (in_range) {
            const size_t krow = is_ctx ? static_cast<size_t>((st.lo + key) % ring)
                                       : static_cast<size_t>(s * block) + static_cast<size_t>(key - st.retained);
            row_off = static_cast<uint32_t>((krow * kKVH + kh) * kD);
            const uint16_t* k = (is_ctx ? K_ring : KB) + row_off;
            for (int d = 0; d < kD; d += 4) {
                const float k0 = bf(k[d]), k1 = bf(k[d + 1]), k2 = bf(k[d + 2]), k3 = bf(k[d + 3]);
#pragma unroll
                for (int g = 0; g < kG; ++g) {
                    dot[g] = fmaf(qs[g][d + 3], k3,
                             fmaf(qs[g][d + 2], k2,
                             fmaf(qs[g][d + 1], k1, fmaf(qs[g][d], k0, dot[g]))));
                }
            }
        }
        float p[kG];
#pragma unroll
        for (int g = 0; g < kG; ++g) {
            const float score = live ? dot[g] * scale : -CUDART_INF_F;
            const bool has_nan = __any_sync(0xffffffffu, isnan(score)) || isnan(maximum[g]);
            const float next = has_nan ? CUDART_NAN_F : fmaxf(maximum[g], warp_max(score));
            const float old_w = maximum[g] == -CUDART_INF_F ? 0.0f : expf(maximum[g] - next);
            p[g] = live ? expf(score - next) : 0.0f;
            total[g] = fmaf(total[g], old_w, warp_sum(p[g]));
#pragma unroll
            for (int j = 0; j < 4; ++j) out[g][j] *= old_w;
            maximum[g] = next;
        }
        const uint32_t count = min(32u, last - base);
        for (uint32_t j = 0; j < count; ++j) {
            const bool seen = __shfl_sync(0xffffffffu, live ? 1 : 0, static_cast<int>(j)) != 0;
            const uint32_t off_j = __shfl_sync(0xffffffffu, row_off, static_cast<int>(j));
            const uint16_t* vsrc = (base + j < st.retained ? V_ring : VB) + off_j;
            const float v0 = seen ? bf(vsrc[lane * 4 + 0]) : 0.0f;
            const float v1 = seen ? bf(vsrc[lane * 4 + 1]) : 0.0f;
            const float v2 = seen ? bf(vsrc[lane * 4 + 2]) : 0.0f;
            const float v3 = seen ? bf(vsrc[lane * 4 + 3]) : 0.0f;
#pragma unroll
            for (int g = 0; g < kG; ++g) {
                const float pj = __shfl_sync(0xffffffffu, p[g], static_cast<int>(j));
                out[g][0] = fmaf(pj, v0, out[g][0]);
                out[g][1] = fmaf(pj, v1, out[g][1]);
                out[g][2] = fmaf(pj, v2, out[g][2]);
                out[g][3] = fmaf(pj, v3, out[g][3]);
            }
        }
    }
#pragma unroll
    for (int g = 0; g < kG; ++g) {
        float* o = part + ((((static_cast<size_t>(row) * kKVH + kh) * part_chunks + chunk) * kG + g) * kPart);
        o[lane * 4 + 0] = out[g][0];
        o[lane * 4 + 1] = out[g][1];
        o[lane * 4 + 2] = out[g][2];
        o[lane * 4 + 3] = out[g][3];
        if (lane == 0) {
            o[kD] = maximum[g];
            o[kD + 1] = total[g];
        }
    }
}

// Merge attention chunk partials for each (head, row) into BF16 output [rows, 4096].
extern "C" __global__ void __launch_bounds__(32) tf_ink2_df2_attend_merge(
    const float* __restrict__ part, const ink2_df2::StreamDesc* __restrict__ streams,
    uint16_t* __restrict__ O, int rows, int block, int part_chunks) {
    using namespace ink2_df2;
    const int head = blockIdx.x, row = blockIdx.y, lane = threadIdx.x;
    if (head >= kQH || row >= rows) return;
    const int s = row / block;
    const uint32_t keys = streams[s].retained + static_cast<uint32_t>(block);
    const int chunks = static_cast<int>((keys + kChunk - 1) / kChunk);
    const int kh = head / kG, g = head % kG;
    const float* first = part + (((static_cast<size_t>(row) * kKVH + kh) * part_chunks * kG + g) * kPart);
    const size_t step = static_cast<size_t>(kG) * kPart;
    float maximum = -CUDART_INF_F;
    for (int c = 0; c < chunks; ++c) {
        const float m = first[c * step + kD];
        maximum = (isnan(maximum) || isnan(m)) ? CUDART_NAN_F : fmaxf(maximum, m);
    }
    float out[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float total = 0.0f;
    for (int c = 0; c < chunks; ++c) {
        const float* p = first + c * step;
        if (p[kD] == -CUDART_INF_F) continue;
        const float w = expf(p[kD] - maximum);
        total = fmaf(p[kD + 1], w, total);
#pragma unroll
        for (int j = 0; j < 4; ++j) out[j] = fmaf(p[lane * 4 + j], w, out[j]);
    }
    uint16_t* dst = O + (static_cast<size_t>(row) * kQH + head) * kD + lane * 4;
#pragma unroll
    for (int j = 0; j < 4; ++j) dst[j] = tobf(total == 0.0f ? 0.0f : out[j] / total);
}

// Qwen3 SwiGLU over fused BF16 gate_up [rows, 2 * inter]: bf16(bf16(silu(g)) * u).
extern "C" __global__ void __launch_bounds__(256) tf_ink2_df2_silu_mul_gu(
    const uint16_t* __restrict__ gu, uint16_t* __restrict__ out, int rows, int inter) {
    using namespace ink2_df2;
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t total = static_cast<size_t>(rows) * inter;
    if (idx >= total) return;
    const size_t r = idx / inter, j = idx % inter;
    const float g = bf(gu[(r * 2) * inter + j]);
    const float u = bf(gu[(r * 2 + 1) * inter + j]);
    const float e = expf(-fabsf(g)), y = 1.0f / (1.0f + e);
    const float s = g < 0.0f ? e * y : y;
    out[idx] = tobf(bfr(g * s) * u);
}

// Gather `slots` draft rows (1..slots of each stream) from [streams * block, width] into [streams * slots, width].
extern "C" __global__ void __launch_bounds__(256) tf_ink2_df2_take_draft(
    const uint16_t* __restrict__ x, uint16_t* __restrict__ out, int streams, int block, int slots, int width) {
    const int row = blockIdx.x;
    if (row >= streams * slots) return;
    const int s = row / slots, b = row % slots + 1;
    const uint16_t* src = x + static_cast<size_t>(s * block + b) * width;
    uint16_t* dst = out + static_cast<size_t>(row) * width;
    for (int c = threadIdx.x; c < width; c += blockDim.x) dst[c] = src[c];
}

// Exact top-k (k <= 16) over vocab BF16 logits per row with optional hot_to_full remap, rejecting non-finite rows.
extern "C" __global__ void __launch_bounds__(256) tf_ink2_df2_topk16(
    const uint16_t* __restrict__ logits, float* __restrict__ vals_out, uint32_t* __restrict__ ids_out,
    const uint32_t* __restrict__ hot_to_full, int rows, int vocab, int k, int stride) {
    using namespace ink2_df2;
    const int row = blockIdx.x, t = threadIdx.x;
    if (row >= rows) return;
    __shared__ float hv[256];
    __shared__ uint32_t hi[256];
    __shared__ int ht[256];
    __shared__ uint32_t bad_flag;
    if (t == 0) bad_flag = 0u;
    __syncthreads();
    float v[kTopK];
    uint32_t id[kTopK];
#pragma unroll
    for (int j = 0; j < kTopK; ++j) {
        v[j] = -CUDART_INF_F;
        id[j] = 0xffffffffu;
    }
    const uint16_t* x = logits + static_cast<size_t>(row) * stride;
    uint32_t local_bad = 0u;
    for (int tok = t; tok < vocab; tok += 256) {
        const uint16_t raw = x[tok];
        if ((raw & 0x7f80u) == 0x7f80u) {
            local_bad = 1u;
            continue;
        }
        const float val = bf(raw);
        const uint32_t uid = static_cast<uint32_t>(tok);
        if (!beats(val, uid, v[kTopK - 1], id[kTopK - 1])) continue;
        int p = kTopK - 1;
        while (p > 0 && beats(val, uid, v[p - 1], id[p - 1])) {
            v[p] = v[p - 1];
            id[p] = id[p - 1];
            --p;
        }
        v[p] = val;
        id[p] = uid;
    }
    if (__any_sync(0xffffffffu, local_bad != 0u) && (t & 31) == 0) atomicOr(&bad_flag, 1u);
    __syncthreads();
    if (bad_flag != 0u) {
        if (t < k) {
            vals_out[static_cast<size_t>(row) * k + t] = -CUDART_INF_F;
            ids_out[static_cast<size_t>(row) * k + t] = 0xffffffffu;
        }
        return;
    }
    int ptr = 0;
    for (int pick = 0; pick < k; ++pick) {
        hv[t] = ptr < kTopK ? v[ptr] : -CUDART_INF_F;
        hi[t] = ptr < kTopK ? id[ptr] : 0xffffffffu;
        ht[t] = t;
        __syncthreads();
        for (int o = 128; o > 0; o >>= 1) {
            if (t < o && beats(hv[t + o], hi[t + o], hv[t], hi[t])) {
                hv[t] = hv[t + o];
                hi[t] = hi[t + o];
                ht[t] = ht[t + o];
            }
            __syncthreads();
        }
        if (t == 0) {
            vals_out[static_cast<size_t>(row) * k + pick] = hv[0];
            const uint32_t raw_id = hi[0];
            ids_out[static_cast<size_t>(row) * k + pick] =
                (hot_to_full != nullptr && raw_id < static_cast<uint32_t>(vocab)) ? hot_to_full[raw_id] : raw_id;
        }
        const int won = ht[0];
        __syncthreads();
        if (t == won) ++ptr;
    }
}

// Candidate selector greedy walk with after-correction softcap: cap * tanh(score / cap). One block per stream.
extern "C" __global__ void __launch_bounds__(256) tf_ink2_df2_walk(
    const float* __restrict__ UV, const uint32_t* __restrict__ UI, const uint16_t* __restrict__ H,
    const uint16_t* __restrict__ A, const uint16_t* __restrict__ B, uint32_t* __restrict__ seq,
    int streams, int block, int slots, int rank, int top, uint32_t vocab, float softcap) {
    using namespace ink2_df2;
    const int s = blockIdx.x, t = threadIdx.x, lane = t & 31, sg = t >> 5;
    if (s >= streams) return;
    __shared__ float part[8][kTopK];
    __shared__ uint32_t prev;
    uint32_t* s_seq = seq + static_cast<size_t>(s) * block;
    if (t == 0) prev = s_seq[0];
    __syncthreads();
    for (int e = 0; e < slots; ++e) {
        if (prev >= vocab) {
            if (t == 0) s_seq[1 + e] = 0xffffffffu;
            __syncthreads();
            continue;
        }
        const size_t row = static_cast<size_t>(s) * slots + e;
        const float ah = bfr(bf(A[static_cast<size_t>(prev) * rank + t]) * bf(H[row * rank + t]));
        for (int c = 0; c < top; ++c) {
            const uint32_t cand = UI[row * top + c];
            const float bv = cand < vocab ? bf(B[static_cast<size_t>(cand) * rank + t]) : 0.0f;
            const float sum = warp_sum(ah * bv);
            if (lane == 0) part[sg][c] = sum;
        }
        __syncthreads();
        if (t == 0) {
            float best = -CUDART_INF_F;
            uint32_t best_id = 0xffffffffu;
            for (int c = 0; c < top; ++c) {
                const uint32_t cand = UI[row * top + c];
                if (cand >= vocab) continue;
                float sc = UV[row * top + c];
                for (int k = 0; k < rank / 32; ++k) sc += part[k][c];
                if (softcap > 0.0f) sc = softcap * tanhf(sc / softcap);
                if (isfinite(sc) && sc > best) {
                    best = sc;
                    best_id = cand;
                }
            }
            prev = best_id;
            s_seq[1 + e] = prev;
        }
        __syncthreads();
    }
}

#include "dflash2_fast.cuh"
#include "dflash2_p5.cuh"
