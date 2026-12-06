// Flash Next's MTP drafts (cuda_mtp.zig): a score row's best value, its first id and the row's log-sum-exp; and a

#include <cuda_bf16.h>
#include <math_constants.h>
#include <stdint.h>

namespace fn_mtp {

static __device__ __forceinline__ void better(float& v, int& i, float ov, int oi) {
    if (ov > v || (ov == v && oi < i)) {
        v = ov;
        i = oi;
    }
}

// A value at id i against a thread's best: larger wins, an equal one at a lower id; -Inf never takes INT_MAX's place.
static __device__ __forceinline__ void take(float& v, int& at, float x, int i) {
    if (x > v || (x == v && x > -CUDART_INF_F && i < at)) {
        v = x;
        at = i;
    }
}

// Eight bf16 values from a 16-byte load, ids i to i + 7.
static __device__ __forceinline__ void take8(float& v, int& at, uint4 q, int i) {
    const unsigned int w[4] = {q.x, q.y, q.z, q.w};
#pragma unroll
    for (int j = 0; j < 4; j++) {
        take(v, at, __uint_as_float(w[j] << 16), i + 2 * j);
        take(v, at, __uint_as_float(w[j] & 0xffff0000u), i + 2 * j + 1);
    }
}

// 16-byte loads in flight a thread over the max, value loads ahead of their adds over the sum.
constexpr int max_u = 4, sum_u = 16;

}  // namespace fn_mtp

// Program (row), 1024 threads: out [rows, 4] fp32 holds the best of a row's first V values, its log-sum-exp, its id, 0.
extern "C" __global__ void __launch_bounds__(1024) fn_row_best(const __nv_bfloat16* __restrict__ L, int V, long long ld,
                                                               float* __restrict__ out) {
    using namespace fn_mtp;
    const int r = blockIdx.x, t = threadIdx.x, lane = t & 31, warp = t >> 5, nt = blockDim.x;
    const __nv_bfloat16* row = L + static_cast<long long>(r) * ld;
    float v = -CUDART_INF_F;
    int at = 0x7fffffff;
    // the max over 16-byte loads from the row's first 16-byte boundary, the values outside them one at a time
    const int head = min(V, static_cast<int>((16u - (reinterpret_cast<uintptr_t>(row) & 15u)) & 15u) >> 1);
    const int n8 = (V - head) >> 3;
    const uint4* body = reinterpret_cast<const uint4*>(row + head);
    if (t < head) take(v, at, __bfloat162float(row[t]), t);
    for (int i = head + 8 * n8 + t; i < V; i += nt) take(v, at, __bfloat162float(row[i]), i);
    int c = t;
    for (; c + (max_u - 1) * nt < n8; c += max_u * nt) {
        uint4 q[max_u];
#pragma unroll
        for (int j = 0; j < max_u; j++) q[j] = body[c + j * nt];
#pragma unroll
        for (int j = 0; j < max_u; j++) take8(v, at, q[j], head + 8 * (c + j * nt));
    }
    for (; c < n8; c += nt) take8(v, at, body[c], head + 8 * c);
    for (int o = 16; o; o >>= 1) better(v, at, __shfl_xor_sync(0xffffffffu, v, o), __shfl_xor_sync(0xffffffffu, at, o));
    __shared__ float sv[32];
    __shared__ int si[32];
    __shared__ float top;
    __shared__ int top_at;
    if (lane == 0) {
        sv[warp] = v;
        si[warp] = at;
    }
    __syncthreads();
    if (warp == 0) {
        v = lane < (int)(blockDim.x >> 5) ? sv[lane] : -CUDART_INF_F;
        at = lane < (int)(blockDim.x >> 5) ? si[lane] : 0x7fffffff;
        for (int o = 16; o; o >>= 1) better(v, at, __shfl_xor_sync(0xffffffffu, v, o), __shfl_xor_sync(0xffffffffu, at, o));
        if (lane == 0) {
            top = v;
            top_at = at;
        }
    }
    __syncthreads();
    const float m = top;
    float sum = 0.0f;
    // thread t's terms t, t + nt, ... added in that order, sum_u loads issued ahead of their adds
    int i = t;
    for (; i + (sum_u - 1) * nt < V; i += sum_u * nt) {
        __nv_bfloat16 x[sum_u];
#pragma unroll
        for (int j = 0; j < sum_u; j++) x[j] = row[i + j * nt];
#pragma unroll
        for (int j = 0; j < sum_u; j++) sum += expf(__bfloat162float(x[j]) - m);
    }
    for (; i < V; i += nt) sum += expf(__bfloat162float(row[i]) - m);
    for (int o = 16; o; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
    __shared__ float ss[32];
    if (lane == 0) ss[warp] = sum;
    __syncthreads();
    if (warp == 0) {
        sum = lane < (int)(blockDim.x >> 5) ? ss[lane] : 0.0f;
        for (int o = 16; o; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
        if (lane == 0) {
            out[r * 4 + 0] = m;
            out[r * 4 + 1] = m + logf(sum);
            out[r * 4 + 2] = __int_as_float(top_at);
            out[r * 4 + 3] = 0.0f;
        }
    }
}

namespace fn_mtp {

// fn_row_best split over CTAs: rows a launch and the max's parts a row the static scratch below holds.
constexpr int split_rows = 256, split_parts = 64;
__device__ float part_v[split_rows * split_parts];
__device__ int part_at[split_rows * split_parts];
__device__ float part_sum[split_rows * 32];
// Arrivals a row; the last CTA of a row resets its count, so the next launch on the stream starts from zero.
__device__ unsigned int arrived_max[split_rows], arrived_sum[split_rows];

// Values [a, b) of a row: 16-byte loads from the first 16-byte boundary at or after a, the rest one at a time.
static __device__ __forceinline__ void best_range(const __nv_bfloat16* row, int a, int b, int t, int nt, float& v,
                                                  int& at) {
    const int head = min(b - a, static_cast<int>((16u - (reinterpret_cast<uintptr_t>(row + a) & 15u)) & 15u) >> 1);
    const int n8 = (b - a - head) >> 3, base = a + head;
    const uint4* body = reinterpret_cast<const uint4*>(row + base);
    if (t < head) take(v, at, __bfloat162float(row[a + t]), a + t);
    for (int i = base + 8 * n8 + t; i < b; i += nt) take(v, at, __bfloat162float(row[i]), i);
    int c = t;
    for (; c + (max_u - 1) * nt < n8; c += max_u * nt) {
        uint4 q[max_u];
#pragma unroll
        for (int j = 0; j < max_u; j++) q[j] = body[c + j * nt];
#pragma unroll
        for (int j = 0; j < max_u; j++) take8(v, at, q[j], base + 8 * (c + j * nt));
    }
    for (; c < n8; c += nt) take8(v, at, body[c], base + 8 * c);
}

}  // namespace fn_mtp

// Program (row, part), 256 threads, gridDim.y parts a row: out[r] gets fn_row_best's best, id and 0 (fn_row_best_sum).
extern "C" __global__ void __launch_bounds__(256) fn_row_best_max(const __nv_bfloat16* __restrict__ L, int V,
                                                                  long long ld, float* __restrict__ out) {
    using namespace fn_mtp;
    const int r = blockIdx.x, s = blockIdx.y, parts = gridDim.y, t = threadIdx.x, lane = t & 31, warp = t >> 5;
    if (r >= split_rows || parts > split_parts) __trap();
    const __nv_bfloat16* row = L + static_cast<long long>(r) * ld;
    // part s covers [a, b), a multiple of 8 values: the first maximum is the same whatever the parts
    const int per = ((V + parts - 1) / parts + 7) & ~7, a = min(V, s * per), b = min(V, a + per);
    float v = -CUDART_INF_F;
    int at = 0x7fffffff;
    best_range(row, a, b, t, blockDim.x, v, at);
    for (int o = 16; o; o >>= 1)
        better(v, at, __shfl_xor_sync(0xffffffffu, v, o), __shfl_xor_sync(0xffffffffu, at, o));
    __shared__ float sv[8];
    __shared__ int si[8];
    __shared__ bool last;
    if (lane == 0) {
        sv[warp] = v;
        si[warp] = at;
    }
    __syncthreads();
    if (t == 0) {
        for (int w = 1; w < (int)(blockDim.x >> 5); w++) better(v, at, sv[w], si[w]);
        part_v[r * split_parts + s] = v;
        part_at[r * split_parts + s] = at;
        __threadfence();
        last = atomicAdd(&arrived_max[r], 1u) == static_cast<unsigned int>(parts - 1);
    }
    __syncthreads();
    if (!last || warp != 0) return;
    __threadfence();
    v = -CUDART_INF_F;
    at = 0x7fffffff;
    for (int p = lane; p < parts; p += 32)
        better(v, at, __ldcg(&part_v[r * split_parts + p]), __ldcg(&part_at[r * split_parts + p]));
    for (int o = 16; o; o >>= 1)
        better(v, at, __shfl_xor_sync(0xffffffffu, v, o), __shfl_xor_sync(0xffffffffu, at, o));
    if (lane == 0) {
        out[r * 4 + 0] = v;
        out[r * 4 + 2] = __int_as_float(at);
        out[r * 4 + 3] = 0.0f;
        arrived_max[r] = 0;
    }
}

namespace fn_mtp {

// fn_row_best_sum: 2 warps a CTA, each warp's terms of a row up to V = 1024 * sum_k staged in shared memory.
constexpr int sum_warps = 2, sum_k = 243, sum_s = 16;

// 16 bytes global to shared, of which `bytes` are read and the rest zero.
static __device__ __forceinline__ void copy16(void* dst, const void* src, int bytes) {
    const unsigned int d = static_cast<unsigned int>(__cvta_generic_to_shared(dst));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(d), "l"(src), "r"(bytes) : "memory");
}

}  // namespace fn_mtp

// Program (row, warps) after fn_row_best_max: warp w adds 32w + lane + 1024k in order, the last CTA the 32-warp tree.
extern "C" __global__ void __launch_bounds__(64) fn_row_best_sum(const __nv_bfloat16* __restrict__ L, int V,
                                                                 long long ld, float* __restrict__ out) {
    using namespace fn_mtp;
    const int r = blockIdx.x, wl = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int w = blockIdx.y * sum_warps + wl, t = 32 * w + lane;
    if (r >= split_rows || gridDim.y * sum_warps != 32 || blockDim.x != 32 * sum_warps) __trap();
    const __nv_bfloat16* row = L + static_cast<long long>(r) * ld;
    __shared__ __align__(16) unsigned short terms[sum_warps][sum_k * 32];
    // a 16-byte aligned row up to sum_k blocks: the warp's 64 bytes a block in flight at once, then read from shared
    const bool staged = (reinterpret_cast<uintptr_t>(row) & 15u) == 0 && V <= sum_k * 1024;
    const int blocks = (V + 1023) >> 10;
    if (staged) {
        for (int p = lane; p < 4 * blocks; p += 32) {
            const int k = p >> 2, e = 1024 * k + 32 * w + 8 * (p & 3);
            if (e < V) copy16(&terms[wl][32 * k + 8 * (p & 3)], row + e, 2 * min(8, V - e));
        }
        asm volatile("cp.async.wait_all;" ::: "memory");
        __syncwarp();
    }
    const float m = out[r * 4 + 0];
    float sum = 0.0f;
    if (staged) {
        const unsigned short* x = &terms[wl][lane];
        int i = t;
        for (; i + (sum_s - 1) * 1024 < V; i += sum_s * 1024, x += sum_s * 32) {
#pragma unroll
            for (int j = 0; j < sum_s; j++)
                sum += expf(__uint_as_float(static_cast<unsigned int>(x[32 * j]) << 16) - m);
        }
        for (; i < V; i += 1024, x += 32) sum += expf(__uint_as_float(static_cast<unsigned int>(*x) << 16) - m);
    } else {
        for (int i = t; i < V; i += 1024) sum += expf(__bfloat162float(row[i]) - m);
    }
    for (int o = 16; o; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
    __shared__ bool last;
    if (lane == 0) {
        part_sum[r * 32 + w] = sum;
        __threadfence();
    }
    __syncthreads();
    if (threadIdx.x == 0) last = atomicAdd(&arrived_sum[r], 1u) == gridDim.y - 1;
    __syncthreads();
    if (!last || threadIdx.x >= 32) return;
    __threadfence();
    sum = __ldcg(&part_sum[r * 32 + lane]);
    for (int o = 16; o; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
    if (lane == 0) {
        out[r * 4 + 1] = m + logf(sum);
        arrived_sum[r] = 0;
    }
}

namespace fn_mtp {
constexpr int none_at = 0x7fffffff;  // an empty candidate: no non-NaN value seen

// (ov, oi) into (v, i) by prompt.argmax's order: the larger value, then the lower id; an empty side never wins.
static __device__ __forceinline__ void first_best(float& v, int& i, float ov, int oi) {
    if (oi == none_at) return;
    if (i == none_at || ov > v || (ov == v && oi < i)) {
        v = ov;
        i = oi;
    }
}

// The block's best over the row's first V values (first_best's order); valid in warp 0's lane 0 only.
static __device__ __forceinline__ void row_best(const __nv_bfloat16* __restrict__ row, int V, float& v, int& at) {
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    v = -CUDART_INF_F;
    at = none_at;
    for (int i = t; i < V; i += blockDim.x) {
        const float x = __bfloat162float(row[i]);
        if (x > v || (at == none_at && x == x)) {
            v = x;
            at = i;
        }
    }
    for (int o = 16; o; o >>= 1) first_best(v, at, __shfl_xor_sync(0xffffffffu, v, o), __shfl_xor_sync(0xffffffffu, at, o));
    __shared__ float sv[32];
    __shared__ int si[32];
    if (lane == 0) {
        sv[warp] = v;
        si[warp] = at;
    }
    __syncthreads();
    if (warp == 0) {
        v = lane < (int)(blockDim.x >> 5) ? sv[lane] : -CUDART_INF_F;
        at = lane < (int)(blockDim.x >> 5) ? si[lane] : none_at;
        for (int o = 16; o; o >>= 1)
            first_best(v, at, __shfl_xor_sync(0xffffffffu, v, o), __shfl_xor_sync(0xffffffffu, at, o));
    }
}
}  // namespace fn_mtp

// Program (row), 1024 threads: ids[r] is cuda_prompt.zig argmax of the row's first V values, bit for bit. That scan
extern "C" __global__ void __launch_bounds__(1024) fn_round_argmax(const __nv_bfloat16* __restrict__ L, int V,
                                                                   long long ld, unsigned* __restrict__ ids) {
    using namespace fn_mtp;
    const int r = blockIdx.x, t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const __nv_bfloat16* row = L + static_cast<long long>(r) * ld;
    float v = -CUDART_INF_F;
    int at = none_at;
    for (int i = t; i < V; i += blockDim.x) {
        const float x = __bfloat162float(row[i]);
        if (x > v || (at == none_at && x == x)) {
            v = x;
            at = i;
        }
    }
    for (int o = 16; o; o >>= 1) first_best(v, at, __shfl_xor_sync(0xffffffffu, v, o), __shfl_xor_sync(0xffffffffu, at, o));
    __shared__ float sv[32];
    __shared__ int si[32];
    if (lane == 0) {
        sv[warp] = v;
        si[warp] = at;
    }
    __syncthreads();
    if (warp == 0) {
        v = lane < (int)(blockDim.x >> 5) ? sv[lane] : -CUDART_INF_F;
        at = lane < (int)(blockDim.x >> 5) ? si[lane] : none_at;
        for (int o = 16; o; o >>= 1)
            first_best(v, at, __shfl_xor_sync(0xffffffffu, v, o), __shfl_xor_sync(0xffffffffu, at, o));
        if (lane == 0) {
            const float x0 = __bfloat162float(row[0]);
            ids[r] = (x0 != x0 || at == none_at) ? 0u : static_cast<unsigned>(at);
        }
    }
}

// One card's columns of rows split by vocabulary across two cards (columns base.. of the whole row): pairs[r] the
extern "C" __global__ void __launch_bounds__(1024) fn_round_argmax_part(const __nv_bfloat16* __restrict__ L, int V,
                                                                        long long ld, unsigned base, int first,
                                                                        float2* __restrict__ pairs) {
    using namespace fn_mtp;
    const int r = blockIdx.x;
    const __nv_bfloat16* row = L + static_cast<long long>(r) * ld;
    float v;
    int at;
    row_best(row, V, v, at);
    if (threadIdx.x == 0) {
        const float x0 = __bfloat162float(row[0]);
        float pv = v;
        unsigned id = base + static_cast<unsigned>(at);
        if (first && (x0 != x0 || at == none_at)) {
            pv = CUDART_INF_F;
            id = 0u;
        } else if (at == none_at) {
            pv = -CUDART_INF_F;
            id = base;
        }
        pairs[r] = make_float2(pv, __uint_as_float(id));
    }
}

namespace fn_mtp {
// A bf16 value's order as an unsigned key (larger value, larger key); -0 as +0, so equal values tie as drawRow's do.
static __device__ __forceinline__ unsigned int order_key(unsigned short u) {
    if (u == 0x8000u) u = 0;
    return (u & 0x8000u) ? (~u & 0xFFFFu) : (u | 0x8000u);
}
}  // namespace fn_mtp

// A row's K best of its first V values as drawRow ranks them (ties: lowest columns): those above the K-th, then ties.
extern "C" __global__ void __launch_bounds__(1024) fn_row_topk(const __nv_bfloat16* __restrict__ L, int V, long long ld,
                                                               int K, unsigned short* __restrict__ out_v,
                                                               int* __restrict__ out_c) {
    using namespace fn_mtp;
    const int r = blockIdx.x, t = threadIdx.x, nt = blockDim.x;
    const unsigned short* row = reinterpret_cast<const unsigned short*>(L + static_cast<long long>(r) * ld);
    unsigned short* ov = out_v + static_cast<long long>(r) * K;
    int* oc = out_c + static_cast<long long>(r) * K;
    __shared__ unsigned int hist[256];
    __shared__ unsigned int scan[1024], scan_eq[1024];
    __shared__ unsigned int pick_hi, pick_lo, above;
    for (int i = t; i < 256; i += nt) hist[i] = 0;
    __syncthreads();
    int bad = 0;
    for (int i = t; i < V; i += nt) {
        const unsigned short u = row[i];
        bad |= ((u & 0x7fff) > 0x7f80) | (u == 0x7f80);
        atomicAdd(&hist[order_key(u) >> 8], 1u);
    }
    const int row_bad = __syncthreads_or(bad);
    if (t == 0) {
        unsigned int cum = 0;
        int b = 255;
        for (; b > 0; --b) {
            if (cum + hist[b] >= static_cast<unsigned int>(K)) break;
            cum += hist[b];
        }
        pick_hi = b;
        above = cum;
    }
    __syncthreads();
    const unsigned int hi = pick_hi;
    for (int i = t; i < 256; i += nt) hist[i] = 0;
    __syncthreads();
    for (int i = t; i < V; i += nt) {
        const unsigned int k = order_key(row[i]);
        if ((k >> 8) == hi) atomicAdd(&hist[k & 255u], 1u);
    }
    __syncthreads();
    if (t == 0) {
        unsigned int cum = above;
        int b = 255;
        for (; b > 0; --b) {
            if (cum + hist[b] >= static_cast<unsigned int>(K)) break;
            cum += hist[b];
        }
        pick_lo = b;
        above = cum;
    }
    __syncthreads();
    const unsigned int kth = (hi << 8) | pick_lo, high = above, need = K - high;
    // each thread's contiguous columns: the values above the K-th and those equal to it, counted, scanned in order
    const int per = (V + nt - 1) / nt, lo = t * per, end = min(V, lo + per);
    unsigned int gt = 0, eq = 0;
    for (int i = lo; i < end; ++i) {
        const unsigned int k = order_key(row[i]);
        gt += k > kth;
        eq += k == kth;
    }
    scan[t] = gt;
    scan_eq[t] = eq;
    __syncthreads();
    if (t == 0) {
        unsigned int s = 0, q = 0;
        for (int i = 0; i < nt; ++i) {
            const unsigned int x = scan[i], y = scan_eq[i];
            scan[i] = s;
            scan_eq[i] = q;
            s += x;
            q += y;
        }
    }
    __syncthreads();
    // in column order: the values above the K-th fill the first `high` slots, the first `need` ties the rest
    unsigned int at = scan[t], rank = scan_eq[t];
    for (int i = lo; i < end; ++i) {
        const unsigned int k = order_key(row[i]);
        if (k > kth) {
            ov[at] = row[i];
            oc[at] = i;
            ++at;
        } else if (k == kth && rank < need) {
            ov[high + rank] = row[i];
            oc[high + rank] = i;
            ++rank;
        }
    }
    __syncthreads();
    if (t == 0 && row_bad) oc[0] = -1;
}
