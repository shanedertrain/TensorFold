// Device-side Flash-Next PLE n-gram table lookup (FITQ int8row or exact bf16).
#pragma once

namespace fn_ngram {
constexpr int MAX_N = 8, MAX_HEADS = 64, MAX_SHARDS = 128;
// cuda_ple_device.Tab field for field (4,200 bytes): the hash's constants and each shard's rows and fp16 scales
struct Tab {
    long long mult[MAX_N];
    long long sizes[MAX_HEADS];
    long long offsets[MAX_HEADS];
    long long starts[MAX_SHARDS + 1];
    long long eos;
    unsigned long long rows[MAX_SHARDS];   // a shard's row bytes: u8 (int8row) or bf16 (exact)
    unsigned long long scale[MAX_SHARDS];  // a shard's fp16 scale a row (0: exact bf16 rows)
    int n, per, heads, dh, shards, kind;   // kind 1 int8row, 2 exact bf16
};

// fp16 bits to fp32, exact (subnormals included); fp32 to bf16 bits, nearest even, a NaN kept quiet (fitq_common.cuh's)
static __device__ __forceinline__ float h2f(uint16_t h) {
    const uint32_t s = uint32_t(h >> 15) << 31, e = (h >> 10) & 31, m = h & 1023;
    if (e == 0) {
        if (m == 0) return __uint_as_float(s);
        const float v = float(m) * (1.0f / 16777216.0f);
        return s ? -v : v;
    }
    if (e == 31) return __uint_as_float(s | 0x7F800000u | (m << 13));
    return __uint_as_float(s | ((e + 112) << 23) | (m << 13));
}
static __device__ __forceinline__ uint16_t f2bf(float f) {
    const uint32_t u = __float_as_uint(f);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return uint16_t((u >> 16) | 0x40u);
    return uint16_t((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}
}  // namespace fn_ngram

// Row r's n-gram embedding, a block a (row, head), a thread a value (dh threads, dh % 32 == 0, dh <= 1024): the head's
extern "C" __global__ void __launch_bounds__(1024) fn_ngram_rows(const fn_ngram::Tab* __restrict__ tab,
                                                                 const int* __restrict__ ids,
                                                                 const int* __restrict__ hist, uint16_t* __restrict__ emb,
                                                                 float* __restrict__ xs) {
    using namespace fn_ngram;
    const Tab& t = *tab;
    const int r = blockIdx.x, head = blockIdx.y, c = threadIdx.x, n = t.n, dh = t.dh;
    __shared__ uint32_t raw[512];  // the row's bytes: at most dh * 2 <= 2,048
    __shared__ uint16_t scale_bits;
    long long seq[MAX_N];
    for (int i = 0; i < n - 1; ++i) seq[i] = hist[static_cast<long long>(r) * (n - 1) + i];
    seq[n - 1] = ids[r];
    int before = -1;  // the last eos among the history
    for (int i = 0; i < n - 1; ++i)
        if (seq[i] == t.eos) before = i;
    const int pos = n - 1, in_segment = pos - (before + 1), gram = 2 + head / t.per;
    unsigned long long mixed = 0;
    for (int p = 0; p < gram; ++p) {
        const long long v = in_segment >= p ? seq[pos - p] : t.eos;
        mixed ^= static_cast<unsigned long long>(v) * static_cast<unsigned long long>(t.mult[p]);
    }
    const long long size = t.sizes[head];
    long long id = static_cast<long long>(mixed) % size;
    if (id < 0) id += size;
    id += t.offsets[head];
    int lo = 0, hi = t.shards;
    while (lo + 1 < hi) {
        const int mid = (lo + hi) / 2;
        if (t.starts[mid] <= id) lo = mid;
        else hi = mid;
    }
    const long long local = id - t.starts[lo];
    const int row_bytes = t.kind == 1 ? dh : dh * 2;
    const uint32_t* src = reinterpret_cast<const uint32_t*>(t.rows[lo] + static_cast<unsigned long long>(local) * row_bytes);
    if (c < row_bytes / 4) raw[c] = src[c];
    if (c == 0 && t.kind != 2) scale_bits = reinterpret_cast<const uint16_t*>(t.scale[lo])[local];
    __syncthreads();
    const uint8_t* bytes = reinterpret_cast<const uint8_t*>(raw);
    uint16_t out;
    if (t.kind == 2) {
        out = reinterpret_cast<const uint16_t*>(raw)[c];
    } else {
        const int u = int(bytes[c]) - 128;
        out = f2bf(__fmul_rn(h2f(scale_bits), __int2float_rn(u)));
    }
    const long long width = static_cast<long long>(t.heads) * dh;
    emb[r * width + static_cast<long long>(head) * dh + c] = out;
    float v = __uint_as_float(uint32_t(out) << 16);
    const int lane = c & 31;
#pragma unroll
    for (int off = 1; off < 32; off *= 2) {
        const float other = __shfl_down_sync(0xFFFFFFFFu, v, off);
        if ((lane & (2 * off - 1)) == 0) v = v + other;
    }
    if (lane == 0) xs[r * (width / 32) + (static_cast<long long>(head) * dh + c) / 32] = v;
}
