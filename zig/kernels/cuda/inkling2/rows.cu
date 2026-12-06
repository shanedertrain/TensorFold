// Inkling 2 prompt-row kernels: tiled router row dots (tf_ink2_rowdot bits), TC prefill dot, GEMM epilogue.
#include <cstdint>
#include <cuda_bf16.h>

#include "common/qmm_frag.cuh"
#include "exl3_candidate.cuh"

namespace ink2r {

constexpr int kRows = 32, kOuts = 16, kCols = 128;

__device__ __forceinline__ float bf(uint16_t u) { return __uint_as_float(static_cast<uint32_t>(u) << 16); }

}  // namespace ink2r

// fp32 sigmoid?(x[row] . W[j]): lane l sums columns l, l + 32, ... then the xor tree, as tf_ink2_rowdot; C % 128 == 0.
extern "C" __global__ void __launch_bounds__(256) tf_ink2_rowdot_tiles(const uint16_t* __restrict__ x,
                                                                       const uint16_t* __restrict__ W,
                                                                       float* __restrict__ out, int rows, int J,
                                                                       int C, int act) {
    using namespace ink2r;
    __shared__ float xs[kRows][kCols];
    __shared__ float ws[kOuts][kCols];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int r0 = blockIdx.x * kRows, j0 = blockIdx.y * kOuts;
    float acc[4][kOuts];
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < kOuts; ++j) acc[i][j] = 0.0f;
    for (int c0 = 0; c0 < C; c0 += kCols) {
        __syncthreads();
        for (int e = threadIdx.x; e < (kRows + kOuts) * kCols / 8; e += 256) {
            const int r = e / (kCols / 8), c = (e % (kCols / 8)) * 8;
            const bool wrow = r >= kRows;
            const int src = wrow ? j0 + r - kRows : r0 + r;
            uint4 v = make_uint4(0, 0, 0, 0);
            if (src < (wrow ? J : rows))
                v = *reinterpret_cast<const uint4*>((wrow ? W : x) + static_cast<size_t>(src) * C + c0 + c);
            float* d = wrow ? &ws[r - kRows][c] : &xs[r][c];
            const uint32_t u[4] = {v.x, v.y, v.z, v.w};
            for (int k = 0; k < 4; ++k) {
                d[2 * k] = ink2r::bf(static_cast<uint16_t>(u[k] & 0xffffu));
                d[2 * k + 1] = ink2r::bf(static_cast<uint16_t>(u[k] >> 16));
            }
        }
        __syncthreads();
        for (int m = 0; m < kCols / 32; ++m) {
            const int c = m * 32 + lane;
            float xv[4], wv[kOuts];
#pragma unroll
            for (int i = 0; i < 4; ++i) xv[i] = xs[warp * 4 + i][c];
#pragma unroll
            for (int j = 0; j < kOuts; ++j) wv[j] = ws[j][c];
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int j = 0; j < kOuts; ++j) acc[i][j] += xv[i] * wv[j];
        }
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int row = r0 + warp * 4 + i;
#pragma unroll
        for (int j = 0; j < kOuts; ++j) {
            float s = acc[i][j];
            for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
            if (lane != 0 || row >= rows || j0 + j >= J) continue;
            out[static_cast<size_t>(row) * J + j0 + j] = act == 1 ? 1.0f / (1.0f + expf(-s)) : (act == 2 ? __uint_as_float(static_cast<uint32_t>(__bfloat16_as_ushort(__float2bfloat16_rn(s))) << 16) : s);
        }
    }
}

// BF16 Tensor-Core prompt rowdot: x[rows, C] @ W[J, C]^T -> out[rows, J] fp32 (with optional sigmoid); C % 32 == 0.
extern "C" __global__ void __launch_bounds__(128) tf_ink2_rowdot_tc(const uint16_t* __restrict__ x,
                                                                    const uint16_t* __restrict__ W,
                                                                    float* __restrict__ out, int rows, int J,
                                                                    int C, int act) {
    __shared__ __align__(16) uint16_t sx[32][40];
    __shared__ __align__(16) uint16_t sw[64][40];
    const int tid = threadIdx.x, w = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3, wr = w >> 1, wc = w & 1;
    const int r0 = static_cast<int>(blockIdx.x) * 32, j0 = static_cast<int>(blockIdx.y) * 64;
    float acc[4][4] = {};
    for (int k0 = 0; k0 < C; k0 += 32) {
        const int ar = tid >> 2, ac = (tid & 3) * 8;
        *reinterpret_cast<uint4*>(&sx[ar][ac]) = (r0 + ar < rows)
            ? *reinterpret_cast<const uint4*>(x + static_cast<size_t>(r0 + ar) * C + k0 + ac) : make_uint4(0u, 0u, 0u, 0u);
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int idx = tid + 128 * i, br = idx >> 2, bc = (idx & 3) * 8;
            *reinterpret_cast<uint4*>(&sw[br][bc]) = (j0 + br < J)
                ? *reinterpret_cast<const uint4*>(W + static_cast<size_t>(j0 + br) * C + k0 + bc) : make_uint4(0u, 0u, 0u, 0u);
        }
        __syncthreads();
#pragma unroll
        for (int ks = 0; ks < 32; ks += 16) {
            const uint32_t a[4] = {
                *reinterpret_cast<const uint32_t*>(&sx[wr * 16 + g][ks + 2 * t]),
                *reinterpret_cast<const uint32_t*>(&sx[wr * 16 + g + 8][ks + 2 * t]),
                *reinterpret_cast<const uint32_t*>(&sx[wr * 16 + g][ks + 2 * t + 8]),
                *reinterpret_cast<const uint32_t*>(&sx[wr * 16 + g + 8][ks + 2 * t + 8]),
            };
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int nr = wc * 32 + j * 8 + g;
                qmm_frag::mma(acc[j], a, *reinterpret_cast<const uint32_t*>(&sw[nr][ks + 2 * t]),
                              *reinterpret_cast<const uint32_t*>(&sw[nr][ks + 2 * t + 8]));
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (int j = 0; j < 4; ++j)
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            const int r = r0 + wr * 16 + g + (e >= 2 ? 8 : 0), col = j0 + wc * 32 + j * 8 + 2 * t + (e & 1);
            if (r < rows && col < J) {
                const float v = acc[j][e];
                out[static_cast<size_t>(r) * J + col] = act == 1 ? 1.0f / (1.0f + expf(-v)) : (act == 2 ? __uint_as_float(static_cast<uint32_t>(__bfloat16_as_ushort(__float2bfloat16_rn(v))) << 16) : v);
            }
        }
}

// A warp a (row, 128-column block) of a prompt GEMM's fp32 sums: transform, svh, 2^-3 (tf_exl3_prompt_job's tail).
extern "C" __global__ void __launch_bounds__(32) tf_ink2_prompt_tail(const float* __restrict__ z, const __half* svh,
                                                                     unsigned n, uint8_t* y, unsigned y_f32) {
    const unsigned lane = threadIdx.x, row = blockIdx.y, ob = blockIdx.x;
    float v[4];
    for (int q = 0; q < 4; ++q) v[q] = z[static_cast<uint64_t>(row) * n + ob * 128 + lane + 32 * q];
    tf_exl3_fwht(v, lane);
    for (int q = 0; q < 4; ++q) {
        const unsigned c = ob * 128 + lane + 32 * q;
        tf_exl3_store(y, static_cast<uint64_t>(row) * n + c, __fmul_rn(v[q], __fmul_rn(__half2float(svh[c]), 0.125f)), y_f32);
    }
}

namespace ink2f {

constexpr int kMaxBlocks = 8, kMaxQueries = 3, kConvTaps = 4;

__device__ __forceinline__ float bf(uint16_t u) { return __uint_as_float(static_cast<uint32_t>(u) << 16); }
__device__ __forceinline__ uint16_t tobf(float f) { return __bfloat16_as_ushort(__float2bfloat16_rn(f)); }
__device__ __forceinline__ float bfr(float f) { return bf(tobf(f)); }
__device__ __forceinline__ float warpSum(float v) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}
template <int N>
__device__ __forceinline__ void blockSums(float (&v)[N], float* sh) {
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5, nw = blockDim.x >> 5;
    for (int i = 0; i < N; ++i) v[i] = warpSum(v[i]);
    __syncthreads();
    if (lane == 0) for (int i = 0; i < N; ++i) sh[i * 32 + w] = v[i];
    __syncthreads();
    for (int i = 0; i < N; ++i) {
        const float t = lane < nw ? sh[i * 32 + lane] : 0.0f;
        v[i] = __shfl_sync(0xffffffffu, warpSum(t), 0);
    }
}

struct MixArgs {
    const uint16_t* blocks[kMaxBlocks];
    const void* partial;
    const float* query;
    const uint16_t* norm[kMaxQueries];
    uint16_t* out;
    int n_blocks, partial_bf16, nq, rows, C;
    float eps;
};

struct ConvArgs {
    const void* x;
    float* state;
    const uint16_t* w;
    const float* dyn;
    const uint16_t* base;
    float* resid;
    uint16_t* out;
    const int4* segs;
    float* hist;
    long long part_stride, state_stride;
    int parts, x_bf16, round_in, heads, C, rows, mode;
};

template <int MN, int NQ, int STRIDE = 512>
__device__ __forceinline__ void mixCore(const MixArgs& a, size_t row, int n, float* sh,
                                        float (&wts)[kMaxQueries][kMaxBlocks + 1], float* rr) {
    const int C = a.C;
    float vals[MN][5], ss[MN] = {};
#pragma unroll
    for (int k = 0; k < 5; ++k) {
        const int c = static_cast<int>(threadIdx.x) + k * STRIDE;
        if (c < C) {
#pragma unroll
            for (int j = 0; j < MN; ++j) if (j < n) {
                const float x = j < a.n_blocks ? bf(a.blocks[j][row * C + c])
                    : (a.partial_bf16 ? bf(static_cast<const uint16_t*>(a.partial)[row * C + c])
                                      : static_cast<const float*>(a.partial)[row * C + c]);
                vals[j][k] = x;
                ss[j] += x * x;
            }
        }
    }
    blockSums<MN>(ss, sh);
    if (threadIdx.x < n) rr[threadIdx.x] = rsqrtf(ss[threadIdx.x] / C + 1e-6f);
    __syncthreads();
    float dots[MN * NQ] = {};
#pragma unroll
    for (int k = 0; k < 5; ++k) {
        const int c = static_cast<int>(threadIdx.x) + k * STRIDE;
        if (c < C) {
            float qv[NQ];
#pragma unroll
            for (int q = 0; q < NQ; ++q) qv[q] = a.query[static_cast<size_t>(q) * C + c];
#pragma unroll
            for (int j = 0; j < MN; ++j) if (j < n) {
                const float nv = vals[j][k] * rr[j];
                vals[j][k] = nv;
#pragma unroll
                for (int q = 0; q < NQ; ++q) dots[j * NQ + q] += qv[q] * nv;
            }
        }
    }
    blockSums<MN * NQ>(dots, sh);
    if (threadIdx.x == 0) {
        const float sc = rsqrtf(static_cast<float>(C));
        for (int j = 0; j < n; ++j) for (int q = 0; q < NQ; ++q) wts[q][j] = dots[j * NQ + q] * sc;
    }
    __syncthreads();
    if (threadIdx.x < NQ) {
        float* l = wts[threadIdx.x]; float m = -INFINITY, t = 0.0f;
        for (int j = 0; j < n; ++j) m = fmaxf(m, l[j]);
        for (int j = 0; j < n; ++j) t += expf(l[j] - m);
        for (int j = 0; j < n; ++j) l[j] = expf(l[j] - m) / t;
    }
    __syncthreads();
    float s[NQ] = {}, hc[NQ][5];
#pragma unroll
    for (int k = 0; k < 5; ++k) {
        const int c = static_cast<int>(threadIdx.x) + k * STRIDE;
        float h[NQ] = {};
        if (c < C) {
#pragma unroll
            for (int j = 0; j < MN; ++j) if (j < n) {
                const float vj = vals[j][k];
#pragma unroll
                for (int q = 0; q < NQ; ++q) h[q] += wts[q][j] * vj;
            }
        }
#pragma unroll
        for (int q = 0; q < NQ; ++q) { s[q] += h[q] * h[q]; hc[q][k] = h[q]; }
    }
    blockSums<NQ>(s, sh);
#pragma unroll
    for (int q = 0; q < NQ; ++q) {
        const float r = rsqrtf(s[q] / C + a.eps);
        uint16_t* o = a.out + (static_cast<size_t>(q) * a.rows + row) * C;
#pragma unroll
        for (int k = 0; k < 5; ++k) {
            const int c = static_cast<int>(threadIdx.x) + k * STRIDE;
            if (c < C) o[c] = tobf(bf(a.norm[q][c]) * (hc[q][k] * r));
        }
    }
}

}  // namespace ink2f

// Single-read register-cached residual mix + RMSNorm (n <= 5, 1.9 KB smem vs 45 KB, bit-exact with tf_ink2_mix).
extern "C" __global__ void __launch_bounds__(512) tf_ink2_mix_fast(const ink2f::MixArgs a) {
    using namespace ink2f;
    __shared__ float sh[32 * 15], wts[kMaxQueries][kMaxBlocks + 1], rr[kMaxBlocks + 1];
    const size_t row = blockIdx.x;
    const int C = a.C, n = a.n_blocks + 1;
    if (!a.query) {
        float v[5], s[1] = {0.0f};
#pragma unroll
        for (int k = 0; k < 5; ++k) {
            const int c = static_cast<int>(threadIdx.x) + k * 512;
            const float val = c < C ? (a.partial_bf16 ? bf(static_cast<const uint16_t*>(a.partial)[row * C + c])
                                                      : static_cast<const float*>(a.partial)[row * C + c]) : 0.0f;
            v[k] = val;
            s[0] += val * val;
        }
        blockSums<1>(s, sh);
        const float r = rsqrtf(s[0] / C + a.eps);
        uint16_t* o = a.out + row * C;
#pragma unroll
        for (int k = 0; k < 5; ++k) {
            const int c = static_cast<int>(threadIdx.x) + k * 512;
            if (c < C) o[c] = tobf(bf(a.norm[0][c]) * (v[k] * r));
        }
        return;
    }
    if (n == 1) { if (a.nq == 1) mixCore<1, 1>(a, row, n, sh, wts, rr); else mixCore<1, 3>(a, row, n, sh, wts, rr); }
    else if (n == 2) { if (a.nq == 1) mixCore<2, 1>(a, row, n, sh, wts, rr); else mixCore<2, 3>(a, row, n, sh, wts, rr); }
    else if (n <= 4) { if (a.nq == 1) mixCore<4, 1>(a, row, n, sh, wts, rr); else mixCore<4, 3>(a, row, n, sh, wts, rr); }
    else { if (a.nq == 1) mixCore<5, 1>(a, row, n, sh, wts, rr); else mixCore<5, 3>(a, row, n, sh, wts, rr); }
}

// Single-read register-cached residual mix + RMSNorm for wide C<=5120, n<=7 (1024 threads, 3 KB smem).
extern "C" __global__ void __launch_bounds__(1024) tf_ink2_mix_fast_1024(const ink2f::MixArgs a) {
    using namespace ink2f;
    __shared__ float sh[32 * 21], wts[kMaxQueries][kMaxBlocks + 1], rr[kMaxBlocks + 1];
    const size_t row = blockIdx.x;
    const int C = a.C, n = a.n_blocks + 1;
    if (!a.query) {
        float v[5], s[1] = {0.0f};
#pragma unroll
        for (int k = 0; k < 5; ++k) {
            const int c = static_cast<int>(threadIdx.x) + k * 1024;
            const float val = c < C ? (a.partial_bf16 ? bf(static_cast<const uint16_t*>(a.partial)[row * C + c])
                                                      : static_cast<const float*>(a.partial)[row * C + c]) : 0.0f;
            v[k] = val;
            s[0] += val * val;
        }
        blockSums<1>(s, sh);
        const float r = rsqrtf(s[0] / C + a.eps);
        uint16_t* o = a.out + row * C;
#pragma unroll
        for (int k = 0; k < 5; ++k) {
            const int c = static_cast<int>(threadIdx.x) + k * 1024;
            if (c < C) o[c] = tobf(bf(a.norm[0][c]) * (v[k] * r));
        }
        return;
    }
    if (n == 1) { if (a.nq == 1) mixCore<1, 1, 1024>(a, row, n, sh, wts, rr); else mixCore<1, 3, 1024>(a, row, n, sh, wts, rr); }
    else if (n == 2) { if (a.nq == 1) mixCore<2, 1, 1024>(a, row, n, sh, wts, rr); else mixCore<2, 3, 1024>(a, row, n, sh, wts, rr); }
    else if (n <= 4) { if (a.nq == 1) mixCore<4, 1, 1024>(a, row, n, sh, wts, rr); else mixCore<4, 3, 1024>(a, row, n, sh, wts, rr); }
    else if (n <= 6) { if (a.nq == 1) mixCore<6, 1, 1024>(a, row, n, sh, wts, rr); else mixCore<6, 3, 1024>(a, row, n, sh, wts, rr); }
    else { if (a.nq == 1) mixCore<7, 1, 1024>(a, row, n, sh, wts, rr); else mixCore<7, 3, 1024>(a, row, n, sh, wts, rr); }
}

__device__ __forceinline__ unsigned mix_arrive_acq_rel(unsigned* p, unsigned v) {
    unsigned old;
    asm volatile("atom.add.acq_rel.gpu.global.u32 %0, [%1], %2;" : "=r"(old) : "l"(p), "r"(v) : "memory");
    return old;
}
__device__ __forceinline__ unsigned mix_ld_acquire_u32(const unsigned* p) {
    unsigned r;
    asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(r) : "l"(p) : "memory");
    return r;
}

// Multi-block single-read residual mix + RMSNorm for C=4608, n<=9, rows<=8 (grid=(9,rows), block=512).
// Non-atomic per-CTA partials (4096 B/row double-buffered scratch) + parallel 16-warp reduction + NQ=1/3 specialization.
template <int NQ>
__device__ __forceinline__ void mixMbCore(const ink2f::MixArgs& a, void* __restrict__ scratch) {
    using namespace ink2f;
    constexpr int kBlocks = 9;
    constexpr int kPartStride = 40; // 9 ss + 27 dots + 3 s + 1 pad
    __shared__ float sh[36 * 16];
    __shared__ float wts[NQ][kMaxBlocks + 1];
    __shared__ float rr[kMaxBlocks + 1];
    __shared__ float r_out[NQ];
    __shared__ unsigned s_base;

    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31, warp = tid >> 5;
    const int bx = static_cast<int>(blockIdx.x);
    const size_t row = blockIdx.y;
    const int C = a.C, n = a.n_blocks + 1;
    const int c = bx * 512 + tid;

    unsigned* row_u = reinterpret_cast<unsigned*>(static_cast<char*>(scratch) + row * 4096);
    if (tid == 0) s_base = mix_ld_acquire_u32(row_u);
    __syncthreads();
    const unsigned base = s_base & ~63u;
    const unsigned slot = (base >> 6) & 1u;
    float* partials = reinterpret_cast<float*>(row_u + 4) + slot * 512;
    float* my_p = partials + bx * kPartStride;

    // Single coalesced read of all n<=9 blocks into registers
    float vals[kMaxBlocks + 1];
    float qv[NQ];
    if (a.query && c < C) {
#pragma unroll
        for (int q = 0; q < NQ; ++q) qv[q] = a.query[static_cast<size_t>(q) * C + c];
    } else {
#pragma unroll
        for (int q = 0; q < NQ; ++q) qv[q] = 0.0f;
    }

    for (int j = 0; j < n; ++j) {
        float x = 0.0f;
        if (c < C) {
            x = j < a.n_blocks
                ? bf(a.blocks[j][row * C + c])
                : (a.partial_bf16 ? bf(static_cast<const uint16_t*>(a.partial)[row * C + c])
                                  : static_cast<const float*>(a.partial)[row * C + c]);
        }
        vals[j] = x;
        const float ws = warpSum(x * x);
        if (lane == 0) sh[j * 16 + warp] = ws;
        if (a.query) {
#pragma unroll
            for (int q = 0; q < NQ; ++q) {
                const float wd = warpSum(qv[q] * x);
                if (lane == 0) sh[(9 + j * NQ + q) * 16 + warp] = wd;
            }
        }
    }
    __syncthreads();

    // Parallel reduction across 16 warps and non-atomic store to this CTA's partial row
    if (tid < n) {
        float sum = 0.0f;
#pragma unroll
        for (int w = 0; w < 16; ++w) sum += sh[tid * 16 + w];
        my_p[tid] = sum;
    } else if (a.query && tid >= 16 && tid < 16 + n * NQ) {
        const int idx = tid - 16;
        float sum = 0.0f;
#pragma unroll
        for (int w = 0; w < 16; ++w) sum += sh[(9 + idx) * 16 + w];
        my_p[9 + idx] = sum;
    }
    __syncthreads();

    if (tid == 0) {
        mix_arrive_acq_rel(row_u, 1u);
        while (static_cast<unsigned>(mix_ld_acquire_u32(row_u) - base) < static_cast<unsigned>(kBlocks)) {}
    }
    __syncthreads();

    float h[NQ];
#pragma unroll
    for (int q = 0; q < NQ; ++q) h[q] = 0.0f;

    if (a.query) {
        // Reduce 9 CTAs' partials in parallel (zero atomics!)
        if (tid < n) {
            float sum = 0.0f;
#pragma unroll
            for (int b = 0; b < kBlocks; ++b) sum += partials[b * kPartStride + tid];
            rr[tid] = rsqrtf(sum / C + 1e-6f);
        } else if (tid >= 16 && tid < 16 + n * NQ) {
            const int idx = tid - 16;
            float sum = 0.0f;
#pragma unroll
            for (int b = 0; b < kBlocks; ++b) sum += partials[b * kPartStride + 9 + idx];
            sh[idx] = sum;
        }
        __syncthreads();
        if (tid < NQ) {
            const float sc = rsqrtf(static_cast<float>(C));
            float* l = wts[tid];
            float m = -INFINITY, t = 0.0f;
            for (int j = 0; j < n; ++j) {
                const float v = sh[j * NQ + tid] * rr[j] * sc;
                l[j] = v;
                m = fmaxf(m, v);
            }
            for (int j = 0; j < n; ++j) t += expf(l[j] - m);
            for (int j = 0; j < n; ++j) l[j] = expf(l[j] - m) / t;
        }
        __syncthreads();
        if (c < C) {
            for (int j = 0; j < n; ++j) {
                const float nv = vals[j] * rr[j];
#pragma unroll
                for (int q = 0; q < NQ; ++q) h[q] += wts[q][j] * nv;
            }
        }
    } else {
        if (c < C) h[0] = vals[0];
    }

#pragma unroll
    for (int q = 0; q < NQ; ++q) {
        const float ws = warpSum(h[q] * h[q]);
        if (lane == 0) sh[q * 16 + warp] = ws;
    }
    __syncthreads();
    if (tid < NQ) {
        float sum = 0.0f;
#pragma unroll
        for (int w = 0; w < 16; ++w) sum += sh[tid * 16 + w];
        my_p[36 + tid] = sum;
    }
    __syncthreads();

    if (tid == 0) {
        const unsigned old2 = mix_arrive_acq_rel(row_u, 1u);
        if (static_cast<unsigned>(old2 - base) == static_cast<unsigned>(2 * kBlocks - 1)) {
            mix_arrive_acq_rel(row_u, 64u - static_cast<unsigned>(2 * kBlocks));
        }
        while (static_cast<unsigned>(mix_ld_acquire_u32(row_u) - base) < 64u) {}
    }
    __syncthreads();

    if (tid < NQ) {
        float sum = 0.0f;
#pragma unroll
        for (int b = 0; b < kBlocks; ++b) sum += partials[b * kPartStride + 36 + tid];
        r_out[tid] = rsqrtf(sum / C + a.eps);
    }
    __syncthreads();

    if (c < C) {
#pragma unroll
        for (int q = 0; q < NQ; ++q) {
            uint16_t* o = a.out + (static_cast<size_t>(q) * a.rows + row) * C;
            o[c] = tobf(bf(a.norm[q][c]) * (h[q] * r_out[q]));
        }
    }
}

extern "C" __global__ void __launch_bounds__(512) tf_ink2_mix_mb(const ink2f::MixArgs a, void* __restrict__ scratch) {
    if (a.nq == 1) mixMbCore<1>(a, scratch);
    else mixMbCore<3>(a, scratch);
}

__device__ __forceinline__ float mix_warp_max(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}
__device__ __forceinline__ int mix_warp_isum(int v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

// Fused multi-block MLP residual mix + RMSNorm + 512-pt FWHT + INT8 quant (C=4608, n<=9, rows<=8, nq=1).
// Each of the 9 CTAs (512 threads) already holds one exact 512-element FWHT block in registers!
extern "C" __global__ void __launch_bounds__(512) tf_ink2_mix_mb_rot512(
    const ink2f::MixArgs a, void* __restrict__ scratch,
    const uint32_t* __restrict__ isign, int8_t* __restrict__ xq, int ldq,
    float* __restrict__ xamax, int* __restrict__ xsum) {
    using namespace ink2f;
    constexpr int kBlocks = 9;
    constexpr int kPartStride = 40;
    __shared__ float sh[576];
    __shared__ float wts[kMaxBlocks + 1];
    __shared__ float rr[kMaxBlocks + 1];
    __shared__ float s_rout;
    __shared__ float s_amax;
    __shared__ unsigned s_base;

    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31, warp = tid >> 5;
    const int bx = static_cast<int>(blockIdx.x);
    const size_t row = blockIdx.y;
    const int C = a.C, n = a.n_blocks + 1;
    const int c = bx * 512 + tid;

    unsigned* row_u = reinterpret_cast<unsigned*>(static_cast<char*>(scratch) + row * 4096);
    if (tid == 0) s_base = mix_ld_acquire_u32(row_u);
    __syncthreads();
    const unsigned base = s_base & ~63u;
    const unsigned slot = (base >> 6) & 1u;
    float* partials = reinterpret_cast<float*>(row_u + 4) + slot * 512;
    float* my_p = partials + bx * kPartStride;

    float vals[kMaxBlocks + 1];
    const float qv = (a.query && c < C) ? a.query[c] : 0.0f;

    for (int j = 0; j < n; ++j) {
        float x = 0.0f;
        if (c < C) {
            x = j < a.n_blocks
                ? bf(a.blocks[j][row * C + c])
                : (a.partial_bf16 ? bf(static_cast<const uint16_t*>(a.partial)[row * C + c])
                                  : static_cast<const float*>(a.partial)[row * C + c]);
        }
        vals[j] = x;
        const float ws = warpSum(x * x);
        if (lane == 0) sh[j * 16 + warp] = ws;
        if (a.query) {
            const float wd = warpSum(qv * x);
            if (lane == 0) sh[(9 + j) * 16 + warp] = wd;
        }
    }
    __syncthreads();

    if (tid < n) {
        float sum = 0.0f;
#pragma unroll
        for (int w = 0; w < 16; ++w) sum += sh[tid * 16 + w];
        my_p[tid] = sum;
    } else if (a.query && tid >= 16 && tid < 16 + n) {
        const int idx = tid - 16;
        float sum = 0.0f;
#pragma unroll
        for (int w = 0; w < 16; ++w) sum += sh[(9 + idx) * 16 + w];
        my_p[9 + idx] = sum;
    }
    __syncthreads();

    if (tid == 0) {
        mix_arrive_acq_rel(row_u, 1u);
        while (static_cast<unsigned>(mix_ld_acquire_u32(row_u) - base) < static_cast<unsigned>(kBlocks)) {}
    }
    __syncthreads();

    float h = 0.0f;
    if (a.query) {
        if (tid < n) {
            float sum = 0.0f;
#pragma unroll
            for (int b = 0; b < kBlocks; ++b) sum += partials[b * kPartStride + tid];
            rr[tid] = rsqrtf(sum / C + 1e-6f);
        } else if (tid >= 16 && tid < 16 + n) {
            const int idx = tid - 16;
            float sum = 0.0f;
#pragma unroll
            for (int b = 0; b < kBlocks; ++b) sum += partials[b * kPartStride + 9 + idx];
            sh[idx] = sum;
        }
        __syncthreads();
        if (tid == 0) {
            const float sc = rsqrtf(static_cast<float>(C));
            float m = -INFINITY, t = 0.0f;
            for (int j = 0; j < n; ++j) {
                const float v = sh[j] * rr[j] * sc;
                wts[j] = v;
                m = fmaxf(m, v);
            }
            for (int j = 0; j < n; ++j) t += expf(wts[j] - m);
            for (int j = 0; j < n; ++j) wts[j] = expf(wts[j] - m) / t;
        }
        __syncthreads();
        if (c < C) {
            for (int j = 0; j < n; ++j) h += wts[j] * (vals[j] * rr[j]);
        }
    } else {
        if (c < C) h = vals[0];
    }

    const float ws = warpSum(h * h);
    if (lane == 0) sh[warp] = ws;
    __syncthreads();
    if (tid == 0) {
        float sum = 0.0f;
#pragma unroll
        for (int w = 0; w < 16; ++w) sum += sh[w];
        my_p[36] = sum;
        if (bx == 0) xsum[row] = 0;
        mix_arrive_acq_rel(row_u, 1u);
        while (static_cast<unsigned>(mix_ld_acquire_u32(row_u) - base) < static_cast<unsigned>(2 * kBlocks)) {}
    }
    __syncthreads();

    if (tid == 0) {
        float sum = 0.0f;
#pragma unroll
        for (int b = 0; b < kBlocks; ++b) sum += partials[b * kPartStride + 36];
        s_rout = rsqrtf(sum / C + a.eps);
    }
    __syncthreads();

    // Write BF16 normalized output (for router) and keep exact BF16-rounded value for FWHT-512
    float y = 0.0f;
    if (c < C) {
        const uint16_t bfu = tobf(bf(a.norm[0][c]) * (h * s_rout));
        a.out[row * C + c] = bfu;
        y = bf(bfu);
        if (isign) {
            const uint32_t word = __ldg(isign + (c >> 5));
            if ((word >> (c & 31)) & 1u) y = -y;
        }
    }

    // 512-point FWHT across this CTA (stages 1..16 via warp shfl, stages 32..256 via sh[512])
#pragma unroll
    for (int st = 1; st < 32; st <<= 1) {
        const float o = __shfl_xor_sync(0xffffffffu, y, st);
        y = (lane & st) ? __fsub_rn(o, y) : __fadd_rn(y, o);
    }
#pragma unroll
    for (int st = 32; st < 512; st <<= 1) {
        sh[tid] = y;
        __syncthreads();
        const float o = sh[tid ^ st];
        __syncthreads();
        y = (tid & st) ? __fsub_rn(o, y) : __fadd_rn(y, o);
    }

    // CTA absmax -> my_p[39] -> Barrier 3 (advances counter by 64)
    const float ay = fabsf(y);
    const float wm = mix_warp_max(ay == ay ? ay : __int_as_float(0x7F800000));
    if (lane == 0) sh[warp] = wm;
    __syncthreads();
    if (tid == 0) {
        float cm = 0.0f;
#pragma unroll
        for (int w = 0; w < 16; ++w) cm = fmaxf(cm, sh[w]);
        my_p[39] = cm;
        const unsigned old3 = mix_arrive_acq_rel(row_u, 1u);
        if (static_cast<unsigned>(old3 - base) == static_cast<unsigned>(3 * kBlocks - 1)) {
            mix_arrive_acq_rel(row_u, 64u - static_cast<unsigned>(3 * kBlocks));
        }
        while (static_cast<unsigned>(mix_ld_acquire_u32(row_u) - base) < 64u) {}
        float gm = 0.0f;
#pragma unroll
        for (int b = 0; b < kBlocks; ++b) gm = fmaxf(gm, partials[b * kPartStride + 39]);
        s_amax = gm;
        if (bx == 0) xamax[row] = (gm == __int_as_float(0x7F800000)) ? __int_as_float(0x7FFFFFFF) : gm;
    }
    __syncthreads();

    const float amax = s_amax;
    const bool bad = (amax == __int_as_float(0x7F800000));
    const float inv = (amax > 0.0f && !bad) ? __fdiv_rn(127.0f, amax) : 0.0f;
    const float yq = bad ? 0.0f : y;
    const uint32_t qb = __float_as_uint(__fadd_rn(__fmul_rn(yq, inv), 12582912.0f));
    const int8_t qi = static_cast<int8_t>(qb & 255u);
    if (c < ldq) xq[row * ldq + c] = qi;

    const int wis = mix_warp_isum(static_cast<int>(qi));
    if (lane == 0) sh[warp] = __int_as_float(wis);
    __syncthreads();
    if (tid == 0) {
        int tot = 0;
#pragma unroll
        for (int w = 0; w < 16; ++w) tot += __float_as_int(sh[w]);
        atomicAdd(xsum + row, tot);
    }
}

// Fused post-attn static causal conv (mode 1) + optional boundary copy + mix_mb_rot512.
extern "C" __global__ void __launch_bounds__(512) tf_ink2_conv_mix_mb_rot512(
    const ink2f::MixArgs a, void* __restrict__ scratch,
    const uint32_t* __restrict__ isign, int8_t* __restrict__ xq, int ldq,
    float* __restrict__ xamax, int* __restrict__ xsum,
    const uint16_t* __restrict__ conv_x, const float* __restrict__ conv_state_in, float* __restrict__ conv_state_out,
    const uint16_t* __restrict__ conv_w, const uint16_t* __restrict__ base_in, uint16_t* __restrict__ copy_dst,
    float* __restrict__ resid_out, const int4* __restrict__ segs, float* __restrict__ hist,
    long long state_stride, int multi_row_stream, int mode2) {
    using namespace ink2f;
    constexpr int kBlocks = 9;
    constexpr int kPartStride = 40;
    __shared__ float sh[576];
    __shared__ float wts[kMaxBlocks + 1];
    __shared__ float rr[kMaxBlocks + 1];
    __shared__ float s_rout;
    __shared__ float s_amax;
    __shared__ unsigned s_base;

    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31, warp = tid >> 5;
    const int bx = static_cast<int>(blockIdx.x);
    const size_t row = blockIdx.y;
    const int C = a.C, n = a.n_blocks + 1;
    const int c = bx * 512 + tid;

    // Fused static causal conv (mode 1) + optional block-boundary copy on channel c
    float res_c = 0.0f;
    uint16_t b_raw_c = 0u;
    if (c < C) {
        const int4 sg = (!multi_row_stream && segs) ? segs[row] : make_int4(static_cast<int>(row), 1, 0, 0);
        const float* st_in = conv_state_in + static_cast<long long>(sg.z) * state_stride;
        float* st_out = conv_state_out + static_cast<long long>(sg.z) * state_stride;
        const size_t at = row * C + c;
        if (!mode2) {
            b_raw_c = base_in ? base_in[at] : 0u;
            if (copy_dst) copy_dst[at] = b_raw_c;
        }
        const float xv = bf(conv_x[at]);
        if (hist) hist[at] = xv;
        float h0, h1, h2;
        if (multi_row_stream) {
            h0 = (row >= 3) ? bf(conv_x[(row - 3) * C + c]) : st_in[row * C + c];
            h1 = (row >= 2) ? bf(conv_x[(row - 2) * C + c]) : st_in[(1 + row) * C + c];
            h2 = (row >= 1) ? bf(conv_x[(row - 1) * C + c]) : st_in[(2 + row) * C + c];
        } else {
            h0 = st_in[c];
            h1 = st_in[C + c];
            h2 = st_in[2 * C + c];
        }
        const uint2 ww = __ldg(reinterpret_cast<const uint2*>(conv_w + static_cast<size_t>(c) * 4));
        const float w0 = bf(static_cast<uint16_t>(ww.x & 0xffffu));
        const float w1 = bf(static_cast<uint16_t>(ww.x >> 16));
        const float w2 = bf(static_cast<uint16_t>(ww.y & 0xffffu));
        const float w3 = bf(static_cast<uint16_t>(ww.y >> 16));
        float y = w0 * h0 + w1 * h1;
        y += w2 * h2;
        y += w3 * xv;
        y = (y + xv) / 2.2360679774997896f;
        if (mode2) {
            const uint16_t p_bf = tobf(resid_out[at] + bf(tobf(y)));
            if (copy_dst) copy_dst[at] = p_bf;
            res_c = bf(p_bf);
        } else {
            const float bv = copy_dst ? 0.0f : bf(b_raw_c);
            res_c = bv + bf(tobf(y));
            resid_out[at] = res_c;
        }
        if (!multi_row_stream || row + 1 == static_cast<size_t>(gridDim.y)) {
            st_out[c] = h1;
            st_out[C + c] = h2;
            st_out[2 * C + c] = xv;
        }
    }

    unsigned* row_u = reinterpret_cast<unsigned*>(static_cast<char*>(scratch) + row * 4096);
    if (tid == 0) s_base = mix_ld_acquire_u32(row_u);
    __syncthreads();
    const unsigned base = s_base & ~63u;
    const unsigned slot = (base >> 6) & 1u;
    float* partials = reinterpret_cast<float*>(row_u + 4) + slot * 512;
    float* my_p = partials + bx * kPartStride;

    float vals[kMaxBlocks + 1];
    const float qv = (a.query && c < C) ? a.query[c] : 0.0f;

    for (int j = 0; j < n; ++j) {
        float x = 0.0f;
        if (c < C) {
            if (j < a.n_blocks) {
                x = (!mode2 && copy_dst && j == a.n_blocks - 1) ? bf(b_raw_c) : bf(a.blocks[j][row * C + c]);
            } else {
                x = res_c;
            }
        }
        vals[j] = x;
        const float ws = warpSum(x * x);
        if (lane == 0) sh[j * 16 + warp] = ws;
        if (a.query) {
            const float wd = warpSum(qv * x);
            if (lane == 0) sh[(9 + j) * 16 + warp] = wd;
        }
    }
    __syncthreads();

    if (tid < n) {
        float sum = 0.0f;
#pragma unroll
        for (int w = 0; w < 16; ++w) sum += sh[tid * 16 + w];
        my_p[tid] = sum;
    } else if (a.query && tid >= 16 && tid < 16 + n) {
        const int idx = tid - 16;
        float sum = 0.0f;
#pragma unroll
        for (int w = 0; w < 16; ++w) sum += sh[(9 + idx) * 16 + w];
        my_p[9 + idx] = sum;
    }
    __syncthreads();

    if (tid == 0) {
        mix_arrive_acq_rel(row_u, 1u);
        while (static_cast<unsigned>(mix_ld_acquire_u32(row_u) - base) < static_cast<unsigned>(kBlocks)) {}
    }
    __syncthreads();

    float h = 0.0f;
    if (a.query) {
        if (tid < n) {
            float sum = 0.0f;
#pragma unroll
            for (int b = 0; b < kBlocks; ++b) sum += partials[b * kPartStride + tid];
            rr[tid] = rsqrtf(sum / C + 1e-6f);
        } else if (tid >= 16 && tid < 16 + n) {
            const int idx = tid - 16;
            float sum = 0.0f;
#pragma unroll
            for (int b = 0; b < kBlocks; ++b) sum += partials[b * kPartStride + 9 + idx];
            sh[idx] = sum;
        }
        __syncthreads();
        if (tid == 0) {
            const float sc = rsqrtf(static_cast<float>(C));
            float m = -INFINITY, t = 0.0f;
            for (int j = 0; j < n; ++j) {
                const float v = sh[j] * rr[j] * sc;
                wts[j] = v;
                m = fmaxf(m, v);
            }
            for (int j = 0; j < n; ++j) t += expf(wts[j] - m);
            for (int j = 0; j < n; ++j) wts[j] = expf(wts[j] - m) / t;
        }
        __syncthreads();
        if (c < C) {
            for (int j = 0; j < n; ++j) h += wts[j] * (vals[j] * rr[j]);
        }
    } else {
        if (c < C) h = vals[0];
    }

    const float ws = warpSum(h * h);
    if (lane == 0) sh[warp] = ws;
    __syncthreads();
    if (tid == 0) {
        float sum = 0.0f;
#pragma unroll
        for (int w = 0; w < 16; ++w) sum += sh[w];
        my_p[36] = sum;
        if (bx == 0) xsum[row] = 0;
        mix_arrive_acq_rel(row_u, 1u);
        while (static_cast<unsigned>(mix_ld_acquire_u32(row_u) - base) < static_cast<unsigned>(2 * kBlocks)) {}
    }
    __syncthreads();

    if (tid == 0) {
        float sum = 0.0f;
#pragma unroll
        for (int b = 0; b < kBlocks; ++b) sum += partials[b * kPartStride + 36];
        s_rout = rsqrtf(sum / C + a.eps);
    }
    __syncthreads();

    // Write BF16 normalized output (for router) and keep exact BF16-rounded value for FWHT-512
    float y = 0.0f;
    if (c < C) {
        const uint16_t bfu = tobf(bf(a.norm[0][c]) * (h * s_rout));
        a.out[row * C + c] = bfu;
        y = bf(bfu);
        if (isign) {
            const uint32_t word = __ldg(isign + (c >> 5));
            if ((word >> (c & 31)) & 1u) y = -y;
        }
    }

    // 512-point FWHT across this CTA (stages 1..16 via warp shfl, stages 32..256 via sh[512])
#pragma unroll
    for (int st = 1; st < 32; st <<= 1) {
        const float o = __shfl_xor_sync(0xffffffffu, y, st);
        y = (lane & st) ? __fsub_rn(o, y) : __fadd_rn(y, o);
    }
#pragma unroll
    for (int st = 32; st < 512; st <<= 1) {
        sh[tid] = y;
        __syncthreads();
        const float o = sh[tid ^ st];
        __syncthreads();
        y = (tid & st) ? __fsub_rn(o, y) : __fadd_rn(y, o);
    }

    // CTA absmax -> my_p[39] -> Barrier 3 (advances counter by 64)
    const float ay = fabsf(y);
    const float wm = mix_warp_max(ay == ay ? ay : __int_as_float(0x7F800000));
    if (lane == 0) sh[warp] = wm;
    __syncthreads();
    if (tid == 0) {
        float cm = 0.0f;
#pragma unroll
        for (int w = 0; w < 16; ++w) cm = fmaxf(cm, sh[w]);
        my_p[39] = cm;
        const unsigned old3 = mix_arrive_acq_rel(row_u, 1u);
        if (static_cast<unsigned>(old3 - base) == static_cast<unsigned>(3 * kBlocks - 1)) {
            mix_arrive_acq_rel(row_u, 64u - static_cast<unsigned>(3 * kBlocks));
        }
        while (static_cast<unsigned>(mix_ld_acquire_u32(row_u) - base) < 64u) {}
        float gm = 0.0f;
#pragma unroll
        for (int b = 0; b < kBlocks; ++b) gm = fmaxf(gm, partials[b * kPartStride + 39]);
        s_amax = gm;
        if (bx == 0) xamax[row] = (gm == __int_as_float(0x7F800000)) ? __int_as_float(0x7FFFFFFF) : gm;
    }
    __syncthreads();

    const float amax = s_amax;
    const bool bad = (amax == __int_as_float(0x7F800000));
    const float inv = (amax > 0.0f && !bad) ? __fdiv_rn(127.0f, amax) : 0.0f;
    const float yq = bad ? 0.0f : y;
    const uint32_t qb = __float_as_uint(__fadd_rn(__fmul_rn(yq, inv), 12582912.0f));
    const int8_t qi = static_cast<int8_t>(qb & 255u);
    if (c < ldq) xq[row * ldq + c] = qi;

    const int wis = mix_warp_isum(static_cast<int>(qi));
    if (lane == 0) sh[warp] = __int_as_float(wis);
    __syncthreads();
    if (tid == 0) {
        int tot = 0;
#pragma unroll
        for (int w = 0; w < 16; ++w) tot += __float_as_int(sh[w]);
        atomicAdd(xsum + row, tot);
    }
}

// 1-warp-per-(row, out) uint4 rowdot: full GPU saturation (1u/8u/16u), fused act==2 BF16 round, bit-exact.
extern "C" __global__ void __launch_bounds__(32) tf_ink2_rowdot_warp(const uint16_t* __restrict__ x,
                                                                     const uint16_t* __restrict__ W,
                                                                     void* __restrict__ out, int J, int C,
                                                                     int out_bf16, int act) {
    using namespace ink2f;
    const int lane = threadIdx.x, j = static_cast<int>(blockIdx.y);
    const size_t row = blockIdx.x;
    const uint16_t* xr = x + row * C;
    const uint16_t* wr = W + static_cast<size_t>(j) * C;
    __shared__ __align__(16) uint16_t xs[256], ws[256];
    float s = 0.0f;
    for (int c0 = 0; c0 < C; c0 += 256) {
        *reinterpret_cast<uint4*>(&xs[lane * 8]) = __ldg(reinterpret_cast<const uint4*>(xr + c0 + lane * 8));
        *reinterpret_cast<uint4*>(&ws[lane * 8]) = __ldg(reinterpret_cast<const uint4*>(wr + c0 + lane * 8));
        __syncwarp();
#pragma unroll
        for (int m = 0; m < 8; ++m) s += bf(xs[m * 32 + lane]) * bf(ws[m * 32 + lane]);
        __syncwarp();
    }
    s = warpSum(s);
    if (lane != 0) return;
    if (act == 1) s = 1.0f / (1.0f + expf(-s));
    else if (act == 2) s = bfr(s);
    if (out_bf16) static_cast<uint16_t*>(out)[row * J + j] = tobf(s);
    else static_cast<float*>(out)[row * J + j] = s;
}

// Fused K+V short causal conv (blockIdx.y spans 2*streams: kind = y/streams, stream = y%streams); bit-exact.
extern "C" __global__ void __launch_bounds__(128) tf_ink2_conv_kv(const ink2f::ConvArgs ka, const ink2f::ConvArgs va, int streams) {
    using namespace ink2f;
    const int kind = static_cast<int>(blockIdx.y) / streams, sy = static_cast<int>(blockIdx.y) - kind * streams;
    const ConvArgs a = kind == 0 ? ka : va;
    const int c = blockIdx.x * blockDim.x + threadIdx.x, C = a.C, r0 = blockIdx.z * 32, hd = a.dyn ? c / (C / a.heads) : 0;
    const int4 sg = a.segs ? a.segs[sy] : make_int4(0, a.rows, 0, 0);
    if (c >= C || r0 >= sg.y) return;
    float* state = a.state + sg.z * a.state_stride;
    const auto input = [&](int t) { return bf(static_cast<const uint16_t*>(a.x)[static_cast<size_t>(t) * C + c]); };
    const int t0 = sg.x + r0, t1 = sg.x + min(sg.y, r0 + 32), end = sg.x + sg.y;
    float h0 = r0 == 0 ? state[c] : input(t0 - 3), h1 = r0 == 0 ? state[C + c] : input(t0 - 2), h2 = r0 == 0 ? state[2 * C + c] : input(t0 - 1);
    for (int t = t0; t < t1; ++t) {
        const size_t at = static_cast<size_t>(t) * C + c;
        const float x = input(t);
        if (a.hist) a.hist[at] = x;
        float y;
        if (a.dyn) {
            const float* d = a.dyn + (static_cast<size_t>(t) * a.heads + hd) * kConvTaps;
            y = (bf(a.w[c]) + d[0]) * x + (bf(a.w[C + c]) + d[1]) * h2;
            y += (bf(a.w[2 * C + c]) + d[2]) * h1;
            y += (bf(a.w[3 * C + c]) + d[3]) * h0;
            y = (y + x) / 3.0f;
        } else {
            const uint16_t* w = a.w + static_cast<size_t>(c) * kConvTaps;
            y = bf(w[0]) * h0 + bf(w[1]) * h1;
            y += bf(w[2]) * h2;
            y += bf(w[3]) * x;
            y = (y + x) / 2.2360679774997896f;
        }
        a.out[at] = tobf(y);
        h0 = h1; h1 = h2; h2 = x;
    }
    if (r0 != 0) return;
    const bool last = t1 == end;
    state[c] = last ? h0 : input(end - 3);
    state[C + c] = last ? h1 : input(end - 2);
    state[2 * C + c] = last ? h2 : input(end - 1);
}

#include "ops_fast.cuh"
#include "ops_p4.cuh"
#include "ops_p5.cuh"
#define INK2_W3_SELECT
#define INK2_W3_OPS
#include "router_w3.cuh"
