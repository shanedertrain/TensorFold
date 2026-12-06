// Per-head symmetric INT8 global KV helpers (128 int8 + 1 fp16 scale = 130 B/head = 16.25 KiB/tok).
#pragma once

#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include "common/qmm_frag.cuh"

namespace ink2kv8 {

constexpr int kDim = 128;

__device__ __forceinline__ float warpMax(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}

// Quantize 128-dim head (4 floats/lane) to int8 + fp16 scale; layout: q[kv_heads][ring][128], then s[kv_heads][ring].
__device__ __forceinline__ void storeHeadI8(
    uint16_t* __restrict__ cache, long long seg_off, int kv_heads, int ring, int h, int slot,
    const float x[4], int lane) {
    const float amax = warpMax(fmaxf(fmaxf(fabsf(x[0]), fabsf(x[1])), fmaxf(fabsf(x[2]), fabsf(x[3]))));
    const __half sc_h = __float2half_rn(amax * (1.0f / 127.0f));
    const float sc = __half2float(sc_h);
    const float inv = sc > 0.0f ? (1.0f / sc) : 0.0f;
    uint32_t packed = 0u;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int q = min(127, max(-127, __float2int_rn(x[i] * inv)));
        packed |= static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q))) << (8 * i);
    }
    uint8_t* base = reinterpret_cast<uint8_t*>(cache) + static_cast<size_t>(seg_off) * 2;
    const size_t row_idx = static_cast<size_t>(h) * ring + slot;
    *reinterpret_cast<uint32_t*>(base + row_idx * kDim + lane * 4) = packed;
    if (lane == 0) {
        uint16_t* scales = reinterpret_cast<uint16_t*>(base + static_cast<size_t>(kv_heads) * ring * kDim);
        scales[row_idx] = __half_as_ushort(sc_h);
    }
}

// Fast exact scale-free int8x4 -> bf16x4: integers in [-128,127] are exact in BF16 (top 16 bits of FP32).
__device__ __forceinline__ void i8x4ToBf16x4(uint32_t w, uint32_t& b0, uint32_t& b1) {
    const uint32_t u = w ^ 0x80808080u;
    const uint32_t f0 = __float_as_uint(__uint_as_float(__byte_perm(u, 0x4b000000u, 0x7650)) - 8388736.0f);
    const uint32_t f1 = __float_as_uint(__uint_as_float(__byte_perm(u, 0x4b000000u, 0x7651)) - 8388736.0f);
    const uint32_t f2 = __float_as_uint(__uint_as_float(__byte_perm(u, 0x4b000000u, 0x7652)) - 8388736.0f);
    const uint32_t f3 = __float_as_uint(__uint_as_float(__byte_perm(u, 0x4b000000u, 0x7653)) - 8388736.0f);
    b0 = __byte_perm(f0, f1, 0x7632);
    b1 = __byte_perm(f2, f3, 0x7632);
}

// Fast exact int8x4 -> bf16x4 using PRMT + FP32 FADD (zero I2F pipe) + packed cvt.rn.bf16x2.f32.
__device__ __forceinline__ void deq4ToBf16(uint32_t w, float sc, uint32_t& lo, uint32_t& hi) {
    const uint32_t u = w ^ 0x80808080u;
    const float f0 = (__uint_as_float(__byte_perm(u, 0x4b000000u, 0x7650)) - 8388736.0f) * sc;
    const float f1 = (__uint_as_float(__byte_perm(u, 0x4b000000u, 0x7651)) - 8388736.0f) * sc;
    const float f2 = (__uint_as_float(__byte_perm(u, 0x4b000000u, 0x7652)) - 8388736.0f) * sc;
    const float f3 = (__uint_as_float(__byte_perm(u, 0x4b000000u, 0x7653)) - 8388736.0f) * sc;
    const __nv_bfloat162 b01 = __floats2bfloat162_rn(f0, f1);
    const __nv_bfloat162 b23 = __floats2bfloat162_rn(f2, f3);
    lo = *reinterpret_cast<const uint32_t*>(&b01);
    hi = *reinterpret_cast<const uint32_t*>(&b23);
}

// Dequantize 8 int8 values (uint2) with fp16 scale `sc` into 8 packed bf16 values (uint4).
__device__ __forceinline__ uint4 deq8ToBf16(uint2 q8, float sc) {
    uint4 out;
    deq4ToBf16(q8.x, sc, out.x, out.y);
    deq4ToBf16(q8.y, sc, out.z, out.w);
    return out;
}

// Load and dequantize 8 elements at (kvh, slot, col) from per-head symmetric int8 cache; zeros when `!in`.
__device__ __forceinline__ uint4 loadDeq8(
    const uint16_t* __restrict__ cache, long long seg_off, int kv_heads, int ring, int kvh, size_t slot, int col,
    bool in) {
    if (!in) return make_uint4(0u, 0u, 0u, 0u);
    const uint8_t* base = reinterpret_cast<const uint8_t*>(cache) + static_cast<size_t>(seg_off) * 2;
    const size_t row_idx = static_cast<size_t>(kvh) * ring + slot;
    const uint2 q8 = __ldg(reinterpret_cast<const uint2*>(base + row_idx * kDim + col));
    const uint16_t* scales = reinterpret_cast<const uint16_t*>(base + static_cast<size_t>(kv_heads) * ring * kDim);
    const float sc = __half2float(__ushort_as_half(__ldg(scales + row_idx)));
    return deq8ToBf16(q8, sc);
}

// Base pointers for head `kvh` inside a stream slot's int8 K (or V) cache.
__device__ __forceinline__ const uint8_t* qHeadPtr(const uint16_t* cache, long long seg_off, int ring, int kvh) {
    const uint8_t* base = reinterpret_cast<const uint8_t*>(cache) + static_cast<size_t>(seg_off) * 2;
    return base + static_cast<size_t>(kvh) * ring * kDim;
}

__device__ __forceinline__ const uint16_t* sHeadPtr(
    const uint16_t* cache, long long seg_off, int kv_heads, int ring, int kvh) {
    const uint8_t* base = reinterpret_cast<const uint8_t*>(cache) + static_cast<size_t>(seg_off) * 2;
    return reinterpret_cast<const uint16_t*>(base + static_cast<size_t>(kv_heads) * ring * kDim) +
           static_cast<size_t>(kvh) * ring;
}

// Async cp.async load of KEYS int8 rows + fp16 scales into SMEM (does NOT commit; caller commits).
template <int KEYS, int THREADS>
__device__ __forceinline__ void cpRowsI8(
    uint8_t* qdst, uint16_t* sdst, const uint8_t* __restrict__ qsrc, const uint16_t* __restrict__ ssrc,
    int ring, int kt, int k_lo, int k_hi) {
    const size_t slot0 = (kt < ring) ? static_cast<size_t>(kt) : static_cast<size_t>(kt % ring);
#pragma unroll
    for (int e = static_cast<int>(threadIdx.x); e < KEYS * (kDim / 16); e += THREADS) {
        const int key = e >> 3, c16 = e & 7;
        const int kp = kt + key;
        const bool in = kp >= k_lo && kp <= k_hi;
        tf_common::cp16z(qdst + e * 16, qsrc + (slot0 + (in ? key : 0)) * kDim + c16 * 16, in);
    }
    if (static_cast<int>(threadIdx.x) < (KEYS / 8)) {
        const int key0 = static_cast<int>(threadIdx.x) * 8;
        const int kp0 = kt + key0;
        const bool in_s = (kp0 + 7) >= k_lo && kp0 <= k_hi;
        tf_common::cp16z(sdst + key0, ssrc + slot0 + key0, in_s);
    }
}

// Cooperative SMEM int8 -> XOR-swizzled BF16 unpack (2 x uint4/thread for 32x128@128t or 64x128@256t).
template <int KEYS, int THREADS>
__device__ __forceinline__ void unpackSwizI8(
    uint16_t* bdst, const uint8_t* qsrc, const uint16_t* ssrc, int kt, int k_lo, int k_hi) {
#pragma unroll
    for (int e = static_cast<int>(threadIdx.x); e < KEYS * (kDim / 16); e += THREADS) {
        const int key = e >> 3, c16 = e & 7;
        const int kp = kt + key;
        const bool in = kp >= k_lo && kp <= k_hi;
        uint4 v0 = make_uint4(0u, 0u, 0u, 0u), v1 = make_uint4(0u, 0u, 0u, 0u);
        if (in) {
            const uint4 q16 = *reinterpret_cast<const uint4*>(qsrc + e * 16);
            const float sc = __half2float(__ushort_as_half(ssrc[key]));
            deq4ToBf16(q16.x, sc, v0.x, v0.y);
            deq4ToBf16(q16.y, sc, v0.z, v0.w);
            deq4ToBf16(q16.z, sc, v1.x, v1.y);
            deq4ToBf16(q16.w, sc, v1.z, v1.w);
        }
        const int c0 = c16 * 2;
        *reinterpret_cast<uint4*>(bdst + key * kDim + ((c0 ^ (key & 7)) << 3)) = v0;
        *reinterpret_cast<uint4*>(bdst + key * kDim + (((c0 + 1) ^ (key & 7)) << 3)) = v1;
    }
}

// Cooperative scale-free SMEM int8 -> XOR-swizzled BF16 unpack (scales folded into QK^T scores and PV P).
template <int KEYS, int THREADS>
__device__ __forceinline__ void unpackSwizI8NoScale(uint16_t* bdst, const uint8_t* qsrc) {
#pragma unroll
    for (int e = static_cast<int>(threadIdx.x); e < KEYS * (kDim / 16); e += THREADS) {
        const int key = e >> 3, c16 = e & 7;
        const uint4 q16 = *reinterpret_cast<const uint4*>(qsrc + e * 16);
        uint4 v0, v1;
        i8x4ToBf16x4(q16.x, v0.x, v0.y);
        i8x4ToBf16x4(q16.y, v0.z, v0.w);
        i8x4ToBf16x4(q16.z, v1.x, v1.y);
        i8x4ToBf16x4(q16.w, v1.z, v1.w);
        const int c0 = c16 * 2;
        *reinterpret_cast<uint4*>(bdst + key * kDim + ((c0 ^ (key & 7)) << 3)) = v0;
        *reinterpret_cast<uint4*>(bdst + key * kDim + (((c0 + 1) ^ (key & 7)) << 3)) = v1;
    }
}

}  // namespace ink2kv8
