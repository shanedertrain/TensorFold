// FITQ 1.0 packedrow token rows (SPEC 5.7); FAULT 0 = served, 1/2 = planted contract controls.
#pragma once
#include <cuda_bf16.h>
#include <stdint.h>
#include "fitq_codes.cuh"

namespace tf_embed_coded {

// Matches core/fitq_codes.zig Code enum order (0..6).
enum RowCode { T2 = 0, T2P5 = 1, T3 = 2, T3P5 = 3, T4 = 4, T5 = 5, T6 = 6 };

__device__ __forceinline__ uint32_t bits_at(const uint32_t* w, int nw, int x, int n) {
    const int j = x >> 5;
    const uint64_t comb = (uint64_t(w[j]) << 32) | (j + 1 < nw ? w[j + 1] : 0u);
    return uint32_t((comb >> (64 - (x & 31) - n)) & ((1ull << n) - 1));
}

__device__ __forceinline__ uint32_t ring_state(const uint32_t* w, int B, int nw, int e, int L) {
    const int first = ((e - L) % B + B) % B;
    if (first + L <= B) return bits_at(w, nw, first, L);
    const int h = B - first;
    return (bits_at(w, nw, first, h) << (L - h)) | bits_at(w, nw, 0, L - h);
}

__device__ __forceinline__ uint32_t fq10_fine_at(const uint32_t* wf, int t, int f_bits) {
    if (f_bits == 2) return (wf[t >> 2] >> (2 * (t & 3))) & 0x03030303u;
    if (f_bits == 3) {
        const int g = t >> 3, s = t & 7;
        const uint32_t w0 = wf[3 * g], w1 = wf[3 * g + 1];
        const uint32_t w2 = s >= 4 ? wf[3 * g + 2] : 0u;
        if (s == 0) return w0 & 0x07070707u;
        if (s == 1) return (w0 >> 3) & 0x07070707u;
        if (s == 2) return w1 & 0x07070707u;
        if (s == 3) return (w1 >> 3) & 0x07070707u;
        if (s == 4) return w2 & 0x07070707u;
        if (s == 5) return (w2 >> 3) & 0x07070707u;
        if (s == 6) return ((w0 >> 6) & 0x03030303u) | ((w1 >> 4) & 0x04040404u);
        return ((w1 >> 7) & 0x01010101u) | ((w2 >> 5) & 0x06060606u);
    }
    const uint32_t w = wf[t >> 1];
    return (t & 1) ? ((w >> 4) & 0x0F0F0F0Fu) : (w & 0x0F0F0F0Fu);
}

// One thread per step (V=4 values): bf16(fl32(fl32(q - centre) * unit) * fl32(scale[tok])).
template <int FAULT>
__device__ __forceinline__ void rows(const int* __restrict__ ids, const uint32_t* __restrict__ streams,
                                     const uint16_t* __restrict__ scale, __nv_bfloat16* __restrict__ out, int d,
                                     int copies, int code, int V, int L, int kS, int W, float centre, float unit, int nt) {
    using namespace tf_fitq;
    const int64_t r = blockIdx.x;
    const int step = blockIdx.y * nt + threadIdx.x;
    if (step * V >= d) return;
    const int full = d / 256, per = 256 / V, tail = d % 256;
    const int tail_bits = tail / V * kS, tail_words = (tail_bits + 31) / 32;
    const int64_t tok = ids[r];
    const uint32_t* row = streams + tok * int64_t(full * W + tail_words);
    const int p = step / per;
    const int t = step - p * per;
    uint32_t q;
    if (code >= T3P5 && code <= T6) {
        const int n_steps = p < full ? 64 : (tail / 4);
        const int kS_c = (code == T3P5) ? 6 : 8;
        const int f_bits = (code == T3P5 || code == T4) ? 2 : (code == T5) ? 3 : 4;
        const int B_c = n_steps * kS_c;
        const int W_c = (B_c + 31) / 32;
        const int B_ring = p < full ? 32 * W_c : (FAULT == 1 ? 32 * W_c : B_c);
        const uint32_t x = ring_state(row + p * W, B_ring, W_c, (t + 1) * kS_c, L);
        const int tp = FAULT == 2 ? t + 1 : t;
        const uint32_t A = x * fq10_k0(tp & 3);
        uint32_t cv = A - 15u * ((A >> 4) & 0x0F0F0F0Fu);
        if (code != T3P5) {
            const uint32_t B = x * fq10_k1(tp & 3);
            cv += B & 0x0F0F0F0Fu;
        }
        const uint32_t fv = fq10_fine_at(row + p * W + W_c, t, f_bits);
        const uint32_t sc = (code == T5 || code == T6) ? 4u : 1u;
        const uint32_t delta = (code == T5) ? 7u : (code == T6) ? 3u : 4u;
        q = sc * cv + delta * fv;
    } else {
        const int nw = p < full ? W : tail_words;
        const int B = p < full ? 32 * W : (FAULT == 1 ? 32 * tail_words : tail_bits);
        const uint32_t x = ring_state(row + p * W, B, nw, (t + 1) * kS, L);
        q = SyAv4f4::val(x, (FAULT == 2 ? t + 1 : t) & 3);
    }
    const float s = h2f_bits(scale[tok]);
    uint32_t h[2];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        uint32_t v[2];
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const float c = fsub(i2f(int((q >> (16 * i + 8 * j)) & 0xFFu)), centre);
            v[j] = f2bf_bits(fmul(fmul(c, unit), s));
        }
        h[i] = v[0] | (v[1] << 16);
    }
    for (int k = 0; k < copies; ++k) {
        __nv_bfloat16* dst = out + (r * copies + k) * d + int64_t(step) * V;
        if (V == 4) *reinterpret_cast<uint2*>(dst) = make_uint2(h[0], h[1]);
        else *reinterpret_cast<uint32_t*>(dst) = h[0];
    }
}

}  // namespace tf_embed_coded
