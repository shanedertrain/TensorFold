// FITQ 8-bit route's exact number helpers (the CUDA fitq_common.cuh's): bit conversions and one IEEE op each. Every
#pragma once
#ifndef __METAL_VERSION__   // a Metal library is one text with the headers in order (sources.zig); the CPU includes
#include "fitq_simt.h"
#endif

// x with its sign bit flipped when bit is 1
FQ_FN float fq_fneg_if(float x, uint bit) { return fq_as_float(fq_as_uint(x) ^ (bit << 31)); }

// bf16 bits to fp32 (exact)
FQ_FN float fq_bf2f(uint b) { return fq_as_float((b & 0xFFFFu) << 16); }

// fp32 to bf16 bits, round to nearest even, NaN kept quiet
FQ_FN uint fq_f2bf(float f) {
    const uint u = fq_as_uint(f);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return (u >> 16) | 0x40u;
    return (u + 0x7FFFu + ((u >> 16) & 1u)) >> 16;
}

// fp16 bits to fp32, exact (subnormals included); integer-only, the same on every GPU
FQ_FN float fq_h2f(uint h) {
    const uint s = (h >> 15 & 1u) << 31, e = (h >> 10) & 31u, m = h & 1023u;
    if (e == 0u) {
        if (m == 0u) return fq_as_float(s);
        const float v = float(m) * (1.0f / 16777216.0f);
        return s ? -v : v;
    }
    if (e == 31u) return fq_as_float(s | 0x7F800000u | (m << 13));
    return fq_as_float(s | ((e + 112u) << 23) | (m << 13));
}

// Sign bit i of a packed sign vector (bit i % 32 of word i / 32)
FQ_FN uint fq_sign_bit(const FQ_DEV fq_u32* s, int i) { return (s[i >> 5] >> (i & 31)) & 1u; }

// The A8 epilogue's z = (float(acc) - c float(xsum)) (amax g s_row), split as the CUDA epi_z: cx = c * float(xsum)
FQ_FN float fq_epi_z(int acc, float cx, float mg, uint srow) { return (float(acc) - cx) * (mg * fq_h2f(srow)); }
