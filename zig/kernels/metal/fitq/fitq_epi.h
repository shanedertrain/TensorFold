// FITQ A8 epilogue (SPEC 9.3), the step after every 8-bit matrix: z = (acc - c xsum) (xamax g s_row) a row, the
#pragma once
#ifndef __METAL_VERSION__   // a Metal library is one text with the headers in order (sources.zig)
#include "fitq_num.h"
#endif

// One expert's (or one matrix's) epilogue constants: what the CUDA MoeW / Seg carry.
struct FqEpi {
    FQ_DEV const fq_u16* srow;   // fp16 row scales [n]
    FQ_DEV const fq_u32* osign;  // output sign bits (bit r of word r / 32), null when rot_out = 1
    float g;                     // unit / (127 sqrt(rot_in) sqrt(rot_out)), rounded once from double (host)
    float c;                     // centre c256 / 256 (plain8 128, plain6 32)
    int bo;                      // rot_out: a power of two <= 128
};

// Inverse output rotation of blocks of bo rows over the simdgroup; lane holds rows 4 lane .. 4 lane + 3.
FQ_FN void fq_fwht_out(FQ_TH float* z, uint lane, int bo) {
    float a, b;
    if (bo >= 2) {
        a = z[0]; b = z[1]; z[0] = a + b; z[1] = a - b;
        a = z[2]; b = z[3]; z[2] = a + b; z[3] = a - b;
    }
    if (bo >= 4) {
        a = z[0]; b = z[2]; z[0] = a + b; z[2] = a - b;
        a = z[1]; b = z[3]; z[1] = a + b; z[3] = a - b;
    }
    for (uint dl = 1; dl < 32u && int(4 * dl) < bo; dl <<= 1) {
        const bool up = (lane & dl) != 0u;
        FQ_UNROLL
        for (int q = 0; q < 4; ++q) {
            const float y = fq_shfl_xor(z[q], dl);
            z[q] = up ? y - z[q] : z[q] + y;
        }
    }
}

// Compute 4 epilogue values z[0..3] for rows (blk*128 + 4*lane + 0..3) in registers; returns false if past n.
FQ_FN bool fq_epi_a8_regs(uint lane, FQ_TG const int* acc, int blk, int n, FqEpi e, float xamax, int xsum,
                          FQ_TH float* z) {
    const int row0 = blk * 128 + 4 * int(lane);
    const bool live = row0 < n;
    const float cx = e.c * float(xsum), mg = xamax * e.g;
    FQ_UNROLL
    for (int q = 0; q < 4; ++q) z[q] = fq_epi_z(live ? acc[4 * lane + q] : 0, cx, mg, live ? uint(e.srow[row0 + q]) : 0u);
    fq_fwht_out(z, lane, e.bo);
    if (!live) return false;
    if (e.osign != nullptr) {
        const uint sb = (e.osign[row0 >> 5] >> (row0 & 31)) & 15u;
        FQ_UNROLL
        for (int q = 0; q < 4; ++q) z[q] = fq_fneg_if(z[q], (sb >> q) & 1u);
    }
    return true;
}

// Token row's sums acc[0, 128) of 128-row block blk of a matrix of n rows -> bf16 out[128 blk + r] for rows < n. All
FQ_FN void fq_epi_a8(uint lane, FQ_TG const int* acc, int blk, int n, FqEpi e, float xamax, int xsum,
                     FQ_DEV fq_u16* out) {
    float z[4];
    if (!fq_epi_a8_regs(lane, acc, blk, n, e, xamax, xsum, z)) return;
    const int row0 = blk * 128 + 4 * int(lane);
    FQ_DEV fq_u32* o = (FQ_DEV fq_u32*)(out + row0);
    o[0] = fq_f2bf(z[0]) | (fq_f2bf(z[1]) << 16);
    o[1] = fq_f2bf(z[2]) | (fq_f2bf(z[3]) << 16);
}
