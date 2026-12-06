// FITQ producer (SPEC 7.1, 9.2-9.3), the step before every 8-bit matrix: input signs, Hadamard blocks of rot_in
#pragma once
#ifndef __METAL_VERSION__   // a Metal library is one text with the headers in order (sources.zig)
#include "fitq_num.h"
#endif

// Values a thread passes through threadgroup memory a round, in stages wider than a simdgroup.
#define FQ_ROT_XCH 4

// One producer threadgroup's memory (16.3 KB): the exchange rounds, then the simdgroups' maxima and sums.
struct FqRotSmem {
    float xs[1024 * FQ_ROT_XCH];
    float mx[32];
    int sum[32];
};

// Threads of a producer threadgroup for D values at E a thread (multiple of 32; extra threads hold zeros).
FQ_FN int fq_rot_threads(int D, int E) { return (D + 32 * E - 1) / (32 * E) * 32; }

// The Hadamard stages of block BS over the threadgroup's values, E consecutive values a thread: distances below E in
template <int E, int BS> FQ_FN void fq_rot_stages(fq_ids id, FQ_TG FqRotSmem* sm, FQ_TH float* x) {
    FQ_UNROLL
    for (int h = 1; h < BS; h <<= 1) {
        if (h < E) {
            FQ_UNROLL
            for (int j = 0; j < E; ++j)
                if (!(j & h)) {
                    const float a = x[j], b = x[j + h];
                    x[j] = a + b;
                    x[j + h] = a - b;
                }
        } else if (h < 32 * E) {
            const uint dl = uint(h / E), up = (id.lane & dl) ? 1u : 0u;
            FQ_UNROLL
            for (int j = 0; j < E; ++j) {
                const float y = fq_shfl_xor(x[j], dl);
                x[j] = up ? y - x[j] : x[j] + y;
            }
        } else {
            const uint dt = uint(h / E), up = (id.tid & dt) ? 1u : 0u;
            FQ_UNROLL
            for (int c = 0; c < E; c += FQ_ROT_XCH) {
                fq_tg_barrier();
                FQ_UNROLL
                for (int j = 0; j < FQ_ROT_XCH; ++j) sm->xs[id.tid * FQ_ROT_XCH + j] = x[c + j];
                fq_tg_barrier();
                FQ_UNROLL
                for (int j = 0; j < FQ_ROT_XCH; ++j) {
                    const float y = sm->xs[(id.tid ^ dt) * FQ_ROT_XCH + j];
                    x[c + j] = up ? y - x[c + j] : x[c + j] + y;
                }
            }
        }
    }
}

// Extra rows that receive a producer's int8 row: rows[i] >= 0 of q (pitch ldq), with amax[rows[i]] and sum[rows[i]]
struct FqRotDst {
    FQ_DEV fq_i8* q;
    int ldq;
    FQ_DEV float* amax;
    FQ_DEV int* sum;
    FQ_TG const int* rows;
    int nrows;
};

// absmax of the rotated row, a = RNE(x 127 / amax) as int8 [0, ldq) (zeros past D), xamax and xsum of the row; to q1
template <int E>
FQ_FN void fq_rot_quant2(fq_ids id, FQ_TG FqRotSmem* sm, FQ_TH float* x, FQ_DEV fq_i8* q1, FQ_DEV float* amax1,
                         FQ_DEV int* sum1, FqRotDst d) {
    const float inf = fq_as_float(0x7F800000u);
    float m = 0.0f;
    FQ_UNROLL
    for (int j = 0; j < E; ++j) {
        const float a = fq_fabs(x[j]);
        m = fq_fmax(m, a == a ? a : inf);
    }
    m = fq_simd_max(m);
    if (id.lane == 0) sm->mx[id.sg] = m;
    fq_tg_barrier();
    float amax = sm->mx[0];
    for (uint i = 1; i < id.nsg; ++i) amax = fq_fmax(amax, sm->mx[i]);
    const bool bad = amax == inf;
    const float s = amax > 0.0f && !bad ? fq_div(127.0f, amax) : 0.0f;
    const int base = int(id.tid) * E;
    int sum = 0;
    FQ_UNROLL
    for (int k = 0; k < E / 4; ++k) {
        uint w = 0;
        FQ_UNROLL
        for (int i = 0; i < 4; ++i) {
            const uint r = fq_as_uint((bad ? 0.0f : x[4 * k + i]) * s + 12582912.0f) & 255u;
            sum += int(fq_i8(fq_u8(r)));
            w |= r << (8 * i);
        }
        if (base + 4 * k < d.ldq) {
            if (q1 != nullptr) ((FQ_DEV fq_u32*)q1)[base / 4 + k] = w;
            for (int i = 0; i < d.nrows; ++i)
                if (d.rows[i] >= 0) ((FQ_DEV fq_u32*)(d.q + size_t(d.rows[i]) * d.ldq))[base / 4 + k] = w;
        }
    }
    sum = fq_simd_sum(sum);
    if (id.lane == 0) sm->sum[id.sg] = sum;
    fq_tg_barrier();
    if (id.tid == 0) {
        int tot = 0;
        for (uint i = 0; i < id.nsg; ++i) tot += sm->sum[i];
        const float am = bad ? fq_as_float(0x7FFFFFFFu) : amax;
        if (q1 != nullptr) {
            *amax1 = am;
            *sum1 = tot;
        }
        for (int i = 0; i < d.nrows; ++i)
            if (d.rows[i] >= 0) {
                d.amax[d.rows[i]] = am;
                d.sum[d.rows[i]] = tot;
            }
    }
    fq_tg_barrier();   // sm is free for the threadgroup's next row
}

// The one-row form: q[0, ldq), *xamax, *xsum.
template <int E>
FQ_FN void fq_rot_quant(fq_ids id, FQ_TG FqRotSmem* sm, FQ_TH float* x, FQ_DEV fq_i8* q, int ldq, FQ_DEV float* xamax,
                        FQ_DEV int* xsum) {
    FqRotDst d;
    d.q = nullptr;
    d.ldq = ldq;
    d.amax = nullptr;
    d.sum = nullptr;
    d.rows = nullptr;
    d.nrows = 0;
    fq_rot_quant2<E>(id, sm, x, q, xamax, xsum, d);
}

// One bf16 row in[0, D) with input signs sg (null: none) -> q, xamax, xsum; fq_rot_threads(D, E) threads or more.
template <int E, int BS>
FQ_FN void fq_rot_row(fq_ids id, FQ_TG FqRotSmem* sm, const FQ_DEV fq_u16* in, int D, const FQ_DEV fq_u32* sg,
                      FQ_DEV fq_i8* q, int ldq, FQ_DEV float* xamax, FQ_DEV int* xsum) {
    static_assert(E >= 4 && E % FQ_ROT_XCH == 0 && (E & (E - 1)) == 0, "values a thread: a power of two >= 4");
    const int base = int(id.tid) * E;
    float x[E];
    FQ_UNROLL
    for (int j = 0; j < E; ++j) {
        const int i = base + j;
        x[j] = i < D ? fq_bf2f(in[i]) : 0.0f;
        if (sg != nullptr && i < D) x[j] = fq_fneg_if(x[j], fq_sign_bit(sg, i));
    }
    fq_rot_stages<E, BS>(id, sm, x);
    fq_rot_quant<E>(id, sm, x, q, ldq, xamax, xsum);
}

// A routed expert's SiLU row and its down producer in one pass: act = bf16(silu(gate) * up) of h = gate | up (2 I
template <int E, int BS>
FQ_FN void fq_act_rot_row(fq_ids id, FQ_TG FqRotSmem* sm, const FQ_DEV fq_u16* h, int I, FQ_DEV fq_u16* act,
                          const FQ_DEV fq_u32* sg, FQ_DEV fq_i8* q, int ldq, FQ_DEV float* xamax, FQ_DEV int* xsum) {
    static_assert(E >= 4 && E % FQ_ROT_XCH == 0 && (E & (E - 1)) == 0, "values a thread: a power of two >= 4");
    const int base = int(id.tid) * E;
    float x[E];
    FQ_UNROLL
    for (int j = 0; j < E; ++j) {
        const int i = base + j;
        x[j] = 0.0f;
        if (i < I) {
            const float g = fq_bf2f(h[i]), u = fq_bf2f(h[I + i]);
            const uint a = fq_f2bf(fq_div(g, 1.0f + fq_exp(-g)) * u);
            act[i] = fq_u16(a);
            x[j] = fq_bf2f(a);
            if (sg != nullptr) x[j] = fq_fneg_if(x[j], fq_sign_bit(sg, i));
        }
    }
    fq_rot_stages<E, BS>(id, sm, x);
    fq_rot_quant<E>(id, sm, x, q, ldq, xamax, xsum);
}
