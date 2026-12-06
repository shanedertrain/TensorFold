// FITQ 1.0 tile decoders (SPEC 6) for Metal and the CPU from one text: the same values as CUDA fitq_codes.cuh.
#ifndef FITQ_DECODE_H
#define FITQ_DECODE_H

#ifndef FQ_FN
#include <cstdint>
typedef uint32_t fq_u32;
#define FQ_FN static inline
#define FQ_UNROLL
#endif

// The 32 stream bits ending at stream bit e of a ring of WORDS words (MSB-first stream, newest bit lowest).
template <int WORDS, class P> FQ_FN fq_u32 fq_win32(P w, int e) {
    const int nb = 32 * WORDS;
    const int b = ((e - 32) % nb + nb) % nb, i0 = b >> 5, r = b & 31;
    const fq_u32 hi = w[i0], lo = w[(i0 + 1) % WORDS];
    return r == 0 ? hi : (hi << r) | (lo >> (32 - r));
}

// SyAv family (SPEC 6.4): V 4, L 32, phase t mod 4; shared across t2, t2p5, t3.
template <int KS, int W, int QC> struct FqSyAv {
    enum { WORDS = W, XOR8 = 0x80, QBITS = KS, QCHUNK = QC, TURN = 1 };
    static fq_u32 val(fq_u32 x, int p) {
        const fq_u32 r1 = x * (p == 0 ? 0x229C08B7u : p == 1 ? 0x1721C301u : p == 2 ? 0x1CBE79B1u : 0xEF93FDEDu);
        return (r1 & 0x87878787u) * 0x11u + r1;
    }
    template <class P> static fq_u32 quad(P w, int q) { return val(fq_win32<WORDS>(w, (q + 1) * KS), q & 3); }
};
typedef FqSyAv<8, 16, 4> Fq10T2;
typedef FqSyAv<10, 20, 16> Fq10T2p5;
typedef FqSyAv<12, 24, 8> Fq10T3;

// Plain 8-bit (SPEC 5.2): stored bytes, centre 128.
struct FqT8 {
    enum { WORDS = 64, XOR8 = 0x80, QBITS = 32, QCHUNK = 1, TURN = 0 };
    template <class P> static fq_u32 quad(P w, int q) { return w[q]; }
};

// FITQ 1.0 split-trellis V=4 family (SPEC 6.1, 6.5a, 6.6): t3p5, t4, t5, t6.
FQ_FN fq_u32 fq10_k0(int p) {
    return p == 0 ? 0xA4B0A0D3u : p == 1 ? 0x56A38BFBu : p == 2 ? 0x67BC822Du : 0xED744423u;
}
FQ_FN fq_u32 fq10_k1(int p) {
    return p == 0 ? 0xCA260199u : p == 1 ? 0xE0A3BAE7u : p == 2 ? 0x30541CA5u : 0x6764AA37u;
}

// Fast ring window when 0 < e <= 32 * WORDS (true for every in-bounds quad of Fq10Step).
template <int WORDS, class P> FQ_FN fq_u32 fq_win32_inrange(P w, int e) {
    const int nb = 32 * WORDS;
    const int b = e >= 32 ? (e - 32) : (e - 32 + nb);
    const int i0 = b >> 5, r = b & 31;
    const int i1 = (i0 + 1 == WORDS) ? 0 : (i0 + 1);
    const fq_u32 hi = w[i0], lo = w[i1];
    return r == 0 ? hi : (hi << r) | (lo >> (32 - r));
}

template <int L_BITS, int KS_C, int F_BITS, int N_NIBBLES, fq_u32 SC, fq_u32 DELTA, int X8> struct Fq10Step {
    enum { W_C = 2 * KS_C, WORDS = W_C + 8 * F_BITS, XOR8 = X8, QBITS = KS_C + 4 * F_BITS, QCHUNK = 4, TURN = 0 };
    template <class P> static fq_u32 fine_raw(P w, int q) {
        if (F_BITS == 2) {
            const fq_u32 wf = w[W_C + (q >> 2)];
            const int s = q & 3;
            return s == 0 ? (wf & 0x03030303u) : ((wf >> (2 * s)) & 0x03030303u);
        } else if (F_BITS == 3) {
            const int g = q >> 3, s = q & 7, base = W_C + 3 * g;
            if (s == 0) return w[base] & 0x07070707u;
            if (s == 1) return (w[base] >> 3) & 0x07070707u;
            if (s == 2) return w[base + 1] & 0x07070707u;
            if (s == 3) return (w[base + 1] >> 3) & 0x07070707u;
            if (s == 4) return w[base + 2] & 0x07070707u;
            if (s == 5) return (w[base + 2] >> 3) & 0x07070707u;
            if (s == 6) return ((w[base] >> 6) & 0x03030303u) | ((w[base + 1] >> 4) & 0x04040404u);
            return ((w[base + 1] >> 7) & 0x01010101u) | ((w[base + 2] >> 5) & 0x06060606u);
        } else {
            const fq_u32 wf = w[W_C + (q >> 1)];
            return (q & 1) ? ((wf >> 4) & 0x0F0F0F0Fu) : (wf & 0x0F0F0F0Fu);
        }
    }
    template <class P> static fq_u32 quad(P w, int q) {
        fq_u32 x = fq_win32_inrange<W_C>(w, (q + 1) * KS_C);
        if (L_BITS < 32) x &= ((1u << (L_BITS & 31)) - 1u);
        const int p = q & 3;
        const fq_u32 a = x * fq10_k0(p);
        fq_u32 c = (a & 0x0F0F0F0Fu) + ((a >> 4) & 0x0F0F0F0Fu);
        if (N_NIBBLES == 3) {
            const fq_u32 b = x * fq10_k1(p);
            c += (b & 0x0F0F0F0Fu);
        }
        return c * SC + fine_raw(w, q) * DELTA;
    }
};
typedef Fq10Step<24, 6, 2, 2, 1u, 4u, 0> Fq10T3p5;
typedef Fq10Step<32, 8, 2, 3, 1u, 4u, 0> Fq10T4;
typedef Fq10Step<32, 8, 3, 3, 4u, 7u, 0x80> Fq10T5;
typedef Fq10Step<32, 8, 4, 3, 4u, 3u, 0x80> Fq10T6;

// Tile row f's four quads (matching CUDA regs()); a: any pointer or array of 4 fq_u32.
template <class Dec, class P, class A> FQ_FN void fq_regs(P w, int f, A a) {
    FQ_UNROLL
    for (int i = 0; i < 4; ++i) a[i] = Dec::quad(w, 4 * f + i);
}

#endif  // FITQ_DECODE_H
