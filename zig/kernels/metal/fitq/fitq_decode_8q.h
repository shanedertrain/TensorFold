// FITQ 1.0 zero-branch 8-quad slice decoders (all 8 codes): 2 rows (8 quads) per thread, compile-time constants.
#ifndef FITQ_DECODE_8Q_H
#define FITQ_DECODE_8Q_H

// 32 stream bits ending at compile-time bit e in local register window r[] (r[0] holds stream bits [-32..-1]).
FQ_FN fq_u32 fq8q_win(FQ_TH const fq_u32* r, int e) {
    const int i0 = e >> 5, sh = e & 31;
    return sh == 0 ? r[i0] : ((r[i0] << sh) | (r[i0 + 1] >> (32 - sh)));
}

template <class Dec> struct Fq8Q;

// t2: KS=8, WORDS=16 -> 8 quads = 64 bits = 2 words (base = 2 * s).
template <> struct Fq8Q<Fq10T2> {
    static inline void decode(FQ_DEV const fq_u32* w, int K, int R, int C, int s, FQ_TH fq_u32 q[8]) {
        FQ_DEV const fq_u32* p = w + (size_t(R) * (K >> 4) + C) * 16;
        const int b = 2 * s;
        const fq_u32 r[3] = { p[(b - 1) & 15], p[b], p[b + 1] };
        FQ_UNROLL
        for (int j = 0; j < 8; ++j) q[j] = Fq10T2::val(fq8q_win(r, (j + 1) * 8), j & 3);
    }
};

// t2p5: KS=10, WORDS=20 -> 8 quads = 80 bits (branchless 16-bit pre-shift eliminates odd/even SIMD divergence).
template <> struct Fq8Q<Fq10T2p5> {
    static inline void decode(FQ_DEV const fq_u32* w, int K, int R, int C, int s, FQ_TH fq_u32 q[8]) {
        FQ_DEV const fq_u32* p = w + (size_t(R) * (K >> 4) + C) * 20;
        const int odd = s & 1;
        const int b = 5 * (s >> 1) + 2 * odd;
        const fq_u32 raw0 = p[b == 0 ? 19 : b - 1], raw1 = p[b], raw2 = p[b + 1], raw3 = p[b + 2];
        const fq_u32 r[4] = {
            odd ? ((raw0 << 16) | (raw1 >> 16)) : raw0,
            odd ? ((raw1 << 16) | (raw2 >> 16)) : raw1,
            odd ? ((raw2 << 16) | (raw3 >> 16)) : raw2,
            odd ? (raw3 << 16) : raw3,
        };
        FQ_UNROLL
        for (int j = 0; j < 8; ++j) q[j] = Fq10T2p5::val(fq8q_win(r, (j + 1) * 10), j & 3);
    }
};

// t3: KS=12, WORDS=24 -> 8 quads = 96 bits = 3 words (base = 3 * s).
template <> struct Fq8Q<Fq10T3> {
    static inline void decode(FQ_DEV const fq_u32* w, int K, int R, int C, int s, FQ_TH fq_u32 q[8]) {
        FQ_DEV const fq_u32* p = w + (size_t(R) * (K >> 4) + C) * 24;
        const int b = 3 * s;
        const fq_u32 r[4] = { p[b == 0 ? 23 : b - 1], p[b], p[b + 1], p[b + 2] };
        FQ_UNROLL
        for (int j = 0; j < 8; ++j) q[j] = Fq10T3::val(fq8q_win(r, (j + 1) * 12), j & 3);
    }
};

// t3p5: L=24, KS_C=6, W_C=12, F_BITS=2, Q2 (1 mul K0), SC=1, DELTA=4 -> branchless 48 coarse bits + 2 fine words.
template <> struct Fq8Q<Fq10T3p5> {
    static inline void decode(FQ_DEV const fq_u32* w, int K, int R, int C, int s, FQ_TH fq_u32 q[8]) {
        FQ_DEV const fq_u32* p = w + (size_t(R) * (K >> 4) + C) * 28;
        const fq_u32 f0 = p[12 + 2 * s], f1 = p[12 + 2 * s + 1];
        const fq_u32 fr[8] = {
            f0 & 0x03030303u, (f0 >> 2) & 0x03030303u, (f0 >> 4) & 0x03030303u, (f0 >> 6) & 0x03030303u,
            f1 & 0x03030303u, (f1 >> 2) & 0x03030303u, (f1 >> 4) & 0x03030303u, (f1 >> 6) & 0x03030303u,
        };
        const int odd = s & 1;
        const int b = 3 * (s >> 1) + odd;
        const fq_u32 raw0 = p[b == 0 ? 11 : b - 1], raw1 = p[b], raw2 = p[b + 1];
        const fq_u32 r[3] = {
            odd ? ((raw0 << 16) | (raw1 >> 16)) : raw0,
            odd ? ((raw1 << 16) | (raw2 >> 16)) : raw1,
            odd ? (raw2 << 16) : raw2,
        };
        FQ_UNROLL
        for (int j = 0; j < 8; ++j) {
            const fq_u32 x = fq8q_win(r, (j + 1) * 6) & 0x00FFFFFFu;
            const fq_u32 a = x * fq10_k0(j & 3);
            const fq_u32 c = (a & 0x0F0F0F0Fu) + ((a >> 4) & 0x0F0F0F0Fu);
            q[j] = c + (fr[j] << 2);
        }
    }
};

// t4: L=32, KS_C=8, W_C=16, F_BITS=2, Q3, SC=1, DELTA=4 -> 2 coarse words + 2 fine words.
template <> struct Fq8Q<Fq10T4> {
    static inline void decode(FQ_DEV const fq_u32* w, int K, int R, int C, int s, FQ_TH fq_u32 q[8]) {
        FQ_DEV const fq_u32* p = w + (size_t(R) * (K >> 4) + C) * 32;
        const int b = 2 * s;
        const fq_u32 r[3] = { p[(b - 1) & 15], p[b], p[b + 1] };
        const fq_u32 f0 = p[16 + 2 * s], f1 = p[16 + 2 * s + 1];
        const fq_u32 fr[8] = {
            f0 & 0x03030303u, (f0 >> 2) & 0x03030303u, (f0 >> 4) & 0x03030303u, (f0 >> 6) & 0x03030303u,
            f1 & 0x03030303u, (f1 >> 2) & 0x03030303u, (f1 >> 4) & 0x03030303u, (f1 >> 6) & 0x03030303u,
        };
        FQ_UNROLL
        for (int j = 0; j < 8; ++j) {
            const fq_u32 x = fq8q_win(r, (j + 1) * 8);
            const int ph = j & 3;
            const fq_u32 a = x * fq10_k0(ph), bb = x * fq10_k1(ph);
            const fq_u32 c = (a & 0x0F0F0F0Fu) + ((a >> 4) & 0x0F0F0F0Fu) + (bb & 0x0F0F0F0Fu);
            q[j] = c + (fr[j] << 2);
        }
    }
};

// t5: L=32, KS_C=8, W_C=16, F_BITS=3, Q3, SC=4, DELTA=7 -> 2 coarse words + 3 fine words (zero branches).
template <> struct Fq8Q<Fq10T5> {
    static inline void decode(FQ_DEV const fq_u32* w, int K, int R, int C, int s, FQ_TH fq_u32 q[8]) {
        FQ_DEV const fq_u32* p = w + (size_t(R) * (K >> 4) + C) * 40;
        const int b = 2 * s;
        const fq_u32 r[3] = { p[(b - 1) & 15], p[b], p[b + 1] };
        const fq_u32 fb0 = p[16 + 3 * s], fb1 = p[16 + 3 * s + 1], fb2 = p[16 + 3 * s + 2];
        const fq_u32 fr[8] = {
            fb0 & 0x07070707u, (fb0 >> 3) & 0x07070707u,
            fb1 & 0x07070707u, (fb1 >> 3) & 0x07070707u,
            fb2 & 0x07070707u, (fb2 >> 3) & 0x07070707u,
            ((fb0 >> 6) & 0x03030303u) | ((fb1 >> 4) & 0x04040404u),
            ((fb1 >> 7) & 0x01010101u) | ((fb2 >> 5) & 0x06060606u),
        };
        FQ_UNROLL
        for (int j = 0; j < 8; ++j) {
            const fq_u32 x = fq8q_win(r, (j + 1) * 8);
            const int ph = j & 3;
            const fq_u32 a = x * fq10_k0(ph), bb = x * fq10_k1(ph);
            const fq_u32 c = (a & 0x0F0F0F0Fu) + ((a >> 4) & 0x0F0F0F0Fu) + (bb & 0x0F0F0F0Fu);
            q[j] = (c << 2) + fr[j] * 7u;
        }
    }
};

// t6: L=32, KS_C=8, W_C=16, F_BITS=4, Q3, SC=4, DELTA=3 -> 2 coarse words + 4 fine words.
template <> struct Fq8Q<Fq10T6> {
    static inline void decode(FQ_DEV const fq_u32* w, int K, int R, int C, int s, FQ_TH fq_u32 q[8]) {
        FQ_DEV const fq_u32* p = w + (size_t(R) * (K >> 4) + C) * 48;
        const int b = 2 * s;
        const fq_u32 r[3] = { p[(b - 1) & 15], p[b], p[b + 1] };
        const fq_u32 f0 = p[16 + 4 * s], f1 = p[16 + 4 * s + 1], f2 = p[16 + 4 * s + 2], f3 = p[16 + 4 * s + 3];
        const fq_u32 fr[8] = {
            f0 & 0x0F0F0F0Fu, (f0 >> 4) & 0x0F0F0F0Fu,
            f1 & 0x0F0F0F0Fu, (f1 >> 4) & 0x0F0F0F0Fu,
            f2 & 0x0F0F0F0Fu, (f2 >> 4) & 0x0F0F0F0Fu,
            f3 & 0x0F0F0F0Fu, (f3 >> 4) & 0x0F0F0F0Fu,
        };
        FQ_UNROLL
        for (int j = 0; j < 8; ++j) {
            const fq_u32 x = fq8q_win(r, (j + 1) * 8);
            const int ph = j & 3;
            const fq_u32 a = x * fq10_k0(ph), bb = x * fq10_k1(ph);
            const fq_u32 c = (a & 0x0F0F0F0Fu) + ((a >> 4) & 0x0F0F0F0Fu) + (bb & 0x0F0F0F0Fu);
            q[j] = (c << 2) + fr[j] * 3u;
        }
    }
};

// plain8: 2 complete 16-col rows -> vectorized uint4 loads on Metal.
template <> struct Fq8Q<FqT8> {
    static inline void decode(FQ_DEV const fq_u32* w, int K, int R, int C, int s, FQ_TH fq_u32 q[8]) {
        const int ld = K >> 2;
        FQ_DEV const fq_u32* p0 = w + size_t(16 * R + 2 * s) * ld + 4 * C;
        FQ_DEV const fq_u32* p1 = p0 + ld;
#if FQ_METAL
        const uint4 v0 = *(const device uint4*)p0;
        const uint4 v1 = *(const device uint4*)p1;
        q[0] = v0.x; q[1] = v0.y; q[2] = v0.z; q[3] = v0.w;
        q[4] = v1.x; q[5] = v1.y; q[6] = v1.z; q[7] = v1.w;
#else
        for (int i = 0; i < 4; ++i) { q[i] = p0[i]; q[4 + i] = p1[i]; }
#endif
    }
};

#endif  // FITQ_DECODE_8Q_H
