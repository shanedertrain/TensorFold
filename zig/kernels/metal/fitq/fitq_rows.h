// FITQ int8 matrix rows on the M5 matrix units: 1-16 token rows x one matrix, int32 sums equal to the CUDA engine's
#ifndef FITQ_ROWS_H
#define FITQ_ROWS_H

enum { FQ_UNIT_ROWS = 128, FQ_UNIT_TOK = 16 };

// The tile (R, C) of a matrix with K columns as the decoder's word source: a pointer for packed tiles, a strided
template <class Dec> struct FqTileOf {
    typedef FQ_DEV const fq_u32* type;
    enum { SHFL = Dec::WORDS <= 32 };   // a tile's words fit one a lane (FQ_FILL 2)
    static type at(FQ_DEV const fq_u32* w, int K, int R, int C) { return w + (size_t(R) * (K / 16) + C) * Dec::WORDS; }
};
struct FqT8View {
    FQ_DEV const fq_u32* p;
    int ld;
    fq_u32 operator[](int j) const { return p[(j >> 2) * ld + (j & 3)]; }
};
template <> struct FqTileOf<FqT8> {
    typedef FqT8View type;
    enum { SHFL = 0 };
    static type at(FQ_DEV const fq_u32* w, int K, int R, int C) { return FqT8View{w + size_t(16 * R) * (K / 4) + 4 * C, K / 4}; }
};

// Decode-only timing (fitq_dtime.metal): tile (R, C) in file order, its words loaded once into registers, its 64
template <class Dec> FQ_FN fq_u32 fq_dtime_tile(FQ_DEV const fq_u32* w, int K, int R, int C) {
    const auto src = FqTileOf<Dec>::at(w, K, R, C);
    fq_u32 t[Dec::WORDS];
    FQ_UNROLL
    for (int i = 0; i < Dec::WORDS; ++i) t[i] = src[i];
    fq_u32 x = 0;
    FQ_UNROLL
    for (int q = 0; q < 64; ++q) x ^= Dec::quad(t, q);
    return x;
}

// Byte b of word v as a signed char (arithmetic shift: exact in C++20 and MSL).
FQ_FN fq_i8 fq_byte_i8(fq_u32 v, int b) { return fq_i8(int(v << (24 - 8 * b)) >> 24); }

// A packed tile's ring turned by `base` words (fitq_decode.h QCHUNK): word i of the view is word base + i of the
template <int WORDS> struct FqTurned {
    FQ_DEV const fq_u32* w;
    int base;
    fq_u32 operator[](int i) const { return w[(base + i) % WORDS]; }
};
// Decode-only timing with 64 / QCHUNK threads a tile: thread t decodes quads t QCHUNK .. + QCHUNK of tile (R, C), as
template <class Dec> FQ_FN fq_u32 fq_dtime_chunk(FQ_DEV const fq_u32* w, int K, int R, int C, int t) {
    fq_u32 x = 0;
    if (Dec::TURN) {
        const FqTurned<Dec::WORDS> v{w + (size_t(R) * (K / 16) + C) * Dec::WORDS, t * Dec::QCHUNK * Dec::QBITS / 32};
        FQ_UNROLL
        for (int j = 0; j < Dec::QCHUNK; ++j) x ^= Dec::quad(v, j);
    } else {
        const auto v = FqTileOf<Dec>::at(w, K, R, C);
        FQ_UNROLL
        for (int j = 0; j < Dec::QCHUNK; ++j) x ^= Dec::quad(v, t * Dec::QCHUNK + j);
    }
    return x;
}

// One matrix x up to 16 token rows on GPUs without matrix units (M1-M4), a full matmul as MLX's qmv is one: decode
enum { FQ_SIMT_TOK = 16 };
struct FqSimtArgs {
    int n, kt, ldx, nt, lda;
};
template <class Dec>
FQ_FN void fq_rows_simt(fq_ids id, FQ_TG int* red, FQ_DEV const fq_u32* w, FQ_DEV const fq_i8* xq, FQ_DEV int* acc,
                        FqSimtArgs a) {
    const int K = 64 * a.kt, kc = K / 16, R = int(id.tg), f = int(id.lane) & 15;
    const int slot = 2 * int(id.sg) + (int(id.lane) >> 4), slots = 2 * int(id.nsg);
    int s[FQ_SIMT_TOK];
    FQ_UNROLL
    for (int m = 0; m < FQ_SIMT_TOK; ++m) s[m] = 0;
    for (int c = slot; c < kc; c += slots) {
        fq_u32 q[4];
        fq_regs<Dec>(FqTileOf<Dec>::at(w, K, R, c), f, q);
        FQ_UNROLL
        for (int m = 0; m < FQ_SIMT_TOK; ++m) {
            if (m < a.nt) {
                const FQ_DEV fq_u32* xw = (const FQ_DEV fq_u32*)(xq + size_t(m) * a.ldx + 16 * c);
                int d = 0;
                FQ_UNROLL
                for (int i = 0; i < 4; ++i) {
                    const fq_u32 x = xw[i];
                    FQ_UNROLL
                    for (int b = 0; b < 4; ++b) d += int((q[i] >> (8 * b)) & 255u) * fq_byte_i8(x, b);
                }
                s[m] += d;
            }
        }
    }
    FQ_UNROLL
    for (int m = 0; m < FQ_SIMT_TOK; ++m) s[m] += fq_shfl_xor(s[m], 16u);
    if ((id.lane >> 4) == 0)
        for (int m = 0; m < FQ_SIMT_TOK; ++m) red[(int(id.sg) * FQ_SIMT_TOK + m) * 16 + f] = s[m];
    fq_tg_barrier();
    for (int e = int(id.tid); e < a.nt * 16; e += int(id.ntid)) {
        const int m = e / 16, r = e % 16, row = 16 * R + r;
        int t = 0;
        for (int g = 0; g < int(id.nsg); ++g) t += red[(g * FQ_SIMT_TOK + m) * 16 + r];
        if (row < a.n) acc[size_t(m) * a.lda + row] = t;
    }
}

// The same full step with float multiply-adds (MLX's qmv arithmetic) and still the CUDA acc's exact integer sums: a
#if FQ_METAL
#define FQ_FMAF(a, b, c) metal::fma(a, b, c)
#else
#define FQ_FMAF(a, b, c) std::fma(a, b, c)
#endif
enum { FQ_FMA_STAGE = 8 * 64 };   // words of one simdgroup's staging: up to 8 tiles x 64 quads
template <class Dec> struct FqFma {
    enum {
        PASS = Dec::TURN && Dec::QCHUNK / 2 > 2 ? Dec::QCHUNK / 2 : 2,   // tiles a simdgroup takes a pass
        CH = Dec::TURN ? 2 * PASS / Dec::QCHUNK : 0                       // chunks a lane decodes a pass
    };
};
template <class Dec>
FQ_FN void fq_rows_fma(fq_ids id, FQ_TG fq_u32* stage, FQ_TG int* red, FQ_DEV const fq_u32* w, FQ_DEV const float* xf,
                       FQ_DEV int* acc, FqSimtArgs a) {
    enum { P = FqFma<Dec>::PASS, CH = FqFma<Dec>::CH };
    const int K = 64 * a.kt, kc = K / 16, R = int(id.tg), f = int(id.lane) & 15, h = int(id.lane) >> 4;
    FQ_TG fq_u32* st = stage + int(id.sg) * FQ_FMA_STAGE;
    int s[FQ_SIMT_TOK];
    FQ_UNROLL
    for (int m = 0; m < FQ_SIMT_TOK; ++m) s[m] = 0;
    for (int c0 = P * int(id.sg); c0 < kc; c0 += P * int(id.nsg)) {
        if (Dec::TURN) {
            FQ_UNROLL
            for (int j = 0; j < CH; ++j) {
                const int g = int(id.lane) * CH + j, p = g * Dec::QCHUNK / 64, t = g % (64 / Dec::QCHUNK);
                if (c0 + p < kc) {
                    const FqTurned<Dec::WORDS> v{w + (size_t(R) * kc + c0 + p) * Dec::WORDS, t * Dec::QCHUNK * Dec::QBITS / 32};
                    FQ_UNROLL
                    for (int i = 0; i < Dec::QCHUNK; ++i) st[64 * p + t * Dec::QCHUNK + i] = Dec::quad(v, i);
                }
            }
            fq_sg_barrier();
        }
        for (int p = h; p < P && c0 + p < kc; p += 2) {
            const int c = c0 + p;
            fq_u32 q[4];
            if (Dec::TURN) {
                FQ_UNROLL
                for (int i = 0; i < 4; ++i) q[i] = st[64 * p + 4 * f + i];
            } else {
                fq_regs<Dec>(FqTileOf<Dec>::at(w, K, R, c), f, q);
            }
            float wf[16];
            FQ_UNROLL
            for (int e = 0; e < 16; ++e) wf[e] = float((q[e >> 2] >> (8 * (e & 3))) & 255u);
            FQ_UNROLL
            for (int m = 0; m < FQ_SIMT_TOK; ++m) {
                if (m < a.nt) {
                    const FQ_DEV float* xr = xf + size_t(m) * a.ldx + 16 * c;
                    float d = 0.0f;
                    FQ_UNROLL
                    for (int e = 0; e < 16; ++e) d = FQ_FMAF(wf[e], xr[e], d);
                    s[m] += int(d);
                }
            }
        }
        if (Dec::TURN) fq_sg_barrier();   // the next pass rewrites the staging
    }
    FQ_UNROLL
    for (int m = 0; m < FQ_SIMT_TOK; ++m) s[m] += fq_shfl_xor(s[m], 16u);
    if (h == 0)
        for (int m = 0; m < FQ_SIMT_TOK; ++m) red[(int(id.sg) * FQ_SIMT_TOK + m) * 16 + f] = s[m];
    fq_tg_barrier();
    for (int e = int(id.tid); e < a.nt * 16; e += int(id.ntid)) {
        const int m = e / 16, r = e % 16, row = 16 * R + r;
        int t = 0;
        for (int g = 0; g < int(id.nsg); ++g) t += red[(g * FQ_SIMT_TOK + m) * 16 + r];
        if (row < a.n) acc[size_t(m) * a.lda + row] = t;
    }
}

// Threadgroup memory of a grouped-expert unit beyond the caller's plane: none for fq_unit_i8 (simdgroups add into
#define FQ_MMA_TOK 32
#define FQ_MMA_PLANE 32
#define FQ_MMA_WIDE (FQ_MMA_TOK > FQ_MMA_PLANE)
enum { FQ_FMA_XCH = 64, FQ_MMA_XCH = 32 };
struct FqUnitSmem {
#if !FQ_METAL
    float xf[FQ_SIMT_TOK * FQ_FMA_XCH];
    fq_u32 st[4 * FQ_FMA_XCH / 16 * 64];
#elif !FQ_MPP
    union {
        struct {
            float xf[FQ_SIMT_TOK * FQ_FMA_XCH];
            fq_u32 st[4 * FQ_FMA_XCH / 16 * 64];
        };
        struct {
            bfloat xb[FQ_MMA_TOK * FQ_MMA_XCH];
            bfloat wb[4 * 32 * FQ_MMA_XCH];
        };
    };
#else
    int unused;
#endif
};

// One matrix x nt token rows (the one-matrix driver): threadgroup g = 128-row block g / nks, K split g % nks (cps
struct FqRowsArgs {
    int n, kt, nks, cps, ldx, nt, n128;
};
// acc[m n128 + row] = the splits' sum, one thread an entry (grid over nt x n128 threads).
FQ_FN void fq_rows_finish(fq_ids id, FQ_DEV const int* part, FQ_DEV int* acc, FqRowsArgs a) {
    const int e = int(id.tg * id.ntid + id.tid), m = e / a.n128, row = e % a.n128;
    if (m >= a.nt || row >= a.n) return;
    int s = 0;
    for (int ks = 0; ks < a.nks; ++ks) s += part[(size_t(ks) * FQ_UNIT_TOK + m) * a.n128 + row];
    acc[size_t(m) * a.n128 + row] = s;
}

// The matrix-unit part (M5): the CPU emulation, or Metal with FQ_MPP 1.
#if !FQ_METAL || FQ_MPP
#if FQ_METAL
#define FQ_NOAS(x) metal::remove_addrspace_t<decltype(x)>
typedef int8_t fq_mi8;   // the matrix units' 8-bit elements: MPP takes int8_t (signed char), not MSL's plain char
#else
#define FQ_NOAS(x) decltype(x)
typedef fq_i8 fq_mi8;
#endif

// A right input element's place: its {column, row} index is the stored [N][K] weight tile's (k, n), as the CPU
#ifndef FQ_RIGHT_KN
#define FQ_RIGHT_KN 1
#endif

// How a lane fills the right input (FQ_FILL; stage 2b times each, and the default stays 0 until it has): 0  per
enum { FQ_STAGE_WORDS = 8 * 64 };   // fill 3: one simdgroup's staging, 8 tiles x 64 quads (4 simdgroups = the plane)
