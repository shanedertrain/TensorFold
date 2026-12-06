// A FITQ hyper-connection read-out at decode and verify rows in one launch, included by flashnext_hc.cu after the dense
#pragma once
#include "common/cp_async.cuh"
#include "fitq_gemv.cuh"
#include "flashnext_hc_lut.cuh"

namespace fn_hro {
using namespace tf_fitq;

constexpr int WIDE = 10 * 256 * 4, LOW = 320, SS = 4, DM = WIDE / SS;
constexpr int DN_BS = 2048, DN_E = 8, DN_NB = WIDE / DN_BS;   // the down's producer: Hadamard blocks of 2048
constexpr int UP_E = 8, UP_TR = LOW / UP_E;                   // the up's producer: blocks of 64, 40 threads a row
constexpr int CH = TOKPAD, MAXR = 2 * CH, NT = 256, NW = NT / 32;   // chunk rows (two n8 tiles); rows a launch at most
constexpr int UPB = WIDE / 128, MIXG = DM / 128;              // up blocks; mix column groups (four blocks each)
constexpr int DN_MAXB = 3;                                    // the down's 128-row blocks at most (N <= 384)
// counters, a 128-byte line each: a row's items, int8 rows ready, down CTAs done, readers of the down, mix groups, act
constexpr int CS = 32, C_ROW = 0, C_XQ = MAXR, C_DN = MAXR + 1, C_RD = MAXR + 2, C_MIX = MAXR + 3, C_N = 96;
constexpr int C_ACT = C_MIX + MIXG, C_TAIL = C_ACT + 1, C_PSS = 64;
constexpr int XQS = LOW + 16;                                 // the up's int8 row stride in shared memory
// the exact inject tail (block_inject_weight, SS x WIDE BF16 on the native lane's packing): K slices at most
constexpr int TAIL_SK = 8;
static_assert(C_TAIL + MAXR / CH <= C_PSS && C_PSS + MAXR <= C_N && UPB % DN_NB == 0 && UPB >= CH * DN_NB && DN_BS == DN_E * NT && FJ == NW, "read-out geometry");

constexpr int SCR_CNT = C_N * CS * 4, SCR_BMAX = SCR_CNT, SCR_XSUM = SCR_BMAX + MAXR * 8 * 4, SCR_ACC = SCR_XSUM + MAXR * 4;
constexpr int SCR_TPART = SCR_ACC + MAXR * DN_MAXB * 128 * 4;
// Scratch bytes: counters, the rows' block absmax, int8 sums, the down's int32 sums [MAXR][n128 <= 384], the tail's sli
__host__ __device__ constexpr int hro_scratch() { return SCR_TPART + TAIL_SK * MAXR * SS * 4; }
// Shared bytes after the tiles: a chunk's sums plane, then its bf16 SiLU rows and int8 rows (a down CTA: its int8 slice
constexpr int SM_PLANE = CH * 128 * 4, SM_WORK = CH * LOW * 2 + CH * XQS;
__host__ __device__ constexpr int hro_smem(int tile_bytes) { return tile_bytes + SM_PLANE + SM_WORK; }
// a down CTA's int8 slice row stride for nk k-tiles (16 bytes of padding: conflict-free B loads)
__host__ __device__ constexpr int xb_stride(int nk) { return nk * KSPAN + 16; }

struct Args {
    Seg dn;                      // the down's planned segment (its xq / ldx are the int8 rows step 1 writes)
    Seg up;                      // the up's (out: the up rows [rows][WIDE])
    const uint16_t* norm;        // normed rows bf16 [rows][WIDE]
    const uint32_t* isign_dn;    // the down's input signs (WIDE bits)
    const uint32_t* isign_up;    // the up's (LOW bits)
    uint8_t* scratch;            // hro_scratch(dn n128) bytes, zero at rest
    uint16_t* act;               // bf16 SiLU rows [rows][LOW]
    float* xs;                   // their 32-value sums [rows][LOW / 32]
    uint16_t* mixed;             // bf16 mixed rows [rows][DM]
    float* xsm;                  // their 32-value sums [rows][DM / 32]
    const uint16_t* tail_w;      // the exact inject tail's BF16 weights (native lane packing), or null: no tail here
    uint16_t* inj;               // the inject gates bf16 [rows][SS] (fn_hc_inject_fitq's), with tail_w
    int rows;                    // 1 .. MAXR
    int tile_bytes;              // shared bytes of the weight tiles (the host's tile plan)
    int tail_sk;                 // the tail's K slices (the native lane's plan: 1 .. TAIL_SK)
    int flags; // bit 0: the down producer's stages by shared memory (TF_FLASHNEXT_HC_HI=0); bit 1: no L2 prefetch of th
    const uint16_t* h; // the streams after the writeback bf16 [rows][WIDE], or null: norm holds the normed rows already
    const float* pss;            // their per-256-column sums of squares [rows][WIDE / 1024][SS] (the writeback's)
    const float* nscale;         // the normalize's fp32 gamma [WIDE]
    float eps;
    int pad2;
    const void* wb_br; // folded hc_writeback branch: bf16 [rows][DM] (wb_mode 1) or fp32 [rows][DM] (wb_mode 2), else n
    const uint16_t* wb_inj; // folded hc_writeback inject gates bf16 [rows][SS] (read before C_XQ, so safe to alias a.in
    int wb_mode; // 0: off, 1: bf16 branch (MODE 5), 2: fp32 branch world=1 (MODE 4), 3: pss only (MODE 0)
    int pad3;
};

#ifdef HRO_PROBE   // bench only: %globaltimer stamps a CTA, read back by the bench
__device__ unsigned long long hro_probe[512][8];
__device__ unsigned long long hro_probe_i[512][8];
#define HRO_T(i) do { if (threadIdx.x == 0) { unsigned long long t_; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t_)); hro_probe[blockIdx.x][i] = t_; } } while (0)
#define HRO_I(i) do { if (threadIdx.x == 0) { unsigned long long t_; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t_)); hro_probe_i[item][i] = t_; } } while (0)
#define HRO_IB(i) do { if (threadIdx.x == 0) { unsigned long long t_; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t_)); hro_probe_i[blockIdx.x][i] = t_; } } while (0)
#else
#define HRO_T(i) do {} while (0)
#define HRO_I(i) do {} while (0)
#define HRO_IB(i) do {} while (0)
#endif

FQ_DEV unsigned ld_acq(const unsigned* p) {
    unsigned v;
    asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
}
// thread 0 waits for *p >= v (acquire), then the CTA goes on
FQ_DEV void wait_ge(const unsigned* p, unsigned v) {
    if (threadIdx.x == 0) {
        while (ld_acq(p) < v) {}
    }
    __syncthreads();
}
// the CTA's writes made visible (thread 0's fence after the barrier, as a grid barrier), then one count; thread 0
FQ_DEV unsigned publish(unsigned* p) {
    __syncthreads();
    unsigned old = 0;
    if (threadIdx.x == 0) {
        __threadfence();
        old = atomicAdd(p, 1u);
    }
    return old;
}
// one count, no data to publish (the CTA's reads are done)
FQ_DEV unsigned count(unsigned* p) {
    __syncthreads();
    return threadIdx.x == 0 ? atomicAdd(p, 1u) : 0u;
}

// 16-row groups of block blk holding matrix rows (lanes 4 g + t, g below this, carry rows)
FQ_DEV int row_groups(const Seg& s, int blk) { return min(8, (s.N - blk * 128) / 16); }

// Down CTA i of nd: its block and k-tiles; blocks get CTAs in proportion to their rows, k-tiles split evenly
__host__ __device__ inline void dn_part(int N, int n128, int kt, int i, int nd, int& blk, int& k0, int& k1) {
    const int nb = n128 / 128;
    int tot = 0;
    for (int b = 0; b < nb; ++b) tot += (N - b * 128) / 16 < 8 ? (N - b * 128) / 16 : 8;
    int pre = 0;
    for (int b = 0; b < nb; ++b) {
        const int w = (N - b * 128) / 16 < 8 ? (N - b * 128) / 16 : 8, c0 = nd * pre / tot, c1 = nd * (pre + w) / tot;
        if (i < c1) {
            const int per = (kt + (c1 - c0) - 1) / (c1 - c0);
            blk = b;
            k0 = (i - c0) * per < kt ? (i - c0) * per : kt;
            k1 = k0 + per < kt ? k0 + per : kt;
            return;
        }
        pre += w;
    }
    blk = 0; k0 = k1 = 0;
}

#ifndef HRO_PIECE
#define HRO_PIECE 1024
#endif
// cp.async of k-tiles [k0, k1) of block blk (lanes below vl) into tiles: slot (kt - k0), chunk c, lane l at (slot WCH +
template <int WCH> FQ_DEV void load_tiles(const Seg& s, int blk, int k0, int k1, int vl, uint4* tiles) {
    const uint4* src = reinterpret_cast<const uint4*>(s.w) + (size_t(blk) * s.kt + k0) * WCH * 32;
    const int n = (k1 - k0) * WCH * vl;
    const int sh = (vl == 32) ? 5 : 4;
    const int msk = vl - 1;
    const int piece = HRO_PIECE > 0 ? HRO_PIECE : n;
    for (int p0 = 0; p0 < n; p0 += piece) {
        for (int q = p0 + threadIdx.x; q < min(n, p0 + piece); q += NT) {
            const int lane = q & msk, sc = q >> sh;
            tf_common::cp16(tiles + q, src + sc * 32 + lane);
        }
        tf_common::cp_commit();
        if (p0 > 0) tf_common::cp_wait<1>();
    }
}

// The words of tile rows 2 j and 2 j + 1 of a lane's tile (chunks at stride vl) into w[0 .. 2 R): T8 4 a row, T6 3
template <class Dec> FQ_DEV void row_words(const uint4* tile, int vl, int j, uint32_t (&w)[Dec::WORDS]) {
    constexpr int R = Dec::WORDS / 16;
    const int lane = threadIdx.x & 31;
    if constexpr (R == 4) {
        const uint4 u = tile[(2 * j) * vl + lane], v = tile[(2 * j + 1) * vl + lane];
        w[0] = u.x; w[1] = u.y; w[2] = u.z; w[3] = u.w; w[4] = v.x; w[5] = v.y; w[6] = v.z; w[7] = v.w;
    } else {
        static_assert(R == 3, "plain decoders: 4 or 3 words a tile row");
        const int c = (6 * j) >> 2;   // words 6 j .. 6 j + 5 start at word 0 (j even) or 2 (j odd) of chunk c
        const uint4 u = tile[c * vl + lane], v = tile[(c + 1) * vl + lane];
        const bool odd = j & 1;
        w[0] = odd ? u.z : u.x; w[1] = odd ? u.w : u.y; w[2] = odd ? v.x : u.z;
        w[3] = odd ? v.y : u.w; w[4] = odd ? v.z : v.x; w[5] = odd ? v.w : v.y;
    }
}

// Warp j's 16-row slice (block rows 16 g + 2 j + b) over k-tiles [0, nk) of the shared tiles, NT8 n8 token tiles.
template <class Dec, int NT8, class BQ>
FQ_DEV void warp_rows(const uint4* tiles, int nk, int vl, bool here, int (&acc)[NT8][4], BQ bq) {
    constexpr int WCH = Dec::WORDS / 4;
    const int j = threadIdx.x >> 5;
#pragma unroll 1
    for (int k = 0; k < nk; ++k) {
        uint4 b[NT8];
#pragma unroll
        for (int n = 0; n < NT8; ++n) b[n] = bq(k, n);
        uint32_t w[Dec::WORDS];
        if (here) row_words<Dec>(tiles + k * WCH * vl, vl, j, w);
        else {
#pragma unroll
            for (int i = 0; i < Dec::WORDS; ++i) w[i] = 0u;
        }
#pragma unroll
        for (int f = 0; f < FF; ++f) {
            uint32_t a[4];
            tile_regs<Dec>(w, 0, f, a);
#pragma unroll
            for (int n = 0; n < NT8; ++n) mma_u8(acc[n], a, f ? b[n].z : b[n].x, f ? b[n].w : b[n].y);
        }
    }
}

// a warp's sums of its rows (16 g + 2 j + b) for token columns below rows into plane [token][128 rows]
template <int NT8> FQ_DEV void put_rows(const int (&acc)[NT8][4], int rows, int* plane) {
    const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3, j = threadIdx.x >> 5;
#pragma unroll
    for (int n = 0; n < NT8; ++n)
#pragma unroll
        for (int c = 0; c < 2; ++c) {
            const int col = 8 * n + 2 * t + c;
            if (col >= rows) continue;
            plane[col * 128 + 16 * g + 2 * j] = acc[n][c];
            plane[col * 128 + 16 * g + 2 * j + 1] = acc[n][2 + c];
        }
}

// the CTA's sums [token][128 rows] into plane, a warp its own rows
template <class Dec, class BQ> FQ_DEV void cta_rows(const uint4* tiles, int nk, int vl, int rows, bool here, int* plane, BQ bq) {
    if (rows > 8) {
        int acc[2][4] = {};
        warp_rows<Dec, 2>(tiles, nk, vl, here, acc, bq);
        if (here) put_rows<2>(acc, rows, plane);
    } else {
        int acc[1][4] = {};
        warp_rows<Dec, 1>(tiles, nk, vl, here, acc, bq);
        if (here) put_rows<1>(acc, rows, plane);
    }
}

// A lane's row scales (rows row0 .. row0 + 3 of block blk) and their four output sign bits; srow / osign from row r0 on
struct EpiIn {
    uint2 sv;
    uint32_t sb;
};
FQ_DEV EpiIn epi_in(const Seg& s, int blk, int r0, const uint16_t* srow, const uint32_t* osign) {
    const int row0 = blk * 128 + 4 * (threadIdx.x & 31);
    EpiIn e{make_uint2(0u, 0u), 0u};
    if (row0 < s.N) {
        e.sv = *reinterpret_cast<const uint2*>(srow + (row0 - r0));
        if (s.osign) e.sb = (osign[(row0 - r0) >> 5] >> (row0 & 31)) & 15u;
    }
    return e;
}

// epi_a8's z values of a lane's rows, rotated back and signed: z before the bf16 store.
FQ_DEV void epi_vals(const Seg& s, EpiIn e, float amax, int xsum, int4 v, float (&z)[4]) {
    const float cx = fmul(s.c, i2f(xsum)), mg = fmul(amax, s.g);
    z[0] = epi_z(v.x, cx, mg, uint16_t(e.sv.x)); z[1] = epi_z(v.y, cx, mg, uint16_t(e.sv.x >> 16));
    z[2] = epi_z(v.z, cx, mg, uint16_t(e.sv.y)); z[3] = epi_z(v.w, cx, mg, uint16_t(e.sv.y >> 16));
    fwht_out(z, threadIdx.x & 31, s.bo);
#pragma unroll
    for (int q = 0; q < 4; ++q) z[q] = fneg_if(z[q], (e.sb >> q) & 1u);
}

// Exact 16-bit bf16 -> float bsig lookup (zero expf/fdiv on finite values; exact fallback for Inf/NaN)
FQ_DEV float bsig_lut(uint16_t ub) {
    const uint32_t e = (ub >> 7) & 0xFFu;
    if (e - uint32_t(fn_hro_lut::LUT_E0) < uint32_t(fn_hro_lut::LUT_NE)) {
        const uint32_t idx = ((ub >> 15) * fn_hro_lut::LUT_NE + (e - fn_hro_lut::LUT_E0)) * 128u + (ub & 127u);
        return bf2f_bits(__ldg(&fn_hro_lut::BSIG_LUT[idx]));
    }
    if (e < uint32_t(fn_hro_lut::LUT_E0)) return 0.5f;
    if (e < 255u) return (ub & 0x8000u) ? 0.0f : 1.0f;
    return fn_hc::bsig(bf2f_bits(ub));
}

// Exact 16-bit bf16 -> uint16_t bf16 bsilu lookup (exact fallback outside [2^-8, 128))
FQ_DEV uint16_t bsilu_lut_u16(uint16_t xb) {
    const uint32_t e = (xb >> 7) & 0xFFu;
    if (e - uint32_t(fn_hro_lut::LUT_E0) < uint32_t(fn_hro_lut::LUT_NE)) {
        const uint32_t idx = ((xb >> 15) * fn_hro_lut::LUT_NE + (e - fn_hro_lut::LUT_E0)) * 128u + (xb & 127u);
        return __ldg(&fn_hro_lut::BSILU_LUT[idx]);
    }
    return __bfloat16_as_ushort(__float2bfloat16_rn(fn_hc::bsilu(bf2f_bits(xb))));
}

// The exact inject tail on a down CTA while it waits for the producer: task t is K slice t % sk of row tile t / sk, one
FQ_DEV void tail_task(const Args& a, int task, int maxr, float* part, unsigned* tcnt) {
    const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3, sk = a.tail_sk;
    if (threadIdx.x >= 32) return;
    const int s = task % sk, rt = task / sk, r0 = rt * CH + g, r1 = r0 + 8;
    constexpr int KG = WIDE / 64;
    const int per = KG / sk, g0 = s * per;
    const uint32_t* x0 = reinterpret_cast<const uint32_t*>(a.norm + size_t(min(r0, a.rows - 1)) * WIDE) + t;
    const uint32_t* x1 = reinterpret_cast<const uint32_t*>(a.norm + size_t(min(r1, a.rows - 1)) * WIDE) + t;
    const bool v0 = r0 < a.rows, v1 = r1 < a.rows;
    const uint2* w = reinterpret_cast<const uint2*>(a.tail_w) + lane;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    // the slice's weights (per groups x 4 steps x 256 B, two 128-byte lines each) into L2 at once, so the dependent cha
    if (!(a.flags & 2)) {   // a.flags bit 1: TF_FLASHNEXT_HC_TAIL_PF=0
        for (int i = lane; i < per * 8; i += 32) {
            const char* at = reinterpret_cast<const char*>(a.tail_w) + (size_t(g0 + i / 8) * 32 + (i / 2) % 4) * 256 + (i % 2) * 128;
            asm volatile("prefetch.global.L2 [%0];" ::"l"(at));
        }
    }
    for (int gi = g0; gi < g0 + per; ++gi) {
#pragma unroll
        for (int kt = 0; kt < 4; ++kt) {
            const int k2 = (gi * 64 + kt * 16) / 2;   // in bf16 pairs
            uint32_t af[4];
            af[0] = v0 ? x0[k2] : 0u;
            af[1] = v1 ? x1[k2] : 0u;
            af[2] = v0 ? x0[k2 + 4] : 0u;
            af[3] = v1 ? x1[k2 + 4] : 0u;
            const uint2 b = w[(size_t(gi) * 32 + kt) * 32];   // tile (column block 0, group gi): n8 tile 0, step kt
            qmm_frag::mma(acc, af, b.x, b.y);
        }
    }
    if (t < 2) {
        if (v0) { part[(s * maxr + r0) * SS + 2 * t] = acc[0]; part[(s * maxr + r0) * SS + 2 * t + 1] = acc[1]; }
        if (v1) { part[(s * maxr + r1) * SS + 2 * t] = acc[2]; part[(s * maxr + r1) * SS + 2 * t + 1] = acc[3]; }
    }
    __threadfence();
    __syncwarp();
    unsigned old = 0;
    if (lane == 0) old = atomicAdd(tcnt + rt * CS, 1u);
    old = __shfl_sync(0xffffffffu, old, 0);
    if (old != unsigned(sk - 1)) return;
    // the row tile's last slice: the others' sums are in (their fences before their counts)
    __threadfence();
    if (lane == 0) tcnt[rt * CS] = 0u;
#pragma unroll
    for (int h = 0; h < 2; ++h) {
        const int q = lane + 32 * h, r = rt * CH + q / SS, c = q % SS;
        if (r >= a.rows) continue;
        float v = __ldcg(part + r * SS + c);
        for (int i = 1; i < sk; ++i) v = fadd(v, __ldcg(part + (i * maxr + r) * SS + c));
        v = rbf(fmul(rbf(v), 0.25f));
        a.inj[r * SS + c] = __bfloat16_as_ushort(__float2bfloat16_rn(fmul(2.0f, bsig_lut(f2bf_bits(v)))));
    }
}

// Load normed uint4 word for (row, blk), folding optional hc_writeback (a.wb_mode) and hc_normalize (a.h != 0).
FQ_DEV uint4 load_norm_u(const Args& a, int row, int blk, int base, unsigned* cnt, int pss_base) {
    const int tid = threadIdx.x, lane = tid & 31;
    if (!a.h) return *reinterpret_cast<const uint4*>(a.norm + size_t(row) * WIDE + base);
    const uint4 hv_raw = *reinterpret_cast<const uint4*>(a.h + size_t(row) * WIDE + base);
    const uint32_t hw0[4] = {hv_raw.x, hv_raw.y, hv_raw.z, hv_raw.w};
    const int st = base / DM;
    float hf[8];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        hf[2 * i] = bf2f_bits(uint16_t(hw0[i]));
        hf[2 * i + 1] = bf2f_bits(uint16_t(hw0[i] >> 16));
    }
    if (a.wb_mode != 0) {
        const int d0 = base - st * DM, c = d0 >> 8;
        if (a.wb_mode == 1 || a.wb_mode == 2) {
            const float inj_v = bf2f_bits(a.wb_inj[row * SS + st]);
            float br[8];
            if (a.wb_mode == 1) {
                const uint4 bu = *reinterpret_cast<const uint4*>(reinterpret_cast<const uint16_t*>(a.wb_br) + size_t(row) * DM + d0);
                const uint32_t bw[4] = {bu.x, bu.y, bu.z, bu.w};
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    br[2 * i] = bf2f_bits(uint16_t(bw[i]));
                    br[2 * i + 1] = bf2f_bits(uint16_t(bw[i] >> 16));
                }
            } else {
                const float4 b0 = *reinterpret_cast<const float4*>(reinterpret_cast<const float*>(a.wb_br) + size_t(row) * DM + d0);
                const float4 b1 = *reinterpret_cast<const float4*>(reinterpret_cast<const float*>(a.wb_br) + size_t(row) * DM + d0 + 4);
                br[0] = rbf(b0.x); br[1] = rbf(b0.y); br[2] = rbf(b0.z); br[3] = rbf(b0.w);
                br[4] = rbf(b1.x); br[5] = rbf(b1.y); br[6] = rbf(b1.z); br[7] = rbf(b1.w);
            }
            uint32_t hnew[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                hf[2 * i] = rbf(__fmaf_rn(br[2 * i], inj_v, hf[2 * i]));
                hf[2 * i + 1] = rbf(__fmaf_rn(br[2 * i + 1], inj_v, hf[2 * i + 1]));
                hnew[i] = uint32_t(__bfloat16_as_ushort(__float2bfloat16_rn(hf[2 * i]))) |
                          (uint32_t(__bfloat16_as_ushort(__float2bfloat16_rn(hf[2 * i + 1]))) << 16);
            }
            *reinterpret_cast<uint4*>(const_cast<uint16_t*>(a.h) + size_t(row) * WIDE + base) = make_uint4(hnew[0], hnew[1], hnew[2], hnew[3]);
        }
        float ss[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) ss[i] = fmul(hf[i], hf[i]);
#pragma unroll
        for (int i = 0; i < 8; ++i) ss[i] = fadd(ss[i], __shfl_xor_sync(0xffffffffu, ss[i], 2));
#pragma unroll
        for (int i = 0; i < 8; ++i) ss[i] = fadd(ss[i], __shfl_xor_sync(0xffffffffu, ss[i], 1));
#pragma unroll
        for (int i = 0; i < 4; ++i) ss[i] = fadd(ss[i], ss[i + 4]);
#pragma unroll
        for (int i = 0; i < 2; ++i) ss[i] = fadd(ss[i], ss[i + 2]);
        const float red_q = fadd(ss[0], ss[1]);
        float pss_tot = 0.0f;
#pragma unroll
        for (int q = 0; q < 8; ++q) pss_tot = fadd(pss_tot, __shfl_sync(0xffffffffu, red_q, 4 * q));
        if (lane == 0) const_cast<float*>(a.pss)[(size_t(row) * (DM / 256) + c) * SS + st] = pss_tot;
        __syncthreads();
        if (tid == 0) {
            __threadfence();
            atomicAdd(cnt + (pss_base + row) * CS, 1u);
            while (ld_acq(cnt + (pss_base + row) * CS) < unsigned(DN_NB)) {}
        }
        __syncthreads();
    }
    const float* ps = a.pss + size_t(row) * (DM / 256) * SS + st;
    float tot = 0.0f;
#pragma unroll
    for (int c = 0; c < DM / 256; ++c) tot = fadd(tot, a.wb_mode ? __ldcg(ps + c * SS) : ps[c * SS]);
    const float rinv = tf_common::rms_scale(tot, DM, a.eps);
    const float4 g0 = *reinterpret_cast<const float4*>(a.nscale + base), g1 = *reinterpret_cast<const float4*>(a.nscale + base + 4);
    const float gm[8] = {g0.x, g0.y, g0.z, g0.w, g1.x, g1.y, g1.z, g1.w};
    uint32_t ow[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint16_t lo = __bfloat16_as_ushort(__float2bfloat16_rn(fmul(fmul(hf[2 * i], rinv), gm[2 * i])));
        const uint16_t hi = __bfloat16_as_ushort(__float2bfloat16_rn(fmul(fmul(hf[2 * i + 1], rinv), gm[2 * i + 1])));
        ow[i] = uint32_t(lo) | (uint32_t(hi) << 16);
    }
    const uint4 u = make_uint4(ow[0], ow[1], ow[2], ow[3]);
    *reinterpret_cast<uint4*>(const_cast<uint16_t*>(a.norm) + size_t(row) * WIDE + base) = u;
    (void)blk;
    return u;
}

// 1. item (row, block) of the down's producer: fn_hc_rot_down_spread's values, absmax met on the row's counter
FQ_DEV void rot_item(const Args& a, const Seg& dn, int item, float* sm, unsigned* cnt, float* bmax, int* xsum) {
    __shared__ float w_mx[NW];
    __shared__ int w_sum[NW];
    __shared__ float row_amax;
    const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5;
    const int row = item / DN_NB, blk = item % DN_NB, base = blk * DN_BS + tid * DN_E;
    float x[DN_E];
    {
        const uint4 u = load_norm_u(a, row, blk, base, cnt, C_PSS);
        const uint32_t sg = a.isign_dn ? a.isign_dn[base >> 5] >> (base & 31) : 0u;   // 8 signs in one word
        const uint32_t ww[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            x[2 * i] = fneg_if(bf2f_bits(uint16_t(ww[i])), (sg >> (2 * i)) & 1u);
            x[2 * i + 1] = fneg_if(bf2f_bits(uint16_t(ww[i] >> 16)), (sg >> (2 * i + 1)) & 1u);
        }
    }
    HRO_I(1);
    // a.flags bit 0 (TF_FLASHNEXT_HC_HI=0): the stages past 32 E by shared-memory stages, thread t holding values E t .
    const bool hi = !(a.flags & 1);
    if (hi) {
        fwht_cta<DN_E, 32 * DN_E>(x, tid, NT, lane, sm);
        fwht_hi<DN_E>(x, tid, NT, sm);
    } else {
        fwht_cta<DN_E, DN_BS>(x, tid, NT, lane, sm);
    }
    HRO_I(2);
    float m = 0.f;
#pragma unroll
    for (int j = 0; j < DN_E; ++j) { const float v = fabsf(x[j]); m = fmaxf(m, v == v ? v : __int_as_float(0x7F800000)); }
    m = warp_max(m);
    if (lane == 0) w_mx[w] = m;
    __syncthreads();
    if (tid == 0) {
        float bm = w_mx[0];
        for (int i = 1; i < NW; ++i) bm = fmaxf(bm, w_mx[i]);
        bmax[row * 8 + blk] = bm;
        __threadfence();
        atomicAdd(cnt + (C_ROW + row) * CS, 1u);
        HRO_I(3);
        while (ld_acq(cnt + (C_ROW + row) * CS) < unsigned(DN_NB)) {}
        HRO_I(4);
        float am = __ldcg(bmax + row * 8);
        for (int i = 1; i < DN_NB; ++i) am = fmaxf(am, __ldcg(bmax + row * 8 + i));
        row_amax = am;
    }
    __syncthreads();
    const float amax = row_amax;
    const bool bad = amax == __int_as_float(0x7F800000);
    const float s = amax > 0.f && !bad ? fdiv(127.f, amax) : 0.f;
    uint32_t r[DN_E];
    int sum = 0;
#pragma unroll
    for (int j = 0; j < DN_E; ++j) { r[j] = f2u(fadd(fmul(bad ? 0.f : x[j], s), 12582912.f)); sum += int(int8_t(r[j] & 255u)); }
    if (hi) {
        int8_t* dst = const_cast<int8_t*>(dn.xq) + size_t(row) * dn.ldx + blk * DN_BS + tid; // the down's producer rows
#pragma unroll
        for (int j = 0; j < DN_E; ++j) dst[j * NT] = int8_t(r[j] & 255u);
    } else {
        uint32_t* dst = reinterpret_cast<uint32_t*>(const_cast<int8_t*>(dn.xq) + size_t(row) * dn.ldx + base);
        *reinterpret_cast<uint2*>(dst) = make_uint2(__byte_perm(__byte_perm(r[0], r[1], 0x0040), __byte_perm(r[2], r[3], 0x0040), 0x5410),
                                                    __byte_perm(__byte_perm(r[4], r[5], 0x0040), __byte_perm(r[6], r[7], 0x0040), 0x5410));
    }
    HRO_I(5);
    sum = warp_isum(sum);
    if (lane == 0) w_sum[w] = sum;
    __syncthreads();
    if (tid == 0) {
        int tot = 0;
        for (int i = 0; i < NW; ++i) tot += w_sum[i];
        atomicAdd(xsum + row, tot);
    }
    publish(cnt + C_XQ * CS);
    HRO_I(6);
}

// 3. the act of job (token n, the down's 128-row block b), one warp. From fewer than JOB_ROWS rows on every up CTA runs
constexpr int JOB_ROWS = 2;
static_assert((JOB_ROWS - 1) * DN_MAXB <= NW, "read-out: an up CTA's own jobs, a warp each");

// a row's absmax from its five Hadamard blocks (the down's producer; NaN for a non-finite row), final once C_XQ is in
FQ_DEV float row_amax(const float* bmax, int n) {
    float am = __ldcg(bmax + n * 8);
    for (int i = 1; i < DN_NB; ++i) am = fmaxf(am, __ldcg(bmax + n * 8 + i));
    return am == __int_as_float(0x7F800000) ? __int_as_float(0x7FFFFFFF) : am;
}

// the summed down rows' epilogue, their bf16, then fn_hc_reduce_act_fitq's bf16 SiLU: the act bits of the lane's rows
FQ_DEV void act_vals(const Seg& dn, EpiIn e, float amax, int xsum, int4 v, uint16_t (&h)[4]) {
    float z[4];
    epi_vals(dn, e, amax, xsum, v, z);
#pragma unroll
    for (int q = 0; q < 4; ++q) {
        const float x = rbf(fdiv(bf2f_bits(f2bf_bits(z[q])), float(SS)));
        h[q] = __bfloat16_as_ushort(__float2bfloat16_rn(fn_hc::bsilu(x)));
    }
}

// Bit-exact act_vals using fmul(0.25f) (exact IEEE power-of-2) + BSILU_LUT
FQ_DEV void act_vals_lut(const Seg& dn, EpiIn e, float amax, int xsum, int4 v, uint16_t (&h)[4]) {
    float z[4];
    epi_vals(dn, e, amax, xsum, v, z);
#pragma unroll
    for (int q = 0; q < 4; ++q) {
        const uint16_t xb = f2bf_bits(fmul(bf2f_bits(f2bf_bits(z[q])), 0.25f));
        h[q] = bsilu_lut_u16(xb);
    }
}

// the act rows' output of block b: the lane's four values, and each 32-row group's sum in row order (lanes 8 q .. 8 q +
FQ_DEV void act_store(const Args& a, int n, int b, const uint16_t (&h)[4]) {
    const int lane = threadIdx.x & 31, row0 = b * 128 + 4 * lane;
    if (row0 < LOW)
        *reinterpret_cast<uint2*>(a.act + n * LOW + row0) = make_uint2(uint32_t(h[0]) | (uint32_t(h[1]) << 16), uint32_t(h[2]) | (uint32_t(h[3]) << 16));
    float sum = 0.f;
#pragma unroll
    for (int j = 0; j < 8; ++j)
#pragma unroll
        for (int q = 0; q < 4; ++q) sum = fadd(sum, __shfl_sync(0xffffffffu, bf2f_bits(h[q]), (lane & ~7) + j));
    if ((lane & 7) == 0 && row0 < LOW) a.xs[n * (LOW / 32) + row0 / 32] = sum;
}

}  // namespace fn_hro
