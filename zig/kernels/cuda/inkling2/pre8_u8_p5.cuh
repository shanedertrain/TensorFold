// 3-stage cp.async ldmatrix m16n8k32.u8.s8 grouped MoE prefill kernel (128x128x64, occ=2, bit-exact).
#pragma once

namespace ink2_u8 {

__device__ __forceinline__ void cp16z(void* sdst, const void* gsrc, bool ok) {
    const uint32_t s = static_cast<uint32_t>(__cvta_generic_to_shared(sdst));
    const int bytes = ok ? 16 : 0;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(s), "l"(gsrc), "r"(bytes) : "memory");
}

__device__ __forceinline__ uint32_t smem_u32(const void* p) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

__device__ __forceinline__ void ldmatrix4(uint32_t (&r)[4], uint32_t addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr));
}

__device__ __forceinline__ void mma_u8s8(int (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ int seg_at(const tf_fitq::Seg* __restrict__ segs, int nseg, int gb) {
    int lo = 0, hi = nseg - 1;
    while (lo < hi) {
        const int mid = (lo + hi + 1) >> 1;
        if (segs[mid].b0 <= gb) lo = mid;
        else hi = mid - 1;
    }
    return lo;
}

__device__ __forceinline__ void fwht_out(float (&z)[4], int lane, int bo) {
    float a, b;
    if (bo >= 2) {
        a = z[0]; b = z[1]; z[0] = tf_fitq::fadd(a, b); z[1] = tf_fitq::fsub(a, b);
        a = z[2]; b = z[3]; z[2] = tf_fitq::fadd(a, b); z[3] = tf_fitq::fsub(a, b);
    }
    if (bo >= 4) {
        a = z[0]; b = z[2]; z[0] = tf_fitq::fadd(a, b); z[2] = tf_fitq::fsub(a, b);
        a = z[1]; b = z[3]; z[1] = tf_fitq::fadd(a, b); z[3] = tf_fitq::fsub(a, b);
    }
#pragma unroll
    for (int dl = 1; dl < 32; dl <<= 1) {
        if (4 * dl >= bo) break;
        const uint32_t up = (lane & dl) ? 1u : 0u;
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const float y = __shfl_xor_sync(0xffffffffu, z[q], dl);
            z[q] = tf_fitq::fadd(y, tf_fitq::fneg_if(z[q], up));
        }
    }
}

__device__ __forceinline__ void epi_rows(const tf_fitq::Seg& s, int tok, int row0, uint2 sv, uint32_t sb,
                                         float cx, float mg, int lane, int4 v) {
    float z[4] = {
        tf_fitq::epi_z(v.x, cx, mg, static_cast<uint16_t>(sv.x)),
        tf_fitq::epi_z(v.y, cx, mg, static_cast<uint16_t>(sv.x >> 16)),
        tf_fitq::epi_z(v.z, cx, mg, static_cast<uint16_t>(sv.y)),
        tf_fitq::epi_z(v.w, cx, mg, static_cast<uint16_t>(sv.y >> 16)),
    };
    fwht_out(z, lane, s.bo);
    if (row0 >= s.N) return;
#pragma unroll
    for (int q = 0; q < 4; ++q) z[q] = tf_fitq::fneg_if(z[q], (sb >> q) & 1u);
    *reinterpret_cast<uint2*>(s.out + static_cast<size_t>(tok) * s.ldo + row0) = make_uint2(
        static_cast<uint32_t>(tf_fitq::f2bf_bits(z[0])) | (static_cast<uint32_t>(tf_fitq::f2bf_bits(z[1])) << 16),
        static_cast<uint32_t>(tf_fitq::f2bf_bits(z[2])) | (static_cast<uint32_t>(tf_fitq::f2bf_bits(z[3])) << 16));
}

}  // namespace ink2_u8

// 3-stage cp.async 128x128x64 grouped u8 x s8 IMMA over raw row-major u8 weights (48 KiB smem, occ=2).
extern "C" __global__ void __launch_bounds__(256, 2)
tf_ink2_pre8_u8_p5(const tf_fitq::Seg* __restrict__ segs, int nseg) {
    using namespace ink2_u8;
    if (nseg <= 0) return;
    const int gb = static_cast<int>(blockIdx.x);
    if (gb >= segs[nseg - 1].b0 + segs[nseg - 1].n128 / 128) return;
    const tf_fitq::Seg s = segs[seg_at(segs, nseg, gb)];
    const int nth = min(128, s.ntok);
    if (nth <= 0) return;
    const int blk = gb - s.b0;
    const int tid = static_cast<int>(threadIdx.x), lane = tid & 31, w = tid >> 5;
    const int g = lane >> 2, t = lane & 3, wr = w & 1, wc = w >> 1;
    const bool wact = (32 * wc) < nth;
    const int nch = s.kt, K = nch * 64;

    extern __shared__ uint4 smem[];
    uint8_t* sbase = reinterpret_cast<uint8_t*>(smem);
    constexpr int kTile = 128 * 64;
    auto sA = [&](int st) { return sbase + st * 2 * kTile; };
    auto sB = [&](int st) { return sbase + st * 2 * kTile + kTile; };
    uint64_t* sOff = reinterpret_cast<uint64_t*>(smem);

    const int row0 = blk * 128 + 4 * lane;
    float tcx = 0.0f, tmg = 0.0f;
    if (lane < 16) {
        const int half_l = lane >> 3, tt_l = lane & 7;
        const int tok_p = 64 * half_l + 8 * w + tt_l;
        if (tok_p < nth) {
            const int xr = s.tok_in ? s.tok_in[tok_p] : tok_p;
            tcx = tf_fitq::fmul(s.c, tf_fitq::i2f(s.xsum[xr]));
            tmg = tf_fitq::fmul(s.xamax[xr], s.g);
        }
    }
    const uint2 sv = row0 < s.N ? *reinterpret_cast<const uint2*>(s.srow + row0) : make_uint2(0u, 0u);
    const uint32_t sb = (s.osign && row0 < s.N) ? ((s.osign[row0 >> 5] >> (row0 & 31)) & 15u) : 0u;

    if (tid < 128) {
        const int xr = tid < nth ? (s.tok_in ? s.tok_in[tid] : tid) : 0;
        sOff[tid] = static_cast<uint64_t>(xr) * static_cast<uint64_t>(s.ldx);
    }
    __syncthreads();

    const int r0 = tid >> 2, c16 = tid & 3, csw = c16 ^ ((r0 >> 1) & 3);
    const uint8_t* w_u8 = reinterpret_cast<const uint8_t*>(s.w);
    const uint8_t* xb = reinterpret_cast<const uint8_t*>(s.xq) + 16 * c16;
    const int rowA0 = blk * 128 + r0, rowA1 = rowA0 + 64;
    const bool aok0 = rowA0 < s.N, aok1 = rowA1 < s.N;
    const bool bok0 = r0 < nth, bok1 = (r0 + 64) < nth;
    const uint8_t* ga0 = w_u8 + (aok0 ? static_cast<size_t>(rowA0) * K : 0u) + 16 * c16;
    const uint8_t* ga1 = w_u8 + (aok1 ? static_cast<size_t>(rowA1) * K : 0u) + 16 * c16;
    const uint8_t* gb0 = xb + sOff[r0];
    const uint8_t* gb1 = xb + sOff[r0 + 64];
    __syncthreads();

    auto stage = [&](int c, int st) {
        uint8_t* da = sA(st) + r0 * 64 + csw * 16;
        uint8_t* db = sB(st) + r0 * 64 + csw * 16;
        const size_t koff = static_cast<size_t>(c) * 64;
        cp16z(da, ga0 + koff, aok0);
        cp16z(da + 64 * 64, ga1 + koff, aok1);
        cp16z(db, gb0 + koff, bok0);
        cp16z(db + 64 * 64, gb1 + koff, bok1);
        tf_common::cp_commit();
    };

    int acc[4][4][4];
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int n = 0; n < 4; ++n)
#pragma unroll
            for (int r = 0; r < 4; ++r) acc[i][n][r] = 0;

    if (nch > 0) stage(0, 0);
    if (nch > 1) stage(1, 1);

    const int a_row_base = 64 * wr + (lane & 15);
    const int a_c_hi = lane >> 4;
    const int b_row_base = 32 * wc + ((lane >> 4) << 3) + (lane & 7);
    const int b_c_hi = (lane >> 3) & 1;

    int cur = 0;
#pragma unroll 1
    for (int c = 0; c < nch; ++c) {
        if (c + 1 < nch) tf_common::cp_wait<1>();
        else tf_common::cp_wait<0>();
        __syncthreads();
        if (c + 2 < nch) {
            const int nxt = (cur == 0) ? 2 : (cur == 1 ? 0 : 1);
            stage(c + 2, nxt);
        }
        if (wact) {
            const uint8_t* sa_cur = sA(cur);
            const uint8_t* sb_cur = sB(cur);
#pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
                uint32_t b0[4], b1[4];
                const int br0 = b_row_base, br1 = b_row_base + 16;
                ldmatrix4(b0, smem_u32(sb_cur + br0 * 64 + ((2 * ks + b_c_hi) ^ ((br0 >> 1) & 3)) * 16));
                ldmatrix4(b1, smem_u32(sb_cur + br1 * 64 + ((2 * ks + b_c_hi) ^ ((br1 >> 1) & 3)) * 16));
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const int ar = a_row_base + 16 * i;
                    uint32_t af[4];
                    ldmatrix4(af, smem_u32(sa_cur + ar * 64 + ((2 * ks + a_c_hi) ^ ((ar >> 1) & 3)) * 16));
                    mma_u8s8(acc[i][0], af, b0[0], b0[1]);
                    mma_u8s8(acc[i][1], af, b0[2], b0[3]);
                    mma_u8s8(acc[i][2], af, b1[0], b1[1]);
                    mma_u8s8(acc[i][3], af, b1[2], b1[3]);
                }
            }
        }
        cur = (cur == 2) ? 0 : (cur + 1);
    }

    __syncthreads();
    int* sI = reinterpret_cast<int*>(smem);
    for (int half = 0; half < 2; ++half) {
        const int base_tok = 64 * half;
        if (base_tok >= nth) break;
        if ((wc >> 1) == half && wact) {
            const int ltok0 = 32 * (wc & 1);
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int n = 0; n < 4; ++n)
#pragma unroll
                    for (int r = 0; r < 4; ++r) {
                        const int R = 64 * wr + 16 * i + g + 8 * (r >> 1);
                        const int ltok = ltok0 + 8 * n + 2 * t + (r & 1);
                        if (base_tok + ltok < nth) sI[ltok * 132 + R] = acc[i][n][r];
                    }
        }
        __syncthreads();
#pragma unroll 4
        for (int tt = 0; tt < 8; ++tt) {
            const int ltok = 8 * w + tt;
            const int tok = base_tok + ltok;
            if (tok >= nth) break;
            const int4 v = *reinterpret_cast<const int4*>(sI + ltok * 132 + 4 * lane);
            epi_rows(s, tok, row0, sv, sb, __shfl_sync(0xffffffffu, tcx, 8 * half + tt), __shfl_sync(0xffffffffu, tmg, 8 * half + tt), lane, v);
        }
        if (half == 0) __syncthreads();
    }
}
