// The prompt DeltaNet chain in chunks of C = 32 rows on tensor cores (the gated delta rule's WY / UT form, as
namespace gdn_chunk {
constexpr int DK = 128, DV = 128, C = 32, NTH = 256;
constexpr int LDK = DK;       // a staged k or q row's stride (floats)
constexpr int LDF = DK + 4;  // a staged v row's stride (floats): 132, so the accumulator-layout reads of v hit
constexpr int LDB = DK + 8;  // a bf16 plane row's stride (elements): 272 bytes, so ldmatrix's eight rows hit distinct
constexpr int LDM = C + 8;    // M's plane row stride (elements): 80 bytes
constexpr int LDL = C + 4;    // L's row stride (floats)

// shared memory, byte offsets
constexpr int SZ_RAWKQ = C * LDK * 4;
constexpr int SZ_RAW = C * LDF * 4;
constexpr int SZ_PLANE = C * LDB * 2;
constexpr int O_RAWK = 0;
constexpr int O_RAWQ = O_RAWK + SZ_RAWKQ;
constexpr int O_RAWV = O_RAWQ + SZ_RAWKQ;
constexpr int O_GB = O_RAWV + SZ_RAW;                 // C (g, beta) pairs
constexpr int O_KH = O_GB + C * 2 * 4;
constexpr int O_KL = O_KH + SZ_PLANE;
constexpr int O_QH = O_KL + SZ_PLANE;
constexpr int O_QL = O_QH + SZ_PLANE;
constexpr int O_MH = O_QL + SZ_PLANE;                 // M and T as bf16 hi / lo planes [token][source row]
constexpr int O_ML = O_MH + C * LDM * 2;
constexpr int O_TH = O_ML + C * LDM * 2;
constexpr int O_TL = O_TH + C * LDM * 2;
constexpr int O_L = O_TL + C * LDM * 2;
constexpr int O_VEC = O_L + C * LDL * 4;              // gam, G, exp(gam_last - gam), beta
constexpr int SMEM = O_VEC + 4 * C * 4;

__device__ __forceinline__ uint32_t sa(const void* p) { return static_cast<uint32_t>(__cvta_generic_to_shared(p)); }
__device__ __forceinline__ float bf(float x) { return __bfloat162float(__float2bfloat16_rn(x)); }
__device__ __forceinline__ void cp16z(void* dst, const void* src, int bytes) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(sa(dst)), "l"(src), "r"(bytes));
}
__device__ __forceinline__ void cp8z(void* dst, const void* src, int bytes) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8, %2;\n" ::"r"(sa(dst)), "l"(src), "r"(bytes));
}
__device__ __forceinline__ void ldsm4(uint32_t (&r)[4], const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(sa(p)));
}
__device__ __forceinline__ void ldsm4t(uint32_t (&r)[4], const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(sa(p)));
}
__device__ __forceinline__ void ldsm2(uint32_t (&r)[2], const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(r[0]), "=r"(r[1]) : "r"(sa(p)));
}
__device__ __forceinline__ void mma16816(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
// c += a b with a = ah + al and b = bh + bl (al bh + ah bl + ah bh)
__device__ __forceinline__ void step3(float (&c)[4], const uint32_t (&ah)[4], const uint32_t (&al)[4], uint32_t bh0, uint32_t bh1,
                                      uint32_t bl0, uint32_t bl1) {
    mma16816(c, al, bh0, bh1);
    mma16816(c, ah, bl0, bl1);
    mma16816(c, ah, bh0, bh1);
}
// two values as a bf16 pair (x0 in the low half) and the pair of their remainders
__device__ __forceinline__ uint32_t pack2(float x0, float x1) {
    const __nv_bfloat162 h = __floats2bfloat162_rn(x0, x1);
    return *reinterpret_cast<const uint32_t*>(&h);
}
__device__ __forceinline__ void split2(float x0, float x1, uint32_t& hi, uint32_t& lo) {
    hi = pack2(x0, x1);
    lo = pack2(x0 - __uint_as_float(hi << 16), x1 - __uint_as_float(hi & 0xffff0000u));
}

template <int NK, int NV, int V_SPLITS = 1>
__device__ __forceinline__ void chain(const float* __restrict__ qn, const float* __restrict__ kn, const float* __restrict__ v,
                                      const float* __restrict__ gb, const float* state_in, float* state_out, int rows,
                                      float* __restrict__ ys_out, int plant) {
    constexpr int DV_CTA = DV / V_SPLITS;
    constexpr int NTH_C = (DV_CTA / 16) * 32;
    constexpr int LDF_C = DV_CTA + 4;
    constexpr int SZ_RAW_C = C * LDF_C * 4;
    constexpr int V_F4 = DV_CTA / 4;
    constexpr int O_GB_C = O_RAWV + SZ_RAW_C;
    constexpr int O_KH_C = O_GB_C + C * 2 * 4;
    constexpr int O_KL_C = O_KH_C + SZ_PLANE;
    constexpr int O_QH_C = O_KL_C + SZ_PLANE;
    constexpr int O_QL_C = O_QH_C + SZ_PLANE;
    constexpr int O_MH_C = O_QL_C + SZ_PLANE;
    constexpr int O_ML_C = O_MH_C + C * LDM * 2;
    constexpr int O_TH_C = O_ML_C + C * LDM * 2;
    constexpr int O_TL_C = O_TH_C + C * LDM * 2;
    constexpr int O_L_C = O_TL_C + C * LDM * 2;
    constexpr int O_VEC_C = O_L_C + C * LDL * 4;
    extern __shared__ __align__(16) unsigned char smem[];
    float* rawK = reinterpret_cast<float*>(smem + O_RAWK);
    float* rawQ = reinterpret_cast<float*>(smem + O_RAWQ);
    float* rawV = reinterpret_cast<float*>(smem + O_RAWV);
    float* gbr = reinterpret_cast<float*>(smem + O_GB_C);
    __nv_bfloat16* Kh = reinterpret_cast<__nv_bfloat16*>(smem + O_KH_C);
    __nv_bfloat16* Kl = reinterpret_cast<__nv_bfloat16*>(smem + O_KL_C);
    __nv_bfloat16* Qh = reinterpret_cast<__nv_bfloat16*>(smem + O_QH_C);
    __nv_bfloat16* Ql = reinterpret_cast<__nv_bfloat16*>(smem + O_QL_C);
    __nv_bfloat16* Th = reinterpret_cast<__nv_bfloat16*>(smem + O_TH_C);
    __nv_bfloat16* Tl = reinterpret_cast<__nv_bfloat16*>(smem + O_TL_C);
    __nv_bfloat16* Mh = reinterpret_cast<__nv_bfloat16*>(smem + O_MH_C);
    __nv_bfloat16* Ml = reinterpret_cast<__nv_bfloat16*>(smem + O_ML_C);
    float* Lm = reinterpret_cast<float*>(smem + O_L_C);
    float* gam = reinterpret_cast<float*>(smem + O_VEC_C);
    float* Gv = gam + C;
    float* dv = Gv + C;
    float* bt = dv + C;

    const int hv = blockIdx.x, hk = hv / (NV / NK), v0 = V_SPLITS > 1 ? static_cast<int>(blockIdx.y) * DV_CTA : 0;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, tq = lane & 3;
    const int mi = lane >> 3, lr = lane & 7;   // ldmatrix: the matrix this lane addresses, its row in it
    const int jb_loc = 16 * warp, jb = v0 + jb_loc; // the warp's first state row (local in rawV, global in S/ys)
    const int nch = (rows + C - 1) / C;

    // the state: rows jb + g and jb + g + 8, columns 8 nt + 2 tq, +1 of the accumulator tile nt
    float S[16][4];
    {
        const float* s0 = state_in + ((size_t)hv * DV + jb + g) * DK;
#pragma unroll
        for (int nt = 0; nt < 16; ++nt) {
            const float2 a = *reinterpret_cast<const float2*>(s0 + nt * 8 + 2 * tq);
            const float2 b = *reinterpret_cast<const float2*>(s0 + 8 * DK + nt * 8 + 2 * tq);
            S[nt][0] = a.x; S[nt][1] = a.y; S[nt][2] = b.x; S[nt][3] = b.y;
        }
    }

    auto load_kq = [&](int c) {
        const int r0 = c * C, n = min(C, rows - r0);
        for (int e = tid; e < C * 32; e += NTH_C) {
            const int r = e >> 5, u = e & 31;
            const bool in = r < n;
            const size_t row = r0 + (in ? r : 0);
            cp16z(rawK + r * LDK + u * 4, kn + (row * NK + hk) * DK + u * 4, in ? 16 : 0);
            cp16z(rawQ + r * LDK + u * 4, qn + (row * NK + hk) * DK + u * 4, in ? 16 : 0);
        }
        asm volatile("cp.async.commit_group;\n" ::);
    };
    auto load_v = [&](int c) {
        const int r0 = c * C, n = min(C, rows - r0);
        float* rv = rawV;
        for (int e = tid; e < C * V_F4; e += NTH_C) {
            const int r = e / V_F4, u = e % V_F4;
            const bool in = r < n;
            const size_t row = r0 + (in ? r : 0);
            cp16z(rv + r * LDF_C + u * 4, v + (row * NV + hv) * DV + v0 + u * 4, in ? 16 : 0);
        }
        if (tid < C) {
            const bool in = tid < n;
            const size_t row = r0 + (in ? tid : 0);
            cp8z(gbr + tid * 2, gb + (row * NV + hv) * 2, in ? 8 : 0);
        }
        asm volatile("cp.async.commit_group;\n" ::);
    };

    load_kq(0);
    load_v(0);
    for (int c = 0; c < nch; ++c) {
        const int r0 = c * C, n = min(C, rows - r0);
        asm volatile("cp.async.wait_all;\n" ::);
        __syncthreads();   // B1: this chunk's rows are in, the last chunk's work is done

        // the chunk's gates (warp 0, a lane a row) and the rows as bf16 hi / lo planes
        if (warp == 0) {
            const bool in = lane < n;
            const float gg = in ? gbr[lane * 2] : 1.0f;
            float s = logf(fmaxf(gg, 1.17549435e-38f));
#pragma unroll
            for (int off = 1; off < 32; off <<= 1) {
                const float u = __shfl_up_sync(0xffffffffu, s, off);
                if (lane >= off) s = s + u;
            }
            const float last = __shfl_sync(0xffffffffu, s, 31);
            gam[lane] = s;
            Gv[lane] = expf(s);
            dv[lane] = expf(last - s);
            bt[lane] = in ? gbr[lane * 2 + 1] : 0.0f;
        }
        if (warp != 0) {   // warp 0 spends the time on the gates above
            for (int e = tid - 32; e < C * 32; e += NTH_C - 32) {
                const int r = e >> 5, u = e & 31;
                const float4 k4 = *reinterpret_cast<const float4*>(rawK + r * LDK + u * 4);
                const float4 q4 = *reinterpret_cast<const float4*>(rawQ + r * LDK + u * 4);
                uint2 kh, kl, qh, ql;
                split2(k4.x, k4.y, kh.x, kl.x);
                split2(k4.z, k4.w, kh.y, kl.y);
                split2(q4.x, q4.y, qh.x, ql.x);
                split2(q4.z, q4.w, qh.y, ql.y);
                *reinterpret_cast<uint2*>(Kh + r * LDB + u * 4) = kh;
                *reinterpret_cast<uint2*>(Kl + r * LDB + u * 4) = kl;
                *reinterpret_cast<uint2*>(Qh + r * LDB + u * 4) = qh;
                *reinterpret_cast<uint2*>(Ql + r * LDB + u * 4) = ql;
            }
        }
        __syncthreads();   // B2: planes and gates ready, the staged k, q free
        if (c + 1 < nch) load_kq(c + 1);

        // the Gram tiles K K^T and Q K^T (state-free): L (fp32) and M (planes)
        {
            for (int tile_id = warp; tile_id < 8; tile_id += (NTH_C >> 5)) {
            const int mt = tile_id >> 2, nt = tile_id & 3;  // output tile rows 16 mt.., columns 8 nt..
            if (8 * nt <= 16 * mt + 15) {
                float kk[4] = {0, 0, 0, 0}, qk[4] = {0, 0, 0, 0};
#pragma unroll
                for (int ks = 0; ks < 8; ++ks) {
                    uint32_t ah[4], al[4], qh[4], ql[4], bh[2], bl[2];
                    const int offa = (mt * 16 + (mi & 1) * 8 + lr) * LDB + ks * 16 + (mi >> 1) * 8;
                    ldsm4(ah, Kh + offa);
                    ldsm4(al, Kl + offa);
                    ldsm4(qh, Qh + offa);
                    ldsm4(ql, Ql + offa);
                    const int offb = (nt * 8 + lr) * LDB + ks * 16 + ((lane >> 3) & 1) * 8;
                    ldsm2(bh, Kh + offb);
                    ldsm2(bl, Kl + offb);
                    step3(kk, ah, al, bh[0], bh[1], bl[0], bl[1]);
                    step3(qk, qh, ql, bh[0], bh[1], bl[0], bl[1]);
                }
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const int i = mt * 16 + g + 8 * h, j = nt * 8 + 2 * tq;
                    float l[2], m[2];
#pragma unroll
                    for (int e = 0; e < 2; ++e) {
                        const float rr = (j + e <= i) ? expf(gam[i] - gam[j + e]) : 0.0f;
                        m[e] = rr * qk[2 * h + e];
                        l[e] = (j + e < i) ? bt[i] * rr * kk[2 * h + e] : 0.0f;
                    }
                    *reinterpret_cast<float2*>(Lm + i * LDL + j) = make_float2(l[0], l[1]);
                    uint32_t mh, ml;
                    split2(m[0], m[1], mh, ml);
                    *reinterpret_cast<uint32_t*>(Mh + i * LDM + j) = mh;
                    *reinterpret_cast<uint32_t*>(Ml + i * LDM + j) = ml;
                }
            }
            }
        }
        __syncthreads();   // B3: L and M are complete

        // T = (I + L)^-1, a lane a column (warp 0), as hi / lo planes [t][column]; the other warps start on the
        if (warp == 0) {
            float Tc[C];
#pragma unroll
            for (int t = 0; t < C; ++t) {
                float p0 = 0.0f, p1 = 0.0f, p2 = 0.0f, p3 = 0.0f;
#pragma unroll
                for (int s = 0; s + 4 <= t; s += 4) {
                    const float4 l = *reinterpret_cast<const float4*>(Lm + t * LDL + s);
                    p0 = fmaf(l.x, Tc[s], p0);
                    p1 = fmaf(l.y, Tc[s + 1], p1);
                    p2 = fmaf(l.z, Tc[s + 2], p2);
                    p3 = fmaf(l.w, Tc[s + 3], p3);
                }
#pragma unroll
                for (int s = t & ~3; s < t; ++s) p0 = fmaf(Lm[t * LDL + s], Tc[s], p0);
                Tc[t] = (t == lane ? 1.0f : 0.0f) - ((p0 + p1) + (p2 + p3));
            }
#pragma unroll
            for (int t = 0; t < C; ++t) {
                const __nv_bfloat16 h = __float2bfloat16_rn(Tc[t]);
                Th[t * LDM + lane] = h;
                Tl[t * LDM + lane] = __float2bfloat16_rn(Tc[t] - __bfloat162float(h));
            }
        }

        // S k_t and S q_t for the warp's rows (all 32 tokens)
        float z[4][4], y0[4][4];
#pragma unroll
        for (int i = 0; i < 4; ++i)
#pragma unroll
            for (int r = 0; r < 4; ++r) { z[i][r] = 0.0f; y0[i][r] = 0.0f; }
#pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            uint32_t ah[4], al[4];
            split2(S[2 * ks][0], S[2 * ks][1], ah[0], al[0]);
            split2(S[2 * ks][2], S[2 * ks][3], ah[1], al[1]);
            split2(S[2 * ks + 1][0], S[2 * ks + 1][1], ah[2], al[2]);
            split2(S[2 * ks + 1][2], S[2 * ks + 1][3], ah[3], al[3]);
#pragma unroll
            for (int np = 0; np < 2; ++np) {
                const int off = (np * 16 + (mi >> 1) * 8 + lr) * LDB + ks * 16 + (mi & 1) * 8;
                uint32_t kh[4], kl[4], qh[4], ql[4];
                ldsm4(kh, Kh + off);
                ldsm4(kl, Kl + off);
                ldsm4(qh, Qh + off);
                ldsm4(ql, Ql + off);
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    step3(z[2 * np + h], ah, al, kh[2 * h], kh[2 * h + 1], kl[2 * h], kl[2 * h + 1]);
                    step3(y0[2 * np + h], ah, al, qh[2 * h], qh[2 * h + 1], ql[2 * h], ql[2 * h + 1]);
                }
            }
        }
        __syncthreads();   // B4: T is complete

        // R = beta (v - G S k) in the accumulators, then D^T = R^T T^T (rows j, tokens t)
        float dd[4][4];
        {
#pragma unroll
            for (int nt = 0; nt < 4; ++nt)
#pragma unroll
                for (int r = 0; r < 4; ++r) {
                    const int t = nt * 8 + 2 * tq + (r & 1), j_loc = jb_loc + g + 8 * (r >> 1);
                    z[nt][r] = bt[t] * (rawV[t * LDF_C + j_loc] - Gv[t] * z[nt][r]);
                    dd[nt][r] = 0.0f;
                }
        }
        __syncthreads();   // B5: every warp has read its columns of v and the chunk's gates: the next chunk's may land
        if (c + 1 < nch) load_v(c + 1);
        {
#pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
                uint32_t ah[4], al[4];
                split2(z[2 * ks][0], z[2 * ks][1], ah[0], al[0]);
                split2(z[2 * ks][2], z[2 * ks][3], ah[1], al[1]);
                split2(z[2 * ks + 1][0], z[2 * ks + 1][1], ah[2], al[2]);
                split2(z[2 * ks + 1][2], z[2 * ks + 1][3], ah[3], al[3]);
#pragma unroll
                for (int np = 0; np < 2; ++np) {
                    if (ks == 0 || np == 1) {   // T[t][s] is zero for s > t
                        const int offb = (np * 16 + (mi >> 1) * 8 + lr) * LDM + ks * 16 + (mi & 1) * 8;
                        uint32_t bh[4], bl[4];
                        ldsm4(bh, Th + offb);
                        ldsm4(bl, Tl + offb);
#pragma unroll
                        for (int h = 0; h < 2; ++h) step3(dd[2 * np + h], ah, al, bh[2 * h], bh[2 * h + 1], bl[2 * h], bl[2 * h + 1]);
                    }
                }
            }
        }
        // y = G (S q) + M D, stored as bf16-rounded fp32
        {
            float yp[4][4];
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int r = 0; r < 4; ++r) yp[i][r] = 0.0f;
#pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
                uint32_t ah[4], al[4];
                split2(dd[2 * ks][0], dd[2 * ks][1], ah[0], al[0]);
                split2(dd[2 * ks][2], dd[2 * ks][3], ah[1], al[1]);
                split2(dd[2 * ks + 1][0], dd[2 * ks + 1][1], ah[2], al[2]);
                split2(dd[2 * ks + 1][2], dd[2 * ks + 1][3], ah[3], al[3]);
#pragma unroll
                for (int np = 0; np < 2; ++np) {
                    if (ks == 0 || np == 1) {   // M[t][s] is zero for s > t
                        const int offb = (np * 16 + (mi >> 1) * 8 + lr) * LDM + ks * 16 + (mi & 1) * 8;
                        uint32_t mh[4], ml[4];
                        ldsm4(mh, Mh + offb);
                        ldsm4(ml, Ml + offb);
#pragma unroll
                        for (int h = 0; h < 2; ++h) step3(yp[2 * np + h], ah, al, mh[2 * h], mh[2 * h + 1], ml[2 * h], ml[2 * h + 1]);
                    }
                }
            }
#pragma unroll
            for (int nt = 0; nt < 4; ++nt)
#pragma unroll
                for (int r = 0; r < 4; ++r) {
                    const int t = nt * 8 + 2 * tq + (r & 1), j = jb + g + 8 * (r >> 1);
                    if (t < n) ys_out[((size_t)(r0 + t) * NV + hv) * DV + j] = bf(Gv[t] * y0[nt][r] + yp[nt][r]);
                }
        }
        // the state: S = G_last S + sum_t exp(gam_last - gam_t) D[t] k_t^T
        {
            const float gl = Gv[C - 1];
#pragma unroll
            for (int nt = 0; nt < 16; ++nt)
#pragma unroll
                for (int r = 0; r < 4; ++r) S[nt][r] = S[nt][r] * gl;
#pragma unroll
            for (int nt = 0; nt < 4; ++nt)
#pragma unroll
                for (int r = 0; r < 4; ++r) dd[nt][r] = dd[nt][r] * dv[nt * 8 + 2 * tq + (r & 1)];
#pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
                uint32_t ah[4], al[4];
                split2(dd[2 * ks][0], dd[2 * ks][1], ah[0], al[0]);
                split2(dd[2 * ks][2], dd[2 * ks][3], ah[1], al[1]);
                split2(dd[2 * ks + 1][0], dd[2 * ks + 1][1], ah[2], al[2]);
                split2(dd[2 * ks + 1][2], dd[2 * ks + 1][3], ah[3], al[3]);
#pragma unroll
                for (int np = 0; np < 8; ++np) {
                    const int offb = (ks * 16 + (mi & 1) * 8 + lr) * LDB + np * 16 + (mi >> 1) * 8;
                    uint32_t bh[4], bl[4];
                    ldsm4t(bh, Kh + offb);
                    ldsm4t(bl, Kl + offb);
                    step3(S[2 * np], ah, al, bh[0], bh[1], bl[0], bl[1]);
                    step3(S[2 * np + 1], ah, al, bh[2], bh[3], bl[2], bl[3]);
                }
            }
            if (plant) {
#pragma unroll
                for (int nt = 0; nt < 16; ++nt)
#pragma unroll
                    for (int r = 0; r < 4; ++r) S[nt][r] = bf(S[nt][r]);
            }
        }
    }
    {
        float* s0 = state_out + ((size_t)hv * DV + jb + g) * DK;
#pragma unroll
        for (int nt = 0; nt < 16; ++nt) {
            *reinterpret_cast<float2*>(s0 + nt * 8 + 2 * tq) = make_float2(S[nt][0], S[nt][1]);
            *reinterpret_cast<float2*>(s0 + 8 * DK + nt * 8 + 2 * tq) = make_float2(S[nt][2], S[nt][3]);
        }
    }
}
}  // namespace gdn_chunk

// fn_gdn_chain_tpr's arguments and outputs (ys bf16-rounded, in fp32; state in place or apart) from the chunked
extern "C" __global__ void __launch_bounds__(gdn_chunk::NTH, 1) fn_gdn_chain_chunk(const float* qn, const float* kn, const float* v,
                                                                                  const float* gb, const float* state_in,
                                                                                  float* state_out, int rows, float* ys_out,
                                                                                  int plant) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
    gdn_chunk::chain<16, 48>(qn, kn, v, gb, state_in, state_out, rows, ys_out, plant);
#endif
}

// fn_gdn_chain_chunk on one rank's 8 key and 24 value heads (grid 24 x 2 blocks, 4 warps / 64 V-rows each).
extern "C" __global__ void __launch_bounds__(gdn_chunk::NTH / 2, 1) fn_gdn_chain_chunk_h8(const float* qn, const float* kn, const float* v,
                                                                                     const float* gb, const float* state_in,
                                                                                     float* state_out, int rows, float* ys_out,
                                                                                     int plant) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
    gdn_chunk::chain<8, 24, 2>(qn, kn, v, gb, state_in, state_out, rows, ys_out, plant);
#endif
}

#include "flashnext_gdn_opt_front.cuh"
#include "flashnext_gdn_opt_scan_v4.cuh"
#include "flashnext_gdn_opt_scan_kh.cuh"
