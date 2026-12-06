// DeltaNet Stage 2 strict bit-exact chunk scan (v4_2w, selected when TF_FLASHNEXT_GDN_KHEAD=0).
#pragma once
namespace fn_gdn_opt {
// Stage 2A: fn_gdn_chunk_scan_v4_2w (Grid=(24, 4)=96 CTAs, Block=64, SMEM=67,840 B)
struct ScanV4Smem {
    static constexpr int DV_CTA  = DV / 4;
    static constexpr int LDF_C   = DV_CTA + 4;
    static constexpr int SZ_RAWV = C_CHUNK * LDF_C * 4;
    static constexpr int O_KH    = 0;
    static constexpr int O_KL    = O_KH   + 2 * SZ_PLANE;
    static constexpr int O_QH    = O_KL   + 2 * SZ_PLANE;
    static constexpr int O_QL    = O_QH   + SZ_PLANE;
    static constexpr int O_TH    = O_QL   + SZ_PLANE;
    static constexpr int O_TL    = O_TH   + SZ_MPLANE;
    static constexpr int O_MH    = O_TL   + SZ_MPLANE;
    static constexpr int O_ML    = O_MH   + SZ_MPLANE;
    static constexpr int O_RAWV  = O_ML   + SZ_MPLANE;
    static constexpr int O_VEC   = O_RAWV + SZ_RAWV;
    static constexpr int SMEM    = O_VEC  + 2 * 3 * C_CHUNK * 4;  // 67,840 B
};
static_assert(ScanV4Smem::SMEM == 67840, "ScanV4Smem must be 67,840 B");

// Shared interleaved compute helpers (100% bit-exact!)
__device__ __forceinline__ void compute_sk_sq(
        const float (&S)[16][4], const __nv_bfloat16* Kh, const __nv_bfloat16* Kl,
        const __nv_bfloat16* Qh, const __nv_bfloat16* Ql,
        int mi, int lr, float (&z)[4][4], float (&y0)[4][4]) {
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int r = 0; r < 4; ++r) { z[i][r] = 0.0f; y0[i][r] = 0.0f; }

    // Software-pipelined split2(S) + ldsm4 + interleaved step3_quad!
    uint32_t ah[4], al[4];
    split2(S[0][0], S[0][1], ah[0], al[0]);
    split2(S[0][2], S[0][3], ah[1], al[1]);
    split2(S[1][0], S[1][1], ah[2], al[2]);
    split2(S[1][2], S[1][3], ah[3], al[3]);

#pragma unroll
    for (int ks = 0; ks < 8; ++ks) {
        const int off0 = (0 * 16 + (mi >> 1) * 8 + lr) * LDB + ks * 16 + (mi & 1) * 8;
        const int off1 = (1 * 16 + (mi >> 1) * 8 + lr) * LDB + ks * 16 + (mi & 1) * 8;
        uint32_t kh0[4], kl0[4], qh0[4], ql0[4];
        ldsm4(kh0, Kh + off0); ldsm4(kl0, Kl + off0);
        ldsm4(qh0, Qh + off0); ldsm4(ql0, Ql + off0);

        uint32_t kh1[4], kl1[4], qh1[4], ql1[4];
        ldsm4(kh1, Kh + off1); ldsm4(kl1, Kl + off1);
        ldsm4(qh1, Qh + off1); ldsm4(ql1, Ql + off1);

        step3_quad(z[0], y0[0], z[1], y0[1], ah, al, kh0, kl0, qh0, ql0);

        uint32_t ah_n[4], al_n[4];
        if (ks + 1 < 8) {
            split2(S[2 * (ks + 1)][0],     S[2 * (ks + 1)][1],     ah_n[0], al_n[0]);
            split2(S[2 * (ks + 1)][2],     S[2 * (ks + 1)][3],     ah_n[1], al_n[1]);
            split2(S[2 * (ks + 1) + 1][0], S[2 * (ks + 1) + 1][1], ah_n[2], al_n[2]);
            split2(S[2 * (ks + 1) + 1][2], S[2 * (ks + 1) + 1][3], ah_n[3], al_n[3]);
        }

        step3_quad(z[2], y0[2], z[3], y0[3], ah, al, kh1, kl1, qh1, ql1);

        if (ks + 1 < 8) {
#pragma unroll
            for (int q = 0; q < 4; ++q) { ah[q] = ah_n[q]; al[q] = al_n[q]; }
        }
    }
}

__device__ __forceinline__ void compute_tr_and_md_exact(
        const float (&z)[4][4], const __nv_bfloat16* Th, const __nv_bfloat16* Tl,
        const __nv_bfloat16* Mh, const __nv_bfloat16* Ml,
        int mi, int lr, float (&dd)[4][4], float (&yp)[4][4]) {
    const int off00 = (0 * 16 + (mi >> 1) * 8 + lr) * LDM + 0 * 16 + (mi & 1) * 8;
    const int off10 = (1 * 16 + (mi >> 1) * 8 + lr) * LDM + 0 * 16 + (mi & 1) * 8;
    const int off11 = (1 * 16 + (mi >> 1) * 8 + lr) * LDM + 1 * 16 + (mi & 1) * 8;

    // 1. D = T * R
    {
        uint32_t ah0[4], al0[4], ah1[4], al1[4];
        split2(z[0][0], z[0][1], ah0[0], al0[0]);
        split2(z[0][2], z[0][3], ah0[1], al0[1]);
        split2(z[1][0], z[1][1], ah0[2], al0[2]);
        split2(z[1][2], z[1][3], ah0[3], al0[3]);
        split2(z[2][0], z[2][1], ah1[0], al1[0]);
        split2(z[2][2], z[2][3], ah1[1], al1[1]);
        split2(z[3][0], z[3][1], ah1[2], al1[2]);
        split2(z[3][2], z[3][3], ah1[3], al1[3]);

        uint32_t b00h[4], b00l[4], b10h[4], b10l[4], b11h[4], b11l[4];
        ldsm4(b00h, Th + off00); ldsm4(b00l, Tl + off00);
        ldsm4(b10h, Th + off10); ldsm4(b10l, Tl + off10);
        ldsm4(b11h, Th + off11); ldsm4(b11l, Tl + off11);

        // Interleave across all 4 outputs dd[0], dd[1], dd[2], dd[3] for ks=0:
        mma16816(dd[0], al0, b00h[0], b00h[1]);
        mma16816(dd[1], al0, b00h[2], b00h[3]);
        mma16816(dd[2], al0, b10h[0], b10h[1]);
        mma16816(dd[3], al0, b10h[2], b10h[3]);

        mma16816(dd[0], ah0, b00l[0], b00l[1]);
        mma16816(dd[1], ah0, b00l[2], b00l[3]);
        mma16816(dd[2], ah0, b10l[0], b10l[1]);
        mma16816(dd[3], ah0, b10l[2], b10l[3]);

        mma16816(dd[0], ah0, b00h[0], b00h[1]);
        mma16816(dd[1], ah0, b00h[2], b00h[3]);
        mma16816(dd[2], ah0, b10h[0], b10h[1]);
        mma16816(dd[3], ah0, b10h[2], b10h[3]);

        // ks=1, np=1 (dd[2], dd[3]):
        step3_pair(dd[2], dd[3], ah1, al1, b11h[0], b11h[1], b11l[0], b11l[1], b11h[2], b11h[3], b11l[2], b11l[3]);
    }
    // 2. yp = M * D
    {
#pragma unroll
        for (int i = 0; i < 4; ++i)
#pragma unroll
            for (int r = 0; r < 4; ++r) yp[i][r] = 0.0f;

        uint32_t ah0[4], al0[4], ah1[4], al1[4];
        split2(dd[0][0], dd[0][1], ah0[0], al0[0]);
        split2(dd[0][2], dd[0][3], ah0[1], al0[1]);
        split2(dd[1][0], dd[1][1], ah0[2], al0[2]);
        split2(dd[1][2], dd[1][3], ah0[3], al0[3]);
        split2(dd[2][0], dd[2][1], ah1[0], al1[0]);
        split2(dd[2][2], dd[2][3], ah1[1], al1[1]);
        split2(dd[3][0], dd[3][1], ah1[2], al1[2]);
        split2(dd[3][2], dd[3][3], ah1[3], al1[3]);

        uint32_t m00h[4], m00l[4], m10h[4], m10l[4], m11h[4], m11l[4];
        ldsm4(m00h, Mh + off00); ldsm4(m00l, Ml + off00);
        ldsm4(m10h, Mh + off10); ldsm4(m10l, Ml + off10);
        ldsm4(m11h, Mh + off11); ldsm4(m11l, Ml + off11);

        mma16816(yp[0], al0, m00h[0], m00h[1]);
        mma16816(yp[1], al0, m00h[2], m00h[3]);
        mma16816(yp[2], al0, m10h[0], m10h[1]);
        mma16816(yp[3], al0, m10h[2], m10h[3]);

        mma16816(yp[0], ah0, m00l[0], m00l[1]);
        mma16816(yp[1], ah0, m00l[2], m00l[3]);
        mma16816(yp[2], ah0, m10l[0], m10l[1]);
        mma16816(yp[3], ah0, m10l[2], m10l[3]);

        mma16816(yp[0], ah0, m00h[0], m00h[1]);
        mma16816(yp[1], ah0, m00h[2], m00h[3]);
        mma16816(yp[2], ah0, m10h[0], m10h[1]);
        mma16816(yp[3], ah0, m10h[2], m10h[3]);

        step3_pair(yp[2], yp[3], ah1, al1, m11h[0], m11h[1], m11l[0], m11l[1], m11h[2], m11h[3], m11l[2], m11l[3]);
    }
}

__device__ __forceinline__ void compute_state_update(
        float (&S)[16][4], const float (&dd)[4][4],
        const __nv_bfloat16* Kh, const __nv_bfloat16* Kl,
        int mi, int lr) {
    // Interleave across 4 state tiles S[4*p + 0..3] per iteration -> 100% HMMA RAW latency hidden!
#pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
        uint32_t ah[4], al[4];
        split2(dd[2 * ks][0],     dd[2 * ks][1],     ah[0], al[0]);
        split2(dd[2 * ks][2],     dd[2 * ks][3],     ah[1], al[1]);
        split2(dd[2 * ks + 1][0], dd[2 * ks + 1][1], ah[2], al[2]);
        split2(dd[2 * ks + 1][2], dd[2 * ks + 1][3], ah[3], al[3]);
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            const int np0 = 2 * p, np1 = 2 * p + 1;
            const int off0 = (ks * 16 + (mi & 1) * 8 + lr) * LDB + np0 * 16 + (mi >> 1) * 8;
            const int off1 = (ks * 16 + (mi & 1) * 8 + lr) * LDB + np1 * 16 + (mi >> 1) * 8;
            uint32_t b0h[4], b0l[4], b1h[4], b1l[4];
            ldsm4t(b0h, Kh + off0); ldsm4t(b0l, Kl + off0);
            ldsm4t(b1h, Kh + off1); ldsm4t(b1l, Kl + off1);

            mma16816(S[4 * p + 0], al, b0h[0], b0h[1]);
            mma16816(S[4 * p + 1], al, b0h[2], b0h[3]);
            mma16816(S[4 * p + 2], al, b1h[0], b1h[1]);
            mma16816(S[4 * p + 3], al, b1h[2], b1h[3]);

            mma16816(S[4 * p + 0], ah, b0l[0], b0l[1]);
            mma16816(S[4 * p + 1], ah, b0l[2], b0l[3]);
            mma16816(S[4 * p + 2], ah, b1l[0], b1l[1]);
            mma16816(S[4 * p + 3], ah, b1l[2], b1l[3]);

            mma16816(S[4 * p + 0], ah, b0h[0], b0h[1]);
            mma16816(S[4 * p + 1], ah, b0h[2], b0h[3]);
            mma16816(S[4 * p + 2], ah, b1h[0], b1h[1]);
            mma16816(S[4 * p + 3], ah, b1h[2], b1h[3]);
        }
    }
}

extern "C" __global__ void __launch_bounds__(64, 2) fn_gdn_chunk_scan_v4_2w(
        GdnChunkScratch sc, const float* __restrict__ v,
        const float* __restrict__ state_in, float* __restrict__ state_out,
        int rows, float* __restrict__ ys_out, int plant, int plant_fault = 0) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
    constexpr int NK = 8, NV = 24, NTH = 64;
    using SM = ScanV4Smem;
    constexpr int DV_CTA = SM::DV_CTA, LDF_C = SM::LDF_C, V_F4 = DV_CTA / 4;

    extern __shared__ __align__(16) unsigned char smem[];
    __nv_bfloat16* Kh_base = reinterpret_cast<__nv_bfloat16*>(smem + SM::O_KH);
    __nv_bfloat16* Kl_base = reinterpret_cast<__nv_bfloat16*>(smem + SM::O_KL);
    __nv_bfloat16* Qh      = reinterpret_cast<__nv_bfloat16*>(smem + SM::O_QH);
    __nv_bfloat16* Ql      = reinterpret_cast<__nv_bfloat16*>(smem + SM::O_QL);
    __nv_bfloat16* Th      = reinterpret_cast<__nv_bfloat16*>(smem + SM::O_TH);
    __nv_bfloat16* Tl      = reinterpret_cast<__nv_bfloat16*>(smem + SM::O_TL);
    __nv_bfloat16* Mh      = reinterpret_cast<__nv_bfloat16*>(smem + SM::O_MH);
    __nv_bfloat16* Ml      = reinterpret_cast<__nv_bfloat16*>(smem + SM::O_ML);
    float* rawV            = reinterpret_cast<float*>(smem + SM::O_RAWV);
    float* vec_base        = reinterpret_cast<float*>(smem + SM::O_VEC);

    const int hv = static_cast<int>(blockIdx.x);
    const int hk = hv / (NV / NK);
    const int v0 = static_cast<int>(blockIdx.y) * DV_CTA;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5, lane = tid & 31, g = lane >> 2, tq = lane & 3;
    const int mi = lane >> 3, lr = lane & 7;
    const int jb_loc = 16 * warp, jb = v0 + jb_loc;
    const int nch = (rows + C_CHUNK - 1) / C_CHUNK;

    float S[16][4];
    {
        const float* s0 = state_in + (static_cast<size_t>(hv) * DV + jb + g) * DK;
#pragma unroll
        for (int nt = 0; nt < 16; ++nt) {
            const float2 a = __ldg(reinterpret_cast<const float2*>(s0 + nt * 8 + 2 * tq));
            const float2 b = __ldg(reinterpret_cast<const float2*>(s0 + 8 * DK + nt * 8 + 2 * tq));
            S[nt][0] = a.x; S[nt][1] = a.y; S[nt][2] = b.x; S[nt][3] = b.y;
        }
    }

    auto load_k = [&](int c, int bi) {
        const size_t base = (static_cast<size_t>(c) * NK + hk) * (C_CHUNK * DK);
        __nv_bfloat16* dKh = Kh_base + bi * (C_CHUNK * LDB);
        __nv_bfloat16* dKl = Kl_base + bi * (C_CHUNK * LDB);
        for (int e = tid; e < C_CHUNK * 16; e += NTH) {
            const int r = e >> 4, u = e & 15;
            cp16(dKh + r * LDB + u * 8, sc.Kh + base + r * DK + u * 8);
            cp16(dKl + r * LDB + u * 8, sc.Kl + base + r * DK + u * 8);
        }
    };
    auto load_q = [&](int c) {
        const size_t base = (static_cast<size_t>(c) * NK + hk) * (C_CHUNK * DK);
        for (int e = tid; e < C_CHUNK * 16; e += NTH) {
            const int r = e >> 4, u = e & 15;
            cp16(Qh + r * LDB + u * 8, sc.Qh + base + r * DK + u * 8);
            cp16(Ql + r * LDB + u * 8, sc.Ql + base + r * DK + u * 8);
        }
    };
    auto load_tm = [&](int c) {
        const size_t base = (static_cast<size_t>(c) * NV + hv) * (C_CHUNK * C_CHUNK);
        for (int e = tid; e < C_CHUNK * 4; e += NTH) {
            const int r = e >> 2, u = e & 3;
            cp16(Th + r * LDM + u * 8, sc.Th + base + r * C_CHUNK + u * 8);
            cp16(Tl + r * LDM + u * 8, sc.Tl + base + r * C_CHUNK + u * 8);
            cp16(Mh + r * LDM + u * 8, sc.Mh + base + r * C_CHUNK + u * 8);
            cp16(Ml + r * LDM + u * 8, sc.Ml + base + r * C_CHUNK + u * 8);
        }
    };
    auto load_v = [&](int c) {
        const int r0 = c * C_CHUNK, n = min(C_CHUNK, rows - r0);
        for (int e = tid; e < C_CHUNK * V_F4; e += NTH) {
            const int r = e / V_F4, u = e % V_F4;
            const bool in = r < n;
            const size_t row = r0 + (in ? r : 0);
            cp16z(rawV + r * LDF_C + u * 4, v + (row * NV + hv) * DV + v0 + u * 4, in ? 16 : 0);
        }
    };
    auto load_vec = [&](int c, int bi) {
        const size_t base = (static_cast<size_t>(c) * NV + hv) * (3 * C_CHUNK);
        if (tid < 24) cp16(vec_base + bi * (3 * C_CHUNK) + tid * 4, sc.Vec + base + tid * 4);
    };

    if (nch > 0) {
        load_k(0, 0); load_q(0); load_tm(0); load_v(0); load_vec(0, 0);
        asm volatile("cp.async.commit_group;\n" ::);
    }

    for (int c = 0; c < nch; ++c) {
        const int cur = c & 1, nxt = cur ^ 1;
        const int r0 = c * C_CHUNK, n = min(C_CHUNK, rows - r0);

        asm volatile("cp.async.wait_all;\n" ::);
        __syncthreads();
        if (c + 1 < nch) { load_k(c + 1, nxt); load_vec(c + 1, nxt); }

        const __nv_bfloat16* Kh = Kh_base + cur * (C_CHUNK * LDB);
        const __nv_bfloat16* Kl = Kl_base + cur * (C_CHUNK * LDB);
        const float* Gv = vec_base + cur * (3 * C_CHUNK);
        const float* dv = Gv + C_CHUNK;
        const float* bt = dv + C_CHUNK;

        float z[4][4], y0[4][4];
        compute_sk_sq(S, Kh, Kl, Qh, Ql, mi, lr, z, y0);

        float dd[4][4];
#pragma unroll
        for (int nt = 0; nt < 4; ++nt)
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                const int t = nt * 8 + 2 * tq + (r & 1), j_loc = jb_loc + g + 8 * (r >> 1);
                z[nt][r] = bt[t] * (rawV[t * LDF_C + j_loc] - Gv[t] * z[nt][r]);
                dd[nt][r] = 0.0f;
            }
        __syncthreads();
        if (c + 1 < nch) { load_q(c + 1); load_v(c + 1); }

        float yp[4][4];
        compute_tr_and_md_exact(z, Th, Tl, Mh, Ml, mi, lr, dd, yp);

#pragma unroll
        for (int nt = 0; nt < 4; ++nt)
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                const int t = nt * 8 + 2 * tq + (r & 1), j = jb + g + 8 * (r >> 1);
                if (t < n) {
                    float yv = bf(Gv[t] * y0[nt][r] + yp[nt][r]);
                    if (plant_fault && c == 0 && hv == 0 && t == 0 && j == 0) yv = bf(yv + 1.0f);
                    ys_out[(static_cast<size_t>(r0 + t) * NV + hv) * DV + j] = yv;
                }
            }
        __syncthreads();
        if (c + 1 < nch) { load_tm(c + 1); asm volatile("cp.async.commit_group;\n" ::); }

        const float gl = Gv[C_CHUNK - 1];
#pragma unroll
        for (int nt = 0; nt < 16; ++nt)
#pragma unroll
            for (int r = 0; r < 4; ++r) S[nt][r] = S[nt][r] * gl;
#pragma unroll
        for (int nt = 0; nt < 4; ++nt)
#pragma unroll
            for (int r = 0; r < 4; ++r) dd[nt][r] = dd[nt][r] * dv[nt * 8 + 2 * tq + (r & 1)];

        compute_state_update(S, dd, Kh, Kl, mi, lr);

        if (plant) {
#pragma unroll
            for (int nt = 0; nt < 16; ++nt)
#pragma unroll
                for (int r = 0; r < 4; ++r) S[nt][r] = bf(S[nt][r]);
        }
    }

    float* s0 = state_out + (static_cast<size_t>(hv) * DV + jb + g) * DK;
#pragma unroll
    for (int nt = 0; nt < 16; ++nt) {
        *reinterpret_cast<float2*>(s0 + nt * 8 + 2 * tq)          = make_float2(S[nt][0], S[nt][1]);
        *reinterpret_cast<float2*>(s0 + 8 * DK + nt * 8 + 2 * tq) = make_float2(S[nt][2], S[nt][3]);
    }
#endif
}
}  // namespace fn_gdn_opt
