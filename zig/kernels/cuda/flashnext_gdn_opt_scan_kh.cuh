// DeltaNet Stage 2 shared-K-head chunk scan (khead_v8_k2, opt-out via TF_FLASHNEXT_GDN_KHEAD=0).
#pragma once
namespace fn_gdn_opt {
struct ScanKHeadV8K2Smem {
    static constexpr int DV_CTA  = DV / 8;  // 16
    static constexpr int LDF_C   = DV_CTA + 4;
    static constexpr int SZ_RAWV = C_CHUNK * LDF_C * 4;  // 2,560 B
    static constexpr int O_KH    = 0;
    static constexpr int O_KL    = O_KH   + 2 * SZ_PLANE;      // 17,408
    static constexpr int O_QH    = O_KL   + 2 * SZ_PLANE;      // 34,816 (17,408 B; reused for K-reduce 12,288 B!)
    static constexpr int O_QL    = O_QH   + SZ_PLANE;          // 43,520
    static constexpr int O_TH    = O_QL   + SZ_PLANE;          // 52,224 (3 x 2,560 = 7,680)
    static constexpr int O_TL    = O_TH   + 3 * SZ_MPLANE;     // 59,904
    static constexpr int O_MH    = O_TL   + 3 * SZ_MPLANE;     // 67,584
    static constexpr int O_ML    = O_MH   + 3 * SZ_MPLANE;     // 75,264
    static constexpr int O_RAWV  = O_ML   + 3 * SZ_MPLANE;     // 82,944 (3 x 2,560 = 7,680)
    static constexpr int O_VEC   = O_RAWV + 3 * SZ_RAWV;       // 90,624 (3 x 2 x 384 = 2,304)
    static constexpr int SMEM    = O_VEC  + 3 * 2 * 3 * C_CHUNK * 4;  // 92,928 B (90.75 KiB <= 99 KiB!)
};
static_assert(ScanKHeadV8K2Smem::SMEM == 92928, "ScanKHeadV8K2Smem must be 92,928 B");

// Stage 2C: fn_gdn_chunk_scan_khead_v8_k2 (Grid=(NK=8, V_SPLITS=8)=64 CTAs, Block=192 (6 warps), SMEM=92,928 B)
extern "C" __global__ void __launch_bounds__(192, 1) fn_gdn_chunk_scan_khead_v8_k2(
        GdnChunkScratch sc, const float* __restrict__ v,
        const float* __restrict__ state_in, float* __restrict__ state_out,
        int rows, float* __restrict__ ys_out, int plant, int plant_fault = 0) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
    constexpr int NK = 8, NV = 24, NTH = 192;
    using SM = ScanKHeadV8K2Smem;
    constexpr int DV_CTA = SM::DV_CTA, LDF_C = SM::LDF_C, V_F4 = DV_CTA / 4;

    extern __shared__ __align__(16) unsigned char smem[];
    __nv_bfloat16* Kh_base = reinterpret_cast<__nv_bfloat16*>(smem + SM::O_KH);
    __nv_bfloat16* Kl_base = reinterpret_cast<__nv_bfloat16*>(smem + SM::O_KL);
    __nv_bfloat16* Qh      = reinterpret_cast<__nv_bfloat16*>(smem + SM::O_QH);
    __nv_bfloat16* Ql      = reinterpret_cast<__nv_bfloat16*>(smem + SM::O_QL);
    __nv_bfloat16* Th_all  = reinterpret_cast<__nv_bfloat16*>(smem + SM::O_TH);
    __nv_bfloat16* Tl_all  = reinterpret_cast<__nv_bfloat16*>(smem + SM::O_TL);
    __nv_bfloat16* Mh_all  = reinterpret_cast<__nv_bfloat16*>(smem + SM::O_MH);
    __nv_bfloat16* Ml_all  = reinterpret_cast<__nv_bfloat16*>(smem + SM::O_ML);
    float* rawV_all        = reinterpret_cast<float*>(smem + SM::O_RAWV);
    float* vec_all         = reinterpret_cast<float*>(smem + SM::O_VEC);
    // K-reduce buffer aliased inside dead Qh/Ql (17,408 B >= 3 * 2 * 512 * 4 = 12,288 B!)
    float* kred            = reinterpret_cast<float*>(smem + SM::O_QH);

    const int hk = static_cast<int>(blockIdx.x);
    const int v0 = static_cast<int>(blockIdx.y) * DV_CTA;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5, lane = tid & 31, g = lane >> 2, tq = lane & 3;
    const int mi = lane >> 3, lr = lane & 7;
    const int vh = warp >> 1;    // 0, 1, 2 (which of the 3 V-heads)
    const int wk = warp & 1;     // 0 or 1 (which K-half: ks=0..3 or ks=4..7)
    const int hv = hk * 3 + vh;
    const int jb = v0;
    const int nt0 = wk * 8;
    const int ks0 = wk * 4;
    const int nch = (rows + C_CHUNK - 1) / C_CHUNK;

    // Each warp holds ONLY half of S: [16 V-rows][64 K-cols] = 32 regs!
    float S[8][4];
    {
        const float* s0 = state_in + (static_cast<size_t>(hv) * DV + jb + g) * DK;
#pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            const float2 a = __ldg(reinterpret_cast<const float2*>(s0 + (nt0 + nt) * 8 + 2 * tq));
            const float2 b = __ldg(reinterpret_cast<const float2*>(s0 + 8 * DK + (nt0 + nt) * 8 + 2 * tq));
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
    auto load_t = [&](int c) {
        for (int e = tid; e < 3 * C_CHUNK * 4; e += NTH) {
            const int lvh = e >> 7, rem = e & 127;
            const int r = rem >> 2, u = rem & 3;
            const size_t base = (static_cast<size_t>(c) * NV + hk * 3 + lvh) * (C_CHUNK * C_CHUNK);
            cp16(Th_all + lvh * (C_CHUNK * LDM) + r * LDM + u * 8, sc.Th + base + r * C_CHUNK + u * 8);
            cp16(Tl_all + lvh * (C_CHUNK * LDM) + r * LDM + u * 8, sc.Tl + base + r * C_CHUNK + u * 8);
        }
    };
    auto load_m = [&](int c) {
        for (int e = tid; e < 3 * C_CHUNK * 4; e += NTH) {
            const int lvh = e >> 7, rem = e & 127;
            const int r = rem >> 2, u = rem & 3;
            const size_t base = (static_cast<size_t>(c) * NV + hk * 3 + lvh) * (C_CHUNK * C_CHUNK);
            cp16(Mh_all + lvh * (C_CHUNK * LDM) + r * LDM + u * 8, sc.Mh + base + r * C_CHUNK + u * 8);
            cp16(Ml_all + lvh * (C_CHUNK * LDM) + r * LDM + u * 8, sc.Ml + base + r * C_CHUNK + u * 8);
        }
    };
    auto load_tm = [&](int c) { load_t(c); load_m(c); };
    auto load_v = [&](int c) {
        const int r0 = c * C_CHUNK, n = min(C_CHUNK, rows - r0);
        for (int e = tid; e < 3 * C_CHUNK * V_F4; e += NTH) {
            const int lvh = e / (C_CHUNK * V_F4), rem = e % (C_CHUNK * V_F4);
            const int r = rem / V_F4, u = rem % V_F4;
            const bool in = r < n;
            const size_t row = r0 + (in ? r : 0);
            cp16z(rawV_all + lvh * (C_CHUNK * LDF_C) + r * LDF_C + u * 4,
                  v + (row * NV + hk * 3 + lvh) * DV + v0 + u * 4, in ? 16 : 0);
        }
    };
    auto load_vec = [&](int c, int bi) {
        // 3 V-heads x 24 float4s = 72 float4s
        if (tid < 72) {
            const int lvh = tid / 24, u = tid % 24;
            const size_t base = (static_cast<size_t>(c) * NV + hk * 3 + lvh) * (3 * C_CHUNK);
            cp16(vec_all + (lvh * 2 + bi) * (3 * C_CHUNK) + u * 4, sc.Vec + base + u * 4);
        }
    };

    if (nch > 0) {
        load_k(0, 0); load_q(0); load_tm(0); load_v(0); load_vec(0, 0);
        asm volatile("cp.async.commit_group;\n" ::);
    }

    __nv_bfloat16* Th = Th_all + vh * (C_CHUNK * LDM);
    __nv_bfloat16* Tl = Tl_all + vh * (C_CHUNK * LDM);
    __nv_bfloat16* Mh = Mh_all + vh * (C_CHUNK * LDM);
    __nv_bfloat16* Ml = Ml_all + vh * (C_CHUNK * LDM);
    float* rawV       = rawV_all + vh * (C_CHUNK * LDF_C);

    for (int c = 0; c < nch; ++c) {
        const int cur = c & 1, nxt = cur ^ 1;
        const int r0 = c * C_CHUNK, n = min(C_CHUNK, rows - r0);

        asm volatile("cp.async.wait_all;\n" ::);
        __syncthreads();
        if (c + 1 < nch) { load_k(c + 1, nxt); load_vec(c + 1, nxt); }

        const __nv_bfloat16* Kh = Kh_base + cur * (C_CHUNK * LDB);
        const __nv_bfloat16* Kl = Kl_base + cur * (C_CHUNK * LDB);
        const float* Gv = vec_all + (vh * 2 + cur) * (3 * C_CHUNK);
        const float* dv = Gv + C_CHUNK;
        const float* bt = dv + C_CHUNK;

        // 1. Half S*k and S*q (ONLY 4 ks steps per warp -> 96 HMMAs instead of 192!)
        float z[4][4], y0[4][4];
#pragma unroll
        for (int i = 0; i < 4; ++i)
#pragma unroll
            for (int r = 0; r < 4; ++r) { z[i][r] = 0.0f; y0[i][r] = 0.0f; }

        uint32_t ah[4], al[4];
        split2(S[0][0], S[0][1], ah[0], al[0]);
        split2(S[0][2], S[0][3], ah[1], al[1]);
        split2(S[1][0], S[1][1], ah[2], al[2]);
        split2(S[1][2], S[1][3], ah[3], al[3]);
#pragma unroll
        for (int ksl = 0; ksl < 4; ++ksl) {
            const int ks = ks0 + ksl;
            const int off0 = (0 * 16 + (mi >> 1) * 8 + lr) * LDB + ks * 16 + (mi & 1) * 8;
            const int off1 = (1 * 16 + (mi >> 1) * 8 + lr) * LDB + ks * 16 + (mi & 1) * 8;
            uint32_t kh0[4], kl0[4], qh0[4], ql0[4], kh1[4], kl1[4], qh1[4], ql1[4];
            ldsm4(kh0, Kh + off0); ldsm4(kl0, Kl + off0);
            ldsm4(qh0, Qh + off0); ldsm4(ql0, Ql + off0);
            ldsm4(kh1, Kh + off1); ldsm4(kl1, Kl + off1);
            ldsm4(qh1, Qh + off1); ldsm4(ql1, Ql + off1);
            step3_quad(z[0], y0[0], z[1], y0[1], ah, al, kh0, kl0, qh0, ql0);
            uint32_t ah_n[4], al_n[4];
            if (ksl + 1 < 4) {
                split2(S[2 * (ksl + 1)][0],     S[2 * (ksl + 1)][1],     ah_n[0], al_n[0]);
                split2(S[2 * (ksl + 1)][2],     S[2 * (ksl + 1)][3],     ah_n[1], al_n[1]);
                split2(S[2 * (ksl + 1) + 1][0], S[2 * (ksl + 1) + 1][1], ah_n[2], al_n[2]);
                split2(S[2 * (ksl + 1) + 1][2], S[2 * (ksl + 1) + 1][3], ah_n[3], al_n[3]);
            }
            step3_quad(z[2], y0[2], z[3], y0[3], ah, al, kh1, kl1, qh1, ql1);
            if (ksl + 1 < 4) {
#pragma unroll
                for (int q = 0; q < 4; ++q) { ah[q] = ah_n[q]; al[q] = al_n[q]; }
            }
        }
        __syncthreads();  // Qh/Ql now DEAD -> reduce z and y0 in kred (12,288 B <= 17,408 B)!

        if (wk == 1) {
            float* pz = kred + (vh * 2 + 0) * 512 + lane * 16;
            float* py = kred + (vh * 2 + 1) * 512 + lane * 16;
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                *reinterpret_cast<float4*>(pz + nt * 4) = make_float4(z[nt][0], z[nt][1], z[nt][2], z[nt][3]);
                *reinterpret_cast<float4*>(py + nt * 4) = make_float4(y0[nt][0], y0[nt][1], y0[nt][2], y0[nt][3]);
            }
        }
        __syncthreads();

        const float gl = Gv[C_CHUNK - 1];
        float dd[4][4];
        if (wk == 0) {
            const float* pz = kred + (vh * 2 + 0) * 512 + lane * 16;
            const float* py = kred + (vh * 2 + 1) * 512 + lane * 16;
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const float4 dz = *reinterpret_cast<const float4*>(pz + nt * 4);
                const float4 dy = *reinterpret_cast<const float4*>(py + nt * 4);
                z[nt][0] += dz.x; z[nt][1] += dz.y; z[nt][2] += dz.z; z[nt][3] += dz.w;
                y0[nt][0] += dy.x; y0[nt][1] += dy.y; y0[nt][2] += dy.z; y0[nt][3] += dy.w;
            }
#pragma unroll
            for (int nt = 0; nt < 4; ++nt)
#pragma unroll
                for (int r = 0; r < 4; ++r) {
                    const int t = nt * 8 + 2 * tq + (r & 1), j_loc = g + 8 * (r >> 1);
                    z[nt][r] = bt[t] * (rawV[t * LDF_C + j_loc] - Gv[t] * z[nt][r]);
                    dd[nt][r] = 0.0f;
                }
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
                    dd[nt][r] = dd[nt][r] * dv[t];
                }
            float* pd = kred + (vh * 2) * 512 + lane * 16;
#pragma unroll
            for (int nt = 0; nt < 4; ++nt)
                *reinterpret_cast<float4*>(pd + nt * 4) = make_float4(dd[nt][0], dd[nt][1], dd[nt][2], dd[nt][3]);
        }
#pragma unroll
        for (int nt = 0; nt < 8; ++nt)
#pragma unroll
            for (int r = 0; r < 4; ++r) S[nt][r] = S[nt][r] * gl;
        __syncthreads();

        if (wk == 1) {
            const float* pd = kred + (vh * 2) * 512 + lane * 16;
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const float4 d4 = *reinterpret_cast<const float4*>(pd + nt * 4);
                dd[nt][0] = d4.x; dd[nt][1] = d4.y; dd[nt][2] = d4.z; dd[nt][3] = d4.w;
            }
        }
        __syncthreads();
        if (c + 1 < nch) {
            load_q(c + 1);
            load_v(c + 1);
            load_tm(c + 1);
            asm volatile("cp.async.commit_group;\n" ::);
        }

        // 5. Half state update: S[0..7] += (dd*dv) @ K[np0..np0+3]^T (48 HMMAs instead of 96!)
        const int np_base = wk * 4;
#pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            uint32_t dah[4], dal[4];
            split2(dd[2 * ks][0],     dd[2 * ks][1],     dah[0], dal[0]);
            split2(dd[2 * ks][2],     dd[2 * ks][3],     dah[1], dal[1]);
            split2(dd[2 * ks + 1][0], dd[2 * ks + 1][1], dah[2], dal[2]);
            split2(dd[2 * ks + 1][2], dd[2 * ks + 1][3], dah[3], dal[3]);
#pragma unroll
            for (int p = 0; p < 2; ++p) {
                const int np0 = np_base + 2 * p, np1 = np0 + 1;
                const int off0 = (ks * 16 + (mi & 1) * 8 + lr) * LDB + np0 * 16 + (mi >> 1) * 8;
                const int off1 = (ks * 16 + (mi & 1) * 8 + lr) * LDB + np1 * 16 + (mi >> 1) * 8;
                uint32_t b0h[4], b0l[4], b1h[4], b1l[4];
                ldsm4t(b0h, Kh + off0); ldsm4t(b0l, Kl + off0);
                ldsm4t(b1h, Kh + off1); ldsm4t(b1l, Kl + off1);

                mma16816(S[4 * p + 0], dal, b0h[0], b0h[1]);
                mma16816(S[4 * p + 1], dal, b0h[2], b0h[3]);
                mma16816(S[4 * p + 2], dal, b1h[0], b1h[1]);
                mma16816(S[4 * p + 3], dal, b1h[2], b1h[3]);

                mma16816(S[4 * p + 0], dah, b0l[0], b0l[1]);
                mma16816(S[4 * p + 1], dah, b0l[2], b0l[3]);
                mma16816(S[4 * p + 2], dah, b1l[0], b1l[1]);
                mma16816(S[4 * p + 3], dah, b1l[2], b1l[3]);

                mma16816(S[4 * p + 0], dah, b0h[0], b0h[1]);
                mma16816(S[4 * p + 1], dah, b0h[2], b0h[3]);
                mma16816(S[4 * p + 2], dah, b1h[0], b1h[1]);
                mma16816(S[4 * p + 3], dah, b1h[2], b1h[3]);
            }
        }
        if (plant) {
#pragma unroll
            for (int nt = 0; nt < 8; ++nt)
#pragma unroll
                for (int r = 0; r < 4; ++r) S[nt][r] = bf(S[nt][r]);
        }
    }

    float* s0 = state_out + (static_cast<size_t>(hv) * DV + jb + g) * DK;
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
        *reinterpret_cast<float2*>(s0 + (nt0 + nt) * 8 + 2 * tq)          = make_float2(S[nt][0], S[nt][1]);
        *reinterpret_cast<float2*>(s0 + 8 * DK + (nt0 + nt) * 8 + 2 * tq) = make_float2(S[nt][2], S[nt][3]);
    }
#endif
}


}  // namespace fn_gdn_opt
