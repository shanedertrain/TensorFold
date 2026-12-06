// FITQ 1.0 M5 Metal 4 zero-branch Fq8Q + double-buffered threadgroup-tensor MPP units (1-16 rows & 64-row prompt).
#ifndef FITQ_ROWS_V2_H
#define FITQ_ROWS_V2_H

#if FQ_METAL && FQ_MPP

// Shared double-buffered 64x64 weight tile decoder: 128 threads = 4 tile-rows x 4 tile-cols x 8 slices.
template <class Dec>
FQ_FN void fq_v2_decode64(uint tid, FQ_DEV const fq_u32* w, int K, int R0, int trows_rem, int c_base, int c1,
                          FQ_TG fq_u32* dst) {
    const fq_u32 x8 = fq_u32(Dec::XOR8) * 0x01010101u;
    const int tr = int(tid) >> 5;
    const int tc = (int(tid) >> 3) & 3;
    const int s = int(tid) & 7;
    const int col = c_base + tc;
    FQ_TG fq_u32* d0 = dst + (tr * 16 + 2 * s) * 16 + tc * 4;
    FQ_TG fq_u32* d1 = d0 + 16;
    if (tr < trows_rem && col < c1) {
        fq_u32 q[8];
        Fq8Q<Dec>::decode(w, K, R0 + tr, col, s, q);
        d0[0] = q[0] ^ x8; d0[1] = q[1] ^ x8; d0[2] = q[2] ^ x8; d0[3] = q[3] ^ x8;
        d1[0] = q[4] ^ x8; d1[1] = q[5] ^ x8; d1[2] = q[6] ^ x8; d1[3] = q[7] ^ x8;
    } else {
        d0[0] = 0u; d0[1] = 0u; d0[2] = 0u; d0[3] = 0u;
        d1[0] = 0u; d1[1] = 0u; d1[2] = 0u; d1[3] = 0u;
    }
}

// Low-row SIMT FP32-exact unit for nt <= 4 over [c0, c1) using upper half of plane for 2-way K reduction.
template <class Dec, int NT>
FQ_FN void fq_v2_simt_cols(fq_ids id, FQ_DEV const fq_u32* w, int K, int blk, int trows, FQ_DEV const fq_i8* xq,
                           int ldx, int nt, FQ_TG int* plane, int c0, int c1) {
    const int kw = int(id.tid) >> 6;
    const int tr = (int(id.tid) >> 3) & 7;
    const int s = int(id.tid) & 7;
    const int R = 8 * blk + tr;
    const int live = tr < trows;
    const int sw = R & 1;

    int ia0[NT], ia1[NT];
    float fa0[NT], fa1[NT];
    FQ_UNROLL
    for (int m = 0; m < NT; ++m) { ia0[m] = 0; ia1[m] = 0; fa0[m] = 0.0f; fa1[m] = 0.0f; }
    int iter = 0;

    if (live) {
        for (int base = c0; base < c1; base += 2) {
            const int c = base + ((kw + sw) & 1);
            if (c < c1) {
                fq_u32 q[8];
                Fq8Q<Dec>::decode(w, K, R, c, s, q);
                const float4 w0 = float4(as_type<uchar4>(q[0])), w1 = float4(as_type<uchar4>(q[1]));
                const float4 w2 = float4(as_type<uchar4>(q[2])), w3 = float4(as_type<uchar4>(q[3]));
                const float4 w4 = float4(as_type<uchar4>(q[4])), w5 = float4(as_type<uchar4>(q[5]));
                const float4 w6 = float4(as_type<uchar4>(q[6])), w7 = float4(as_type<uchar4>(q[7]));
                FQ_UNROLL
                for (int m = 0; m < NT; ++m) {
                    if (m < nt) {
                        const device char4* xp = (const device char4*)(xq + size_t(m) * ldx + 16 * c);
                        const float4 x0 = float4(xp[0]), x1 = float4(xp[1]), x2 = float4(xp[2]), x3 = float4(xp[3]);
                        fa0[m] = metal::fma(w0.x, x0.x, metal::fma(w0.y, x0.y, metal::fma(w0.z, x0.z, metal::fma(w0.w, x0.w, fa0[m]))));
                        fa0[m] = metal::fma(w1.x, x1.x, metal::fma(w1.y, x1.y, metal::fma(w1.z, x1.z, metal::fma(w1.w, x1.w, fa0[m]))));
                        fa0[m] = metal::fma(w2.x, x2.x, metal::fma(w2.y, x2.y, metal::fma(w2.z, x2.z, metal::fma(w2.w, x2.w, fa0[m]))));
                        fa0[m] = metal::fma(w3.x, x3.x, metal::fma(w3.y, x3.y, metal::fma(w3.z, x3.z, metal::fma(w3.w, x3.w, fa0[m]))));
                        fa1[m] = metal::fma(w4.x, x0.x, metal::fma(w4.y, x0.y, metal::fma(w4.z, x0.z, metal::fma(w4.w, x0.w, fa1[m]))));
                        fa1[m] = metal::fma(w5.x, x1.x, metal::fma(w5.y, x1.y, metal::fma(w5.z, x1.z, metal::fma(w5.w, x1.w, fa1[m]))));
                        fa1[m] = metal::fma(w6.x, x2.x, metal::fma(w6.y, x2.y, metal::fma(w6.z, x2.z, metal::fma(w6.w, x2.w, fa1[m]))));
                        fa1[m] = metal::fma(w7.x, x3.x, metal::fma(w7.y, x3.y, metal::fma(w7.z, x3.z, metal::fma(w7.w, x3.w, fa1[m]))));
                    }
                }
            }
            if (++iter == 16) {
                FQ_UNROLL
                for (int m = 0; m < NT; ++m) { ia0[m] += int(fa0[m]); fa0[m] = 0.0f; ia1[m] += int(fa1[m]); fa1[m] = 0.0f; }
                iter = 0;
            }
        }
    }
    const int r0 = 16 * tr + 2 * s;
    if (kw == 1) {
        FQ_UNROLL
        for (int m = 0; m < NT; ++m) {
            if (m < nt) {
                plane[(4 + m) * 128 + r0] = ia0[m] + int(fa0[m]);
                plane[(4 + m) * 128 + r0 + 1] = ia1[m] + int(fa1[m]);
            }
        }
    }
    fq_tg_barrier();
    if (kw == 0) {
        FQ_UNROLL
        for (int m = 0; m < NT; ++m) {
            if (m < nt) {
                plane[m * 128 + r0] = ia0[m] + int(fa0[m]) + plane[(4 + m) * 128 + r0];
                plane[m * 128 + r0 + 1] = ia1[m] + int(fa1[m]) + plane[(4 + m) * 128 + r0 + 1];
            }
        }
    }
    fq_tg_barrier();
}

// Drop-in M5 Metal 4 MPP unit for nt in [2..M_TILE] over [c0, c1): single K-loop interleaving 64-row halves.
template <class Dec, int M_TILE>
FQ_FN void fq_v2_mpp_cols(fq_ids id, FQ_DEV const fq_u32* w, int K, int blk, int trows, FQ_DEV const fq_i8* xq,
                          int ldx, FQ_DEV const int* xsum, int nt, FQ_TG int* plane, int c0, int c1, bool corr) {
    FQ_TG fq_u32* const w_tg0 = (FQ_TG fq_u32*)plane;
    FQ_TG fq_u32* const w_tg1 = w_tg0 + 64 * 16;
    const int k_steps = (c1 - c0 + 3) >> 2;
    auto tA = metal::tensor<device int8_t, metal::dextents<int, 2>, metal::tensor_inline>(
        const_cast<device int8_t*>((const device int8_t*)xq), metal::dextents<int, 2>(ldx, nt));
    auto tB0 = metal::tensor<threadgroup int8_t, metal::dextents<int, 2>, metal::tensor_inline>(
        (threadgroup int8_t*)w_tg0, metal::dextents<int, 2>(64, 64));
    constexpr auto desc = matmul2d_descriptor(M_TILE, 64, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;

    auto c0_acc = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tB0), int>();
    auto c1_acc = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tB0), int>();
    FQ_UNROLL
    for (int i = 0; i < int(c0_acc.get_capacity()); ++i) { c0_acc[i] = 0; c1_acc[i] = 0; }

    if (k_steps > 0) {
        if (trows > 4) {
            auto tB1 = metal::tensor<threadgroup int8_t, metal::dextents<int, 2>, metal::tensor_inline>(
                (threadgroup int8_t*)w_tg1, metal::dextents<int, 2>(64, 64));
            fq_v2_decode64<Dec>(id.tid, w, K, 8 * blk, trows, c0, c1, w_tg0);
            for (int st = 0; st < k_steps; ++st) {
                fq_tg_barrier();
                fq_v2_decode64<Dec>(id.tid, w, K, 8 * blk + 4, trows - 4, c0 + 4 * st, c1, w_tg1);
                auto sA = tA.template slice<64, M_TILE>(16 * c0 + 64 * st, 0);
                op.run(sA, tB0, c0_acc);
                fq_tg_barrier();
                if (st + 1 < k_steps)
                    fq_v2_decode64<Dec>(id.tid, w, K, 8 * blk, trows, c0 + 4 * (st + 1), c1, w_tg0);
                op.run(sA, tB1, c1_acc);
            }
        } else {
            fq_v2_decode64<Dec>(id.tid, w, K, 8 * blk, trows, c0, c1, w_tg0);
            for (int st = 0; st < k_steps; ++st) {
                fq_tg_barrier();
                if (st + 1 < k_steps)
                    fq_v2_decode64<Dec>(id.tid, w, K, 8 * blk, trows, c0 + 4 * (st + 1), c1, ((st + 1) & 1) ? w_tg1 : w_tg0);
                auto tB = metal::tensor<threadgroup int8_t, metal::dextents<int, 2>, metal::tensor_inline>(
                    (threadgroup int8_t*)((st & 1) ? w_tg1 : w_tg0), metal::dextents<int, 2>(64, 64));
                auto sA = tA.template slice<64, M_TILE>(16 * c0 + 64 * st, 0);
                op.run(sA, tB, c0_acc);
            }
        }
    }
    fq_tg_barrier();
    FQ_UNROLL
    for (int i = 0; i < int(c0_acc.get_capacity()); ++i) {
        if (c0_acc.is_valid_element(i)) {
            const auto ix = c0_acc.get_multidimensional_index(i);
            const int m = int(ix[1]), r = int(ix[0]);
            if (m < nt) {
                const int adj = (corr && Dec::XOR8 != 0) ? 128 * xsum[m] : 0;
                if (r < 16 * trows) plane[m * 128 + r] = c0_acc[i] + adj;
                if (64 + r < 16 * trows) plane[m * 128 + 64 + r] = c1_acc[i] + adj;
            }
        }
    }
    fq_tg_barrier();
}

// Drop-in replacement for fq_unit_i8_cols on M5 Metal 4: 1-16 token rows x 128 weight rows over [c0, c1).
template <class Dec>
FQ_FN void fq_unit_i8_v2_cols(fq_ids id, FQ_DEV const fq_u32* w, int n, int kt, int blk, FQ_DEV const fq_i8* xq,
                              int ldx, FQ_DEV const int* xsum, int nt, FQ_TG int* plane, int c0, int c1, bool corr) {
    const int K = 64 * kt, left = n / 16 - 8 * blk, trows = left < 8 ? left : 8;
    if (nt <= 1) {
        fq_v2_simt_cols<Dec, 1>(id, w, K, blk, trows, xq, ldx, nt, plane, c0, c1);
        return;
    }
    if (nt <= 8) {
        fq_v2_mpp_cols<Dec, 8>(id, w, K, blk, trows, xq, ldx, xsum, nt, plane, c0, c1, corr);
        return;
    }
    fq_v2_mpp_cols<Dec, 16>(id, w, K, blk, trows, xq, ldx, xsum, nt, plane, c0, c1, corr);
}

// Drop-in replacement for fq_prompt_tile on M5 Metal 4 (rows_in == nullptr): 128 weight rows x up to 64 token rows.
template <class Dec>
FQ_FN void fq_prompt_v2_tile(fq_ids id, FQ_TG fq_u32* w_tg0, FQ_DEV const fq_u32* w, int n, int kt, int blk, int m0, int mt,
                             FQ_DEV const fq_i8* xq, int ldx, FQ_DEV const int* xsum, FQ_DEV int* acc, int lda) {
    const int K = 64 * kt, left = n / 16 - 8 * blk, trows = left < 8 ? left : 8;
    const int c1 = 4 * kt;
    FQ_TG fq_u32* const w_tg1 = w_tg0 + 64 * 16;
    auto tA = metal::tensor<device int8_t, metal::dextents<int, 2>, metal::tensor_inline>(
        const_cast<device int8_t*>((const device int8_t*)(xq + size_t(m0) * ldx)), metal::dextents<int, 2>(ldx, mt));
    auto tB0 = metal::tensor<threadgroup int8_t, metal::dextents<int, 2>, metal::tensor_inline>(
        (threadgroup int8_t*)w_tg0, metal::dextents<int, 2>(64, 64));
    constexpr auto desc = matmul2d_descriptor(64, 64, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;

    for (int h = 0; h < 2; ++h) {
        const int r_off = 4 * h;
        const int tr_rem = trows - r_off;
        if (tr_rem <= 0) break;
        auto c = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tB0), int>();
        FQ_UNROLL
        for (int i = 0; i < int(c.get_capacity()); ++i) c[i] = 0;
        if (kt > 0) {
            fq_v2_decode64<Dec>(id.tid, w, K, 8 * blk + r_off, tr_rem, 0, c1, w_tg0);
            for (int st = 0; st < kt; ++st) {
                fq_tg_barrier();
                if (st + 1 < kt)
                    fq_v2_decode64<Dec>(id.tid, w, K, 8 * blk + r_off, tr_rem, 4 * (st + 1), c1, ((st + 1) & 1) ? w_tg1 : w_tg0);
                auto tB = metal::tensor<threadgroup int8_t, metal::dextents<int, 2>, metal::tensor_inline>(
                    (threadgroup int8_t*)((st & 1) ? w_tg1 : w_tg0), metal::dextents<int, 2>(64, 64));
                auto sA = tA.template slice<64, 64>(64 * st, 0);
                op.run(sA, tB, c);
            }
        }
        const int n0 = 128 * blk + 64 * h;
        FQ_UNROLL
        for (int i = 0; i < int(c.get_capacity()); ++i) {
            if (c.is_valid_element(i)) {
                const auto ix = c.get_multidimensional_index(i);
                const int m = int(ix[1]), row = n0 + int(ix[0]);
                if (m < mt && row < n)
                    acc[size_t(m0 + m) * lda + row] = c[i] + (Dec::XOR8 != 0 ? 128 * xsum[m0 + m] : 0);
            }
        }
        if (h == 0 && trows > 4) fq_tg_barrier();
    }
}

#endif  // FQ_METAL && FQ_MPP
#endif  // FITQ_ROWS_V2_H
