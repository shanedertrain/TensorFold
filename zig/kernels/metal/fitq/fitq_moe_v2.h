// FITQ 1.0 M5 Metal 4 zero-branch MoE prompt GEMM tile (up to 64 token rows x 128 weight rows + full fq_moe_epi).
#ifndef FITQ_MOE_V2_H
#define FITQ_MOE_V2_H

#if FQ_METAL && FQ_MPP

// 64-row half-block epilogue (bo <= 64): two token rows per simdgroup, bit-exact with fq_epi_a8.
FQ_FN void fq_moe_v2_epi64(fq_ids id, FQ_TG const int* plane64, FqMoePlan pl, FqMoeSide s, FqMoeW W,
                           int first, int q0, int q1, int blk, int h) {
    const int n128 = (s.n + 127) / 128 * 128;
    const uint hl = id.lane & 15u, pair = id.lane >> 4;
    const int row0 = blk * 128 + 64 * h + 4 * int(hl);
    const bool live = row0 < s.n;
    FqEpi ep;
    ep.srow = W.srow; ep.osign = W.osign; ep.g = W.g; ep.c = W.c; ep.bo = W.bo;
    for (int mb = q0 + 2 * int(id.sg); mb < q1; mb += 2 * int(id.nsg)) {
        const int m = mb + int(pair);
        const bool m_live = m < q1;
        const int sp = m_live ? first + m : first + q0;
        const float cx = ep.c * float(s.xsum[sp]), mg = s.xamax[sp] * ep.g;
        FQ_TG const int* acc = plane64 + (m_live ? (m - q0) : 0) * 64;
        float z[4];
        FQ_UNROLL
        for (int q = 0; q < 4; ++q)
            z[q] = fq_epi_z((m_live && live) ? acc[4 * hl + q] : 0, cx, mg, (m_live && live) ? uint(ep.srow[row0 + q]) : 0u);
        fq_fwht_out(z, hl, ep.bo);
        if (m_live && live) {
            if (ep.osign != nullptr) {
                const uint sb = (ep.osign[row0 >> 5] >> (row0 & 31)) & 15u;
                FQ_UNROLL
                for (int q = 0; q < 4; ++q) z[q] = fq_fneg_if(z[q], (sb >> q) & 1u);
            }
            const int orow = s.out_by_pair ? pl.sorted[sp] : sp;
            FQ_DEV fq_u32* o = (FQ_DEV fq_u32*)(s.out + size_t(orow) * s.ldo + row0);
            o[0] = fq_f2bf(z[0]) | (fq_f2bf(z[1]) << 16);
            o[1] = fq_f2bf(z[2]) | (fq_f2bf(z[3]) << 16);
            if (s.acc != nullptr) {
                FQ_UNROLL
                for (int q = 0; q < 4; ++q) s.acc[size_t(sp) * n128 + row0 + q] = acc[4 * hl + q];
            }
        }
    }
}

// Single-accumulator 64x64 half-by-half M5 Metal 4 prompt tile (W.bo <= 64, half registers -> 4 TGs/core).
template <class Dec, int M_TILE>
FQ_FN void fq_moe_v2_half64(fq_ids id, FQ_TG int* plane, FQ_TG fq_u32* w_tg0, FqMoePlan pl, FqMoeSide s, FqMoeW W,
                            int first, int nt, int blk) {
    const int kt = s.kt, K = 64 * kt, ldx = s.ldx, left = s.n / 16 - 8 * blk, trows = left < 8 ? left : 8, c1 = 4 * kt;
    FQ_DEV const fq_i8* const xq = s.xq + size_t(first) * ldx;
    FQ_DEV const int* const xsum = s.xsum + first;
    FQ_TG fq_u32* const w_tg1 = w_tg0 + 64 * 16;
    auto tA = metal::tensor<device int8_t, metal::dextents<int, 2>, metal::tensor_inline>(
        const_cast<device int8_t*>((const device int8_t*)xq), metal::dextents<int, 2>(ldx, nt));
    auto tB0 = metal::tensor<threadgroup int8_t, metal::dextents<int, 2>, metal::tensor_inline>(
        (threadgroup int8_t*)w_tg0, metal::dextents<int, 2>(64, 64));
    constexpr auto desc = matmul2d_descriptor(M_TILE, 64, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;

    for (int h = 0; h < 2; ++h) {
        const int tr_rem = trows - 4 * h;
        if (tr_rem <= 0) break;
        auto c = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tB0), int>();
        FQ_UNROLL
        for (int i = 0; i < int(c.get_capacity()); ++i) c[i] = 0;
        if (kt > 0) {
            fq_v2_decode64<Dec>(id.tid, W.w, K, 8 * blk + 4 * h, tr_rem, 0, c1, w_tg0);
            for (int st = 0; st < kt; ++st) {
                fq_tg_barrier();
                if (st + 1 < kt)
                    fq_v2_decode64<Dec>(id.tid, W.w, K, 8 * blk + 4 * h, tr_rem, 4 * (st + 1), c1, ((st + 1) & 1) ? w_tg1 : w_tg0);
                auto tB = metal::tensor<threadgroup int8_t, metal::dextents<int, 2>, metal::tensor_inline>(
                    (threadgroup int8_t*)((st & 1) ? w_tg1 : w_tg0), metal::dextents<int, 2>(64, 64));
                auto sA = tA.template slice<64, M_TILE>(64 * st, 0);
                op.run(sA, tB, c);
            }
        }
        // 32 rows x 64 ints = 8 KiB fits completely inside plane!
        for (int q0 = 0; q0 < nt; q0 += 32) {
            const int q1 = nt < q0 + 32 ? nt : q0 + 32;
            fq_tg_barrier();
            FQ_UNROLL
            for (int i = 0; i < int(c.get_capacity()); ++i) {
                if (c.is_valid_element(i)) {
                    const auto ix = c.get_multidimensional_index(i);
                    const int m = int(ix[1]), r = int(ix[0]);
                    if (m >= q0 && m < q1)
                        plane[(m - q0) * 64 + r] = c[i] + (Dec::XOR8 != 0 ? 128 * xsum[m] : 0);
                }
            }
            fq_tg_barrier();
            fq_moe_v2_epi64(id, plane, pl, s, W, first, q0, q1, blk, h);
        }
        if (h == 0 && trows > 4) fq_tg_barrier();
    }
    fq_tg_barrier();
}

// Shared M5 Metal 4 prompt GEMM tile (16x64x64 for nt <= 16, 64x64x64 for 17..64) + full fq_moe_epi.
template <class Dec, int M_TILE>
FQ_FN void fq_moe_v2_core(fq_ids id, FQ_TG int* plane, FQ_TG fq_u32* w_tg0, FqMoePlan pl, FqMoeSide s, FqMoeW W,
                          int first, int nt, int blk, int part_rows) {
    if (W.bo <= 64) {
        fq_moe_v2_half64<Dec, M_TILE>(id, plane, w_tg0, pl, s, W, first, nt, blk);
        return;
    }
    const int kt = s.kt, K = 64 * kt, ldx = s.ldx, left = s.n / 16 - 8 * blk, trows = left < 8 ? left : 8;
    const int c1 = 4 * kt;
    FQ_DEV const fq_i8* const xq = s.xq + size_t(first) * ldx;
    FQ_DEV const int* const xsum = s.xsum + first;
    FQ_TG fq_u32* const w_tg1 = w_tg0 + 64 * 16;

    auto tA = metal::tensor<device int8_t, metal::dextents<int, 2>, metal::tensor_inline>(
        const_cast<device int8_t*>((const device int8_t*)xq), metal::dextents<int, 2>(ldx, nt));
    auto tB0 = metal::tensor<threadgroup int8_t, metal::dextents<int, 2>, metal::tensor_inline>(
        (threadgroup int8_t*)w_tg0, metal::dextents<int, 2>(64, 64));
    constexpr auto desc = matmul2d_descriptor(M_TILE, 64, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;

    auto c0 = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tB0), int>();
    auto c1_acc = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tB0), int>();
    FQ_UNROLL
    for (int i = 0; i < int(c0.get_capacity()); ++i) { c0[i] = 0; c1_acc[i] = 0; }

    // Keep both 64-row halves in registers so plane (aliasing w_tg after K-loop) writes once per epilogue part.
    if (kt > 0) {
        fq_v2_decode64<Dec>(id.tid, W.w, K, 8 * blk, trows, 0, c1, w_tg0);
        for (int st = 0; st < kt; ++st) {
            fq_tg_barrier();
            if (st + 1 < kt)
                fq_v2_decode64<Dec>(id.tid, W.w, K, 8 * blk, trows, 4 * (st + 1), c1, ((st + 1) & 1) ? w_tg1 : w_tg0);
            auto tB = metal::tensor<threadgroup int8_t, metal::dextents<int, 2>, metal::tensor_inline>(
                (threadgroup int8_t*)((st & 1) ? w_tg1 : w_tg0), metal::dextents<int, 2>(64, 64));
            auto sA = tA.template slice<64, M_TILE>(64 * st, 0);
            op.run(sA, tB, c0);
        }
        if (trows > 4) {
            fq_tg_barrier();
            fq_v2_decode64<Dec>(id.tid, W.w, K, 8 * blk + 4, trows - 4, 0, c1, w_tg0);
            for (int st = 0; st < kt; ++st) {
                fq_tg_barrier();
                if (st + 1 < kt)
                    fq_v2_decode64<Dec>(id.tid, W.w, K, 8 * blk + 4, trows - 4, 4 * (st + 1), c1, ((st + 1) & 1) ? w_tg1 : w_tg0);
                auto tB = metal::tensor<threadgroup int8_t, metal::dextents<int, 2>, metal::tensor_inline>(
                    (threadgroup int8_t*)((st & 1) ? w_tg1 : w_tg0), metal::dextents<int, 2>(64, 64));
                auto sA = tA.template slice<64, M_TILE>(64 * st, 0);
                op.run(sA, tB, c1_acc);
            }
        }
    }

    for (int q0 = 0; q0 < nt; q0 += part_rows) {
        const int q1 = nt < q0 + part_rows ? nt : q0 + part_rows;
        fq_tg_barrier();
        FQ_UNROLL
        for (int i = 0; i < int(c0.get_capacity()); ++i) {
            if (c0.is_valid_element(i)) {
                const auto ix = c0.get_multidimensional_index(i);
                const int m = int(ix[1]), r = int(ix[0]);
                if (m >= q0 && m < q1) {
                    const int corr = Dec::XOR8 != 0 ? 128 * xsum[m] : 0;
                    plane[(m - q0) * 128 + r] = c0[i] + corr;
                    if (trows > 4) plane[(m - q0) * 128 + 64 + r] = c1_acc[i] + corr;
                }
            }
        }
        fq_tg_barrier();
        fq_moe_epi(id, plane, pl, s, W, first, q0, q1, blk);
    }
    fq_tg_barrier();
}

template <class Dec>
FQ_FN void fq_moe_v2_pgemm(fq_ids id, FQ_TG int* plane, FQ_TG fq_u32* w_tg, FqMoePlan pl, FqMoeSide s, FqMoeW W,
                           int first, int nt, int blk, int part_rows) {
    if (nt <= 16) fq_moe_v2_core<Dec, 16>(id, plane, w_tg, pl, s, W, first, nt, blk, part_rows);
    else fq_moe_v2_core<Dec, 64>(id, plane, w_tg, pl, s, W, first, nt, blk, part_rows);
}

#endif  // FQ_METAL && FQ_MPP
#endif  // FITQ_MOE_V2_H
