// Flash-Next HC readout verify path (17..64 rows, Wave 9) and plain8 entry points.
#pragma once
#include "flashnext_hc_readout_decode.cuh"

namespace fn_hro {
// Non-blocking cp.async tile loader with shift/mask for power-of-2 vl (16 or 32)
template <int WCH> FQ_DEV void load_tiles_noblock(const Seg& s, int blk, int k0, int k1, int vl, uint4* tiles) {
    const uint4* src = reinterpret_cast<const uint4*>(s.w) + (size_t(blk) * s.kt + k0) * WCH * 32;
    const int n = (k1 - k0) * WCH * vl;
    const int sh = (vl == 32) ? 5 : 4;
    const int msk = vl - 1;
    for (int q = threadIdx.x; q < n; q += NT) {
        const int lane = q & msk, sc = q >> sh;
        tf_common::cp16(tiles + q, src + sc * 32 + lane);
    }
    tf_common::cp_commit();
}

FQ_DEV uint32_t ld_cg_u32(const void* p) {
    uint32_t r;
    asm volatile("ld.global.cg.u32 %0, [%1];" : "=r"(r) : "l"(p) : "memory");
    return r;
}

// Compile-time NK warp_rows (unrolled for NK=5 in both down and up)
template <class Dec, int NT8, int NK, class BQ>
FQ_DEV void warp_rows_c(const uint4* tiles, int vl, bool here, int (&acc)[NT8][4], BQ bq) {
    constexpr int WCH = Dec::WORDS / 4;
    const int j = threadIdx.x >> 5;
#pragma unroll
    for (int k = 0; k < NK; ++k) {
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

// A piece's sums plane [16][128 rows], row r of token column n at n 128 + (r ^ pswz(n))
FQ_DEV int pswz(int n) { return ((n >> 1) & 3) << 3; }

template <int P> FQ_DEV void put_piece(const int (&acc)[4][4], int pr, int* plane) {
    const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3, j = threadIdx.x >> 5;
#pragma unroll
    for (int n = 2 * P; n < 2 * P + 2; ++n)
#pragma unroll
        for (int c = 0; c < 2; ++c) {
            const int col = 8 * n + 2 * t + c - 16 * P;
            if (col + 16 * P >= pr) continue;
            *reinterpret_cast<int2*>(plane + col * 128 + ((16 * g + 2 * j) ^ pswz(col))) = make_int2(acc[n][c], acc[n][2 + c]);
        }
}

FQ_DEV void put_piece2(const int (&acc)[2][4], int pr, int* plane) {
    const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3, j = threadIdx.x >> 5;
#pragma unroll
    for (int n = 0; n < 2; ++n)
#pragma unroll
        for (int c = 0; c < 2; ++c) {
            const int col = 8 * n + 2 * t + c;
            if (col >= pr) continue;
            *reinterpret_cast<int2*>(plane + col * 128 + ((16 * g + 2 * j) ^ pswz(col))) = make_int2(acc[n][c], acc[n][2 + c]);
        }
}

// 1. Single-row down producer item taking preloaded uint4 norm word `u`
FQ_DEV void rot_one_u(const Args& a, const Seg& dn, int row, int rblk, int split_r, uint4 u, float* exch, unsigned* cnt, float* bmax, int* xsum) {
    __shared__ float w_mx[NW];
    __shared__ int w_sum[NW];
    __shared__ float row_am;
    const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5;
    const int base = rblk * DN_BS + tid * DN_E;
    const uint32_t sg = a.isign_dn ? a.isign_dn[base >> 5] >> (base & 31) : 0u;
    const uint32_t ww[4] = {u.x, u.y, u.z, u.w};
    float x[DN_E];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        x[2 * i] = fneg_if(bf2f_bits(uint16_t(ww[i])), (sg >> (2 * i)) & 1u);
        x[2 * i + 1] = fneg_if(bf2f_bits(uint16_t(ww[i] >> 16)), (sg >> (2 * i + 1)) & 1u);
    }
#pragma unroll
    for (int h = 1; h < DN_E; h <<= 1)
#pragma unroll
        for (int k = 0; k < DN_E; ++k)
            if (!(k & h)) { const float p0 = x[k], p1 = x[k + h]; x[k] = fadd(p0, p1); x[k + h] = fsub(p0, p1); }
#pragma unroll
    for (int dl = 1; dl < 32; dl <<= 1) {
        const uint32_t upper = (lane & dl) ? 1u : 0u;
#pragma unroll
        for (int k = 0; k < DN_E; ++k) { const float y = __shfl_xor_sync(0xffffffffu, x[k], dl); x[k] = fadd(y, fneg_if(x[k], upper)); }
    }
#pragma unroll
    for (int k = 0; k < DN_E; k += 4)
        *reinterpret_cast<float4*>(&exch[tid * DN_E + k]) = make_float4(x[k], x[k + 1], x[k + 2], x[k + 3]);
    __syncthreads();
#pragma unroll
    for (int k = 0; k < DN_E; ++k) x[k] = exch[k * NT + tid];
#pragma unroll
    for (int h = 1; h < DN_E; h <<= 1)
#pragma unroll
        for (int k = 0; k < DN_E; ++k)
            if (!(k & h)) { const float p0 = x[k], p1 = x[k + h]; x[k] = fadd(p0, p1); x[k + h] = fsub(p0, p1); }
    float m = 0.f;
#pragma unroll
    for (int k = 0; k < DN_E; ++k) { const float v = fabsf(x[k]); m = fmaxf(m, v == v ? v : __int_as_float(0x7F800000)); }
    m = warp_max(m);
    if (lane == 0) w_mx[w] = m;
    __syncthreads();
    if (tid == 0) {
        float bm = w_mx[0];
        for (int i = 1; i < NW; ++i) bm = fmaxf(bm, w_mx[i]);
        bmax[row * 8 + rblk] = bm;
        __threadfence();
        atomicAdd(cnt + (V_ROW + row) * CS, 1u);
        while (ld_acq(cnt + (V_ROW + row) * CS) < unsigned(DN_NB)) {}
        float am = __ldcg(bmax + row * 8);
        for (int i = 1; i < DN_NB; ++i) am = fmaxf(am, __ldcg(bmax + row * 8 + i));
        row_am = am;
    }
    __syncthreads();
    const float amax = row_am;
    const bool bad = amax == __int_as_float(0x7F800000);
    const float s = amax > 0.f && !bad ? fdiv(127.f, amax) : 0.f;
    int8_t* dst = const_cast<int8_t*>(dn.xq) + size_t(row) * dn.ldx + rblk * DN_BS + tid;
    int sum = 0;
#pragma unroll
    for (int k = 0; k < DN_E; ++k) {
        const uint32_t r = f2u(fadd(fmul(bad ? 0.f : x[k], s), 12582912.f));
        dst[k * NT] = int8_t(r & 255u);
        sum += int(int8_t(r & 255u));
    }
    sum = warp_isum(sum);
    if (lane == 0) w_sum[w] = sum;
    __syncthreads();
    if (tid == 0) {
        int tot = 0;
        for (int i = 0; i < NW; ++i) tot += w_sum[i];
        atomicAdd(xsum + row, tot);
        __threadfence();
        atomicAdd(cnt + (V_XQ + (row >= split_r ? 1 : 0)) * CS, 1u);
    }
    __syncthreads();
}

// 3. Token n's act with preloaded EpiIn, BSILU_LUT, and inline zeroing of acc[n] (race-free after V_DN == V_DN_HALF)
FQ_DEV void act_tok_zero(const Args& a, const Seg& dn, EpiIn e, const float* bmax, const int* xsum, int* acc, int n, uint16_t* stage,
                         int8_t* uxq, float* uamax, int* usum) {
    __shared__ float t_m[2];
    __shared__ int t_s[2];
    const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5, nbd = dn.n128 / 128;
    if (w < nbd) {
        int* ap = acc + n * dn.n128 + w * 128 + 4 * lane;
        const int4 v = ld_cg4(ap);
        *reinterpret_cast<int4*>(ap) = make_int4(0, 0, 0, 0);
        uint16_t h[4];
        act_vals_lut(dn, e, row_amax(bmax, n), __ldcg(xsum + n), v, h);
        act_store(a, n, w, h);
        const int row0 = w * 128 + 4 * lane;
        if (row0 < LOW)
            *reinterpret_cast<uint2*>(stage + row0) = make_uint2(uint32_t(h[0]) | (uint32_t(h[1]) << 16), uint32_t(h[2]) | (uint32_t(h[3]) << 16));
    }
    __syncthreads();
    const int base = tid * UP_E;
    const bool on = tid < UP_TR;
    float x[UP_E];
    if (w < 2) {
        const uint32_t sg = on && a.isign_up ? a.isign_up[base >> 5] >> (base & 31) : 0u;
        const uint4 u = on ? *reinterpret_cast<const uint4*>(stage + base) : make_uint4(0u, 0u, 0u, 0u);
        const uint32_t ww[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            x[2 * i] = fneg_if(bf2f_bits(uint16_t(ww[i])), (sg >> (2 * i)) & 1u);
            x[2 * i + 1] = fneg_if(bf2f_bits(uint16_t(ww[i] >> 16)), (sg >> (2 * i + 1)) & 1u);
        }
#pragma unroll
        for (int h = 1; h < UP_E; h <<= 1)
#pragma unroll
            for (int j = 0; j < UP_E; ++j)
                if (!(j & h)) { const float p0 = x[j], p1 = x[j + h]; x[j] = fadd(p0, p1); x[j + h] = fsub(p0, p1); }
#pragma unroll
        for (int dl = 1; dl < 8; dl <<= 1) {
            const uint32_t upper = (lane & dl) ? 1u : 0u;
#pragma unroll
            for (int j = 0; j < UP_E; ++j) { const float y = __shfl_xor_sync(0xffffffffu, x[j], dl); x[j] = fadd(y, fneg_if(x[j], upper)); }
        }
        float m = 0.f;
        if (on)
#pragma unroll
            for (int j = 0; j < UP_E; ++j) { const float q = fabsf(x[j]); m = fmaxf(m, q == q ? q : __int_as_float(0x7F800000)); }
        m = warp_max(m);
        if (lane == 0) t_m[w] = m;
    }
    __syncthreads();
    if (w < 2) {
        const float amax = fmaxf(t_m[0], t_m[1]);
        const bool bad = amax == __int_as_float(0x7F800000);
        const float s = amax > 0.f && !bad ? fdiv(127.f, amax) : 0.f;
        int sum = 0;
        if (on) {
            uint32_t r[UP_E];
#pragma unroll
            for (int j = 0; j < UP_E; ++j) { r[j] = f2u(fadd(fmul(bad ? 0.f : x[j], s), 12582912.f)); sum += int(int8_t(r[j] & 255u)); }
            *reinterpret_cast<uint2*>(uxq + n * LOW + base) = make_uint2(__byte_perm(__byte_perm(r[0], r[1], 0x0040), __byte_perm(r[2], r[3], 0x0040), 0x5410),
                                                                         __byte_perm(__byte_perm(r[4], r[5], 0x0040), __byte_perm(r[6], r[7], 0x0040), 0x5410));
        }
        sum = warp_isum(sum);
        if (lane == 0) t_s[w] = sum;
    }
    __syncthreads();
    if (tid == 0) {
        uamax[n] = fmaxf(t_m[0], t_m[1]);
        usum[n] = t_s[0] + t_s[1];
    }
}

template <class Dec> FQ_DEV void readout_v(const Args& a) {
    constexpr int WCH = Dec::WORDS / 4;
    constexpr int TILE_BYTES = 5 * WCH * 32 * 16;   // 40,960 (plain8)
    extern __shared__ __align__(128) uint4 hro_sm[];
    __shared__ __align__(16) uint16_t m_usrow[128];
    __shared__ uint32_t m_uos[4];
    __shared__ float u_amax[2 * CH];
    __shared__ int u_sum[2 * CH];
    __shared__ unsigned flag;
    __shared__ int next_tk;

    HRO_T(0);
    const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5, g = lane >> 2, t = lane & 3;
    const int bid = blockIdx.x, G = gridDim.x, rows = a.rows;
    const int split_r = (rows + 1) >> 1;
    const int pr0 = split_r, pr1 = rows - split_r;

    unsigned* const cnt = reinterpret_cast<unsigned*>(a.scratch);
    float* const bmax = reinterpret_cast<float*>(a.scratch + VS_BMAX);
    int* const xsum = reinterpret_cast<int*>(a.scratch + VS_XSUM);
    uint8_t* const sm = reinterpret_cast<uint8_t*>(hro_sm);
    const Seg& dn = a.dn;
    const Seg& up = a.up;

    // 1. Staggered down producer: Wave 0 on all G CTAs; Wave 1 on bid >= V_DN_HALF with a.norm preloaded at t=0.
    {
        const int r_wave0 = min(rows, G / DN_NB);
        const int r0 = bid / DN_NB, rb0 = bid % DN_NB;
        const bool has_w0 = (r0 < r_wave0);
        const int idx1 = bid - V_DN_HALF;
        const int r1 = r_wave0 + (idx1 >= 0 ? idx1 / DN_NB : 0);
        const int rb1 = idx1 >= 0 ? idx1 % DN_NB : 0;
        const bool has_w1 = (rows > r_wave0 && bid >= V_DN_HALF && r1 < rows);

        uint4 u0 = make_uint4(0u, 0u, 0u, 0u);
        uint4 u1 = make_uint4(0u, 0u, 0u, 0u);
        if (!a.h) {
            if (has_w0) u0 = *reinterpret_cast<const uint4*>(a.norm + size_t(r0) * WIDE + rb0 * DN_BS + tid * DN_E);
            if (has_w1) u1 = *reinterpret_cast<const uint4*>(a.norm + size_t(r1) * WIDE + rb1 * DN_BS + tid * DN_E);
        }

        if (has_w0) {
            if (a.h) u0 = load_norm_u(a, r0, rb0, rb0 * DN_BS + tid * DN_E, cnt, V_PSS);
            rot_one_u(a, dn, r0, rb0, split_r, u0, reinterpret_cast<float*>(sm), cnt, bmax, xsum);
        }
        HRO_T(1);

        if (has_w1) {
            if (a.h) u1 = load_norm_u(a, r1, rb1, rb1 * DN_BS + tid * DN_E, cnt, V_PSS);
            rot_one_u(a, dn, r1, rb1, split_r, u1, reinterpret_cast<float*>(sm), cnt, bmax, xsum);
        }
        HRO_T(2);
    }

    int* const acc = reinterpret_cast<int*>(a.scratch + VS_ACC);

    // 2. Balanced 96-CTA/half down GEMM (all nk=5 exact; dead weight tiles overlaid by 32-row plane)
    if (bid < 2 * V_DN_HALF) {
        const int dh = (bid >= V_DN_HALF) ? 1 : 0;
        const int loc = dh ? (bid - V_DN_HALF) : bid;
        const int p0 = dh ? split_r : 0;
        const int pr = dh ? pr1 : pr0;
        const int blk = loc >> 5;
        const int k0 = 5 * (loc & 31);
        const int vg = (blk < 2) ? 8 : 4;
        const int vl = 4 * vg;
        constexpr int XBS5 = xb_stride(5);
        uint8_t* xwork = sm + TILE_BYTES;

        load_tiles_noblock<WCH>(dn, blk, k0, k0 + 5, vl, hro_sm);
        wait_ge(cnt + (V_XQ + dh) * CS, unsigned(pr * DN_NB));
        if (dh == 0) HRO_IB(1);
        for (int q = tid; q < pr * 20; q += NT) {
            const int n = (q * 3277) >> 16;
            const int cc = q - n * 20;
            tf_common::cp16(xwork + n * XBS5 + 16 * cc, reinterpret_cast<const uint4*>(dn.xq + size_t(p0 + n) * dn.ldx + k0 * KSPAN) + cc);
        }
        tf_common::cp_commit();
        tf_common::cp_wait<0>();
        __syncthreads();

        int* dn_plane = reinterpret_cast<int*>(sm);
        if (pr <= CH) {
            int acc2[2][4] = {};
            warp_rows_c<Dec, 2, 5>(hro_sm, vl, g < vg, acc2, [&](int k, int n) {
                const int slot = 8 * n + g;
                return slot < pr ? *reinterpret_cast<const uint4*>(xwork + slot * XBS5 + k * KSPAN + 16 * t) : make_uint4(0u, 0u, 0u, 0u);
            });
            __syncthreads();
            put_piece2(acc2, pr, dn_plane);
        } else {
            int acc4[4][4] = {};
            warp_rows_c<Dec, 4, 5>(hro_sm, vl, g < vg, acc4, [&](int k, int n) {
                const int slot = 8 * n + g;
                return slot < pr ? *reinterpret_cast<const uint4*>(xwork + slot * XBS5 + k * KSPAN + 16 * t) : make_uint4(0u, 0u, 0u, 0u);
            });
            __syncthreads();
            put_piece<0>(acc4, pr, dn_plane);
            put_piece<1>(acc4, pr, dn_plane + CH * 128);
        }
        __syncthreads();
        HRO_T(3);
        const int n_el = pr * 128;
        for (int q = tid; q < n_el; q += NT) {
            const int nr = q >> 7, r = q & 127;
            const int n = (pr == 2 * CH) ? ((nr + loc) & (2 * CH - 1)) : ((nr + loc) % pr);
            const int v = dn_plane[n * 128 + r];
            const int col = r ^ pswz(n & 15);
            if (col < 16 * vg && v != 0) red_add(acc + (p0 + n) * dn.n128 + blk * 128 + col, v);
        }
        publish(cnt + (V_DN + dh) * CS);
        HRO_T(4);
    }

    // Exact inject tail off critical path on dedicated non-up CTAs (bid >= 192 and bid 80..95)
    if (a.tail_w) {
        const int n_tail = a.tail_sk * ((rows + CH - 1) / CH);
        const int n_tctas = (G - 2 * V_DN_HALF) + (V_DN_HALF - UPB);
        int tt = -1;
        if (bid >= 2 * V_DN_HALF) tt = bid - 2 * V_DN_HALF;
        else if (bid >= UPB && bid < V_DN_HALF) tt = (G - 2 * V_DN_HALF) + (bid - UPB);
        if (tt >= 0) {
            if (a.h) {
                wait_ge(cnt + (V_XQ + 0) * CS, unsigned(pr0 * DN_NB));
                wait_ge(cnt + (V_XQ + 1) * CS, unsigned(pr1 * DN_NB));
            }
            for (; tt < n_tail; tt += n_tctas)
                tail_task(a, tt, VMAXR, reinterpret_cast<float*>(a.scratch + VS_TPART), cnt + V_TAIL * CS);
        }
        if (bid >= 2 * V_DN_HALF) HRO_T(4);
    }

    // 3 & 4. Disjoint split-half act_tok (inline acc zero) + overlapped up tiles + up GEMM
    const bool is_up0 = (bid < UPB);
    const bool is_up1 = (bid >= V_DN_HALF && bid < V_DN_HALF + UPB);
    if (is_up0 || is_up1) {
        float* const uamax = reinterpret_cast<float*>(a.scratch + VS_UAMAX);
        int* const usum = reinterpret_cast<int*>(a.scratch + VS_USUM);
        int8_t* const uxq = reinterpret_cast<int8_t*>(a.scratch + VS_XQU);
        const int uh = is_up1 ? 1 : 0;
        const int ub = is_up1 ? (bid - V_DN_HALF) : bid;
        const int p0 = uh ? split_r : 0;
        const int pr = uh ? pr1 : pr0;
        int8_t* xqu = reinterpret_cast<int8_t*>(sm + TILE_BYTES);

        __syncthreads();
        load_tiles_noblock<WCH>(up, ub, 0, 5, 32, hro_sm);
        if (tid < 64) reinterpret_cast<uint32_t*>(m_usrow)[tid] = reinterpret_cast<const uint32_t*>(up.srow + ub * 128)[tid];
        if (tid < 4) m_uos[tid] = up.osign ? up.osign[ub * 4 + tid] : 0u;

        if (ub < pr) {
            const int nbd = dn.n128 / 128;
            const EpiIn de = (w < nbd) ? epi_in(dn, w, 0, dn.srow, dn.osign) : EpiIn{make_uint2(0u, 0u), 0u};
            wait_ge(cnt + (V_DN + uh) * CS, unsigned(V_DN_HALF));
            act_tok_zero(a, dn, de, bmax, xsum, acc, p0 + ub, reinterpret_cast<uint16_t*>(xqu), uxq, uamax, usum);
            publish(cnt + (V_ACT + uh) * CS);
        }
        HRO_T(5);

        wait_ge(cnt + (V_ACT + uh) * CS, unsigned(pr));
        if (uh == 0) HRO_IB(2);
        for (int q = tid; q < pr * 20; q += NT) {
            const int n = (q * 3277) >> 16;
            const int c = q - n * 20;
            tf_common::cp16(xqu + n * XQS + 16 * c, reinterpret_cast<const uint4*>(uxq + (p0 + n) * LOW) + c);
        }
        tf_common::cp_commit();
        if (tid < pr) {
            u_amax[tid] = __ldcg(uamax + p0 + tid);
            u_sum[tid] = __ldcg(usum + p0 + tid);
        }
        tf_common::cp_wait<0>();
        __syncthreads();

        int* up_plane = reinterpret_cast<int*>(sm);
        if (pr <= CH) {
            int acc2[2][4] = {};
            warp_rows_c<Dec, 2, 5>(hro_sm, 32, true, acc2, [&](int k, int n) {
                const int slot = 8 * n + g;
                return slot < pr ? *reinterpret_cast<const uint4*>(xqu + slot * XQS + k * KSPAN + 16 * t) : make_uint4(0u, 0u, 0u, 0u);
            });
            __syncthreads();
            put_piece2(acc2, pr, up_plane);
        } else {
            int acc4[4][4] = {};
            warp_rows_c<Dec, 4, 5>(hro_sm, 32, true, acc4, [&](int k, int n) {
                const int slot = 8 * n + g;
                return slot < pr ? *reinterpret_cast<const uint4*>(xqu + slot * XQS + k * KSPAN + 16 * t) : make_uint4(0u, 0u, 0u, 0u);
            });
            __syncthreads();
            put_piece<0>(acc4, pr, up_plane);
            put_piece<1>(acc4, pr, up_plane + CH * 128);
        }
        __syncthreads();
        const EpiIn ue = epi_in(up, ub, ub * 128, m_usrow, m_uos);
        for (int n = w; n < pr; n += NW) {
            const float amax = u_amax[n];
            float z[4];
            epi_vals(up, ue, amax == __int_as_float(0x7F800000) ? __int_as_float(0x7FFFFFFF) : amax, u_sum[n],
                     *reinterpret_cast<const int4*>(up_plane + n * 128 + ((4 * lane) ^ pswz(n & 15))), z);
            const int row0 = ub * 128 + 4 * lane;
            *reinterpret_cast<uint2*>(up.out + size_t(p0 + n) * up.ldo + row0) =
                make_uint2(uint32_t(f2bf_bits(z[0])) | (uint32_t(f2bf_bits(z[1])) << 16),
                           uint32_t(f2bf_bits(z[2])) | (uint32_t(f2bf_bits(z[3])) << 16));
        }
        publish(cnt + (V_MIX + uh * MIXG + (ub % MIXG)) * CS);
        __syncthreads();
    }
    HRO_T(6);

    // 5. Dynamic work-stealing uint32_t-vectorized mix_tail with exact BSIG_LUT (h=0 first, hides behind h=1 up)
    const int nq0 = (pr0 + 3) >> 2;
    const int nq1 = (pr1 + 3) >> 2;
    const int t0 = nq0 * MIXG;
    const int n_mix = (nq0 + nq1) * MIXG;
    for (;;) {
        if (tid == 0) next_tk = int(atomicAdd(cnt + V_MQ * CS, 1u));
        __syncthreads();
        const int tk = next_tk;
        if (tk >= n_mix) break;
        const int mh = (tk < t0) ? 0 : 1;
        const int ltk = mh ? (tk - t0) : tk;
        const int mg = ltk % MIXG;
        const int rq = ltk / MIXG;
        const int p0 = mh ? split_r : 0;
        const int lim = mh ? rows : split_r;
        const int n = p0 + rq * 4 + (w >> 1);
        const int hg = w & 1;
        const int d0 = mg * 128 + hg * 64 + 2 * lane;
        uint32_t nraw[SS];
        if (n < lim) {
#pragma unroll
            for (int st = 0; st < SS; ++st)
                nraw[st] = a.h ? ld_cg_u32(a.norm + (size_t(n) * SS + st) * DM + d0) : *reinterpret_cast<const uint32_t*>(a.norm + (size_t(n) * SS + st) * DM + d0);
        }
        wait_ge(cnt + (V_MIX + mh * MIXG + mg) * CS, unsigned(SS));
        if (n < lim) {
            uint32_t uraw[SS];
#pragma unroll
            for (int st = 0; st < SS; ++st)
                uraw[st] = ld_cg_u32(reinterpret_cast<const uint16_t*>(up.out) + (size_t(n) * SS + st) * DM + d0);
            float tot0 = 0.0f, tot1 = 0.0f;
#pragma unroll
            for (int st = 0; st < SS; ++st) {
                tot0 = fadd(tot0, rbf(fmul(bsig_lut(uint16_t(uraw[st])), bf2f_bits(uint16_t(nraw[st])))));
                tot1 = fadd(tot1, rbf(fmul(bsig_lut(uint16_t(uraw[st] >> 16)), bf2f_bits(uint16_t(nraw[st] >> 16)))));
            }
            const float m0 = rbf(fmul(tot0, 0.25f));
            const float m1 = rbf(fmul(tot1, 0.25f));
            *reinterpret_cast<uint32_t*>(a.mixed + size_t(n) * DM + d0) =
                uint32_t(__bfloat16_as_ushort(__float2bfloat16_rn(m0))) |
                (uint32_t(__bfloat16_as_ushort(__float2bfloat16_rn(m1))) << 16);
            float sum = 0.0f;
            const int base_l = lane & 16;
#pragma unroll
            for (int j = 0; j < 16; ++j) {
                const float v0 = __shfl_sync(0xffffffffu, m0, base_l + j);
                const float v1 = __shfl_sync(0xffffffffu, m1, base_l + j);
                sum = fadd(sum, v0);
                sum = fadd(sum, v1);
            }
            if ((lane & 15) == 0) a.xsm[size_t(n) * (DM / 32) + mg * 4 + hg * 2 + (lane >> 4)] = sum;
        }
        __syncthreads();
    }
    HRO_T(7);

    // Last CTA out resets counters and xsum to zero (acc was already zeroed inline by act_tok_zero)
    const unsigned rd = count(cnt + V_RD * CS);
    if (tid == 0) flag = (rd == unsigned(G - 1)) ? 1u : 0u;
    __syncthreads();
    if (flag) {
        if (tid < rows) { xsum[tid] = 0; cnt[(V_ROW + tid) * CS] = 0u; cnt[(V_PSS + tid) * CS] = 0u; }
        if (tid < 2) { cnt[(V_XQ + tid) * CS] = 0u; cnt[(V_DN + tid) * CS] = 0u; cnt[(V_ACT + tid) * CS] = 0u; }
        if (tid < 2 * MIXG) cnt[(V_MIX + tid) * CS] = 0u;
        if (tid == 0) { cnt[V_RD * CS] = 0u; cnt[V_MQ * CS] = 0u; }
    }
}

}  // namespace fn_hro

// sm_80 on (cp.async, the int8 IMMA); below, empty: the host plans the read-out only on compute capability 8.x
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
#define HRO_BODY(DEC) fn_hro::readout<tf_fitq::DEC>(a);
#else
#define HRO_BODY(DEC) (void)a;
#endif
extern "C" __global__ void __launch_bounds__(fn_hro::NT, 2) fn_hc_readout_plain8(fn_hro::Args a) { HRO_BODY(T8) }
#undef HRO_BODY

// The verify rows' read-out (17-64 rows), fn_hro::readout_v (3 CTAs/SM)
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
#define HRO_V_BODY(DEC) fn_hro::readout_v<tf_fitq::DEC>(a);
#else
#define HRO_V_BODY(DEC) (void)a;
#endif
extern "C" __global__ void __launch_bounds__(fn_hro::NT, 3) fn_hc_readout_v_plain8(fn_hro::Args a) { HRO_V_BODY(T8) }
#undef HRO_V_BODY

// fn_hc_reduce_act_fitq's inject gates alone (columns past LOW from the exact tail's K slices), a block a row.
extern "C" __global__ void fn_hc_inject_fitq(const float* __restrict__ TAIL, int TSK, int T, __nv_bfloat16* __restrict__ INJ, int M, int S) {
    const int r = blockIdx.x, c = threadIdx.x;
    if (c >= S) return;
    float v = TAIL[static_cast<long long>(r) * T + c];
    for (int s = 1; s < TSK; ++s) v = __fadd_rn(v, TAIL[(static_cast<long long>(s) * M + r) * T + c]);
    v = rbf(__fdiv_rn(rbf(v), static_cast<float>(S)));
    INJ[static_cast<long long>(r) * S + c] = __float2bfloat16_rn(__fmul_rn(2.0f, bsig(v)));
}
