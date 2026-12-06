// Flash-Next HC readout decode path (1..16 rows) and verify scratch geometry.
#pragma once
#include "flashnext_hc_readout_common.cuh"

namespace fn_hro {
template <class Dec> FQ_DEV void down_cta(const Args& a, const Seg& dn, unsigned* cnt, const float* bmax, const int* xsum, int* acc,
                                           uint4* tiles, int* plane, uint8_t* work) {
    constexpr int WCH = Dec::WORDS / 4;
    const int tid = threadIdx.x, lane = tid & 31, g = lane >> 2, t = lane & 3, rows = a.rows;
    const int nd = gridDim.x - UPB;
    int blk, k0, k1;
    dn_part(dn.N, dn.n128, dn.kt, blockIdx.x - UPB, nd, blk, k0, k1);
    const int vg = row_groups(dn, blk), nk = k1 - k0, xbs = xb_stride(nk);
    load_tiles<WCH>(dn, blk, k0, k1, 4 * vg, tiles);
    HRO_T(1);
    wait_ge(cnt + C_XQ * CS, unsigned(rows * DN_NB));
    HRO_T(2);
    // a chunk at a time: this CTA's slice of its int8 rows (cp.async reads L2: the items' rows), multiplied on the tile
    for (int c0 = 0; c0 < rows; c0 += CH) {
        const int cr = min(CH, rows - c0);
        if (c0 > 0) __syncthreads();   // the last chunk's slice and plane read
        for (int q = tid; q < cr * nk * 4; q += NT) {
            const int n = q / (nk * 4), c = q % (nk * 4);
            tf_common::cp16(work + n * xbs + 16 * c, reinterpret_cast<const uint4*>(dn.xq + size_t(c0 + n) * dn.ldx + k0 * KSPAN) + c);
        }
        tf_common::cp_commit();
        tf_common::cp_wait<0>();
        __syncthreads();
        HRO_T(3);
        cta_rows<Dec>(tiles, nk, 4 * vg, cr, g < vg, plane, [&](int k, int n) {
            const int slot = 8 * n + g;
            return slot < cr ? *reinterpret_cast<const uint4*>(work + slot * xbs + k * KSPAN + 16 * t) : make_uint4(0u, 0u, 0u, 0u);
        });
        __syncthreads();
        HRO_T(4);
        for (int q = tid; q < cr * 128; q += NT) {
            const int n = q >> 7, r = q & 127;
            if (r < 16 * vg && plane[q] != 0) red_add(acc + (c0 + n) * dn.n128 + blk * 128 + r, plane[q]);
        }
    }
    publish(cnt + C_DN * CS);
    HRO_T(5);
    // the inject tail's slices once this CTA's sums are out (off the chain: up CTAs still work), on the last down CTAs
    if (a.tail_w && nd - 1 - (blockIdx.x - UPB) < a.tail_sk * ((rows + CH - 1) / CH))
        tail_task(a, nd - 1 - (blockIdx.x - UPB), MAXR, reinterpret_cast<float*>(a.scratch + SCR_TPART), cnt + C_TAIL * CS);
    // 3. act + up-producer runs on up CTAs ub < rows (rows >= 2) or inline on all up CTAs (rows == 1).
    (void)bmax;
    (void)xsum;
}

template <class Dec> FQ_DEV void up_cta(const Args& a, const Seg& dn, const Seg& up, unsigned* cnt, float* bmax, int* xsum, int* acc,
                                         uint4* tiles, int* plane, uint8_t* work) {
    constexpr int WCH = Dec::WORDS / 4;
    __shared__ __align__(16) uint16_t m_usrow[128];
    __shared__ uint32_t m_uos[4];
    __shared__ unsigned u_amax[CH];
    __shared__ int u_sum[CH];
    __shared__ unsigned flag;
    __shared__ __align__(16) float m_mix[NW][32];
    const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5, g = lane >> 2, t = lane & 3, rows = a.rows;
    const int ub = blockIdx.x, nd = gridDim.x - UPB, nbd = dn.n128 / 128;
    uint16_t* actb = reinterpret_cast<uint16_t*>(work);                  // a chunk's bf16 SiLU rows [CH][LOW]
    int8_t* xqu = reinterpret_cast<int8_t*>(work + CH * LOW * 2);        // its up int8 rows [CH][XQS]
    // 1. the up's tiles stream from the start; a CTA with a producer item runs it first (its loads not queued behind)
    const bool items = ub < rows * DN_NB;
    if (!items) load_tiles<WCH>(up, ub, 0, up.kt, 32, tiles);
    for (int item = ub; item < rows * DN_NB; item += UPB) rot_item(a, dn, item, reinterpret_cast<float*>(plane), cnt, bmax, xsum);
    if (items) load_tiles<WCH>(up, ub, 0, up.kt, 32, tiles);
    HRO_T(1);
    // the up epilogue's scales and signs
    if (tid < 64) reinterpret_cast<uint32_t*>(m_usrow)[tid] = reinterpret_cast<const uint32_t*>(up.srow + ub * 128)[tid];
    if (tid < 4) m_uos[tid] = up.osign ? up.osign[ub * 4 + tid] : 0u;
    HRO_T(2);
    // 3. For rows >= JOB_ROWS: ub < rows fuses act + up-producer once into dead dn.xq and zeros acc inline.
    int8_t* const uxq_g = const_cast<int8_t*>(dn.xq);
    float* const uamax_g = reinterpret_cast<float*>(uxq_g + MAXR * LOW);
    int* const usum_g = reinterpret_cast<int*>(uxq_g + MAXR * LOW + MAXR * 4);
    if (rows >= JOB_ROWS) {
        if (ub < rows) {
            __shared__ float t_m[2];
            __shared__ int t_s[2];
            const EpiIn de = (w < nbd) ? epi_in(dn, w, 0, dn.srow, dn.osign) : EpiIn{make_uint2(0u, 0u), 0u};
            wait_ge(cnt + C_DN * CS, unsigned(nd));
            HRO_T(3);
            if (w < nbd) {
                int* ap = acc + ub * dn.n128 + w * 128 + 4 * lane;
                const int4 v = ld_cg4(ap);
                *reinterpret_cast<int4*>(ap) = make_int4(0, 0, 0, 0);
                uint16_t h[4];
                act_vals_lut(dn, de, row_amax(bmax, ub), __ldcg(xsum + ub), v, h);
                act_store(a, ub, w, h);
                const int row0 = w * 128 + 4 * lane;
                if (row0 < LOW)
                    *reinterpret_cast<uint2*>(actb + row0) =
                        make_uint2(uint32_t(h[0]) | (uint32_t(h[1]) << 16), uint32_t(h[2]) | (uint32_t(h[3]) << 16));
            }
            __syncthreads();
            const int base = tid * UP_E;
            const bool on = tid < UP_TR;
            float x[UP_E];
            if (w < 2) {
                const uint32_t sg = on && a.isign_up ? a.isign_up[base >> 5] >> (base & 31) : 0u;
                const uint4 u = on ? *reinterpret_cast<const uint4*>(actb + base) : make_uint4(0u, 0u, 0u, 0u);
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
                    for (int j = 0; j < UP_E; ++j) {
                        const float y = __shfl_xor_sync(0xffffffffu, x[j], dl);
                        x[j] = fadd(y, fneg_if(x[j], upper));
                    }
                }
                float m = 0.f;
                if (on)
#pragma unroll
                    for (int j = 0; j < UP_E; ++j) {
                        const float q = fabsf(x[j]);
                        m = fmaxf(m, q == q ? q : __int_as_float(0x7F800000));
                    }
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
                    for (int j = 0; j < UP_E; ++j) {
                        r[j] = f2u(fadd(fmul(bad ? 0.f : x[j], s), 12582912.f));
                        sum += int(int8_t(r[j] & 255u));
                    }
                    *reinterpret_cast<uint2*>(uxq_g + ub * LOW + base) = make_uint2(
                        __byte_perm(__byte_perm(r[0], r[1], 0x0040), __byte_perm(r[2], r[3], 0x0040), 0x5410),
                        __byte_perm(__byte_perm(r[4], r[5], 0x0040), __byte_perm(r[6], r[7], 0x0040), 0x5410));
                }
                sum = warp_isum(sum);
                if (lane == 0) t_s[w] = sum;
            }
            __syncthreads();
            if (tid == 0) {
                uamax_g[ub] = fmaxf(t_m[0], t_m[1]);
                usum_g[ub] = t_s[0] + t_s[1];
            }
            publish(cnt + C_ACT * CS);
        }
        wait_ge(cnt + C_ACT * CS, unsigned(rows));
    }
    // the mix's column group mg: its four stream blocks meet a chunk at a time (one count a chunk each)
    const int mg = ub % MIXG, quarter = ub / MIXG;
    unsigned* mc = cnt + (C_MIX + mg) * CS;
    int chunks = 0;
    for (int c0 = 0; c0 < rows; c0 += CH, ++chunks) {
        const int cr = min(CH, rows - c0);
        if (rows >= JOB_ROWS) {
            for (int q = tid; q < cr * 20; q += NT) {
                const int n = (q * 3277) >> 16;
                const int cc = q - n * 20;
                tf_common::cp16(xqu + n * XQS + 16 * cc, reinterpret_cast<const uint4*>(uxq_g + (c0 + n) * LOW) + cc);
            }
            tf_common::cp_commit();
            if (tid < cr) {
                u_amax[tid] = f2u(__ldcg(uamax_g + c0 + tid));
                u_sum[tid] = __ldcg(usum_g + c0 + tid);
            }
            HRO_T(4);
            tf_common::cp_wait<0>();
            __syncthreads();
            HRO_T(5);
        } else {
            if (tid < cr) {
                u_amax[tid] = 0u;
                u_sum[tid] = 0;
            }
            const int n = w / nbd, b = w % nbd, row0 = b * 128 + 4 * lane;
            const bool on = w < rows * nbd;
            const EpiIn e = on ? epi_in(dn, b, 0, dn.srow, dn.osign) : EpiIn{make_uint2(0u, 0u), 0u};
            wait_ge(cnt + C_DN * CS, unsigned(nd));
            HRO_T(3);
            if (on) {
                uint16_t h[4];
                act_vals_lut(dn, e, row_amax(bmax, n), __ldcg(xsum + n), ld_cg4(acc + n * dn.n128 + row0), h);
                if (row0 < LOW)
                    *reinterpret_cast<uint2*>(actb + n * LOW + row0) =
                        make_uint2(uint32_t(h[0]) | (uint32_t(h[1]) << 16), uint32_t(h[2]) | (uint32_t(h[3]) << 16));
                if (ub == 0) act_store(a, n, b, h);
            }
            __syncthreads();
            const int base = tid * UP_E;
            const bool on_u = tid < UP_TR;
            float x[UP_E];
            if (w < 2) {
                const uint32_t sg = on_u && a.isign_up ? a.isign_up[base >> 5] >> (base & 31) : 0u;
                const uint4 u = on_u ? *reinterpret_cast<const uint4*>(actb + base) : make_uint4(0u, 0u, 0u, 0u);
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
                    for (int j = 0; j < UP_E; ++j) {
                        const float y = __shfl_xor_sync(0xffffffffu, x[j], dl);
                        x[j] = fadd(y, fneg_if(x[j], upper));
                    }
                }
                float m = 0.f;
                if (on_u)
#pragma unroll
                    for (int j = 0; j < UP_E; ++j) {
                        const float q = fabsf(x[j]);
                        m = fmaxf(m, q == q ? q : __int_as_float(0x7F800000));
                    }
                m = warp_max(m);
                if (lane == 0) atomicMax(u_amax, f2u(m));
            }
            __syncthreads();
            if (w < 2) {
                const float amax = u2f(u_amax[0]);
                const bool bad = amax == __int_as_float(0x7F800000);
                const float s = amax > 0.f && !bad ? fdiv(127.f, amax) : 0.f;
                int sum = 0;
                if (on_u) {
                    uint32_t r[UP_E];
#pragma unroll
                    for (int j = 0; j < UP_E; ++j) {
                        r[j] = f2u(fadd(fmul(bad ? 0.f : x[j], s), 12582912.f));
                        sum += int(int8_t(r[j] & 255u));
                    }
                    *reinterpret_cast<uint2*>(xqu + base) = make_uint2(
                        __byte_perm(__byte_perm(r[0], r[1], 0x0040), __byte_perm(r[2], r[3], 0x0040), 0x5410),
                        __byte_perm(__byte_perm(r[4], r[5], 0x0040), __byte_perm(r[6], r[7], 0x0040), 0x5410));
                }
                sum = warp_isum(sum);
                if (lane == 0) atomicAdd(u_sum, sum);
            }
            HRO_T(4);
            tf_common::cp_wait<0>();
            __syncthreads();
            HRO_T(5);
        }

        // the up's block ub on the chunk, then its epilogue into the up rows
        cta_rows<Dec>(tiles, up.kt, 32, cr, true, plane, [&](int k, int n) {
            const int slot = 8 * n + g;
            return slot < cr ? *reinterpret_cast<const uint4*>(xqu + slot * XQS + k * KSPAN + 16 * t) : make_uint4(0u, 0u, 0u, 0u);
        });
        __syncthreads();
        const EpiIn ue = epi_in(up, ub, ub * 128, m_usrow, m_uos);
        for (int n = w; n < cr; n += NW) {
            const float amax = u2f(u_amax[n]);
            float z[4];
            epi_vals(up, ue, amax == __int_as_float(0x7F800000) ? __int_as_float(0x7FFFFFFF) : amax, u_sum[n], *reinterpret_cast<const int4*>(plane + n * 128 + 4 * lane), z);
            const int row0 = ub * 128 + 4 * lane;
            *reinterpret_cast<uint2*>(up.out + size_t(c0 + n) * up.ldo + row0) =
                make_uint2(uint32_t(f2bf_bits(z[0])) | (uint32_t(f2bf_bits(z[1])) << 16), uint32_t(f2bf_bits(z[2])) | (uint32_t(f2bf_bits(z[3])) << 16));
        }
        HRO_T(6);

        // the mix (fn_hc_dense_mix8's ops) of the chunk's rows in group mg: each CTA writes a 32-column quarter
        const int nm = (cr + NW - 1) / NW;   // a warp's rows: 1 or 2
        float nv[2][SS];
#pragma unroll
        for (int i = 0; i < 2; ++i)
#pragma unroll
            for (int stream = 0; stream < SS; ++stream) {
                const int n = w + NW * i;
                nv[i][stream] = i < nm && n < cr ? bf2f_bits(__ldcg(a.norm + (size_t(c0 + n) * SS + stream) * DM + mg * 128 + quarter * 32 + lane)) : 0.f;
            }
        publish(mc);
        wait_ge(mc, unsigned(SS * (chunks + 1)));
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int n = c0 + w + NW * i;
            if (i >= nm || w + NW * i >= cr) break;
            const int d = mg * 128 + quarter * 32 + lane;
            uint16_t ub[SS];
#pragma unroll
            for (int stream = 0; stream < SS; ++stream) ub[stream] = __ldcg(reinterpret_cast<const unsigned short*>(up.out) + (size_t(n) * SS + stream) * DM + d);
            float total = 0.0f;
#pragma unroll
            for (int stream = 0; stream < SS; ++stream) total = fadd(total, rbf(fmul(bsig_lut(ub[stream]), nv[i][stream])));
            const float mixed = rbf(fmul(total, 0.25f));
            a.mixed[size_t(n) * DM + d] = __bfloat16_as_ushort(__float2bfloat16_rn(mixed));
            m_mix[w][lane] = mixed;
            __syncwarp();
            if (lane == 0) {   // the group's 32 values in order (fn_hc_dense_mix8's lane-0 sum)
                float vals[32];
#pragma unroll
                for (int k = 0; k < 32; k += 4) {
                    const float4 f = *reinterpret_cast<const float4*>(&m_mix[w][k]);
                    vals[k] = f.x; vals[k + 1] = f.y; vals[k + 2] = f.z; vals[k + 3] = f.w;
                }
                float sum = 0.0f;
#pragma unroll
                for (int k = 0; k < 32; ++k) sum = fadd(sum, vals[k]);
                a.xsm[size_t(n) * (DM / 32) + d / 32] = sum;
            }
            __syncwarp();
        }
        HRO_T(7);
    }
    // the group's last count: the last of its four clears its counter; the last up CTA clears the down's scratch
    const unsigned rd = count(cnt + C_RD * CS);
    if (tid == 0) {
        if (atomicAdd(mc, 1u) == unsigned(SS * (chunks + 1) - 1)) *mc = 0u;
        flag = rd == unsigned(UPB - 1) ? 1u : 0u;
    }
    __syncthreads();
    if (flag) {
        if (rows < JOB_ROWS) {
            for (int q = tid; q < rows * dn.n128 / 4; q += NT) reinterpret_cast<int4*>(acc)[q] = make_int4(0, 0, 0, 0);
        }
        if (tid < rows) { xsum[tid] = 0; cnt[(C_ROW + tid) * CS] = 0u; cnt[(C_PSS + tid) * CS] = 0u; }
        if (tid == 0) { cnt[C_XQ * CS] = 0u; cnt[C_DN * CS] = 0u; cnt[C_RD * CS] = 0u; cnt[C_ACT * CS] = 0u; }
    }
}

template <class Dec> FQ_DEV void readout(const Args& a) {
    // 128-byte aligned: the tiles' and planes' offsets then do not move with the static shared bytes before them (a
    extern __shared__ __align__(128) uint4 hro_sm[];
#ifdef HRO_SEG_SM
    __shared__ Seg sdn, sup;
    if (threadIdx.x == 0) { sdn = a.dn; sup = a.up; }
    __syncthreads();
#else
    const Seg& sdn = a.dn;
    const Seg& sup = a.up;
#endif
    HRO_T(0);
    unsigned* cnt = reinterpret_cast<unsigned*>(a.scratch);
    float* bmax = reinterpret_cast<float*>(a.scratch + SCR_BMAX);
    int* xsum = reinterpret_cast<int*>(a.scratch + SCR_XSUM);
    int* acc = reinterpret_cast<int*>(a.scratch + SCR_ACC);
    uint8_t* sm = reinterpret_cast<uint8_t*>(hro_sm);
    int* plane = reinterpret_cast<int*>(sm + a.tile_bytes);   // [MAXR][128] int32; step 1's FWHT before
    uint8_t* work = sm + a.tile_bytes + SM_PLANE;
    if (blockIdx.x >= UPB) down_cta<Dec>(a, sdn, cnt, bmax, xsum, acc, hro_sm, plane, work);
    else up_cta<Dec>(a, sdn, sup, cnt, bmax, xsum, acc, hro_sm, plane, work);
}

// ---- Verify rows (17-64): fn_hc_readout_v_* (3 CTAs/SM staggered split-half all-CTA pipeline) -----------------------
constexpr int VMAXR = 4 * CH, VNCH = VMAXR / CH, VR = VMAXR / CH;
constexpr int V_DN_HALF = 96;   // 32 blk0 + 32 blk1 + 32 blk2 per half (all nk=5 exact)
// Counters inside V_N = 192 cache-aligned lines (all zero at rest, all reset before exit):
constexpr int V_ROW = 0, V_XQ = VMAXR, V_DN = V_XQ + 2, V_ACT = V_DN + 2, V_MIX = V_ACT + 2;
constexpr int V_TAIL = V_MIX + 2 * MIXG, V_RD = V_TAIL + VNCH, V_MQ = V_RD + 1, V_PSS = V_MQ + 1, V_N = 192;
static_assert(V_PSS + VMAXR <= V_N && UPB == CH * DN_NB && V_DN_HALF == 3 * 32, "verify read-out geometry");
// Scratch: counters, the rows' block absmax, int8 sums, the up's absmax / int8 sums / int8 rows, the down's int32 sums
constexpr int VS_BMAX = V_N * CS * 4, VS_XSUM = VS_BMAX + VMAXR * 8 * 4, VS_UAMAX = VS_XSUM + VMAXR * 4;
constexpr int VS_USUM = VS_UAMAX + VMAXR * 4, VS_XQU = VS_USUM + VMAXR * 4, VS_ACC = VS_XQU + VMAXR * LOW;
constexpr int VS_TPART = VS_ACC + VMAXR * DN_MAXB * 128 * 4;
static_assert(VS_XQU % 16 == 0 && VS_ACC % 16 == 0, "verify read-out scratch alignment");
__host__ __device__ constexpr int hro_v_scratch() { return VS_TPART + TAIL_SK * VMAXR * SS * 4; }
// Dynamic shared bytes for verify kernel: 5 k-tiles (up or down nk=5) + 32-row int8 slice (51,712 B plain8)
__host__ __device__ constexpr int hro_v_smem(int up_tile_bytes) { return up_tile_bytes + 2 * CH * XQS; }

}  // namespace fn_hro
