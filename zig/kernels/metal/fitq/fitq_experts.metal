// FITQ routed experts and the 8-bit route's producer on Apple GPUs: the entry points of fitq_moe.h, fitq_rot.h.

// 1 threadgroup of FQ_MOE_PLAN_THREADS (256): picks -> sorted pairs, items.
[[kernel, max_total_threads_per_threadgroup(256)]] void fitq_moe_plan(constant FqMoePlan& p [[buffer(0)]], FQ_IDS_ARGS) {
    threadgroup FqPlanSmem sm;
    fq_moe_plan(FQ_IDS, &sm, p);
}

// 1 threadgroup of FQ_MOE_PLAN_THREADS: the plan of pairs already sorted by expert (a prompt chunk's routing).
[[kernel, max_total_threads_per_threadgroup(256)]]
void fitq_moe_plan_sorted(constant FqMoePlanSorted& p [[buffer(0)]], FQ_IDS_ARGS) {
    threadgroup FqPlanSmem sm;
    fq_moe_plan_sorted(FQ_IDS, &sm, p);
}

// One threadgroup a token row, fq_rot_threads(D, FQ_ROT_E) threads; with a.plan threadgroup 0 also writes the plan.
[[kernel, max_total_threads_per_threadgroup(1024)]]
void fitq_moe_rot_in(constant FqMoePlan& p [[buffer(0)]], constant FqMoeRotIn& a [[buffer(1)]], FQ_IDS_ARGS) {
    threadgroup FqRotInSmem sm;
    fq_moe_rot_in<FQ_ROT_E, FQ_ROT_BS>(FQ_IDS, &sm, p, a);
}

// One threadgroup a possible sorted pair (rows x topk; those past the routed pairs return), fq_rot_threads(I, E).
[[kernel, max_total_threads_per_threadgroup(1024)]]
void fitq_moe_act_rot(constant FqMoePlan& p [[buffer(0)]], constant FqMoeActRot& a [[buffer(1)]], FQ_IDS_ARGS) {
    threadgroup FqRotSmem sm;
    fq_moe_act_rot<FQ_ROT_E, FQ_ROT_BS>(FQ_IDS, &sm, p, a);
}

// Per-expert down producer from pre-computed BF16 activations (e.g. Inkling-2-Mini softcapped SwiGLU).
[[kernel, max_total_threads_per_threadgroup(1024)]]
void fitq_moe_rot_act(constant FqMoePlan& p [[buffer(0)]], constant FqMoeActRot& a [[buffer(1)]], FQ_IDS_ARGS) {
    threadgroup FqRotSmem sm;
    fq_moe_rot_act<FQ_ROT_E, FQ_ROT_BS>(FQ_IDS, &sm, p, a);
}

// Persistent threadgroups of 128 threads (4 simdgroups), as many as the GPU keeps resident (cores x occupancy): one
[[kernel, max_total_threads_per_threadgroup(128)]]
void fitq_moe_gemm(constant FqMoePlan& p [[buffer(0)]], constant FqMoeSide& s [[buffer(1)]], FQ_IDS_ARGS) {
    threadgroup FqMoeSmem sm;
    fq_moe_gemm<FQ_MPP != 0>(FQ_IDS, &sm, p, s);
}

#if FQ_MPP
// After a K-split fitq_moe_gemm (FqMoeSide::ksplit > 1, M5): the splits' sums added and the epilogue, persistent
[[kernel, max_total_threads_per_threadgroup(128)]]
void fitq_moe_reduce(constant FqMoePlan& p [[buffer(0)]], constant FqMoeSide& s [[buffer(1)]], FQ_IDS_ARGS) {
    threadgroup int plane[FQ_PLANE_ROWS * 128];
    fq_moe_reduce(FQ_IDS, plane, p, s);
}
#endif

// gate_up, SiLU and the down producer in one launch (compiled in the down producer's library: FQ_ROT_E and FQ_ROT_BS
[[kernel, max_total_threads_per_threadgroup(128)]]
void fitq_moe_gemm_act(constant FqMoePlan& p [[buffer(0)]], constant FqMoeSide& s [[buffer(1)]],
                       constant FqMoeActRot& a [[buffer(2)]], FQ_IDS_ARGS) {
    threadgroup FqMoeActSmem sm;
    fq_moe_gemm_act<FQ_MPP != 0, FQ_ROT_E, FQ_ROT_BS>(FQ_IDS, &sm, p, s, a);
}

#if FQ_MPP
// The prompt gemm (M5 matrix units, sorted plans): one threadgroup of 128 threads a (item, 128-row block), the grid
[[kernel, max_total_threads_per_threadgroup(128)]]
void fitq_moe_pgemm(constant FqMoePlan& p [[buffer(0)]], constant FqMoeSide& s [[buffer(1)]], FQ_IDS_ARGS) {
    threadgroup FqPgemmSmem sm;
    fq_moe_pgemm(FQ_IDS, &sm, p, s);
}

// B2, the prompt gemm in MLX's NAX form (fitq_moe.h fq_moe_pgemm2): fitq_moe_pgemm's grid, 128 threads, 30 KB of
[[kernel, max_total_threads_per_threadgroup(128)]]
void fitq_moe_pgemm2(constant FqMoePlan& p [[buffer(0)]], constant FqMoeSide& s [[buffer(1)]], FQ_IDS_ARGS) {
    threadgroup FqPgemm2Smem sm;
    fq_moe_pgemm2(FQ_IDS, &sm, p, s);
}
#endif

// A dense matrix's producer (an input group's rows): one threadgroup a row, rows ld apart.
struct FqRotArgs {
    device const ushort* in;
    int ldi, D;
    device const uint* sg;
    device char* q;
    int ldq;
    device float* xamax;
    device int* xsum;
};
[[kernel, max_total_threads_per_threadgroup(1024)]] void fitq_rot(constant FqRotArgs& a [[buffer(0)]], FQ_IDS_ARGS) {
    threadgroup FqRotSmem sm;
    const uint r = fq_tg_;
    fq_rot_row<FQ_ROT_E, FQ_ROT_BS>(FQ_IDS, &sm, a.in + size_t(r) * a.ldi, a.D, a.sg, a.q + size_t(r) * a.ldq, a.ldq,
                                    a.xamax + r, a.xsum + r);
}

#if FQ_MPP
// Fused Flash-Next HC norm + optional 4x10240 BF16 inject + down-proj rotation (1 TG/row, 640 threads).
struct FqHcNormRot {
    device const ushort* hn;
    device const float* ssp;
    device const float* nw;
    device const float* eps;
    device ushort* xn;
    device const ushort* inj_w;
    device ushort* inj;
    device const uint* sg;
    device char* q;
    device float* xamax;
    device int* xsum;
    int ldq, _pad;
};
[[kernel, max_total_threads_per_threadgroup(1024)]]
void fitq_hc_norm_rot(constant FqHcNormRot& a [[buffer(0)]], FQ_IDS_ARGS) {
    threadgroup FqRotSmem sm;
    const fq_ids id = FQ_IDS;
    const int r = int(fq_tg_), base = int(id.tid) * FQ_ROT_E;
    const int s_idx = base / 2560;
    float stot = 0.0f;
    for (int j = 0; j < 10; ++j) stot += a.ssp[(r * 10 + j) * 4 + s_idx];
    const float ri = metal::rsqrt(stot / 2560.0f + a.eps[0]);
    float x[FQ_ROT_E];
    float idot[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const device bfloat4* hnr4 = (const device bfloat4*)(a.hn + size_t(r) * 10240 + base);
    device bfloat4* xnr4 = (device bfloat4*)(a.xn + size_t(r) * 10240 + base);
    const device float4* nwr4 = (const device float4*)(a.nw + base);
    const bool do_inj = (a.inj_w != nullptr);
    FQ_UNROLL
    for (int g = 0; g < FQ_ROT_E / 4; ++g) {
        const float4 hv = float4(hnr4[g]);
        const bfloat4 xb4 = bfloat4((hv * ri) * nwr4[g]);
        xnr4[g] = xb4;
        const float4 xf4 = float4(xb4);
        if (do_inj) {
            FQ_UNROLL
            for (int k = 0; k < 4; ++k) {
                const float4 w4 = float4(((const device bfloat4*)(a.inj_w + size_t(k) * 10240 + base))[g]);
                idot[k] += dot(xf4, w4);
            }
        }
        const int idx = base + 4 * g;
        const uint sb = (a.sg != nullptr) ? ((a.sg[idx >> 5] >> (idx & 31)) & 15u) : 0u;
        x[4 * g + 0] = fq_fneg_if(xf4.x, (sb >> 0) & 1u);
        x[4 * g + 1] = fq_fneg_if(xf4.y, (sb >> 1) & 1u);
        x[4 * g + 2] = fq_fneg_if(xf4.z, (sb >> 2) & 1u);
        x[4 * g + 3] = fq_fneg_if(xf4.w, (sb >> 3) & 1u);
    }
    if (do_inj) {
        FQ_UNROLL
        for (int k = 0; k < 4; ++k) {
            const float s = simd_sum(idot[k]);
            if (id.lane == 0) sm.xs[k * 32 + id.sg] = s;
        }
        fq_tg_barrier();
        if (id.tid < 4u) {
            float tot = 0.0f;
            for (uint g = 0; g < id.nsg; ++g) tot += sm.xs[id.tid * 32 + g];
            const float v4 = float(bfloat(float(bfloat(tot)) / 4.0f));
            const float sig = float(bfloat(1.0f / (1.0f + metal::exp(-v4))));
            ((device bfloat*)a.inj)[size_t(r) * 4 + id.tid] = bfloat(2.0f * sig);
        }
        fq_tg_barrier();
    }
    fq_rot_stages<FQ_ROT_E, FQ_ROT_BS>(id, &sm, x);
    fq_rot_quant<FQ_ROT_E>(id, &sm, x, a.q + size_t(r) * a.ldq, a.ldq, a.xamax + r, a.xsum + r);
}

// Fused Flash-Next h.down K-split reduce + hc_act (bsilu(y/4)) + h.up input rotation (1 TG/row, 128 threads).
struct FqHcRedActRot {
    device const FqMoeW* down_w;
    device const int* part;
    device const float* d_amax;
    device const int* d_xsum;
    device const uint* up_sg;
    device char* q;
    device float* u_amax;
    device int* u_xsum;
    int rows, ksplit, ldq, _pad;
};
[[kernel, max_total_threads_per_threadgroup(128)]]
void fitq_hc_reduce_act_rot(constant FqHcRedActRot& a [[buffer(0)]], FQ_IDS_ARGS) {
    threadgroup union {
        int plane[3 * 128];
        FqRotSmem rot;
    } sm;
    threadgroup ushort ylow[320];
    const fq_ids id = FQ_IDS;
    const int r = int(fq_tg_);
    if (id.sg < 3u) {
        const int blk = int(id.sg);
        const size_t base = (size_t(blk) * a.rows + r) * a.ksplit;
        int4 acc = int4(0);
        const device int4* src = (const device int4*)(a.part + base * 128) + id.lane;
        for (int ks = 0; ks < a.ksplit; ++ks) acc += src[ks * 32];
        ((threadgroup int4*)(sm.plane + blk * 128))[id.lane] = acc;
        simdgroup_barrier(mem_flags::mem_threadgroup);
        const FqMoeW W = a.down_w[0];
        const FqEpi ep = {W.srow, W.osign, W.g, W.c, W.bo};
        float z[4];
        if (fq_epi_a8_regs(id.lane, sm.plane + blk * 128, blk, 320, ep, a.d_amax[r], a.d_xsum[r], z)) {
            const int row0 = blk * 128 + 4 * int(id.lane);
            FQ_UNROLL
            for (int q = 0; q < 4; ++q) ylow[row0 + q] = ushort(fq_f2bf(z[q]));
        }
    }
    fq_tg_barrier();
    const int base = int(id.tid) * FQ_ROT_E;
    float x[FQ_ROT_E];
    FQ_UNROLL
    for (int j = 0; j < FQ_ROT_E; ++j) {
        const int i = base + j;
        if (i < 320) {
            const float v4 = float(bfloat(fq_bf2f(ylow[i]) / 4.0f));
            float xf = float(bfloat(v4 / (1.0f + metal::exp(-v4))));
            if (a.up_sg != nullptr) xf = fq_fneg_if(xf, fq_sign_bit(a.up_sg, i));
            x[j] = xf;
        } else {
            x[j] = 0.0f;
        }
    }
    fq_rot_stages<FQ_ROT_E, FQ_ROT_BS>(id, &sm.rot, x);
    fq_rot_quant<FQ_ROT_E>(id, &sm.rot, x, a.q + size_t(r) * a.ldq, a.ldq, a.u_amax + r, a.u_xsum + r);
}

// Fused Flash-Next h.up K-split reduce + hc_mix (20*rows TGs, 128 threads = 4 streams/TG, zero yup DRAM roundtrip).
struct FqHcUpRedMix {
    device const FqMoeW* up_w;
    device const int* part;
    device const float* u_amax;
    device const int* u_xsum;
    device const ushort* xn;
    device ushort* mixed;
    int rows, ksplit;
};
[[kernel, max_total_threads_per_threadgroup(128)]]
void fitq_hc_up_reduce_mix(constant FqHcUpRedMix& a [[buffer(0)]], FQ_IDS_ARGS) {
    threadgroup int plane[4 * 128];
    threadgroup float mix_tg[4][128];
    const fq_ids id = FQ_IDS;
    const int r = int(fq_tg_) / 20, b = int(fq_tg_) % 20, s_idx = int(id.sg), blk = s_idx * 20 + b;
    const size_t base = (size_t(blk) * a.rows + r) * a.ksplit;
    int4 acc = int4(0);
    const device int4* src = (const device int4*)(a.part + base * 128) + id.lane;
    for (int ks = 0; ks < a.ksplit; ++ks) acc += src[ks * 32];
    ((threadgroup int4*)(plane + s_idx * 128))[id.lane] = acc;
    simdgroup_barrier(mem_flags::mem_threadgroup);
    const FqMoeW W = a.up_w[0];
    const FqEpi ep = {W.srow, W.osign, W.g, W.c, W.bo};
    float z[4];
    fq_epi_a8_regs(id.lane, plane + s_idx * 128, blk, 10240, ep, a.u_amax[r], a.u_xsum[r], z);
    const int col0 = b * 128 + 4 * int(id.lane);
    const device ushort* xnr = a.xn + size_t(r) * 10240 + size_t(s_idx) * 2560 + col0;
    FQ_UNROLL
    for (int q = 0; q < 4; ++q) {
        const float yup = fq_bf2f(fq_f2bf(z[q]));
        const float sig = float(bfloat(1.0f / (1.0f + metal::exp(-yup))));
        mix_tg[s_idx][4 * id.lane + q] = float(bfloat(sig * fq_bf2f(xnr[q])));
    }
    fq_tg_barrier();
    if (s_idx == 0) {
        device uint* out = (device uint*)(a.mixed + size_t(r) * 2560 + col0);
        float m[4];
        FQ_UNROLL
        for (int q = 0; q < 4; ++q) {
            const int c = 4 * int(id.lane) + q;
            m[q] = (((mix_tg[0][c] + mix_tg[1][c]) + mix_tg[2][c]) + mix_tg[3][c]) / 4.0f;
        }
        out[0] = fq_f2bf(m[0]) | (fq_f2bf(m[1]) << 16);
        out[1] = fq_f2bf(m[2]) | (fq_f2bf(m[3]) << 16);
    }
}
#endif

// One thread: the launch structs' sizes and offsets as this GPU compiler lays them out (stage 2b compares them).
[[kernel]] void fitq_moe_abi(device uint* out [[buffer(0)]]) {
    fq_moe_abi(out);
}
