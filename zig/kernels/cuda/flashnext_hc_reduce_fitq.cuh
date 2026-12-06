// flashnext_hc.cu's reduce for a FITQ read-out, included after fn_hc_reduce_act.

// The final file's HC up producer: rot_in 64 over the 320 act values, 8 a thread (64 threads).
constexpr int FEED_UP_E = 8, FEED_UP_BS = 64;

// fn_hc_reduce_act for a FITQ read-out: down rows read where they lie (bf16 + tail slices), then the up's producer.
extern "C" __global__ void __launch_bounds__(1024) fn_hc_reduce_act_fitq(const __nv_bfloat16* __restrict__ YBF, int LDY, int TCOL,
                                                                         const float* __restrict__ TAIL, int TSK, int T,
                                                                         __nv_bfloat16* ACT, float* __restrict__ XS,
                                                                         __nv_bfloat16* __restrict__ INJ, int M, int S, int LOW,
                                                                         int HAS_INJ, HcFeed f) {
    __shared__ float a_s[1024];
    const int r = blockIdx.x, i = threadIdx.x;
    if (i < LOW + (HAS_INJ ? S : 0)) {
        float v;
        if (i < TCOL) {
            v = bf(YBF[static_cast<long long>(r) * LDY + i]);
        } else {
            const int c = i - TCOL;
            v = TAIL[static_cast<long long>(r) * T + c];
            for (int s = 1; s < TSK; ++s) v = __fadd_rn(v, TAIL[(static_cast<long long>(s) * M + r) * T + c]);
        }
        v = rbf(__fdiv_rn(rbf(v), static_cast<float>(S)));
        if (i < LOW) {
            const float a = bsilu(v);
            ACT[static_cast<long long>(r) * LOW + i] = __float2bfloat16_rn(a);
            a_s[i] = a;
        } else {
            INJ[static_cast<long long>(r) * S + (i - LOW)] = __float2bfloat16_rn(__fmul_rn(2.0f, bsig(v)));
        }
    }
    __syncthreads();
    if (i < LOW / 32) {
        float sum = 0.0f;
        for (int k = 0; k < 32; ++k) sum = __fadd_rn(sum, a_s[i * 32 + k]);
        XS[static_cast<long long>(r) * (LOW / 32) + i] = sum;
    }
    if (f.xq == nullptr) return;
    const int nt = tf_fitq::rot_threads(LOW, FEED_UP_E);
    if (i >= nt) return;
    tf_fitq::rot_row<FEED_UP_E, FEED_UP_BS>(r, i, nt, reinterpret_cast<const uint16_t*>(ACT), LOW, LOW, f.isign, nullptr, 0, f.xq, f.ldq,
                                            f.xamax, f.xsum);
}
