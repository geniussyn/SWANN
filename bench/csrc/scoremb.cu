// Scoring-only microbenchmark: the three 4-bit scoring paths of the search kernel, with no
// graph, no queue, no visited table and no claims -- just "score this block of candidates".
//
// The device helpers are the search kernel's own: swann/csrc/local_search.cu is included as is
// (its Python module definition is turned into an unused static function below, because the
// module is defined here). The three inner loops are copied verbatim from that file's advance
// kernel (the int8 MMA branch `tc4 == 2` with U8 = false, the `tc4 == 3` __dp4a branch, and the
// CUDA-core `team_dist<TEAM, nib4>` neighbour loop); only the `finish` lambda is reduced to the
// distance itself (no cache publish / counters / queue writes). The query planes are built by
// the copied prologue (12-bit qq, byte planes h / ones / l).
//
// score_bench(X uint8 [n, d/2], Qv fp32 [nqr, d] rotated, xscale [n], cand int32 [nqr, nc], nblocks,
//             iters, mode, team) -> out [nblocks, nc]
// One CTA (BLOCK = 128 threads) per block; block b scores query row b % nqr against its nc
// candidates `iters` times (results to shared memory each time, the last written out).
#include <torch/extension.h>
#pragma push_macro("PYBIND11_MODULE")
#undef PYBIND11_MODULE
#define PYBIND11_MODULE(name, variable) \
    [[maybe_unused]] static void swann_engine_bindings(pybind11::module_& variable)
#include "local_search.cu"
#pragma pop_macro("PYBIND11_MODULE")

template <int TEAM, int MODE>
__global__ void __launch_bounds__(BLOCK)
scoremb_kernel(const nib4* __restrict__ X, const float* __restrict__ Qv,
               const float* __restrict__ xscale, const int* __restrict__ cand,
               int nqr, int nc, int dim, int iters, float* __restrict__ out) {
    const int q = blockIdx.x % nqr;
    const int tid = threadIdx.x, team = tid / TEAM, lane = tid % TEAM, nteams = BLOCK / TEAM;
    const unsigned tmask = team_mask<TEAM>(tid);
    extern __shared__ __align__(16) char smem[];
    int*   k_v = (int*)smem;                               // nc ids (nc % 4 == 0 keeps alignment)
    float* c_d = (float*)(k_v + nc);
    unsigned* qrow = (unsigned*)(c_d + nc);                // 3 byte planes (MODE 2/3)
    const int qbstride = (dim >> 2) + 8;
    __half* sq = (__half*)(qrow + (MODE >= 2 ? 3 * qbstride : 0));   // fp16 query (MODE 0)
    __shared__ float s_tlo, s_tdel, s_tred[2][BLOCK / 32];
    __shared__ unsigned long long s_tsum;

    for (int i = tid; i < nc; i += BLOCK) { k_v[i] = cand[(size_t)q * nc + i]; c_d[i] = 0.f; }
    if (MODE == 0) {
        for (int t = tid; t < dim; t += BLOCK) qstore(&sq[t], Qv[(size_t)q * dim + t]);
    } else {
        // ---- copied prologue (advance kernel, TC branch, nib4, tc4 >= 2) ----
        const int wid = tid >> 5, l32 = tid & 31;
        float lo = FLT_MAX, hi = -FLT_MAX;
        for (int t = tid; t < dim; t += BLOCK) {
            const float x = Qv[(size_t)q * dim + t]; lo = fminf(lo, x); hi = fmaxf(hi, x);
        }
        for (int o = 16; o > 0; o >>= 1) {
            lo = fminf(lo, __shfl_xor_sync(0xffffffffu, lo, o));
            hi = fmaxf(hi, __shfl_xor_sync(0xffffffffu, hi, o));
        }
        if (l32 == 0) { s_tred[0][wid] = lo; s_tred[1][wid] = hi; }
        if (tid == 0) s_tsum = 0ull;
        __syncthreads();
        if (tid == 0) {
            for (int w = 1; w < BLOCK / 32; ++w) { lo = fminf(lo, s_tred[0][w]); hi = fmaxf(hi, s_tred[1][w]); }
            s_tlo = lo; s_tdel = (hi > lo) ? (hi - lo) / 4095.f : 1.f;
        }
        __syncthreads();
        const float qlo = s_tlo, qinv = 1.f / s_tdel;
        unsigned long long part = 0ull;
        for (int w = tid; w < (dim >> 3); w += BLOCK) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const float x = Qv[(size_t)q * dim + w * 8 + i];
                const int qq = min(4095, max(0, __float2int_rn((x - qlo) * qinv)));
                part += (unsigned)qq;
            }
            unsigned h0 = 0u, h1 = 0u, l0 = 0u, l1 = 0u;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const float x = Qv[(size_t)q * dim + w * 8 + i];
                const int qq = min(4095, max(0, __float2int_rn((x - qlo) * qinv)));
                const int sh = 8 * (i >> 1);
                if (i & 1) { h1 |= (unsigned)(qq >> 8) << sh; l1 |= (unsigned)(qq & 255) << sh; }
                else       { h0 |= (unsigned)(qq >> 8) << sh; l0 |= (unsigned)(qq & 255) << sh; }
            }
            qrow[0 * qbstride + 2 * w] = h0; qrow[0 * qbstride + 2 * w + 1] = h1;
            qrow[1 * qbstride + 2 * w] = 0x01010101u; qrow[1 * qbstride + 2 * w + 1] = 0x01010101u;
            qrow[2 * qbstride + 2 * w] = l0; qrow[2 * qbstride + 2 * w + 1] = l1;
        }
        atomicAdd(&s_tsum, part);
    }
    __syncthreads();

    for (int it = 0; it < iters; ++it) {
        if (MODE == 0) {
            // ---- copied: CUDA-core neighbour loop, one team a candidate (team_dist<TEAM, nib4>) ----
            for (int base = 0; base < nc; base += nteams) {
                const int nidx = base + team;
                if (nidx < nc) {
                    const int v = k_v[nidx];
                    const float d = team_dist<TEAM, nib4>(sq, row_ptr<nib4>(X, (size_t)v, dim),
                                                          dim, METRIC_IP, lane, tmask,
                                                          xscale ? xscale[v] : 1.f);
                    if (lane == 0) c_d[nidx] = d;
                }
            }
        } else {
            const int wid = tid >> 5, l32 = tid & 31;
            const float qlo = s_tlo, qdel = s_tdel;
            constexpr long long OFF = 8ll;                     // nib4 (U8 = false)
            const long long qsum8 = OFF * (long long)s_tsum;
            auto finish = [&](int idx, long long S, long long sn_raw) {
                const long long sn = sn_raw - OFF * dim;
                const float acc = qlo * (float)sn + qdel * (float)(S - qsum8);
                const int v = k_v[idx];
                const float d = 1.f - (xscale ? xscale[v] : 1.f) * acc;
                c_d[idx] = d;
            };
            if (MODE == 3) {
                // ---- copied verbatim: tc4 == 3 (__dp4a) ----
                const int nu = dim >> 5;                          // uint4 code loads a row
                int T = 4; while (T < 32 && 2 * T <= nu) T <<= 1;
                const int NT = BLOCK / T, tm = tid / T, ln = tid % T;
                int rc = (nc + NT - 1) / NT; rc = rc < 1 ? 1 : (rc > 4 ? 4 : rc);
                const uint4* hp = reinterpret_cast<const uint4*>(qrow);                  // plane 0: qq >> 8
                const uint4* lp = reinterpret_cast<const uint4*>(qrow + 2 * qbstride);   // plane 2: qq & 255
                const unsigned char* Xb = reinterpret_cast<const unsigned char*>(X);
                const size_t rowb = (size_t)(dim >> 1);
                for (int cb = 0; cb < nc; cb += NT * rc) {        // uniform trip count
                    const uint4* xp[4]; bool ok[4];
                    unsigned S[4] = {0u, 0u, 0u, 0u}, N[4] = {0u, 0u, 0u, 0u};
                    #pragma unroll
                    for (int r = 0; r < 4; ++r) {
                        const int idx = cb + tm * rc + r;
                        ok[r] = (r < rc) && (idx < nc);
                        xp[r] = reinterpret_cast<const uint4*>(Xb + (size_t)(ok[r] ? k_v[idx] : k_v[0]) * rowb);
                    }
                    for (int u = ln; u < nu; u += T) {
                        const uint4 h0 = hp[2 * u], h1 = hp[2 * u + 1];
                        const uint4 l0 = lp[2 * u], l1 = lp[2 * u + 1];
                        const unsigned hw[8] = {h0.x, h0.y, h0.z, h0.w, h1.x, h1.y, h1.z, h1.w};
                        const unsigned lw[8] = {l0.x, l0.y, l0.z, l0.w, l1.x, l1.y, l1.z, l1.w};
                        uint4 cv[4];
                        #pragma unroll
                        for (int r = 0; r < 4; ++r) cv[r] = ok[r] ? __ldg(xp[r] + u) : make_uint4(0u, 0u, 0u, 0u);
                        #pragma unroll
                        for (int r = 0; r < 4; ++r) {
                            if (!ok[r]) continue;
                            const unsigned cw[4] = {cv[r].x, cv[r].y, cv[r].z, cv[r].w};
                            unsigned h = 0u, l = 0u, sb = 0u;
                            #pragma unroll
                            for (int j2 = 0; j2 < 4; ++j2) {
                                const unsigned e = cw[j2] & 0x0F0F0F0Fu, o = (cw[j2] >> 4) & 0x0F0F0F0Fu;
                                h = __dp4a(e, hw[2 * j2], h); h = __dp4a(o, hw[2 * j2 + 1], h);
                                l = __dp4a(e, lw[2 * j2], l); l = __dp4a(o, lw[2 * j2 + 1], l);
                                sb += e + o;                      // bytes <= 4 * 30: no carry
                            }
                            S[r] += 256u * h + l;
                            N[r] = __dp4a(sb, 0x01010101u, N[r]);
                        }
                    }
                    #pragma unroll
                    for (int r = 0; r < 4; ++r) {
                        unsigned long long pk = ((unsigned long long)S[r] << 16) | (unsigned long long)N[r];
                        for (int off = T >> 1; off > 0; off >>= 1)
                            pk += __shfl_xor_sync(0xffffffffu, pk, off);
                        const int idx = cb + tm * rc + r;
                        if (ln == 0 && ok[r])
                            finish(idx, (long long)(pk >> 16), (long long)(pk & 0xFFFFull));
                    }
                }
            } else {
                // ---- copied verbatim: tc4 == 2 (int8 MMA), U8 = false -> tc8_tile ----
                for (int base = wid * 16; base < nc; base += (BLOCK / 32) * 16) {
                    int hA, nA, lA, hB, nB, lB;
                    tc8_tile(reinterpret_cast<const unsigned char*>(X), dim, qrow, qbstride,
                             k_v, base, nc, l32, hA, nA, lA, hB, nB, lB);
                    if ((l32 & 3) == 0) {
                        const int g = l32 >> 2;
                        if (base + g < nc)     finish(base + g, 256ll * hA + lA, nA);
                        if (base + g + 8 < nc) finish(base + g + 8, 256ll * hB + lB, nB);
                    }
                }
            }
        }
        __syncthreads();
    }
    for (int i = tid; i < nc; i += BLOCK) out[(size_t)blockIdx.x * nc + i] = c_d[i];
}

torch::Tensor score_bench(torch::Tensor X, torch::Tensor Qv, torch::Tensor xscale, torch::Tensor cand,
                          int64_t nblocks, int64_t iters, int64_t mode, int64_t team) {
    TORCH_CHECK(X.is_cuda() && X.scalar_type() == torch::kUInt8 && X.is_contiguous(), "X: cuda uint8 [n, d/2]");
    TORCH_CHECK(Qv.is_cuda() && Qv.scalar_type() == torch::kFloat32 && Qv.is_contiguous(), "Qv: cuda fp32");
    TORCH_CHECK(cand.is_cuda() && cand.scalar_type() == torch::kInt32 && cand.is_contiguous(), "cand: cuda int32");
    TORCH_CHECK(xscale.is_cuda() && xscale.scalar_type() == torch::kFloat32 && xscale.numel() == X.size(0), "xscale");
    const int dim = (int)Qv.size(1), nqr = (int)Qv.size(0), nc = (int)cand.size(1);
    TORCH_CHECK(X.size(1) * 2 == dim && dim % 128 == 0 && dim <= 4096, "d % 128 == 0, d <= 4096");
    TORCH_CHECK(cand.size(0) == nqr && nc % 4 == 0 && nc > 0, "cand [nqr, nc], nc % 4 == 0");
    TORCH_CHECK(mode == 0 || mode == 2 || mode == 3, "mode 0 (float CUDA cores), 2 (int8 MMA), 3 (dp4a)");
    auto out = torch::empty({nblocks, nc}, Qv.options());
    const size_t qbstride = (size_t)(dim >> 2) + 8;
    const size_t shm = (size_t)nc * 8 + (mode >= 2 ? 3 * qbstride * 4 : 0) + (mode == 0 ? (size_t)dim * 2 : 0);
    TORCH_CHECK(shm <= 48u * 1024u, "shared memory ", shm);
    auto stream = at::cuda::getCurrentCUDAStream();
    const nib4* Xp = (const nib4*)X.data_ptr<uint8_t>();
#define SMB_LAUNCH(T, M) scoremb_kernel<T, M><<<(unsigned)nblocks, BLOCK, shm, stream>>>( \
        Xp, Qv.data_ptr<float>(), xscale.data_ptr<float>(), cand.data_ptr<int>(), nqr, nc, dim, (int)iters, \
        out.data_ptr<float>())
    if (mode == 2) SMB_LAUNCH(32, 2);
    else if (mode == 3) SMB_LAUNCH(32, 3);
    else if (team == 8) SMB_LAUNCH(8, 0);
    else if (team == 16) SMB_LAUNCH(16, 0);
    else if (team == 32) SMB_LAUNCH(32, 0);
    else TORCH_CHECK(false, "team must be 8, 16 or 32");
#undef SMB_LAUNCH
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, mod) {
    mod.def("score_bench", &score_bench, "scoring-only microbenchmark: 0 float CUDA cores, 2 int8 MMA, 3 dp4a");
}
