// Exact top-C candidates on integer Tensor Cores: the filter stage of the "phi" builder.
//
// The corpus is rotated and quantised once (int8, or packed int4 from d = 2048) with one
// global scale, so the score of a pair is g * <q_a, q_b> with an exact integer dot. Every
// row gets a threshold from a random sample; this kernel computes the integer GEMM tile by
// tile and appends every (score, id) above the row's threshold to the row's buffer. The
// buffer is not the answer: the host takes the top C+extra of it and rescores those with
// exact fp32 distances, and a row whose buffer under- or overflowed is redone. The
// quantisation only has to rank the true top C inside the shortlist, which is what the
// recall test checks.
//
//   score   ip: g * <qa, qb>          l2: 2 g <qa, qb> - |qb|^2 (the same order as -|a-b|^2)
//
// fused_filter(Q, X, bias, g, thr, nq, n, q0, tstart, tps, nsplit, bufv, bufi, cnt, flags, qmap)
//   Q, X    int8 [rows padded to 128, Dbytes padded to 256]; int4: two s4 per byte
//   flags   bit0 l2, bit2 symmetric, bit3 packed int4, bit4 __dp4a, bit5 FP8 (E4M3) codes
//   A CTA (bx, by) takes query tile bx (rows q0 + 128 bx ...) against database tiles
//   [tstart + by tps, + tps). Symmetric: only tiles >= its own query tile, and the
//   off-diagonal ones also feed the transposed scores to the database rows' buffers, so
//   the upper triangle is computed once for both rows. Buffers, thr and cnt are indexed
//   by row - q0 (non-symmetric) or by global row (symmetric). qmap (non-symmetric only)
//   maps local query rows to global ids, for a re-run over a gathered set of rows.
//
// One tile shape (128 x 128 CTA, four 64 x 64 warps, 128 B of K per stage, two stages).
// Needs sm_80: mma.sync m16n8k32 s8, m16n8k64 s4, ldmatrix and cp.async.
//
// FP8 (flags bit 5, sm_89+): the codes are E4M3 bytes and the MMA accumulates in fp32, so the
// score is g * <qa, qb> up to fp32 rounding instead of an exact integer. The tile, the loads
// and the number of MMAs are those of int8. The warp-level FP8 mma.sync is a native instruction
// on sm_89 and sm_120 only; ptxas lowers it to FP16 HMMAs on sm_90, sm_100 and sm_103, whose
// native FP8 rate needs wgmma (sm_90) or tcgen05.mma (sm_100 / sm_103).

#include <torch/extension.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_runtime.h>
#include <stdint.h>
#include <climits>

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
#define KNN_UNSUPPORTED 1
#endif
// The packed-int4 MMA is an sm_80/sm_90 instruction; newer parts are given the int8 path
// by the host (swann/filtered_gemm.py), and this keeps their build from depending on it.
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
#define KNN_NO_S4 1
#endif

namespace {

constexpr int WM = 2, WN = 2, BKB = 128, ST = 2;
constexpr int BM = 64 * WM, BN = 64 * WN, NT = 32 * WM * WN, CH = BKB / 16, KS = BKB / 32;

__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void cp_async16(uint32_t dst, const void* src) {
#ifndef KNN_UNSUPPORTED
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(dst), "l"(src));
#endif
}
__device__ __forceinline__ void cp_commit() {
#ifndef KNN_UNSUPPORTED
    asm volatile("cp.async.commit_group;\n" ::);
#endif
}
template <int N> __device__ __forceinline__ void cp_wait() {
#ifndef KNN_UNSUPPORTED
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N));
#endif
}
__device__ __forceinline__ void ldsm_x4(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, uint32_t addr) {
#ifndef KNN_UNSUPPORTED
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
#endif
}
__device__ __forceinline__ void mma_s8(int* c, const uint32_t* a, const uint32_t* b, bool zero) {
#ifndef KNN_UNSUPPORTED
    if (zero)
        asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};\n"
                     : "=r"(c[0]), "=r"(c[1]), "=r"(c[2]), "=r"(c[3])
                     : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]), "r"(0));
    else
        asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                     : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
                     : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
#else
    __trap();
#endif
}
__device__ __forceinline__ void mma_s4(int* c, const uint32_t* a, const uint32_t* b, bool zero) {
#if !defined(KNN_UNSUPPORTED) && !defined(KNN_NO_S4)
    if (zero)
        asm volatile("mma.sync.aligned.m16n8k64.row.col.s32.s4.s4.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};\n"
                     : "=r"(c[0]), "=r"(c[1]), "=r"(c[2]), "=r"(c[3])
                     : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]), "r"(0));
    else
        asm volatile("mma.sync.aligned.m16n8k64.row.col.s32.s4.s4.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                     : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
                     : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
#else
    __trap();
#endif
}

__device__ __forceinline__ void mma_f8(float* c, const uint32_t* a, const uint32_t* b, bool zero) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 890
    if (zero) c[0] = c[1] = c[2] = c[3] = 0.f;
    asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
#else
    __trap();
#endif
}

// rows of BKB bytes = CH chunks of 16 B; XOR swizzle keeps ldmatrix conflict-free
__device__ __forceinline__ int swz(int row, int c) { return row * 128 + ((c ^ (row & 7)) << 4); }

template <bool L2, bool SYM, bool S4, bool DP4A, bool F8>
__global__ void __launch_bounds__(NT, 2) filter_kernel(
        const char* __restrict__ Q, const char* __restrict__ X, const float* __restrict__ bias,
        const float* __restrict__ gsc, const float* __restrict__ thr, int nq, int n, int Dbytes, int q0,
        int tstart, int tps, float* __restrict__ bufv, int* __restrict__ bufi, int* __restrict__ cnt, int CAP,
        const int* __restrict__ qmap) {
    extern __shared__ __align__(128) char sm[];
    char* sA = sm;
    char* sB = sm + ST * BM * BKB;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int wm = warp / WN, wn = warp % WN;
    const int qt = blockIdx.x;                       // local query tile
    const int qtg = q0 / BM + qt;                    // global query tile (symmetric: BM == BN)
    const int ntiles = (n + BN - 1) / BN;
    int t0 = tstart + blockIdx.y * tps;
    const int t1 = min(t0 + tps, ntiles);
    if (SYM) t0 = max(t0, qtg);
    if (t0 >= t1) return;
    const int KT = Dbytes / BKB;
    const int total = (t1 - t0) * KT;
    const char* Qb = Q + (long)qt * BM * Dbytes;

    // per-thread copy slots: rows lrow + i*RS (RS a multiple of 8 keeps the swizzle fixed)
    constexpr int RS = NT / CH;
    const int lrow = tid / CH, lkc = tid % CH;
    const int soff = swz(lrow, lkc);
    const long goff = (long)lrow * Dbytes + lkc * 16;
    const long gstep = (long)RS * Dbytes;
    const uint32_t sA0 = smem_u32(sA), sB0 = smem_u32(sB);
    auto load = [&](int it) {
        const int tile = t0 + it / KT, kt = it % KT, slot = it % ST;
        const char* pb = X + (long)tile * BN * Dbytes + kt * BKB + goff;
        const char* pa = Qb + kt * BKB + goff;
        const uint32_t a = sA0 + slot * BM * BKB + soff, b = sB0 + slot * BN * BKB + soff;
        #pragma unroll
        for (int i = 0; i < BM / RS; ++i) { cp_async16(a + i * RS * BKB, pa); pa += gstep; }
        #pragma unroll
        for (int i = 0; i < BN / RS; ++i) { cp_async16(b + i * RS * BKB, pb); pb += gstep; }
    };

    float th[8]; int qg[8]; float qb[8];
    #pragma unroll
    for (int mt = 0; mt < 4; ++mt)
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int loc = qt * BM + wm * 64 + mt * 16 + (lane >> 2) + h * 8;
            const bool v = SYM ? (q0 + loc < n) : (loc < nq);
            const int r = (!SYM && qmap && v) ? qmap[loc] : q0 + loc;                     // global row
            th[mt * 2 + h] = v ? thr[SYM ? r : loc] : INFINITY;
            qg[mt * 2 + h] = v ? r : -1;
            qb[mt * 2 + h] = (SYM && L2) ? (v ? bias[r] : INFINITY) : 0.f;
        }
    const float g = __ldg(gsc);

    float acc[4][8][4];
    // an accumulator entry as a number: int8 / int4 keep int32 bits in the float, FP8 the value
    auto num = [](float a) -> float { if constexpr (F8) return a; else return (float)__float_as_int(a); };
    uint32_t af[2][4][4], bf[2][8][2];
    auto ldfrag = [&](int slot, int ks, int buf) {
        const char* a = sA + slot * BM * BKB; const char* b = sB + slot * BN * BKB;
        #pragma unroll
        for (int mt = 0; mt < 4; ++mt) {
            const int row = wm * 64 + mt * 16 + (lane & 15);
            const int c = ks * 2 + (lane >> 4);
            ldsm_x4(af[buf][mt][0], af[buf][mt][1], af[buf][mt][2], af[buf][mt][3], smem_u32(a + swz(row, c)));
        }
        #pragma unroll
        for (int np = 0; np < 4; ++np) {
            const int mi = lane >> 3;
            const int row = wn * 64 + np * 16 + ((mi >> 1) << 3) + (lane & 7);
            const int c = ks * 2 + (mi & 1);
            ldsm_x4(bf[buf][2 * np][0], bf[buf][2 * np][1], bf[buf][2 * np + 1][0], bf[buf][2 * np + 1][1],
                    smem_u32(b + swz(row, c)));
        }
    };
    auto domma = [&](int buf, bool zero) {
        #pragma unroll
        for (int mt = 0; mt < 4; ++mt)
            #pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                if constexpr (F8) mma_f8(acc[mt][nt], af[buf][mt], bf[buf][nt], zero);
                else if (S4) mma_s4(reinterpret_cast<int*>(acc[mt][nt]), af[buf][mt], bf[buf][nt], zero);
                else         mma_s8(reinterpret_cast<int*>(acc[mt][nt]), af[buf][mt], bf[buf][nt], zero);
            }
    };

    // dp4a variant (flags bit 4): the same integer tile product on CUDA cores. Each thread computes exactly the
    // accumulator entries its MMA fragments would hold (acc[mt][nt][h*2+e] = row wm*64+mt*16+g+8h,
    // col wn*64+nt*8+2t+e, g = lane/4, t = lane%4), straight from the same swizzled shared-memory
    // tiles, 4 signed int8 MACs a __dp4a; so the epilogue below is untouched and the integers are
    // the MMA's (exact). Pipeline: wait for the tile, compute all K steps, then refill the slot.
    auto dodp4a = [&](int slot, int ks, bool zero) {
        const char* a = sA + slot * BM * BKB; const char* b = sB + slot * BN * BKB;
        const int g = lane >> 2, t = lane & 3;
        int4 ar[8][2];
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            const int row = wm * 64 + (r >> 1) * 16 + g + (r & 1) * 8;
            ar[r][0] = *reinterpret_cast<const int4*>(a + swz(row, ks * 2));
            ar[r][1] = *reinterpret_cast<const int4*>(a + swz(row, ks * 2 + 1));
        }
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt)
            #pragma unroll
            for (int e = 0; e < 2; ++e) {
                const int col = wn * 64 + nt * 8 + 2 * t + e;
                const int4 b0 = *reinterpret_cast<const int4*>(b + swz(col, ks * 2));
                const int4 b1 = *reinterpret_cast<const int4*>(b + swz(col, ks * 2 + 1));
                #pragma unroll
                for (int r = 0; r < 8; ++r) {
                    int* c = reinterpret_cast<int*>(acc[r >> 1][nt]) + (r & 1) * 2 + e;
                    int s = zero ? 0 : *c;
                    s = __dp4a(ar[r][0].x, b0.x, s); s = __dp4a(ar[r][0].y, b0.y, s);
                    s = __dp4a(ar[r][0].z, b0.z, s); s = __dp4a(ar[r][0].w, b0.w, s);
                    s = __dp4a(ar[r][1].x, b1.x, s); s = __dp4a(ar[r][1].y, b1.y, s);
                    s = __dp4a(ar[r][1].z, b1.z, s); s = __dp4a(ar[r][1].w, b1.w, s);
                    *c = s;
                }
            }
    };

    #pragma unroll
    for (int s = 0; s < ST; ++s) { if (s < total) load(s); cp_commit(); }
    if constexpr (!DP4A) {
    cp_wait<ST - 1>();
    __syncthreads();
    ldfrag(0, 0, 0);
    }

    for (int it = 0; it < total; ++it) {
        const int slot = it % ST;
        const bool first = (it % KT) == 0;
        if constexpr (DP4A) {
            cp_wait<ST - 1>();
            __syncthreads();
            #pragma unroll 1
            for (int ks = 0; ks < KS; ++ks) dodp4a(slot, ks, ks == 0 && first);
            __syncthreads();
            if (it + ST < total) load(it + ST);
            cp_commit();
        } else {
        #pragma unroll
        for (int ks = 0; ks < KS; ++ks) {
            if (ks < KS - 1) {
                ldfrag(slot, ks + 1, (ks + 1) & 1);
            } else {
                cp_wait<ST - 2>();
                __syncthreads();
                if (it + ST < total) load(it + ST);
                cp_commit();
                if (it + 1 < total) ldfrag((it + 1) % ST, 0, 0);
            }
            domma(ks & 1, ks == 0 && first);
        }
        }
        if (it % KT != KT - 1) continue;
        const int tile = t0 + it / KT;
        // ---- transposed direction (symmetric, off-diagonal): the column rows get the scores
        if constexpr (SYM) {
            if (tile != qtg) {
                #pragma unroll
                for (int j = 0; j < 16; ++j) {
                    const int col = tile * BN + wn * 64 + (j >> 1) * 8 + (lane & 3) * 2 + (j & 1);
                    const float tc = col < n ? __ldg(thr + col) : INFINITY;
                    bool hit;
                    if constexpr (!L2 && F8) {
                        float m = -INFINITY;
                        #pragma unroll
                        for (int r = 0; r < 8; ++r) m = fmaxf(m, acc[r >> 1][j >> 1][(r & 1) * 2 + (j & 1)]);
                        hit = m * g > tc;
                    } else if constexpr (!L2) {
                        int mi = INT_MIN;
                        #pragma unroll
                        for (int r = 0; r < 8; ++r) mi = max(mi, __float_as_int(acc[r >> 1][j >> 1][(r & 1) * 2 + (j & 1)]));
                        hit = (float)mi * g > tc;
                    } else {
                        float m = -INFINITY;
                        #pragma unroll
                        for (int r = 0; r < 8; ++r) {
                            const float a = acc[r >> 1][j >> 1][(r & 1) * 2 + (j & 1)];
                            const float sc = 2.f * (num(a) * g) - qb[r];
                            m = fmaxf(m, sc);
                        }
                        hit = m > tc;
                    }
                    if (hit) {
                        #pragma unroll
                        for (int r = 0; r < 8; ++r) {
                            const float a = acc[r >> 1][j >> 1][(r & 1) * 2 + (j & 1)];
                            float sc = num(a) * g;
                            if (qg[r] < 0) continue;
                            if constexpr (L2) sc = 2.f * sc - qb[r];
                            if (sc > tc) {
                                const int p = atomicAdd(cnt + col, 1);
                                if (p < CAP) { bufv[(long)col * CAP + p] = sc; bufi[(long)col * CAP + p] = qg[r]; }
                            }
                        }
                    }
                }
            }
        }
        // ---- forward direction: the query rows
        float bb[16];
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            const int col = tile * BN + wn * 64 + (j >> 1) * 8 + (lane & 3) * 2 + (j & 1);
            bb[j] = col < n ? (L2 ? __ldg(bias + col) : 0.f) : INFINITY;
        }
        #pragma unroll
        for (int mt = 0; mt < 4; ++mt)
            #pragma unroll
            for (int h = 0; h < 2; ++h) {
                bool hit;
                if constexpr (!L2 && F8) {
                    float m = -INFINITY;
                    #pragma unroll
                    for (int j = 0; j < 16; ++j) m = fmaxf(m, acc[mt][j >> 1][h * 2 + (j & 1)]);
                    hit = m * g > th[mt * 2 + h];
                } else if constexpr (!L2) {
                    int mi = INT_MIN;
                    #pragma unroll
                    for (int j = 0; j < 16; ++j) mi = max(mi, __float_as_int(acc[mt][j >> 1][h * 2 + (j & 1)]));
                    hit = (float)mi * g > th[mt * 2 + h];
                } else {
                    float m = -INFINITY;
                    #pragma unroll
                    for (int j = 0; j < 16; ++j) {
                        float& a = acc[mt][j >> 1][h * 2 + (j & 1)];
                        float sc = num(a) * g;
                        sc = 2.f * sc - bb[j];
                        a = sc; m = fmaxf(m, sc);          // the score replaces the integer in place
                    }
                    hit = m > th[mt * 2 + h];
                }
                if (hit) {
                    const int rg = qg[mt * 2 + h];
                    const int rb = (SYM ? q0 : 0) + qt * BM + wm * 64 + mt * 16 + (lane >> 2) + h * 8;
                    #pragma unroll
                    for (int j = 0; j < 16; ++j) {
                        const float a = acc[mt][j >> 1][h * 2 + (j & 1)];
                        const float sc = !L2 ? num(a) * g : a;
                        const int col = tile * BN + wn * 64 + (j >> 1) * 8 + (lane & 3) * 2 + (j & 1);
                        if (sc > th[mt * 2 + h] && col < n && col != rg && rg >= 0) {
                            const int p = atomicAdd(cnt + rb, 1);
                            if (p < CAP) { bufv[(long)rb * CAP + p] = sc; bufi[(long)rb * CAP + p] = col; }
                        }
                    }
                }
            }
    }
    cp_wait<0>();
}

template <bool L2, bool SYM, bool S4, bool DP4A = false, bool F8 = false>
void launch(const char* Q, const char* X, const float* bias, const float* g, const float* thr, int nq, int n, int Dbytes,
            int q0, int tstart, int tps, int nsplit, float* bufv, int* bufi, int* cnt, int CAP, const int* qmap,
            cudaStream_t stream) {
    auto kern = filter_kernel<L2, SYM, S4, DP4A, F8>;
    const int smem = ST * (BM + BN) * BKB;
    C10_CUDA_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
    dim3 grid((nq + BM - 1) / BM, nsplit);
    kern<<<grid, NT, smem, stream>>>(Q, X, bias, g, thr, nq, n, Dbytes, q0, tstart, tps, bufv, bufi, cnt, CAP, qmap);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

}  // namespace

void knn_filter(torch::Tensor Q, torch::Tensor X, torch::Tensor bias, torch::Tensor g, torch::Tensor thr,
                int64_t nq, int64_t n, int64_t q0, int64_t tstart, int64_t tps, int64_t nsplit,
                torch::Tensor bufv, torch::Tensor bufi, torch::Tensor cnt, int64_t flags, torch::Tensor qmap) {
    TORCH_CHECK(X.scalar_type() == torch::kInt8 && Q.scalar_type() == torch::kInt8, "codes must be int8 storage");
    TORCH_CHECK(X.is_contiguous() && Q.is_contiguous() && X.size(1) == Q.size(1));
    const int Dbytes = X.size(1);
    TORCH_CHECK(Dbytes % BKB == 0, "code rows must be padded to 128 bytes");
    TORCH_CHECK(X.size(0) % BN == 0 && X.size(0) >= n, "code rows must be padded to the 128-row tile");
    TORCH_CHECK(bufv.is_contiguous() && bufi.is_contiguous() && cnt.is_contiguous() && thr.is_contiguous());
    if (nq <= 0 || nsplit <= 0) return;
    const bool l2 = flags & 1, sym = flags & 4, s4 = flags & 8, dp = flags & 16, f8 = flags & 32;   // bit 4: __dp4a on CUDA cores
    TORCH_CHECK(!(dp && s4), "the __dp4a filter is int8 only");
    TORCH_CHECK(!(f8 && (s4 || dp)), "FP8 codes take the FP8 MMA");
    TORCH_CHECK(!sym || qmap.numel() == 0, "symmetric runs take no row map");
    const char* Qp = (const char*)Q.data_ptr(); const char* Xp = (const char*)X.data_ptr();
    const float* bp = bias.data_ptr<float>(); const float* gp = g.data_ptr<float>(); const float* tp = thr.data_ptr<float>();
    float* bv = bufv.data_ptr<float>(); int* bi = bufi.data_ptr<int>(); int* cp = cnt.data_ptr<int>();
    const int CAP = bufv.size(1);
    const int* qm = qmap.numel() ? qmap.data_ptr<int>() : nullptr;
    cudaStream_t st = at::cuda::getCurrentCUDAStream();
#define ARGS Qp, Xp, bp, gp, tp, (int)nq, (int)n, Dbytes, (int)q0, (int)tstart, (int)tps, (int)nsplit, bv, bi, cp, CAP, qm, st
    if (f8) {
        if (l2) { if (sym) launch<true, true, false, false, true>(ARGS); else launch<true, false, false, false, true>(ARGS); }
        else    { if (sym) launch<false, true, false, false, true>(ARGS); else launch<false, false, false, false, true>(ARGS); }
    } else if (dp) {
        if (l2) { if (sym) launch<true, true, false, true>(ARGS); else launch<true, false, false, true>(ARGS); }
        else    { if (sym) launch<false, true, false, true>(ARGS); else launch<false, false, false, true>(ARGS); }
    } else if (s4) {
        if (l2) { if (sym) launch<true, true, true>(ARGS); else launch<true, false, true>(ARGS); }
        else    { if (sym) launch<false, true, true>(ARGS); else launch<false, false, true>(ARGS); }
    } else {
        if (l2) { if (sym) launch<true, true, false>(ARGS); else launch<true, false, false>(ARGS); }
        else    { if (sym) launch<false, true, false>(ARGS); else launch<false, false, false>(ARGS); }
    }
#undef ARGS
}
