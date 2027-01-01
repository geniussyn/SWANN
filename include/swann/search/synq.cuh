// SynQ: 4-bit codes scored exactly in integers on Tensor Core MMAs.
#pragma once

#include "swann/search/init_kernel.cuh"

// ---------------------------------------------------------------------------
// The 4-bit distance on the Tensor Cores.
//
// team_dist<nib4> spends its time unpacking: per value an OR, a subtract and an
// FMA, which is why the 4-bit traversal reads at a third of the bandwidth fp16
// does -- it is bound by per-candidate work, not by bytes. mma.m16n8k64.u4 takes
// the packed nibbles as they are stored, so the unpacking disappears: B is the
// candidates' codes straight from memory (offset-binary n in 0..15), and A is the
// query quantised to W = 8 bits here (r0 = 0) and split into nibble rows plus a row of ones:
//     q ~= lo + del * (256 r0 + 16 r1 + r2),      row 3 = 1
//     sum_i q_i (n_i - 8) = lo * (sum n - 8 d) + del * (S - 8 sum qq),
//     S = 256 C0 + 16 C1 + C2,  sum n = C3.
// Up to twelve bits cost the same MMAs as four -- the tile has sixteen rows and we use
// four -- and leave the query error two orders below the 4-bit code's.
// Layout (m16n8k64 .u4, verified against an integer reference): lane (g, t) holds
// A row g cols [8t, 8t+8) in a0 and [32+8t, 32+8t+8) in a2 (a1, a3 are rows g+8,
// unused here); B col g rows [8t, 8t+8) in b0 and [32+8t, ..) in b1; C row g cols
// 2t, 2t+1 in c0, c1. Lane (g, t) loads one uint4 = code words 16k+4t..16k+4t+3
// and feeds them to two MMAs; A uses the same permutation, so every MMA pairs the
// same dimensions on both sides. Needs d % 128 == 0.
#define TC4_ROWS 4
__device__ __forceinline__ void mma_u4(int* c, unsigned a0, unsigned a2, unsigned b0, unsigned b1) {
    asm volatile("mma.sync.aligned.m16n8k64.row.col.s32.u4.u4.s32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
                 : "r"(a0), "r"(0u), "r"(a2), "r"(0u), "r"(b0), "r"(b1));
}
// One warp, 8 candidates k_v[base..base+8). On return lanes 0..3 hold, for the
// candidates base+2t and base+2t+1, the four row sums in r[0..3] and r[4..7].
__device__ __forceinline__ void tc4_tile(const unsigned char* __restrict__ X, int dim,
                                         const unsigned* __restrict__ qrow, int qstride,
                                         const int* k_v, int base, int n, int lane, int* r) {
    const int g = lane >> 2, t = lane & 3;
    const int v = (base + g < n) ? k_v[base + g] : k_v[base];
    const uint4* b4 = reinterpret_cast<const uint4*>(X + (size_t)v * (size_t)(dim >> 1)) + t;
    const uint4* a4 = reinterpret_cast<const uint4*>(qrow + g * qstride) + t;
    int c[4] = {0, 0, 0, 0};
    const int nk = dim >> 7;                      // 128 dims per uint4 round
    for (int k = 0; k < nk; ++k) {
        const uint4 b = __ldg(b4 + k * 4);
        uint4 a = make_uint4(0, 0, 0, 0);
        if (g < TC4_ROWS) a = a4[k * 4];
        mma_u4(c, a.x, a.y, b.x, b.y);
        mma_u4(c, a.z, a.w, b.z, b.w);
    }
    #pragma unroll
    for (int row = 0; row < TC4_ROWS; ++row) {
        const int x0 = __shfl_sync(0xffffffffu, c[0], row * 4 + t);
        const int x1 = __shfl_sync(0xffffffffu, c[1], row * 4 + t);
        r[row] = x0; r[4 + row] = x1;
    }
}

// The same distance on int8 MMAs, for parts where int4 MMA is emulated. On sm_90
// and sm_120 ptxas lowers mma .u4 to two IMMA.U8 plus a dozen LOP3/SHF per call
// (and .b1 to four), so the nibbles are widened here instead, once per code
// word: w & 0x0F0F0F0F holds coordinates 8w+{0,2,4,6} and (w >> 4) & 0x0F0F0F0F
// the odd ones, three ALU ops for eight values against the decode's thirty-two.
// Candidates go on M (sixteen a warp, g and g+8), the query on N as byte planes:
// column 0 = qq >> 8 (high byte; W = 16 only), 1 = ones (sum of n), 2 = qq & 255; plane
// word 2w holds the even coordinates of code word w and 2w+1 the odd ones.
// m16n8k32 .u8: a0/a1 = rows g/g+8 k[4t,4t+4), a2/a3 = k[16+4t, ..); b0/b1 = col g
// the same k ranges; c0,c1 = row g cols 2t,2t+1, c2,c3 = row g+8.
#define TC8_COLS 3
// Query width W (set_query_bits): 8 (default) or 16 bits, c_qmax = 2^W - 1. W = 16 fills both byte
// planes; W = 8 has the low plane only, column 0 is multiplied by zero and its plane is not stored.
// The MMA count per tile is the same for both widths.
__constant__ int c_qmax = 255;
// F8 (SynQ on FP8 MMAs, below): column 0 = qq >> 4 and column 2 = qq & 15, both always stored (W = 8 only).
template <bool F8 = false>
__device__ __forceinline__ bool tc8_live(int g) { return g < TC8_COLS && (g != 0 || F8 || c_qmax > 255); }
template <bool F8 = false>
__device__ __forceinline__ int tc8_plane(int g) { return tc8_live<F8>(g) ? g : 1; }
__device__ __forceinline__ void mma_u8(int* c, unsigned a0, unsigned a1, unsigned a2, unsigned a3,
                                       unsigned b0, unsigned b1) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.u8.u8.s32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
// SynQ on FP8 MMAs (set_tc4(6)): the same integer counts. The warp-level FP8 mma.sync is a native instruction
// (QMMA) on sm_89 and sm_120 only: on sm_90, sm_100 and sm_103 ptxas lowers it to two FP16 HMMAs plus
// E4M3 -> FP16 unpacks (nvcc 13.2), so there it runs at the FP16 rate at best and tc16_tile, which needs no
// unpacks, is the better form. Their native FP8 rate needs wgmma (sm_90) or tcgen05.mma (sm_100 / sm_103). An E4M3 byte 0x00..0x0F has the value n 2^-9 exactly: 0..7 are the
// subnormals m 2^-9 and 8..15 the first normal binade (1 + m/8) 2^-6 = (8 + m) 2^-9. The masked nibbles the int8
// path feeds its MMA are therefore valid E4M3 operands as they are, with no conversion, and so are the query's
// nibbles: W = 8 is split into column 0 = qq >> 4 and column 2 = qq & 15 (column 1 = ones, byte 0x01), so
//     p = 16 C0 + C2,  s = C1,
// on the same m16n8k32 tile, with the same loads and the same number of MMAs. Every product is an integer times
// 2^-18 and every count is K 2^-18 with K <= 15 * 15 * d < 2^24 for d < 74565, so each partial sum is
// representable in fp32. The Tensor Core's fp32 accumulation is not specified as IEEE, so equality with the
// int8 path is tested (tests/test_index.py, tests/test_kernel_paths.py), not assumed. Needs sm_89 (host-checked).
#define TCF8_SCALE 262144.f
__device__ __forceinline__ void mma_f8(float* c, unsigned a0, unsigned a1, unsigned a2, unsigned a3,
                                       unsigned b0, unsigned b1) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 890
    asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#else
    __trap();
#endif
}
// The accumulator's type selects the MMA: int -> int8, float -> E4M3.
template <bool F8> struct TcAcc { typedef int T; };
template <> struct TcAcc<true> { typedef float T; };
__device__ __forceinline__ void mma_b8(int* c, unsigned a0, unsigned a1, unsigned a2, unsigned a3,
                                       unsigned b0, unsigned b1) { mma_u8(c, a0, a1, a2, a3, b0, b1); }
__device__ __forceinline__ void mma_b8(float* c, unsigned a0, unsigned a1, unsigned a2, unsigned a3,
                                       unsigned b0, unsigned b1) { mma_f8(c, a0, a1, a2, a3, b0, b1); }
__device__ __forceinline__ int tc_count(int c) { return c; }
__device__ __forceinline__ int tc_count(float c) { return __float2int_rn(c * TCF8_SCALE); }
// ---- Tensor Core 4-bit (int8 MMA) traversal: memory-level parallelism.
// The tile loop is bound by the latency of its code-row gathers, not by the MMAs,
// so the kernel keeps more of them in flight. Nothing here changes what is
// computed: every variant sums the same integers (in a different order, which
// integer addition does not see) and feeds them to the same finish().
//
// L2 prefetch: right after the probe says a neighbour is fresh (this branch
// claimed it, or nobody could), prefetch.global.L2 its code row, so the row is on
// its way while the rest of the decide phase runs. Compiled into every TcCfg
// instance (PFC_CFG); at run time only on the instances in c_pfc_mask, and only
// while resident blocks x 64 rows x row bytes <= c_pfc_bytes of L2 and the grid has
// at least PFC_MINB blocks (else it evicts what it fetches). Defaults (mask 1 =
// cfg 0 only, 32 MB) are the previous compile-time gate; set_pfc changes both.
// A prefetch changes no value: results are bit for bit the same either way.
#define PFC_MB   32
#define PFC_MINB 16
#define PFC_CFG  127                // bit c: TcCfg instance c has the prefetch compiled in
__constant__ int c_pfc_nsm = 108;   // the device's SM count, set by the host (set_pfc_nsm)
__constant__ int c_pfc_mask = 1;    // bit c: TcCfg instance c prefetches (set_pfc)
__constant__ long long c_pfc_bytes = (long long)PFC_MB * 1024 * 1024;   // footprint cap (set_pfc)
__device__ __forceinline__ void pfc_row(const unsigned char* a, int bytes) {
    for (int o = 0; o < bytes; o += 128) asm volatile("prefetch.global.L2 [%0];" :: "l"(a + o));
}
// Code-row loads: non-coherent, 256-byte L2 fetch (a row is read 64 B per
// k-iteration, so one DRAM burst serves four of them).
__device__ __forceinline__ uint4 tc8_ld(const uint4* p) {
    uint4 r;
    asm volatile("ld.global.nc.L2::256B.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
    return r;
}
template <bool F8>
__device__ __forceinline__ void tc8_step(typename TcAcc<F8>::T* c, const uint4& xa, const uint4& xb,
                                         const unsigned* brow, int k, int g, int t) {
    const uint4* qp = reinterpret_cast<const uint4*>(brow + 2 * (k * 16 + 4 * t));
    uint4 q0 = qp[0], q1 = qp[1];
    if (!tc8_live<F8>(g)) { q0 = make_uint4(0, 0, 0, 0); q1 = q0; }
    const unsigned wa[4] = {xa.x, xa.y, xa.z, xa.w}, wb[4] = {xb.x, xb.y, xb.z, xb.w};
    const unsigned qq[8] = {q0.x, q0.y, q0.z, q0.w, q1.x, q1.y, q1.z, q1.w};
    #pragma unroll
    for (int j = 0; j < 4; ++j)
        mma_b8(c, wa[j] & 0x0F0F0F0Fu, wb[j] & 0x0F0F0F0Fu,
               (wa[j] >> 4) & 0x0F0F0F0Fu, (wb[j] >> 4) & 0x0F0F0F0Fu, qq[2 * j], qq[2 * j + 1]);
}
// Register software pipeline: the code words of k-iteration k+P are requested
// while iteration k is multiplied, so P KB per warp are in flight instead of
// the 2 KB of the plain loop (which ptxas unrolls by two). Needs nk % P == 0.
// NACC 2 splits even/odd k over two accumulators. Integer sums: the same
// result in any order, so this is bitwise the plain loop.
template <int P, int NACC, bool F8>
__device__ __forceinline__ void tc8_loop(typename TcAcc<F8>::T* c, const uint4* pa, const uint4* pb,
                                         const unsigned* brow, int nk, int g, int t) {
    uint4 ra[P], rb[P];
    typename TcAcc<F8>::T acc[NACC][4];
    #pragma unroll
    for (int a = 0; a < NACC; ++a) { acc[a][0] = acc[a][1] = acc[a][2] = acc[a][3] = 0; }
    #pragma unroll
    for (int s = 0; s < P; ++s) { ra[s] = tc8_ld(pa + 4 * s); rb[s] = tc8_ld(pb + 4 * s); }
    for (int k0 = 0; k0 < nk; k0 += P) {
        #pragma unroll
        for (int s = 0; s < P; ++s) {
            const int k = k0 + s;
            const uint4 xa = ra[s], xb = rb[s];
            if (k0 + P < nk) { ra[s] = tc8_ld(pa + 4 * (k + P)); rb[s] = tc8_ld(pb + 4 * (k + P)); }
            const uint4* qp = reinterpret_cast<const uint4*>(brow + 2 * (k * 16 + 4 * t));
            uint4 q0 = qp[0], q1 = qp[1];
            if (!tc8_live<F8>(g)) { q0 = make_uint4(0, 0, 0, 0); q1 = q0; }
            const unsigned wa[4] = {xa.x, xa.y, xa.z, xa.w}, wb[4] = {xb.x, xb.y, xb.z, xb.w};
            const unsigned qq[8] = {q0.x, q0.y, q0.z, q0.w, q1.x, q1.y, q1.z, q1.w};
            #pragma unroll
            for (int j = 0; j < 4; ++j)   // MMA (s, j) goes to accumulator (4s + j) % NACC
                mma_b8(acc[(4 * s + j) % NACC], wa[j] & 0x0F0F0F0Fu, wb[j] & 0x0F0F0F0Fu,
                       (wa[j] >> 4) & 0x0F0F0F0Fu, (wb[j] >> 4) & 0x0F0F0F0Fu, qq[2 * j], qq[2 * j + 1]);
        }
    }
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        typename TcAcc<F8>::T v = acc[0][i];
        #pragma unroll
        for (int a = 1; a < NACC; ++a) v += acc[a][i];
        c[i] = v;
    }
}
// Tile configurations, chosen per launch on the host (advance, set_tccfg): each
// is its own kernel instantiation with its own register budget.
//   0: 8 blocks/SM (64 regs), plain loop    -- d <= 1024 at full occupancy
//   1: 4 blocks/SM (128 regs), 8-deep pipe  -- d >= 2048 (smem caps it at ~6 anyway)
//   2: 3 blocks/SM (168 regs), 8-deep pipe, 2 accumulators -- grids that fit in 3 blocks/SM
//   4: 6 blocks/SM (80 regs), 4-deep pipe; 5: 8 blocks/SM (64 regs), plain loop;
//   6: 8 blocks/SM (64 regs), 2-deep pipe -- 4..6 run cfg 1's fast control loop
//   3: wide block (NW = 8 warps, 1 block/SM) for grids of at most one block per SM
//      at d >= 2048: the first BLOCK threads run every control phase exactly as
//      before; the extra warps only join the gather, where a tile is split over k
//      (integer partial sums, exact).
// FAST: the instance runs the restructured control loop (advance_fast*) when it
// applies (see advance_tc_kernel); else advance_body.
// TcCfg<C> for C < TC_NCFG is the int8 instance C; TcCfg<TC_NCFG + C> is its twin on FP8 MMAs (FP8 = true).
#define TC_NCFG 7
template <int C> struct TcBase;
template <int CFG> struct TcCfg : TcBase<CFG % TC_NCFG> {
    static const int BASE = CFG % TC_NCFG;
    static const bool FP8 = CFG >= TC_NCFG;
    static const int HB = FP8 ? 4 : 8;            // bits of the query's low plane: p = (C0 << HB) + C2
    static const int LM = FP8 ? 15 : 255;         // its mask
};
template <> struct TcBase<0> { static const int RES = 8, P = 0, NACC = 1, NW = 4, FAST = 0; };
template <> struct TcBase<1> { static const int RES = 4, P = 8, NACC = 1, NW = 4, FAST = 1; };
template <> struct TcBase<2> { static const int RES = 3, P = 8, NACC = 2, NW = 4, FAST = 1; };
template <> struct TcBase<3> { static const int RES = 1, P = 8, NACC = 1, NW = 8, FAST = 1; };
// Higher-residency instances for GPUs whose DRAM needs more bytes in flight per SM than
// 4 blocks of cfg 1 keep (H100 / B200 class): more resident blocks overlap one block's
// control phases (rank sort, merge, parent selection) with the others' gathers. Same
// fast control loop as cfg 1 (advance_fast0); only the register budget and the depth
// of the code-row preload ring differ, so results are bit for bit those of cfg 1.
template <> struct TcBase<4> { static const int RES = 6, P = 4, NACC = 1, NW = 4, FAST = 1; };
template <> struct TcBase<5> { static const int RES = 8, P = 0, NACC = 1, NW = 4, FAST = 1; };
template <> struct TcBase<6> { static const int RES = 8, P = 2, NACC = 1, NW = 4, FAST = 1; };
#define TC3_MINB 16      // cfg 3: a lone block gains nothing from the extra warps (measured Q = 1)
#define TC3_MIND 2048    // cfg 3: the wide block only pays where the tile's k-loop is long
// One warp, a k-range of the int8 tile: the partial sums of tc8_tile over
// k in [k0, k0 + nkc). Same layout of the result as tc8_tile.
template <int CFG>
__device__ __forceinline__ void tc8_part(const unsigned char* __restrict__ X, int dim,
                                         const unsigned* __restrict__ qb, int qbstride,
                                         const int* k_v, int base, int n, int lane, int k0, int nkc,
                                         int& hA, int& nA, int& lA, int& hB, int& nB, int& lB) {
    typedef TcCfg<CFG> C;
    const int g = lane >> 2, t = lane & 3;
    const int va = (base + g < n) ? k_v[base + g] : k_v[base];
    const int vb = (base + g + 8 < n) ? k_v[base + g + 8] : k_v[base];
    const size_t row = (size_t)(dim >> 1);
    const uint4* pa = reinterpret_cast<const uint4*>(X + (size_t)va * row) + t + 4 * k0;
    const uint4* pb = reinterpret_cast<const uint4*>(X + (size_t)vb * row) + t + 4 * k0;
    const unsigned* brow = qb + tc8_plane<C::FP8>(g) * qbstride + 32 * k0;
    typename TcAcc<C::FP8>::T c[4] = {0, 0, 0, 0};
    if (nkc % 8 == 0)      tc8_loop<8, 1, C::FP8>(c, pa, pb, brow, nkc, g, t);
    else if (nkc % 4 == 0) tc8_loop<4, 1, C::FP8>(c, pa, pb, brow, nkc, g, t);
    else if (nkc % 2 == 0) tc8_loop<2, 1, C::FP8>(c, pa, pb, brow, nkc, g, t);
    else                   tc8_loop<1, 1, C::FP8>(c, pa, pb, brow, nkc, g, t);
    const int la = __shfl_down_sync(0xffffffffu, tc_count(c[0]), 1);
    const int lb = __shfl_down_sync(0xffffffffu, tc_count(c[2]), 1);
    hA = tc_count(c[0]); nA = tc_count(c[1]); lA = la; hB = tc_count(c[2]); nB = tc_count(c[3]); lB = lb;
}
// One warp, 16 candidates k_v[base..base+16). On return lanes with t == 0 hold,
// for candidate base+g: r[0] = high-plane sum, r[1] = sum n, r[2] = low-plane sum;
// and r[3..5] the same for candidate base+g+8.
template <int CFG>
__device__ __forceinline__ void tc8_tile(const unsigned char* __restrict__ X, int dim,
                                         const unsigned* __restrict__ qb, int qbstride,
                                         const int* k_v, int base, int n, int lane,
                                         int& hA, int& nA, int& lA, int& hB, int& nB, int& lB) {
    typedef TcCfg<CFG> C;
    const int g = lane >> 2, t = lane & 3;
    const int va = (base + g < n) ? k_v[base + g] : k_v[base];
    const int vb = (base + g + 8 < n) ? k_v[base + g + 8] : k_v[base];
    const size_t row = (size_t)(dim >> 1);
    const uint4* pa = reinterpret_cast<const uint4*>(X + (size_t)va * row) + t;
    const uint4* pb = reinterpret_cast<const uint4*>(X + (size_t)vb * row) + t;
    const unsigned* brow = qb + tc8_plane<C::FP8>(g) * qbstride;
    typename TcAcc<C::FP8>::T c[4] = {0, 0, 0, 0};
    const int nk = dim >> 7;
    if (C::P >= 2 && nk % (C::P >= 2 ? C::P : 1) == 0)
        tc8_loop<(C::P >= 2 ? C::P : 2), C::NACC, C::FP8>(c, pa, pb, brow, nk, g, t);
    else if (C::P >= 2 && nk % 2 == 0)
        tc8_loop<2, C::NACC, C::FP8>(c, pa, pb, brow, nk, g, t);
    else
        for (int k = 0; k < nk; ++k) {
            const uint4 xa = tc8_ld(pa + k * 4), xb = tc8_ld(pb + k * 4);
            tc8_step<C::FP8>(c, xa, xb, brow, k, g, t);
        }
    const int la = __shfl_down_sync(0xffffffffu, tc_count(c[0]), 1);   // lane t=1, col 2: low plane
    const int lb = __shfl_down_sync(0xffffffffu, tc_count(c[2]), 1);
    hA = tc_count(c[0]); nA = tc_count(c[1]); lA = la; hB = tc_count(c[2]); nB = tc_count(c[3]); lB = lb;
}

// 8-bit codes on the same int8 MMA, read as stored. Candidates on M (g, g+8),
// the query's byte planes on N (0 = qq >> 8, 1 = ones, 2 = qq & 255). Lane (g, t)
// loads 16 code bytes at 64k + 16t and the matching 16 bytes of its plane; the
// first MMA takes words 0,1 of both, the second words 2,3, so both sides use one
// permutation of the dimensions. Needs d % 64 == 0. Returns as tc8_tile.
__device__ __forceinline__ void tc8b_tile(const unsigned char* __restrict__ X, int dim,
                                          const unsigned* __restrict__ qb, int qbstride,
                                          const int* k_v, int base, int n, int lane,
                                          int& hA, int& nA, int& lA, int& hB, int& nB, int& lB) {
    const int g = lane >> 2, t = lane & 3;
    const int va = (base + g < n) ? k_v[base + g] : k_v[base];
    const int vb = (base + g + 8 < n) ? k_v[base + g + 8] : k_v[base];
    const uint4* pa = reinterpret_cast<const uint4*>(X + (size_t)va * (size_t)dim) + t;
    const uint4* pb = reinterpret_cast<const uint4*>(X + (size_t)vb * (size_t)dim) + t;
    const uint4* qp = reinterpret_cast<const uint4*>(qb + tc8_plane(g) * qbstride) + t;
    int c[4] = {0, 0, 0, 0};
    const int nk = dim >> 6;
    for (int k = 0; k < nk; ++k) {
        const uint4 xa = __ldg(pa + k * 4), xb = __ldg(pb + k * 4);
        uint4 q = qp[k * 4];
        if (!tc8_live(g)) q = make_uint4(0, 0, 0, 0);
        mma_u8(c, xa.x, xb.x, xa.y, xb.y, q.x, q.y);
        mma_u8(c, xa.z, xb.z, xa.w, xb.w, q.z, q.w);
    }
    const int la = __shfl_down_sync(0xffffffffu, c[0], 1);
    const int lb = __shfl_down_sync(0xffffffffu, c[2], 1);
    hA = c[0]; nA = c[1]; lA = la; hB = c[2]; nB = c[3]; lB = lb;
}

// SynQ on FP16 MMAs (set_tc4(5)): the same integer counts, for parts whose dense int8 Tensor-Core rate is
// cut (Blackwell Ultra). Same operands as tc8_tile -- 16 candidates on M (g, g+8), the query's planes on N
// (column 0 = qq >> 8 <= 15, 1 = ones, 2 = qq & 255) -- as fp16 values on mma.m16n8k16 .f32.f16.f16.f32.
// Codes: a code word w holds nibbles n0..n7 (dims 8w..8w+7, low nibble first). Masking w and w >> 8 with
// 0x000F000F / 0x00F000F0 leaves, in each 16-bit half, a value below 2^8 -- an fp16 SUBNORMAL whose value is
// the bit pattern times 2^-24: (n0, n4), (16 n1, 16 n5), (n2, n6), (16 n3, 16 n7), times 2^-24. The factor 16
// of the odd nibbles is divided out of the query side instead (q / 16 is exact in fp16: q <= 255 has 8
// significant bits), so every product is n_i q_i 2^-24 exactly, with no conversion instruction: one SHF and
// four LOP3 per code word (8 dims) where the int8 path needs one SHF and two LOP3.
// Query planes in shared memory (prologue below): per code word one uint4 = four half2
//     ( (q0, q4), (q1/16, q5/16), (q2, q6), (q3/16, q7/16) )
// for the hi plane and for the lo plane; the ones column is one 16-slot block of the constant uint4
// ((1,1), (1/16,1/16), x2) that the lanes of columns 1 and 3..7 read without advancing (columns 3..7 are never
// read back), so every lane addresses its operand with the same immediate offsets and only the per-round
// pointer step differs (16 or 0). Word w = 16k + 4t + j (lane t, uint4 round k, word j of the uint4) is stored
// at slot 16k + 4j + t, so the four t-lanes of one load read four consecutive uint4 (no bank conflict).
// m16n8k16 .f16 layout: a0 = row g k{2t,2t+1}, a1 = row g+8 same k, a2 = row g k{2t+8,2t+9}, a3 = row g+8;
// b0 = col g k{2t,2t+1}, b1 = col g k{2t+8,2t+9}; c0,c1 = row g cols 2t,2t+1, c2,c3 = row g+8.
// Exactness: every count is K 2^-24 with integer K <= 15 * 255 * d < 2^24 for d <= 4096 (host-checked), so
// every partial sum is a multiple of 2^-24 below 1 and representable in fp32; c * 2^24 is the integer count.
// Bitwise equality with the int8 path is checked by tests/test_index.py, not assumed: the Tensor Core's fp32
// accumulation is not specified as IEEE.
#define TC16_SCALE 16777216.f
__device__ __forceinline__ void mma_f16(float* c, unsigned a0, unsigned a1, unsigned a2, unsigned a3,
                                        unsigned b0, unsigned b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ unsigned tc16_h2(float a, float b) {
    const __half2 h = __floats2half2_rn(a, b);                 // a -> low half
    return *reinterpret_cast<const unsigned*>(&h);
}
// Query planes for set_tc4(5): uint4 [2 * (dim / 8) + 16] (hi plane, lo plane, ones block), see above. Word w of the
// codes covers dims 8w..8w+7; qq[i] its query values (W bits).
__device__ __forceinline__ void tc16_store_word(uint4* hq, int dim, int w, const int* qq) {
    const int nw = dim >> 3;
    const int slot = (w & ~15) | ((w & 3) << 2) | ((w >> 2) & 3);
    const float s16 = 0.0625f;
    float h[8], l[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) { h[i] = (float)(qq[i] >> 8); l[i] = (float)(qq[i] & 255); }
    hq[slot]      = make_uint4(tc16_h2(h[0], h[4]), tc16_h2(h[1] * s16, h[5] * s16),
                               tc16_h2(h[2], h[6]), tc16_h2(h[3] * s16, h[7] * s16));
    hq[nw + slot] = make_uint4(tc16_h2(l[0], l[4]), tc16_h2(l[1] * s16, l[5] * s16),
                               tc16_h2(l[2], l[6]), tc16_h2(l[3] * s16, l[7] * s16));
    if (w < 16)                                                // d >= 128: words 0..15 exist
        hq[2 * nw + w] = make_uint4(tc16_h2(1.f, 1.f), tc16_h2(s16, s16), tc16_h2(1.f, 1.f), tc16_h2(s16, s16));
}
// One warp, 16 candidates k_v[base..base+16). Returns as tc8_tile (lanes t == 0: hi / ones / lo counts of
// candidates base+g and base+g+8), the same integers.
__device__ __forceinline__ void tc16_tile(const unsigned char* __restrict__ X, int dim,
                                          const uint4* __restrict__ hq,
                                          const int* k_v, int base, int n, int lane,
                                          int& hA, int& nA, int& lA, int& hB, int& nB, int& lB) {
    const int g = lane >> 2, t = lane & 3;
    const int va = (base + g < n) ? k_v[base + g] : k_v[base];
    const int vb = (base + g + 8 < n) ? k_v[base + g + 8] : k_v[base];
    const size_t row = (size_t)(dim >> 1);
    const uint4* pa = reinterpret_cast<const uint4*>(X + (size_t)va * row) + t;
    const uint4* pb = reinterpret_cast<const uint4*>(X + (size_t)vb * row) + t;
    const int nw = dim >> 3;
    const bool plane = (g == 0) || (g == 2);
    const uint4* qp = hq + (g == 0 ? t : g == 2 ? nw + t : 2 * nw + t);   // columns 1, 3..7: the ones block
    const int qstep = plane ? 16 : 0;                                     // slots a round (0: ones block)
    // two accumulator sets (the MMAs on w and on w >> 8) halve the dependent-MMA chain per tile; each set's
    // count is a partial sum of the exact one, so both stay integer multiples of 2^-24 below 1.
    float c[4] = {0.f, 0.f, 0.f, 0.f}, e[4] = {0.f, 0.f, 0.f, 0.f};
    const int nk = dim >> 7;
    for (int k = 0; k < nk; ++k) {
        const uint4 xa = __ldg(pa + k * 4), xb = __ldg(pb + k * 4);
        const unsigned wa[4] = {xa.x, xa.y, xa.z, xa.w}, wb[4] = {xb.x, xb.y, xb.z, xb.w};
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint4 q = qp[4 * j];
            const unsigned sa = wa[j] >> 8, sb = wb[j] >> 8;
            mma_f16(c, wa[j] & 0x000F000Fu, wb[j] & 0x000F000Fu, wa[j] & 0x00F000F0u, wb[j] & 0x00F000F0u, q.x, q.y);
            mma_f16(e, sa & 0x000F000Fu, sb & 0x000F000Fu, sa & 0x00F000F0u, sb & 0x00F000F0u, q.z, q.w);
        }
        qp += qstep;
    }
    // c, e = K 2^-24 exactly (K < 2^24): scaling by 2^24 is exact, and so is the conversion
    const int c0 = __float2int_rn(c[0] * TC16_SCALE) + __float2int_rn(e[0] * TC16_SCALE);
    const int c1 = __float2int_rn(c[1] * TC16_SCALE) + __float2int_rn(e[1] * TC16_SCALE);
    const int c2 = __float2int_rn(c[2] * TC16_SCALE) + __float2int_rn(e[2] * TC16_SCALE);
    const int c3 = __float2int_rn(c[3] * TC16_SCALE) + __float2int_rn(e[3] * TC16_SCALE);
    const int la = __shfl_down_sync(0xffffffffu, c0, 1);   // lane t=1, col 2: low plane
    const int lb = __shfl_down_sync(0xffffffffu, c2, 1);
    hA = c0; nA = c1; lA = la; hB = c2; nB = c3; lB = lb;
}
