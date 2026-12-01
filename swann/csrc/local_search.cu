// Common local-search engine for multi-entry graph ANN (stage 1 of the design).
//
// One CTA per (query, branch). Each branch owns an independent best-L queue, an
// independent open-addressing visited table, and its own counters. The queue is
// kept sorted ascending by the total order (distance, id), and the `expanded`
// flag travels with its entry through every merge. A branch stops when its
// expansion budget is spent or when no retained candidate is left unexpanded --
// never merely because a round failed to change the queue.
//
// All state lives in caller-owned tensors, so `advance` is resumable: running
// delta=a then delta=b must equal running delta=a+b from the same init. That
// equality is what stage 2's probe/resume depends on, and it is a test here.
//
// A branch may be seeded with V entries rather than one. They share the queue,
// the visited table and the budget -- which is the point: independent branches
// re-evaluate each other's nodes and each gets a budget too small to go deep,
// and measurement says that costs more than the extra entries are worth. Each
// queue entry carries the lineage of the seed it descends from, so expansion
// can be taken in turn across lineages (POLICY_ROUND_ROBIN) instead of always
// going to the globally nearest candidate (POLICY_BEST). Taking turns is what
// stops the nearest seed's basin from starving the others, which is the whole
// reason for having several.

#include <torch/extension.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_fp16.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <float.h>

#define BLOCK   128
#define MAXL    512   // L, the queue width, may not exceed this
#define MAXD    128   // D, the graph out-degree, may not exceed this (== BLOCK)
#define NCTR   11     // [0] expansions, [1] distance evals, [2] hash failures,
                      // [3] exhausted, [4] cache hits, [5] cache slots claimed,
                      // [6] stopped because the k-th best stopped moving,
                      // [7] lineages retired for expanding into covered ground,
                      // [8] candidates that beat the queue's worst (effective
                      //     fan-out: how much of an adjacency list can matter),
                      // [9] expansions those were counted over,
                      // [10] candidates the code estimate skipped (this shared
                      //     [3] with the exhausted flag, which overwrote it)
// ---- merged feature switches (compile time; every one is result-preserving
// except where noted, so each can be attributed by building with it off) ------
#ifndef PIPE
#define PIPE 11
#endif
// PIPE bits (from the pipe agent):
//  1  warp_code_tile(16): all code loads of a candidate issued before the MMAs (NK templated)
//  2  probe: L2-prefetch the candidate's code as soon as its id is read
//  8  probe: load alpha[v] early, stash in smem
#ifndef PIPE_MAXCW
#define PIPE_MAXCW 32  // PIPE and the 16-wide tiles apply only at cwords <= this (d <= 1024):
                       // at d = 4096 both measured 3-7% slower (merge agent, Qwen A/B)
#endif
#ifndef TILE16_MIN
#define TILE16_MIN 33  // nc >= this: 16-candidate m16n8k256 tiles (m16 agent); large = off
#endif
#ifndef CINIT
#define CINIT 1        // compile in the provisional-radius filter (filter agent; runtime cinit < 0 = off)
#endif
#ifndef FIX_CTR
#define FIX_CTR 1      // counters accumulated in shared, flushed once per launch (profile agent)
#endif
#ifndef ADV2_MINB
#define ADV2_MINB 8    // min blocks/SM of the occupancy instantiation advance2o_kernel (0 = never)
#endif
#ifndef ADV2_MINB_SMALL
#define ADV2_MINB_SMALL 0 // min blocks/SM of the default (small-grid / d > 1024) two-phase kernel;
                          // 0 = no bound (96 registers). 7 (72 regs) measured equal at d = 1024
                          // and 2-3% slower at d = 4096, so the extra registers are kept.
#endif
#ifndef OCC_GRID
#define OCC_GRID 6     // use advance2o only when the grid exceeds OCC_GRID x SMs ...
#endif
#ifndef OCC_MAXDIM
#define OCC_MAXDIM 1024 // ... and dim <= OCC_MAXDIM (register cap hurts at d = 4096)
#endif
#if FIX_CTR
#define CTR(i) s_c[i]
#else
#define CTR(i) ctr[i]
#endif
__device__ __forceinline__ void pf_l2(const void* p) {
    asm volatile("prefetch.global.L2 [%0];" :: "l"(p));
}
#define QPLANES 8     // bits of the quantised query in the two-phase estimator
#define CPROBE  32    // bounded probe into the shared cache; a miss just recomputes

// H == 1 means the per-branch visited table is switched off. In exclusive mode
// the per-query cache already refuses a node that anyone -- including this
// branch -- has claimed, so the second table is redundant there, and dropping it
// removes one random global probe per candidate and the H ints per branch that
// have to be cleared before every search (22 GB a batch at V=384). What it gives
// up is the guarantee: a cache probe that runs out of room returns -1 and the
// node is computed and queued again, so a branch's queue can hold a duplicate.
// Measured equivalence is the thing to check, not assumed.
//
// Exclusive mode: the per-query cache doubles as a claim. A node another branch
// has already taken is skipped outright rather than entered with its cached
// distance, so branches cannot retread each other's ground and are pushed into
// territory nobody has. Measured reason: among a query's 64 nearest candidate
// entries, 94% of pairs end up recovering overlapping fragments -- the entries
// funnel into one basin, so diversity has to come from the trajectories rather
// than from where they start.
static const int POLICY_BEST = 0;          // always the nearest unexpanded candidate
static const int POLICY_ROUND_ROBIN = 1;   // nearest unexpanded of lineage (step % V)

// Stopping. A lineage is retired when its own best unexpanded candidate lies
// beyond (1 + stop_eps) times the current k-th best distance: nothing it can
// still reach will beat the answer, so its turns are waste. The slack is what
// keeps a lineage that is *travelling* -- crossing worse ground on its way to a
// fragment it has not reached yet -- from being retired on arrival's doorstep,
// and measurement is what sets it: at eps=0.25 the recall is the same as running
// the queue to exhaustion. A negative stop_eps disables the rule entirely.
#define NO_EARLY_STOP (-1.0f)

// The bound is the best k-th distance any of this query's CTAs has reached. Every
// branch tests its own frontier against it rather than against its own queue, so
// a branch that landed somewhere the answer has already passed stops at once
// instead of mining a region that cannot contribute. Distances are non-negative,
// so their bit patterns order the same way as the floats and a plain integer
// atomicMin is a float atomicMin.
__device__ __forceinline__ void bound_min(float* bound, float v) {
    atomicMin((int*)bound, __float_as_int(v));
}

static const int METRIC_IP = 0;   // distance = 1 - dot, for L2-normalised vectors
static const int METRIC_L2 = 1;   // distance = ||q - x||^2

// Total order on (distance, id). Ids are unique, so this is a strict total order
// and every tie-break is reproducible on CPU.
__device__ __forceinline__ bool lt(float da, int ia, float db, int ib) {
    return (da < db) || (da == db && ia < ib);
}

// Open addressing, linear probing, slot holds id+1 (0 = empty).
// Returns 1 if this call was the one that inserted the key.
// A full table is reported through `fail` and never silently swallowed.
__device__ __forceinline__ int hash_insert(int* table, int H, int key, int* fail) {
    unsigned mask = (unsigned)(H - 1);
    unsigned pos = (2654435761u * (unsigned)key) & mask;
    for (int probe = 0; probe < H; ++probe) {
        int cur = table[pos];
        if (cur == 0) {
            int old = atomicCAS(&table[pos], 0, key + 1);
            if (old == 0)       return 1;
            if (old == key + 1) return 0;
        } else if (cur == key + 1) {
            return 0;
        }
        pos = (pos + 1) & mask;
    }
    atomicAdd(fail, 1);
    return 0;
}

// Lanes of one team occupy a contiguous sub-warp segment. Every shuffle below
// names exactly that segment: teams diverge from each other (a team may skip an
// already-visited neighbour), so a full-warp mask would be a lie.
template <int TEAM>
__device__ __forceinline__ unsigned team_mask(int tid) {
    if (TEAM == 32) return 0xffffffffu;
    return (((1u << TEAM) - 1u) << (((tid % 32) / TEAM) * TEAM));
}

// The search reads one full vector per distance and does one multiply-add per
// element, so it is bound by how many bytes a candidate costs, not by the
// arithmetic -- measured at 1.76 TB/s on a part whose HBM is about 1.8. Storing
// the corpus in half therefore buys close to the factor its size says it should.
// The query stays in fp32 in shared memory and accumulation stays in fp32: only
// the bytes crossing the bus shrink.
// A lane loads 16 bytes at a time -- 4 floats or 8 halves -- so a 32-lane team
// pulls 512 contiguous bytes per step. Element-at-a-time half loads move two
// bytes per lane per instruction and leave most of the bus idle, which is the
// difference between 1.3 and 1.8 TB/s on this part.
template <typename T> struct Vec;
template <> struct Vec<float>  { static const int N = 4; };
template <> struct Vec<__half> { static const int N = 8; };

template <typename T>
__device__ __forceinline__ void load_vec(const T* p, float* out);

template <>
__device__ __forceinline__ void load_vec<float>(const float* p, float* out) {
    const float4 v = *reinterpret_cast<const float4*>(p);
    out[0] = v.x; out[1] = v.y; out[2] = v.z; out[3] = v.w;
}

template <>
__device__ __forceinline__ void load_vec<__half>(const __half* p, float* out) {
    const uint4 raw = *reinterpret_cast<const uint4*>(p);
    const __half2* h = reinterpret_cast<const __half2*>(&raw);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float2 f = __half22float2(h[i]);
        out[2 * i] = f.x; out[2 * i + 1] = f.y;
    }
}

// A distance belongs to a (query, node) pair, not to a branch, so when a query is
// searched by many branches at once they should compute each one exactly once.
// The per-branch visited table still exists and still does what it did -- keep a
// node out of the same branch's queue twice -- but the arithmetic now goes
// through a table shared by every branch of the query.
//
// Nothing about the result changes: a recomputed distance is bitwise equal to
// the cached one, because the inputs and the reduction order are the same. So a
// miss, a lost race or a full table costs work and never correctness, and the
// probe is bounded for the same reason -- past CPROBE steps it is cheaper to
// recompute than to keep looking.
//
// The table lives in L2: accesses are volatile so they bypass the per-SM L1,
// which is not coherent between the CTAs sharing this query.
__device__ __forceinline__ int cache_slot(int* table, int H, int key, int* claimed) {
    unsigned mask = (unsigned)(H - 1);
    unsigned pos = (2654435761u * (unsigned)key) & mask;
    for (int probe = 0; probe < CPROBE; ++probe) {
        int cur = ((volatile int*)table)[pos];
        if (cur == key + 1) return (int)pos;
        if (cur == 0) {
            int old = atomicCAS(&table[pos], 0, key + 1);
            if (old == 0)       { *claimed = 1; return (int)pos; }
            if (old == key + 1) return (int)pos;
        }
        pos = (pos + 1) & mask;
    }
    return -1;                       // give up and compute it; never a failure
}

template <int TEAM, typename XT>
__device__ __forceinline__ float team_dist(const float* __restrict__ q,
                                           const XT* __restrict__ x,
                                           int dim, int metric, int lane, unsigned tmask) {
    constexpr int V = Vec<XT>::N;
    float acc = 0.f, buf[V];
    for (int base = lane * V; base < dim; base += TEAM * V) {
        load_vec<XT>(x + base, buf);
        #pragma unroll
        for (int i = 0; i < V; ++i) {
            if (base + i >= dim) break;
            if (metric == METRIC_IP) acc += q[base + i] * buf[i];
            else { const float df = q[base + i] - buf[i]; acc += df * df; }
        }
    }
    for (int off = TEAM / 2; off > 0; off >>= 1)
        acc += __shfl_down_sync(tmask, acc, off, TEAM);
    return (metric == METRIC_IP) ? (1.f - acc) : acc;   // meaningful in lane 0
}

// team_dist with its loads issued ahead: U 16-byte loads per lane are in flight
// before the first multiply, rather than one load, a dependent convert-and-add,
// and the next load. A lane of one team otherwise waits a full memory latency per
// 16 bytes, and at batch one -- a few dozen blocks on the device -- that latency,
// not bandwidth, is what an expansion costs. The arithmetic and its order are
// exactly team_dist's, so the result is bit-identical to it.
template <int TEAM, typename XT, int U = 8>
__device__ __forceinline__ float team_dist_ahead(const float* __restrict__ q,
                                                 const XT* __restrict__ x,
                                                 int dim, int metric, int lane, unsigned tmask) {
    constexpr int V = Vec<XT>::N;
    float acc = 0.f;
    for (int b0 = lane * V; b0 < dim; b0 += TEAM * V * U) {
        uint4 raw[U];
        #pragma unroll
        for (int u = 0; u < U; ++u) {
            const int b = b0 + u * TEAM * V;
            raw[u] = (b < dim) ? __ldg(reinterpret_cast<const uint4*>(x + b)) : make_uint4(0, 0, 0, 0);
        }
        #pragma unroll
        for (int u = 0; u < U; ++u) {
            const int b = b0 + u * TEAM * V;
            if (b >= dim) break;
            float buf[V];
            if constexpr (V == 8) {
                const __half2* h = reinterpret_cast<const __half2*>(&raw[u]);
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const float2 f = __half22float2(h[i]);
                    buf[2 * i] = f.x; buf[2 * i + 1] = f.y;
                }
            } else {
                const float4 f = *reinterpret_cast<const float4*>(&raw[u]);
                buf[0] = f.x; buf[1] = f.y; buf[2] = f.z; buf[3] = f.w;
            }
            #pragma unroll
            for (int i = 0; i < V; ++i) {
                if (b + i >= dim) break;
                if (metric == METRIC_IP) acc += q[b + i] * buf[i];
                else { const float df = q[b + i] - buf[i]; acc += df * df; }
            }
        }
    }
    for (int off = TEAM / 2; off > 0; off >>= 1)
        acc += __shfl_down_sync(tmask, acc, off, TEAM);
    return (metric == METRIC_IP) ? (1.f - acc) : acc;   // meaningful in lane 0
}

// An expansion reads one full vector per neighbour and keeps 12.5 of 96: 87% of
// the bytes it moves are spent deciding against a candidate. The decision needs
// far less than the vector. A sign code -- one bit per dimension, taken around
// the corpus mean -- answers it at 1/32 of the bytes, and with the node's own
// ||x - mu||_1 / d as a scale the estimate lands in the corpus's own units, so
// it can be compared against the queue's worst entry directly instead of having
// to be ranked against the other candidates.
//
// Measured on MS MARCO at the shipped operating point: skipping every candidate
// whose estimate exceeds the queue's worst by more than 0.20 lets 27.4% of the
// slots through and keeps 100% of the candidates the exact test would admit.
// The margin is in distance units and has to be set per corpus; at 0.30 it lets
// 85.6% through and buys nothing.
//
// <q, x> = alpha * <q, b> + <q, mu>, and with b in {-1, +1},
// <q, b> = 2 * (sum of q over set bits) - (sum of all q), so one pass over the
// code words suffices given the query's own sum.
template <int TEAM>
__device__ __forceinline__ float team_code_ip(const float* __restrict__ q,
                                              const int* __restrict__ code,
                                              float alpha, float qmu, float qsum,
                                              int dim, int cwords,
                                              int lane, unsigned tmask) {
    float acc = 0.f;
    for (int w = lane; w < cwords; w += TEAM) {
        const unsigned bits = (unsigned)code[w];
        const int base = w * 32;
        #pragma unroll
        for (int b = 0; b < 32; ++b) {
            const int i = base + b;
            if (i >= dim) break;
            if (bits & (1u << b)) acc += q[i];
        }
    }
    for (int off = TEAM / 2; off > 0; off >>= 1)
        acc += __shfl_down_sync(tmask, acc, off, TEAM);
    // meaningful in lane 0
    return 1.f - (alpha * (2.f * acc - qsum) + qmu);
}

// ---------------------------------------------------------------------------
// Two-phase estimator on the Tensor Cores.
//
// A graph expansion is a GEMV -- one query against a gathered set of neighbours
// -- so it has no M dimension for an MMA. The query's bit-planes supply one: with
// q quantised to 8 bits, q ~= lo + del * sum_j 2^j p_j for bit-planes p_j, and
//     sum over the set bits of b of q = lo * popc(b) + del * sum_j 2^j popc(p_j & b)
// is an (8 planes x d bits) x (d bits x 8 candidates) binary product: exactly one
// mma.m8n8k128.b1.and.popc tile per 128 dimensions. An 8-bit query costs the same
// number of MMAs as a 4-bit one (the tile has 8 rows either way) and its rounding
// is 0.7% of the estimate's spread, against 11% at 4 bits.
//
// Layout: lane (g, t) feeds B column g (candidate g) with one uint4 of code words
// k*16 + t*4 + {0..3}, one word per MMA step; the A fragment of row g at that step
// must then be plane g at the same word, which is again one uint4 in a row-major
// [plane][word] buffer. Rows are padded by 16 words so the eight rows of a quarter
// warp land on distinct banks. Requires cwords % 16 == 0, i.e. d % 512 == 0.
// Binary MMA exists from sm_80 (and.popc). Below that the wrappers compile to a
// trap and score_codes never reaches them: it takes the CUDA-core engine instead.
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
#define SWANN_HAS_B1MMA 0
#else
#define SWANN_HAS_B1MMA 1
#endif
__device__ __forceinline__ void mma_b1(int& c0, int& c1, unsigned a, unsigned b) {
#if SWANN_HAS_B1MMA
    asm volatile("mma.sync.aligned.m8n8k128.row.col.s32.b1.b1.s32.and.popc "
                 "{%0,%1}, {%2}, {%3}, {%0,%1};\n"
                 : "+r"(c0), "+r"(c1) : "r"(a), "r"(b));
#else
    __trap();
#endif
}

// One warp scores the 8 candidates k_v[base .. base+8) (padded with k_v[base]).
// Writes S = sum_j 2^j popc(p_j & b) and popc(b) per candidate.
template <int NK>
__device__ __forceinline__ void warp_code_tile_u(const unsigned* __restrict__ planes, int pstride,
                                               const int* __restrict__ codes, int cwords,
                                               const int* k_v, int base, int n,
                                               int* k_S, int* k_pc, int lane) {
    const int g = lane >> 2, t = lane & 3;
    const int v = (base + g < n) ? k_v[base + g] : k_v[base];
    const uint4* c4 = reinterpret_cast<const uint4*>(codes + (size_t)v * cwords) + t;
    const uint4* a4 = reinterpret_cast<const uint4*>(planes + g * pstride) + t;
    int c0 = 0, c1 = 0, pc = 0;
    uint4 b[NK];
    #pragma unroll
    for (int k = 0; k < NK; ++k) b[k] = __ldg(c4 + k * 4);
    #pragma unroll
    for (int k = 0; k < NK; ++k) {
        const uint4 a = a4[k * 4];
        mma_b1(c0, c1, a.x, b[k].x); mma_b1(c0, c1, a.y, b[k].y);
        mma_b1(c0, c1, a.z, b[k].z); mma_b1(c0, c1, a.w, b[k].w);
        pc += __popc(b[k].x) + __popc(b[k].y) + __popc(b[k].z) + __popc(b[k].w);
    }
    pc += __shfl_xor_sync(0xffffffffu, pc, 1);
    pc += __shfl_xor_sync(0xffffffffu, pc, 2);
    int s0 = c0 << g, s1 = c1 << g;
    s0 += __shfl_xor_sync(0xffffffffu, s0, 4);  s1 += __shfl_xor_sync(0xffffffffu, s1, 4);
    s0 += __shfl_xor_sync(0xffffffffu, s0, 8);  s1 += __shfl_xor_sync(0xffffffffu, s1, 8);
    s0 += __shfl_xor_sync(0xffffffffu, s0, 16); s1 += __shfl_xor_sync(0xffffffffu, s1, 16);
    const int pa = __shfl_sync(0xffffffffu, pc, (2 * t) * 4);
    const int pb = __shfl_sync(0xffffffffu, pc, (2 * t + 1) * 4);
    if (g == 0) {
        const int i0 = base + 2 * t, i1 = i0 + 1;
        if (i0 < n) { k_S[i0] = s0; k_pc[i0] = pa; }
        if (i1 < n) { k_S[i1] = s1; k_pc[i1] = pb; }
    }
}

__device__ __forceinline__ void warp_code_tile(const unsigned* __restrict__ planes, int pstride,
                                               const int* __restrict__ codes, int cwords,
                                               const int* k_v, int base, int n,
                                               int* k_S, int* k_pc, int lane) {
    const int g = lane >> 2, t = lane & 3;
    const int v = (base + g < n) ? k_v[base + g] : k_v[base];
    const uint4* c4 = reinterpret_cast<const uint4*>(codes + (size_t)v * cwords) + t;
    const uint4* a4 = reinterpret_cast<const uint4*>(planes + g * pstride) + t;
    int c0 = 0, c1 = 0, pc = 0;
    const int nk = cwords >> 4;
    for (int k = 0; k < nk; ++k) {
        const uint4 b = __ldg(c4 + k * 4);
        const uint4 a = a4[k * 4];
        mma_b1(c0, c1, a.x, b.x); mma_b1(c0, c1, a.y, b.y);
        mma_b1(c0, c1, a.z, b.z); mma_b1(c0, c1, a.w, b.w);
        pc += __popc(b.x) + __popc(b.y) + __popc(b.z) + __popc(b.w);
    }
    pc += __shfl_xor_sync(0xffffffffu, pc, 1);          // popc of candidate g's code
    pc += __shfl_xor_sync(0xffffffffu, pc, 2);
    // C row g = plane g; weight 2^g and sum the rows (lanes 4 apart share a column pair)
    int s0 = c0 << g, s1 = c1 << g;
    s0 += __shfl_xor_sync(0xffffffffu, s0, 4);  s1 += __shfl_xor_sync(0xffffffffu, s1, 4);
    s0 += __shfl_xor_sync(0xffffffffu, s0, 8);  s1 += __shfl_xor_sync(0xffffffffu, s1, 8);
    s0 += __shfl_xor_sync(0xffffffffu, s0, 16); s1 += __shfl_xor_sync(0xffffffffu, s1, 16);
    const int pa = __shfl_sync(0xffffffffu, pc, (2 * t) * 4);
    const int pb = __shfl_sync(0xffffffffu, pc, (2 * t + 1) * 4);
    if (g == 0) {
        const int i0 = base + 2 * t, i1 = i0 + 1;
        if (i0 < n) { k_S[i0] = s0; k_pc[i0] = pa; }
        if (i1 < n) { k_S[i1] = s1; k_pc[i1] = pb; }
    }
}

// Swapped orientation (m16 agent): one warp scores 16 candidates with
// mma.m16n8k256.b1 (A rows = candidates g and g+8, B cols = the 8 query planes).
// .b1 fragments (g = lane>>2, t = lane&3): a0/a1 = rows g/g+8, k [t*32,+32);
// a2/a3 = rows g/g+8, k [128+t*32,+32); b0/b1 = col g, k [t*32,+32) /
// [128+t*32,+32); c0,c1 = row g x cols 2t,2t+1; c2,c3 = row g+8. Lane (g,t)
// loads words k*16+t*4+{0..3} of candidates g, g+8 and plane g; MMA step u uses
// words 2u (k-slot t) and 2u+1 (k-slot 4+t). Same S and popc as warp_code_tile.
// NK > 0: all 2*NK code loads issued before the MMAs (PIPE & 1); NK == 0: loop.
__device__ __forceinline__ void mma_b1_16(int* c, unsigned a0, unsigned a1, unsigned a2, unsigned a3,
                                          unsigned b0, unsigned b1) {
#if SWANN_HAS_B1MMA
    asm volatile("mma.sync.aligned.m16n8k256.row.col.s32.b1.b1.s32.and.popc "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#else
    __trap();
#endif
}
template <int NK>
__device__ __forceinline__ void warp_code_tile16(const unsigned* __restrict__ planes, int pstride,
                                                 const int* __restrict__ codes, int cwords,
                                                 const int* k_v, int base, int n,
                                                 int* k_S, int* k_pc, int lane) {
    const int g = lane >> 2, t = lane & 3;
    const int va = (base + g < n) ? k_v[base + g] : k_v[base];
    const int vb = (base + 8 + g < n) ? k_v[base + 8 + g] : k_v[base];
    const uint4* ca = reinterpret_cast<const uint4*>(codes + (size_t)va * cwords) + t;
    const uint4* cb = reinterpret_cast<const uint4*>(codes + (size_t)vb * cwords) + t;
    const uint4* p4 = reinterpret_cast<const uint4*>(planes + g * pstride) + t;
    int c[4] = {0, 0, 0, 0}, pca = 0, pcb = 0;
    if constexpr (NK > 0) {
        uint4 A[NK], B[NK];
        #pragma unroll
        for (int k = 0; k < NK; ++k) { A[k] = __ldg(ca + k * 4); B[k] = __ldg(cb + k * 4); }
        #pragma unroll
        for (int k = 0; k < NK; ++k) {
            const uint4 a = A[k], b = B[k], p = p4[k * 4];
            mma_b1_16(c, a.x, b.x, a.y, b.y, p.x, p.y);
            mma_b1_16(c, a.z, b.z, a.w, b.w, p.z, p.w);
            pca += __popc(a.x) + __popc(a.y) + __popc(a.z) + __popc(a.w);
            pcb += __popc(b.x) + __popc(b.y) + __popc(b.z) + __popc(b.w);
        }
    } else {
        const int nk = cwords >> 4;
        for (int k = 0; k < nk; ++k) {
            const uint4 a = __ldg(ca + k * 4), b = __ldg(cb + k * 4), p = p4[k * 4];
            mma_b1_16(c, a.x, b.x, a.y, b.y, p.x, p.y);
            mma_b1_16(c, a.z, b.z, a.w, b.w, p.z, p.w);
            pca += __popc(a.x) + __popc(a.y) + __popc(a.z) + __popc(a.w);
            pcb += __popc(b.x) + __popc(b.y) + __popc(b.z) + __popc(b.w);
        }
    }
    int sa = (c[0] << (2 * t)) + (c[1] << (2 * t + 1));     // weight plane 2t / 2t+1
    int sb = (c[2] << (2 * t)) + (c[3] << (2 * t + 1));
    sa += __shfl_xor_sync(0xffffffffu, sa, 1); sb += __shfl_xor_sync(0xffffffffu, sb, 1);
    pca += __shfl_xor_sync(0xffffffffu, pca, 1); pcb += __shfl_xor_sync(0xffffffffu, pcb, 1);
    sa += __shfl_xor_sync(0xffffffffu, sa, 2); sb += __shfl_xor_sync(0xffffffffu, sb, 2);
    pca += __shfl_xor_sync(0xffffffffu, pca, 2); pcb += __shfl_xor_sync(0xffffffffu, pcb, 2);
    if (t == 0) {
        const int i0 = base + g, i1 = base + 8 + g;
        if (i0 < n) { k_S[i0] = sa; k_pc[i0] = pca; }
        if (i1 < n) { k_S[i1] = sb; k_pc[i1] = pcb; }
    }
}

// The same integers on CUDA cores: lane (g, t) takes candidate g and words
// t, t+4, ...; per word and plane one AND and one POPC. Used below sm_80, where
// there is no binary MMA, and wherever SWANN_CODE_ENGINE=popc asks for it (on
// sm_100/sm_120 the b1 MMA is emulated by ptxas with int8 MMAs). The values are
// the MMA's exactly, so the switch changes speed and never results.
__device__ int d_code_engine = 0;            // 0 = MMA where the part has it, 1 = CUDA cores
__device__ __forceinline__ void warp_code_popc(const unsigned* __restrict__ planes, int pstride,
                                               const int* __restrict__ codes, int cwords,
                                               const int* k_v, int base, int n,
                                               int* k_S, int* k_pc, int lane) {
    const int g = lane >> 2, t = lane & 3;
    const int v = (base + g < n) ? k_v[base + g] : k_v[base];
    const unsigned* cw = reinterpret_cast<const unsigned*>(codes + (size_t)v * cwords);
    int S = 0, pc = 0;
    for (int w = t; w < cwords; w += 4) {
        const unsigned b = __ldg(cw + w);
        pc += __popc(b);
        #pragma unroll
        for (int j = 0; j < 8; ++j) S += __popc(planes[j * pstride + w] & b) << j;
    }
    S += __shfl_xor_sync(0xffffffffu, S, 1);   pc += __shfl_xor_sync(0xffffffffu, pc, 1);
    S += __shfl_xor_sync(0xffffffffu, S, 2);   pc += __shfl_xor_sync(0xffffffffu, pc, 2);
    if (t == 0 && base + g < n) { k_S[base + g] = S; k_pc[base + g] = pc; }
}

// Score the nc fresh candidates k_v[0..nc) of one expansion, whole block. The
// tile shape and the load schedule change only how the integers are computed,
// never their values.
template <int NTH = BLOCK>   // threads in the block (the V-pack kernel runs 64 x pack)
__device__ __forceinline__ void score_codes(const unsigned* __restrict__ planes, int pstride,
                                            const int* __restrict__ codes, int cwords,
                                            const int* k_v, int nc, int* k_S, int* k_pc, int tid) {
    const int wid = tid >> 5, l32 = tid & 31;
    if (!SWANN_HAS_B1MMA || d_code_engine == 1) {
        for (int base = wid * 8; base < nc; base += NTH / 32 * 8)
            warp_code_popc(planes, pstride, codes, cwords, k_v, base, nc, k_S, k_pc, l32);
        return;
    }
#if TILE16_MIN <= MAXD
    if (nc >= TILE16_MIN && cwords <= PIPE_MAXCW) {
        for (int base = wid * 16; base < nc; base += NTH / 32 * 16) {
            if ((PIPE & 1) && cwords == 32)
                warp_code_tile16<2>(planes, pstride, codes, cwords, k_v, base, nc, k_S, k_pc, l32);
            // (no <8> preload: 16 uint4 in flight would raise the kernel's register
            // count for every dim, since dim is a runtime value)
            else
                warp_code_tile16<0>(planes, pstride, codes, cwords, k_v, base, nc, k_S, k_pc, l32);
        }
    } else
#endif
    {
        for (int base = wid * 8; base < nc; base += NTH / 32 * 8) {
            if ((PIPE & 1) && cwords == 32)
                warp_code_tile_u<2>(planes, pstride, codes, cwords, k_v, base, nc, k_S, k_pc, l32);
            else if ((PIPE & 1) && cwords == 128 && cwords <= PIPE_MAXCW)
                warp_code_tile_u<8>(planes, pstride, codes, cwords, k_v, base, nc, k_S, k_pc, l32);
            else
                warp_code_tile(planes, pstride, codes, cwords, k_v, base, nc, k_S, k_pc, l32);
        }
    }
}

// Sort the first `n` candidate slots by (distance, id); never-filled slots carry
// FLT_MAX / -1 and land at the end. `n` is the smallest power of two covering the
// graph's out-degree rather than MAXD: at D 64 that is 21 compare-exchange
// stages instead of 28, and 21 barriers instead of 28, on every expansion. In a
// wide fan-out -- many shallow branches -- that per-expansion fixed cost is what
// the kernel is actually spending its time on.
__device__ __forceinline__ void bitonic_sort(int* c_id, float* c_d,
                                             unsigned char* c_l, int tid, int n) {
    for (int k = 2; k <= n; k <<= 1) {
        for (int s = k >> 1; s > 0; s >>= 1) {
            const int i = tid, ixj = tid ^ s;
            if (tid < n && ixj > i) {
                const bool asc = ((i & k) == 0);
                const bool need = asc ? lt(c_d[ixj], c_id[ixj], c_d[i], c_id[i])
                                      : lt(c_d[i], c_id[i], c_d[ixj], c_id[ixj]);
                if (need) {
                    float td = c_d[i]; c_d[i] = c_d[ixj]; c_d[ixj] = td;
                    int   ti = c_id[i]; c_id[i] = c_id[ixj]; c_id[ixj] = ti;
                    unsigned char tl = c_l[i]; c_l[i] = c_l[ixj]; c_l[ixj] = tl;
                }
            }
            __syncthreads();
        }
    }
}

template <int TEAM, typename XT>
__global__ void init_kernel(const XT* __restrict__ X,
                            const float* __restrict__ Qv,
                            const int*   __restrict__ seeds,
                            int* ids, float* dist, unsigned char* expd,
                            unsigned char* lin, int* visited, int* counters,
                            int dim, int J, int V, int L, int H, int metric,
                            int* cache_id, float* cache_d, int Hc, float* bound) {
    const int j = blockIdx.x, q = blockIdx.y;
    const int tid = threadIdx.x, team = tid / TEAM, lane = tid % TEAM, nteams = BLOCK / TEAM;
    const unsigned tmask = team_mask<TEAM>(tid);
    // One dynamic block, carved to the L and D actually in use. Sizing these
    // to MAXL/MAXD instead cost 6.3 KB a block where 0.9 KB was wanted, and
    // shared memory per SM is what caps how many blocks run at once.
    extern __shared__ char smem[];
    int nsort = 2; while (nsort < V && nsort < MAXD) nsort <<= 1;
    int*   c_id = (int*)smem;
    float* c_d  = (float*)(c_id + nsort);
    float* sq   = c_d + nsort;                       // dim floats: the query vector
    unsigned char* c_l = (unsigned char*)(sq + dim);

    const size_t bid = (size_t)q * J + j;
    int*  vis = visited  + bid * H;
    int*  ctr = counters + bid * NCTR;
    int*  qid = ids      + bid * L;
    float* qd = dist     + bid * L;
    unsigned char* qe = expd + bid * L;
    unsigned char* ql = lin  + bid * L;

    for (int t = tid; t < dim; t += BLOCK) sq[t] = Qv[(size_t)q * dim + t];
    for (int t = tid; t < H; t += BLOCK) vis[t] = 0;    // H == 1: one word, free
    // The per-query cache and bound belong to the query, not the branch, so the
    // J blocks of one query clear it between them. Doing it here rather than
    // from the host removes two full-tensor fills per search -- 3.6 GB at
    // Q = 3490, V = 128, which was most of the 7.8% spent initialising.
    if (Hc > 0) {
        int* cid0 = cache_id + (size_t)q * Hc;
        float* cdd0 = cache_d + (size_t)q * Hc;
        for (int t = j * BLOCK + tid; t < Hc; t += J * BLOCK) {
            cid0[t] = 0; cdd0[t] = FLT_MAX;
        }
    }
    if (bound && j == 0 && tid == 0) bound[q] = FLT_MAX;
    for (int i = tid; i < nsort; i += BLOCK) { c_id[i] = -1; c_d[i] = FLT_MAX; c_l[i] = 0; }
    for (int i = tid; i < NCTR; i += BLOCK) ctr[i] = 0;
    __syncthreads();

    // Every seed is evaluated and inserted; a seed repeated inside one branch is
    // kept once, by the same visited table that dedups the search itself.
    for (int base = 0; base < V; base += nteams) {
        const int si = base + team;
        if (si < V) {
            const int v = seeds[(bid * (size_t)V) + si];
            if (v >= 0) {
                int isnew = 1;
                if (H > 1) {
                    if (lane == 0) isnew = hash_insert(vis, H, v, &ctr[2]);
                    isnew = __shfl_sync(tmask, isnew, 0, TEAM);
                }
                if (isnew) {
                    float d = team_dist<TEAM, XT>(sq, X + (size_t)v * dim, dim, metric, lane, tmask);
                    if (lane == 0) {
                        c_id[si] = v; c_d[si] = d; c_l[si] = (unsigned char)si;
                        atomicAdd(&ctr[1], 1);
                    }
                }
            }
        }
        __syncthreads();
    }

    bitonic_sort(c_id, c_d, c_l, tid, nsort);

    for (int i = tid; i < L; i += BLOCK) {
        const bool ok = (i < nsort) && (c_id[i] >= 0);
        qid[i] = ok ? c_id[i] : -1;
        qd[i]  = ok ? c_d[i]  : FLT_MAX;
        qe[i]  = ok ? 0 : 1;
        ql[i]  = ok ? c_l[i] : 0;
    }
}

#define ADVANCE_PARAMS                                                              \
    const XT* __restrict__ X, const int* __restrict__ G, const float* __restrict__ Qv, \
    int* ids, float* dist, unsigned char* expd, unsigned char* lin, int* visited,     \
    int* counters, int dim, int D, int J, int L, int H, int metric, int delta,        \
    int max_expansions, int policy, int V, float stop_eps, int kstop,                 \
    int* cache_id, float* cache_d, int Hc, float* bound, int exclusive,              \
    int stall_patience, float crowd_frac, const int* active,                          \
    const int* __restrict__ codes, const float* __restrict__ alpha,                   \
    const float* __restrict__ cmu, int cwords, float cmargin, float cinit
#define ADVANCE_ARGS                                                                \
    X, G, Qv, ids, dist, expd, lin, visited, counters, dim, D, J, L, H, metric,      \
    delta, max_expansions, policy, V, stop_eps, kstop, cache_id, cache_d, Hc, bound, \
    exclusive, stall_patience, crowd_frac, active, codes, alpha, cmu, cwords, cmargin, cinit

// TP selects the two-phase expansion: probe every neighbour at once (one thread
// each), estimate the fresh ones on the Tensor Cores, and give the exact distance
// only to the survivors, packed densely onto the teams. The one-phase loop hands
// neighbour slot i to team i % nteams whatever happens to it, so a round lasts as
// long as its slowest team and every skip is an idle team rather than saved time.
template <int TEAM, typename XT, bool TP>
__device__ __forceinline__ void advance_body(ADVANCE_PARAMS) {
    // With `active`, the grid is a compacted list of the (query, branch) pairs
    // still running rather than the full J x Q rectangle. Branches finish at
    // very different times -- mean 5 expansions against a maximum of 25 -- so a
    // rectangular grid keeps launching blocks that exit on their first test
    // while the slowest block in flight holds its slot. Re-forming the grid
    // between chunks is what chunked-prefill does for a batch of uneven
    // requests, and the state here is already resumable, so it costs nothing
    // but the launch.
    const int flat = active ? active[blockIdx.x] : (int)(blockIdx.y * gridDim.x + blockIdx.x);
    const int j = active ? (flat % J) : (int)blockIdx.x;
    const int q = active ? (flat / J) : (int)blockIdx.y;
    const int tid = threadIdx.x;
    const int team = tid / TEAM, lane = tid % TEAM, nteams = BLOCK / TEAM;
    const unsigned tmask = team_mask<TEAM>(tid);
    // One dynamic block, carved to the L and D actually in use (see init_kernel).
    extern __shared__ char smem[];
    int nsort = 2; while (nsort < D && nsort < MAXD) nsort <<= 1;
    int*   s_id = (int*)smem;
    int*   n_id = s_id + L;
    int*   c_id = n_id + L;
    float* s_d  = (float*)(c_id + nsort);
    float* n_d  = s_d + L;
    float* c_d  = n_d + L;
    float* sq   = c_d + nsort;
    unsigned char* s_e = (unsigned char*)(sq + dim);
    unsigned char* s_l = s_e + L;
    unsigned char* n_e = s_l + L;
    unsigned char* n_l = n_e + L;
    unsigned char* c_l = n_l + L;
    // Two-phase scratch, 16-byte aligned for the uint4 plane loads: the fresh
    // candidates of one expansion (node, neighbour slot, cache slot, claimed,
    // estimate parts) and the query's bit-planes.
    int* k_v = nullptr; int* k_nidx = nullptr; int* k_slot = nullptr; int* k_clm = nullptr;
    int* k_S = nullptr; int* k_pc = nullptr; unsigned* planes = nullptr; float* k_al = nullptr;
    const int pstride = cwords + 16;
    if (TP) {
        size_t off = (size_t)((c_l + nsort) - (unsigned char*)smem);
        off = (off + 15) & ~(size_t)15;
        k_v = (int*)(smem + off);
        k_nidx = k_v + nsort; k_slot = k_nidx + nsort; k_clm = k_slot + nsort;
        k_S = k_clm + nsort; k_pc = k_S + nsort;
        k_al = (float*)(k_pc + nsort);
        planes = (unsigned*)(k_al + ((PIPE & 8) ? 2 * nsort : 0));   // still 16-aligned
    }
    __shared__ int s_nc, s_ns;
    __shared__ float s_pr;         // provisional radius from the estimates (cinit)
    __shared__ float s_qlo, s_qdel;
    __shared__ float s_red[2][BLOCK / 32];
    __shared__ int   s_slot, s_p, s_plin;
    // 256 lineage bits, because lineage is a uint8 and V may be up to 256. This
    // was one 32-bit word, which silently shifted out of range for V > 32 -- the
    // measurements at V = 32 sat exactly on that boundary.
    __shared__ unsigned s_retired[8];
    // Stalling is a different signal from stop_eps: eps asks "is the frontier
    // too far", this asks "has the answer stopped moving". A hard query keeps a
    // close frontier for a long time without improving, and only this catches it.
    __shared__ float s_best_k;
    __shared__ int   s_stall;
    // How much of an expansion landed on ground already covered -- this branch's
    // own visited set, or a node another branch has claimed. The cache knows this
    // for free, and it says "you are retreading" directly, where stop_eps can only
    // ask "are you far". A branch whose neighbours are all already taken has
    // nowhere to go, and spending its remaining budget is what makes the
    // uncoordinated arm saturate.
    __shared__ int s_nbr, s_cov, s_crowd_run;
    __shared__ int s_nkeep;        // candidates that can still reach the queue
#if FIX_CTR
    __shared__ int s_c[NCTR];      // this launch's counter increments, flushed once
    __shared__ int s_exp;          // ctr[0], held here for the launch
#endif

    const size_t bid = (size_t)q * J + j;
    int*  vis = visited  + bid * H;
    int*  ctr = counters + bid * NCTR;
    int*  qid = ids      + bid * L;
    float* qd = dist     + bid * L;
    unsigned char* qe = expd + bid * L;
    unsigned char* ql = lin  + bid * L;
    int*   cid = (Hc > 0) ? cache_id + (size_t)q * Hc : nullptr;
    float* cdd = (Hc > 0) ? cache_d  + (size_t)q * Hc : nullptr;

    for (int t = tid; t < dim; t += BLOCK) sq[t] = Qv[(size_t)q * dim + t];
    // <q, mu> and sum(q) are the same for every candidate of this query, so the
    // estimator needs them once rather than per neighbour.
    __shared__ float s_qmu, s_qsum, s_rad;
    if (tid == 0) { s_qmu = 0.f; s_qsum = 0.f; }
    __syncthreads();
    if (codes) {
        float a = 0.f, b = 0.f;
        for (int t = tid; t < dim; t += BLOCK) {
            const float qt = Qv[(size_t)q * dim + t];
            a += qt * cmu[t]; b += qt;
        }
        // Fixed-order reduction (shuffle tree, then the warps in order): a float
        // atomicAdd here made <q,mu> and sum(q) -- and so every estimate -- depend
        // on the order the threads arrived in, and runs nondeterministic.
        for (int off = 16; off > 0; off >>= 1) {
            a += __shfl_xor_sync(0xffffffffu, a, off);
            b += __shfl_xor_sync(0xffffffffu, b, off);
        }
        __shared__ float s_pa[BLOCK / 32], s_pb[BLOCK / 32];
        if ((tid & 31) == 0) { s_pa[tid >> 5] = a; s_pb[tid >> 5] = b; }
        __syncthreads();
        if (tid == 0) {
            float x = 0.f, y = 0.f;
            for (int w = 0; w < BLOCK / 32; ++w) { x += s_pa[w]; y += s_pb[w]; }
            s_qmu = x; s_qsum = y;
        }
    }
    __syncthreads();                       // s_qmu / s_qsum are read below
    if (TP && codes) {
        // Quantise q to QPLANES bits over its own range and store the planes,
        // once per launch. Bit b of word w is dimension 32 w + b, as in the codes.
        const int wid = tid >> 5, l32 = tid & 31;
        float lo = FLT_MAX, hi = -FLT_MAX;
        for (int t = tid; t < dim; t += BLOCK) { lo = fminf(lo, sq[t]); hi = fmaxf(hi, sq[t]); }
        for (int off = 16; off > 0; off >>= 1) {
            lo = fminf(lo, __shfl_xor_sync(0xffffffffu, lo, off));
            hi = fmaxf(hi, __shfl_xor_sync(0xffffffffu, hi, off));
        }
        if (l32 == 0) { s_red[0][wid] = lo; s_red[1][wid] = hi; }
        __syncthreads();
        if (tid == 0) {
            for (int w = 1; w < BLOCK / 32; ++w) { lo = fminf(lo, s_red[0][w]); hi = fmaxf(hi, s_red[1][w]); }
            const float del = (hi > lo) ? (hi - lo) / (float)((1 << QPLANES) - 1) : 1.f;
            s_qlo = lo; s_qdel = del;
        }
        __syncthreads();
        const float qlo = s_qlo, qinv = 1.f / s_qdel;
        for (int w = wid; w < cwords; w += BLOCK / 32) {
            const int i = w * 32 + l32;
            int qq = 0;
            if (i < dim) qq = min((1 << QPLANES) - 1, max(0, __float2int_rn((sq[i] - qlo) * qinv)));
            #pragma unroll
            for (int j = 0; j < QPLANES; ++j) {
                const unsigned bits = __ballot_sync(0xffffffffu, (qq >> j) & 1);
                if (l32 == 0) planes[j * pstride + w] = bits;
            }
        }
        __syncthreads();
    }
    for (int i = tid; i < L; i += BLOCK) {
        s_id[i] = qid[i]; s_d[i] = qd[i]; s_e[i] = qe[i]; s_l[i] = ql[i];
    }
    // Retirement is re-derived every call rather than stored: it is a function
    // of the state, it is monotone, and a re-check costs no expansion.
    for (int i = tid; i < 8; i += BLOCK) s_retired[i] = 0u;
    if (tid == 0) { s_best_k = FLT_MAX; s_stall = 0; s_crowd_run = 0; }
    float gb_pref = FLT_MAX;
#if FIX_CTR
    if (tid == 0) s_exp = ctr[0];
    for (int i = tid; i < NCTR; i += BLOCK) s_c[i] = 0;
    if (bound && tid == 0) gb_pref = ((volatile float*)bound)[q];
#endif
    __syncthreads();

    for (int step = 0; step < delta; ++step) {
#if FIX_CTR
        if (s_exp >= max_expansions) break;           // uniform: s_exp only moves in tid 0, before a barrier
#else
        if (ctr[0] >= max_expansions) break;          // uniform: ctr[0] only moves in tid 0
#endif
        if (tid == 0) {
            s_slot = -1;
            const bool early = (stop_eps >= 0.f);
            // The radius is the k-th best this branch holds -- or its L-th, when
            // the queue is narrower than k. L < k is not degenerate: the answer
            // is merged across V branches, so a branch holding fewer than k
            // results is contributing its share and nothing is lost. What does
            // change is the rule's strictness: the L-th best is nearer than the
            // k-th would be, so the radius is tighter and lineages retire
            // sooner. That is a shift along the recall/work curve, which eps is
            // there to move, not a change in what the search may return.
            const int kr = (kstop < L) ? kstop : L;
            float radius = (kr > 0 && s_id[kr - 1] >= 0) ? s_d[kr - 1] : FLT_MAX;
            if (bound) {                      // what the whole query knows, not this branch
#if FIX_CTR
                const float gb = gb_pref;     // read one barrier earlier, latency hidden
#else
                const float gb = ((volatile float*)bound)[q];
#endif
                if (gb < radius) radius = gb;
            }
            const float limit = (radius == FLT_MAX) ? FLT_MAX : radius * (1.f + stop_eps);
            // The code filter needs this one, not the radius. The queue is a
            // frontier and not just a result list: a candidate worse than the
            // k-th best can still be the node that leads to a better one, and
            // dropping those costs recall (-0.0010 measured when the radius was
            // used). `limit` is the line the search itself will not expand past,
            // so a candidate beyond it plus a margin is one the search was
            // never going to follow.
            s_rad = limit;

            if (policy == POLICY_ROUND_ROBIN && V > 1) {
                // Each lineage gets its turn, so the nearest seed's basin cannot
                // starve the others -- and a lineage that is done, or that can no
                // longer reach anything good, gives its turns back instead of
                // spending them.
                for (int turn = 0; turn < V && s_slot < 0; ++turn) {
                    #if FIX_CTR
                    const int want = (s_exp + turn) % V;
#else
                    const int want = (ctr[0] + turn) % V;
#endif
                    if (s_retired[want >> 5] & (1u << (want & 31))) continue;
                    int found = -1;
                    for (int i = 0; i < L; ++i)
                        if (s_id[i] >= 0 && s_e[i] == 0 && s_l[i] == want) { found = i; break; }
                    if (found < 0) { s_retired[want >> 5] |= (1u << (want & 31)); continue; }
                    if (early && s_d[found] > limit) {
                        s_retired[want >> 5] |= (1u << (want & 31)); continue;
                    }
                    s_slot = found;
                }
                if (s_slot < 0 && !early) {          // legacy fallback: global best
                    for (int i = 0; i < L; ++i)
                        if (s_id[i] >= 0 && s_e[i] == 0) { s_slot = i; break; }
                }
            } else {
                for (int i = 0; i < L; ++i)
                    if (s_id[i] >= 0 && s_e[i] == 0) {
                        // s_retired is all zeros unless a crowd or round-robin
                        // retirement set it, so this is a no-op by default.
                        const unsigned li = s_l[i];
                        if (s_retired[li >> 5] & (1u << (li & 31))) continue;
                        if (!early || s_d[i] <= limit) s_slot = i;
                        break;
                    }
            }
            if (s_slot >= 0) {
                s_e[s_slot] = 1; s_p = s_id[s_slot]; s_plin = s_l[s_slot];
#if FIX_CTR
                s_exp += 1;
#else
                ctr[0] += 1;
#endif
            } else {
                ctr[3] = 1;
            }
        }
        __syncthreads();
        if (s_slot < 0) break;
        const int p = s_p;
        const unsigned char plin = (unsigned char)s_plin;

        for (int i = tid; i < nsort; i += BLOCK) { c_id[i] = -1; c_d[i] = FLT_MAX; c_l[i] = 0; }
        if (tid == 0) { s_nbr = 0; s_cov = 0; }
        __syncthreads();

        if constexpr (TP) {
        // ---- phase 1: probe every neighbour at once, one thread each ----------
        // Same decisions as the one-phase loop, in the same order per neighbour:
        // visited table, then the shared cache, then (for the fresh ones) the
        // code, then the vector. Candidate i still lands in slot i of c_*.
        if (tid == 0) { s_nc = 0; s_ns = 0; }
        __syncthreads();
        if (tid < D) {
            const int v = G[(size_t)p * D + tid];
            if (v >= 0) {
                float al_v = 0.f;
                if (codes) {
                    if ((PIPE & 2) && cwords <= PIPE_MAXCW) {
                        const char* cp = reinterpret_cast<const char*>(codes + (size_t)v * cwords);
                        for (int o = 0; o < cwords * 4; o += 128) pf_l2(cp + o);
                    }
                    if ((PIPE & 8) && cwords <= PIPE_MAXCW) al_v = __ldg(alpha + v);
                }
                atomicAdd(&s_nbr, 1);
                int isnew = 1;
                if (H > 1) isnew = hash_insert(vis, H, v, &ctr[2]);
                if (!isnew) {
                    atomicAdd(&s_cov, 1);
                } else {
                    int slot = -1, claimed = 0;
                    float d = FLT_MAX;
                    if (Hc > 0) {
                        slot = cache_slot(cid, Hc, v, &claimed);
                        d = (slot >= 0 && !claimed) ? ((volatile float*)cdd)[slot] : FLT_MAX;
                    }
                    if (exclusive && slot >= 0 && !claimed && d != FLT_MAX) {
                        atomicAdd(&CTR(4), 1);            // another branch's node
                        atomicAdd(&s_cov, 1);
                    } else if (d == FLT_MAX) {            // needs scoring
                        const int k = atomicAdd(&s_nc, 1);
                        k_v[k] = v; k_nidx[k] = tid; k_slot[k] = slot; k_clm[k] = claimed;
                        if ((PIPE & 8) && cwords <= PIPE_MAXCW) k_al[k] = al_v;
                    } else {                              // cached by someone else
                        atomicAdd(&CTR(4), 1);
                        c_id[tid] = v; c_d[tid] = d; c_l[tid] = plin;
                    }
                }
            }
        }
        __syncthreads();
        const int nc = s_nc;
        // ---- phase 2: Tensor Core estimate of the fresh candidates -------------
        // Before the queue holds k entries there is no radius, and the first
        // expansion of every branch used to score all its fresh neighbours. With
        // cinit >= 0 (filter agent) the estimate supplies one instead: R* = the
        // kr-th smallest of the queue's exact distances and the candidates'
        // estimates, and a candidate is skipped when est > R* (1 + eps) + cinit.
        const bool have_rad = (s_rad != FLT_MAX);
        const bool estimated = codes && nc > 0 && (have_rad || (CINIT && cinit >= 0.f));
        if (estimated) {
            score_codes(planes, pstride, codes, cwords, k_v, nc, k_S, k_pc, tid);
            if (tid == 0) s_pr = FLT_MAX;
            __syncthreads();
            float est = FLT_MAX;
            if (tid < nc) {
                const float sset = s_qlo * (float)k_pc[tid] + s_qdel * (float)k_S[tid];
                const float av = ((PIPE & 8) && cwords <= PIPE_MAXCW) ? k_al[tid] : alpha[k_v[tid]];
                est = 1.f - (av * (2.f * sset - s_qsum) + s_qmu);
            }
            float thr = s_rad + cmargin;
            if (CINIT && !have_rad) {
                if (tid < nc) k_pc[tid] = __float_as_int(est);   // own slot only: no race
                __syncthreads();
                const int kr = (kstop < L) ? kstop : L;
                // rank of each element; the loops stay rolled so this cold path
                // (first expansion only) does not raise the kernel's registers
                #pragma unroll 1
                for (int e = tid; e < L + nc; e += BLOCK) {
                    const bool isq = e < L;
                    if (isq && s_id[e] < 0) continue;
                    const float x = isq ? s_d[e] : __int_as_float(k_pc[e - L]);
                    int r = 0;
                    #pragma unroll 1
                    for (int i = 0; i < L; ++i)
                        if (s_id[i] >= 0 && (s_d[i] < x || (s_d[i] == x && i < e))) ++r;
                    #pragma unroll 1
                    for (int i = 0; i < nc; ++i) {
                        const float y = __int_as_float(k_pc[i]);
                        if (y < x || (y == x && i + L < e)) ++r;
                    }
                    if (r == kr - 1) s_pr = x;
                }
                __syncthreads();
                thr = (s_pr == FLT_MAX) ? FLT_MAX : s_pr * (1.f + fmaxf(stop_eps, 0.f)) + cinit;
            }
            bool survive = false;
            if (tid < nc) {
                if (est > thr) {
                    // never read the vector; enters the candidate list unscored,
                    // exactly as the one-phase skip does
                    atomicAdd(&CTR(10), 1);
                    c_id[k_nidx[tid]] = k_v[tid]; c_d[k_nidx[tid]] = FLT_MAX; c_l[k_nidx[tid]] = plin;
                } else {
                    survive = true;
                }
            }
            __syncthreads();                               // k_S is read above, reused below
            if (survive) k_S[atomicAdd(&s_ns, 1)] = tid;   // survivor -> fresh index
        } else if (tid == 0) {
            s_ns = nc;
        }
        __syncthreads();
        const int ns = s_ns;
        // ---- phase 3: exact distances, survivors packed onto the teams --------
        for (int r = team; r < ns; r += nteams) {
            const int k = estimated ? k_S[r] : r;
            const int v = k_v[k], nidx = k_nidx[k], slot = k_slot[k], claimed = k_clm[k];
            const float d = team_dist_ahead<TEAM, XT>(sq, X + (size_t)v * dim, dim, metric, lane, tmask);
            if (lane == 0) {
                if (slot >= 0) { ((volatile float*)cdd)[slot] = d; atomicAdd(&CTR(5), 1); }
                atomicAdd(&CTR(1), 1);
                const bool taken = exclusive && slot >= 0 && !claimed;
                if (taken) atomicAdd(&s_cov, 1);
                else { c_id[nidx] = v; c_d[nidx] = d; c_l[nidx] = plin; }
            }
        }
        __syncthreads();
        } else {
        // Expand p. Candidate i keeps the fixed slot i of G[p], so which lane did
        // the work never changes the result, and it inherits p's lineage.
        for (int base = 0; base < D; base += nteams) {
            const int nidx = base + team;
            if (nidx < D) {
                const int v = G[(size_t)p * D + nidx];
                if (v >= 0) {
                    if (lane == 0) atomicAdd(&s_nbr, 1);
                    int isnew = 1;
                    if (H > 1) {
                        if (lane == 0) isnew = hash_insert(vis, H, v, &ctr[2]);
                        isnew = __shfl_sync(tmask, isnew, 0, TEAM);
                    }
                    if (!isnew) { if (lane == 0) atomicAdd(&s_cov, 1); }
                    if (isnew) {
                        int slot = -1, claimed = 0;
                        float d = FLT_MAX;
                        if (Hc > 0) {
                            if (lane == 0) {
                                slot = cache_slot(cid, Hc, v, &claimed);
                                d = (slot >= 0 && !claimed) ? ((volatile float*)cdd)[slot]
                                                            : FLT_MAX;
                            }
                            slot = __shfl_sync(tmask, slot, 0, TEAM);
                            d = __shfl_sync(tmask, d, 0, TEAM);
                        }
                        if (exclusive && slot >= 0 && !claimed && d != FLT_MAX) {
                            // somebody else owns this node; leave it to them
                            if (lane == 0) atomicAdd(&CTR(4), 1);
                        } else if (d == FLT_MAX) {               // not cached yet
                            // Decide from the code before paying for the vector:
                            // a candidate the estimate puts beyond the queue's
                            // worst by more than the margin cannot enter it, so
                            // its vector is never read. The result is a skip
                            // rather than a `continue` -- the neighbour loop
                            // closes on a __syncthreads() that every team has to
                            // reach, and teams diverge here.
                            bool skip = false;
                            if (codes) {
                                float est = team_code_ip<TEAM>(
                                    sq, codes + (size_t)v * cwords, alpha[v],
                                    s_qmu, s_qsum, dim, cwords, lane, tmask);
                                est = __shfl_sync(tmask, est, 0, TEAM);
                                skip = (s_rad != FLT_MAX) && (est > s_rad + cmargin);
                                if (skip && lane == 0) atomicAdd(&CTR(10), 1);
                            }
                            if (!skip) {
                                d = team_dist<TEAM, XT>(sq, X + (size_t)v * dim,
                                                        dim, metric, lane, tmask);
                                if (lane == 0) {
                                    if (slot >= 0) {
                                        ((volatile float*)cdd)[slot] = d;
                                        atomicAdd(&CTR(5), 1);
                                    }
                                    atomicAdd(&CTR(1), 1);
                                }
                            }
                        } else if (lane == 0) {
                            atomicAdd(&CTR(4), 1);
                        }
                        const bool taken = exclusive && slot >= 0 && !claimed && d != FLT_MAX;
                        if (lane == 0 && taken) atomicAdd(&s_cov, 1);
                        if (lane == 0 && !taken) {
                            c_id[nidx] = v; c_d[nidx] = d; c_l[nidx] = plin;
                        }
                    }
                }
            }
            __syncthreads();
        }
        }   // one-phase

        // Sort only what can still reach the queue. The builder paid for D
        // neighbours, but a candidate no better than the queue's worst cannot
        // enter it, and measurement puts that live fraction at 10-16 of 64. A
        // bitonic sort is (log n)(log n + 1)/2 barriers, so cutting n from 64 to
        // 16 cuts 21 stages to 10. nsort <= MAXD == BLOCK, so each thread owns
        // exactly one slot and the compaction needs no second buffer.
        //
        // <= rather than <: lt() breaks a distance tie by id, so a candidate at
        // exactly the worst distance can still displace it.
        {
            const float worst = (s_id[L - 1] >= 0) ? s_d[L - 1] : FLT_MAX;
            int kv = -1; float kd = FLT_MAX; unsigned char kl = 0;
            bool keep = false;
            if (tid < nsort) {
                kv = c_id[tid]; kd = c_d[tid]; kl = c_l[tid];
                keep = (kv >= 0) && (worst == FLT_MAX || kd <= worst);
            }
            if (tid == 0) s_nkeep = 0;
            __syncthreads();
            int pos = -1;
            if (keep) pos = atomicAdd(&s_nkeep, 1);
            __syncthreads();
            if (tid < nsort) { c_id[tid] = -1; c_d[tid] = FLT_MAX; c_l[tid] = 0; }
            __syncthreads();
            if (keep) { c_id[pos] = kv; c_d[pos] = kd; c_l[pos] = kl; }
            if (tid == 0) { CTR(8) += s_nkeep; CTR(9) += 1; }
            __syncthreads();
        }
        int msort = 2; while (msort < s_nkeep) msort <<= 1;
        if (msort > nsort) msort = nsort;
        bitonic_sort(c_id, c_d, c_l, tid, msort);

        // Two sorted runs -> best L, one output slot per thread.
        //
        // The serial two-pointer merge this replaces ran up to L + D steps in
        // thread 0 with the other 127 idle, every expansion. Merge-path instead:
        // output slot o is fed by exactly i elements of the queue and o - i of
        // the candidates, and that i is found by a binary search of log(L) steps
        // that each thread can run on its own. Same output, same tie-break.
        for (int o = tid; o < L; o += BLOCK) {
            int lo = max(0, o - msort), hi = min(o, L);
            while (lo < hi) {
                const int i = (lo + hi) >> 1, j = o - i;
                if (j > 0 && !lt(c_d[j - 1], c_id[j - 1], s_d[i], s_id[i])) lo = i + 1;
                else                                                       hi = i;
            }
            const int i = lo, j = o - i;
            const bool takeA = (j >= msort) ||
                               (i < L && lt(s_d[i], s_id[i], c_d[j], c_id[j]));
            if (takeA) { n_id[o] = s_id[i]; n_d[o] = s_d[i]; n_e[o] = s_e[i]; n_l[o] = s_l[i]; }
            else       { n_id[o] = c_id[j]; n_d[o] = c_d[j]; n_e[o] = 0;      n_l[o] = c_l[j]; }
            if (n_id[o] < 0) { n_d[o] = FLT_MAX; n_e[o] = 1; n_l[o] = 0; }   // canonical empty
        }
        __syncthreads();
        for (int i = tid; i < L; i += BLOCK) {
            s_id[i] = n_id[i]; s_d[i] = n_d[i]; s_e[i] = n_e[i]; s_l[i] = n_l[i];
        }
        if (bound && tid == 0) {
            const int kr = (kstop < L) ? kstop : L;      // see the radius above
            if (kr > 0 && n_id[kr - 1] >= 0) bound_min(bound + q, n_d[kr - 1]);
            if (FIX_CTR) gb_pref = ((volatile float*)bound)[q];
        }
        if (crowd_frac > 0.f && tid == 0) {
            const float cov = (s_nbr > 0) ? ((float)s_cov / (float)s_nbr) : 0.f;
            if (cov >= crowd_frac) {
                if (++s_crowd_run >= 2) {        // two in a row, not one unlucky step
                    const unsigned li = (unsigned)s_plin;
                    s_retired[li >> 5] |= (1u << (li & 31));
                    ctr[7] += 1;
                    s_crowd_run = 0;
                }
            } else {
                s_crowd_run = 0;
            }
        }
        if (stall_patience > 0 && tid == 0) {
            const int kr = (kstop < L) ? kstop : L;      // see the radius above
            const float bk = (kr > 0 && n_id[kr - 1] >= 0) ? n_d[kr - 1] : FLT_MAX;
            if (bk < s_best_k) { s_best_k = bk; s_stall = 0; } else { s_stall += 1; }
        }
        __syncthreads();
        // s_stall is shared and read after the barrier, so the break is uniform.
        if (stall_patience > 0 && s_stall >= stall_patience) {
            if (tid == 0) ctr[6] = 1;
            break;
        }
    }

    for (int i = tid; i < L; i += BLOCK) {
        qid[i] = s_id[i]; qd[i] = s_d[i]; qe[i] = s_e[i]; ql[i] = s_l[i];
    }
#if FIX_CTR
    __syncthreads();                        // every shared counter increment has landed
    if (tid == 0) {
        ctr[0] = s_exp;
        ctr[1] += s_c[1]; ctr[4] += s_c[4]; ctr[5] += s_c[5];
        ctr[8] += s_c[8]; ctr[9] += s_c[9]; ctr[10] += s_c[10];
    }
#endif
}

template <int TEAM, typename XT>
__global__ void advance_kernel(ADVANCE_PARAMS) { advance_body<TEAM, XT, false>(ADVANCE_ARGS); }
template <int TEAM, typename XT>
__global__ void __launch_bounds__(BLOCK, ADV2_MINB_SMALL > 0 ? ADV2_MINB_SMALL : 1)
advance2_kernel(ADVANCE_PARAMS) { advance_body<TEAM, XT, true>(ADVANCE_ARGS); }
// The same body held to ADV2_MINB blocks per SM (profile agent; 64 registers at
// 8, 56 at 9). Per block the two-phase expansion is latency-bound -- a chain of
// dependent global round trips -- so on a grid that overflows the device the
// register-limited occupancy caps throughput. On a grid that fits anyway the
// extra registers are worth more, and at d = 4096 the cap costs more than the
// occupancy buys (pipe agent), so the host picks this one only for a large grid
// at dim <= OCC_MAXDIM.
template <int TEAM, typename XT>
__global__ void __launch_bounds__(BLOCK, ADV2_MINB > 0 ? ADV2_MINB : 1)
advance2o_kernel(ADVANCE_PARAMS) { advance_body<TEAM, XT, true>(ADVANCE_ARGS); }

// ---------------------------------------------------------------------------
// V-pack (pack = k in {2, 4}): k branches of the same query share one CTA of 64 k threads,
// two-phase only. Every branch still expands its own nearest unexpanded candidate each step
// and keeps its own queue, budget and counters; what is shared is the query (sq, the bit
// planes, <q, mu>), the Tensor Core tiles and the barriers. Thread t owns candidate slot t:
// branch t / 64, neighbour t % 64 (so D <= 64). The fresh candidates of all k branches form
// one list, so phase 1 runs on m16 tiles far more often (nc >= 33), and phase 3 packs the
// survivors of all k branches onto the teams.
//
// Semantics, relative to one CTA per branch:
//  * lockstep: the CTA steps until all its branches have stopped; a stopped branch's slots
//    idle. advance_chunked re-pairs the surviving branches of each query between chunks
//    (pair_list), so a CTA's partners are re-drawn every `chunk` expansions.
//  * dedup: co-resident branches are deduplicated by the shared cache's claim, which they
//    reach in the same round trip as before: in exclusive mode a node whose slot this
//    branch did not claim (another branch's -- co-resident or not -- or its own earlier,
//    code-skipped visit) is skipped outright in phase 1, instead of being scored and then
//    dropped as `taken`. That removes the duplicate's code / vector read; results differ
//    from pack = 1 only by the order in which concurrent branches claim nodes.
//  * the policy is POLICY_BEST; round robin, crowd_frac, stall_patience and cinit are not
//    supported (checked on the host).
// `active`, when given, is a pair list of k flattened (query, branch) indices per CTA, -1
// padded, all of one query (built by _engine.pair_list).
template <int TEAM, typename XT, int NB>
__device__ __forceinline__ void advance2p_body(ADVANCE_PARAMS) {
    constexpr int NT = 64 * NB, SEG = 64;
    const int tid = threadIdx.x;
    const int team = tid / TEAM, lane = tid % TEAM, nteams = NT / TEAM;
    const unsigned tmask = team_mask<TEAM>(tid);
    const int b = tid / SEG, l64 = tid % SEG;
    const int q = active ? active[blockIdx.x * NB] / J : (int)blockIdx.y;
    (void)policy; (void)V; (void)stall_patience; (void)crowd_frac; (void)cinit;

    extern __shared__ __align__(16) char smem_p[];
    const int pstride = cwords + 16;
    float* sq = (float*)smem_p;                                 // dim floats (dim % 4 == 0 here)
    unsigned* planes = (unsigned*)(sq + dim);
    int* s_id = (int*)(planes + QPLANES * pstride);
    float* s_d = (float*)(s_id + NB * L);
    int* n_id = (int*)(s_d + NB * L);
    float* n_d = (float*)(n_id + NB * L);
    int* c_id = (int*)(n_d + NB * L);
    float* c_d = (float*)(c_id + NT);
    int* c_l = (int*)(c_d + NT);
    int* k_v = c_l + NT; int* k_nidx = k_v + NT; int* k_slot = k_nidx + NT; int* k_clm = k_slot + NT;
    int* k_S = k_clm + NT; int* k_pc = k_S + NT; float* k_al = (float*)(k_pc + NT);
    unsigned char* s_e = (unsigned char*)(k_al + NT);
    unsigned char* s_l = s_e + NB * L; unsigned char* n_e = s_l + NB * L; unsigned char* n_l = n_e + NB * L;

    __shared__ int s_flat[NB], s_par[NB], s_plin[NB], s_expb[NB], s_exp0[NB], s_done[NB], s_exh[NB];
    __shared__ int s_nkeep[NB], s_nce, s_ncx, s_ns, s_alive;
    __shared__ float s_rad[NB], s_gb;
    __shared__ float s_qmu, s_qsum, s_qlo, s_qdel;
    __shared__ float s_red[2][NT / 32];
    __shared__ int s_c[NB][NCTR];

    if (tid < NB) {
        int flat;
        if (active) flat = active[blockIdx.x * NB + tid];
        else { const int j = blockIdx.x * NB + tid; flat = (j < J) ? q * J + j : -1; }
        s_flat[tid] = flat;
        s_done[tid] = (flat < 0); s_exh[tid] = 0;
        const int e0 = (flat >= 0) ? counters[(size_t)flat * NCTR] : 0;
        s_expb[tid] = e0; s_exp0[tid] = e0;
    }
    for (int i = tid; i < NB * NCTR; i += NT) (&s_c[0][0])[i] = 0;
    for (int t = tid; t < dim; t += NT) sq[t] = Qv[(size_t)q * dim + t];
    {   // <q, mu> and sum(q): advance_body's reduction exactly (first BLOCK threads, same
        // partition and order), so every estimate is bit-identical to pack = 1
        float a = 0.f, bb = 0.f;
        if (tid < BLOCK)
            for (int t = tid; t < dim; t += BLOCK) { const float qt = Qv[(size_t)q * dim + t]; a += qt * cmu[t]; bb += qt; }
        for (int off = 16; off > 0; off >>= 1) {
            a += __shfl_xor_sync(0xffffffffu, a, off); bb += __shfl_xor_sync(0xffffffffu, bb, off);
        }
        if ((tid & 31) == 0) { s_red[0][tid >> 5] = a; s_red[1][tid >> 5] = bb; }
    }
    __syncthreads();
    if (tid == 0) {
        float x = 0.f, y = 0.f;
        for (int w = 0; w < BLOCK / 32; ++w) { x += s_red[0][w]; y += s_red[1][w]; }
        s_qmu = x; s_qsum = y;
    }
    __syncthreads();
    {   // quantise q to QPLANES bit-planes, once per launch
        float lo = FLT_MAX, hi = -FLT_MAX;
        for (int t = tid; t < dim; t += NT) { lo = fminf(lo, sq[t]); hi = fmaxf(hi, sq[t]); }
        for (int off = 16; off > 0; off >>= 1) {
            lo = fminf(lo, __shfl_xor_sync(0xffffffffu, lo, off)); hi = fmaxf(hi, __shfl_xor_sync(0xffffffffu, hi, off));
        }
        if ((tid & 31) == 0) { s_red[0][tid >> 5] = lo; s_red[1][tid >> 5] = hi; }
        __syncthreads();
        if (tid == 0) {
            for (int w = 0; w < NT / 32; ++w) { lo = fminf(lo, s_red[0][w]); hi = fmaxf(hi, s_red[1][w]); }
            s_qlo = lo; s_qdel = (hi > lo) ? (hi - lo) / (float)((1 << QPLANES) - 1) : 1.f;
        }
        __syncthreads();
        const float qlo = s_qlo, qinv = 1.f / s_qdel;
        const int wid = tid >> 5, l32 = tid & 31;
        for (int w = wid; w < cwords; w += NT / 32) {
            const int i = w * 32 + l32;
            int qq = 0;
            if (i < dim) qq = min((1 << QPLANES) - 1, max(0, __float2int_rn((sq[i] - qlo) * qinv)));
            #pragma unroll
            for (int j = 0; j < QPLANES; ++j) {
                const unsigned bits = __ballot_sync(0xffffffffu, (qq >> j) & 1);
                if (l32 == 0) planes[j * pstride + w] = bits;
            }
        }
    }
    for (int i = tid; i < NB * L; i += NT) {
        const int bb = i / L, f = s_flat[bb];
        if (f >= 0) {
            const size_t g = (size_t)f * L + i % L;
            s_id[i] = ids[g]; s_d[i] = dist[g]; s_e[i] = expd[g]; s_l[i] = lin[g];
        } else { s_id[i] = -1; s_d[i] = FLT_MAX; s_e[i] = 1; s_l[i] = 0; }
    }
    float gb_pref = FLT_MAX;
    if (bound && tid == 0) gb_pref = ((volatile float*)bound)[q];
    const int kr = (kstop < L) ? kstop : L;
    int*   cid = (Hc > 0) ? cache_id + (size_t)q * Hc : nullptr;
    float* cdd = (Hc > 0) ? cache_d  + (size_t)q * Hc : nullptr;
    __syncthreads();

    for (;;) {
        // ---- selection: thread bb picks branch bb's parent (stop rule and budget per branch)
        c_id[tid] = -1; c_d[tid] = FLT_MAX; c_l[tid] = 0;
        if (tid == 0) { s_nce = 0; s_ncx = 0; s_ns = 0; s_alive = 0; s_gb = gb_pref; }
        if (tid < NB) s_nkeep[tid] = 0;
        __syncwarp();
        if (tid < NB) {
            const int bb = tid;
            s_par[bb] = -1;
            if (!s_done[bb]) {
                const int* qi = s_id + bb * L; const float* qdd = s_d + bb * L; unsigned char* qe = s_e + bb * L;
                float radius = (kr > 0 && qi[kr - 1] >= 0) ? qdd[kr - 1] : FLT_MAX;
                if (bound && s_gb < radius) radius = s_gb;
                const bool early = (stop_eps >= 0.f);
                const float limit = (radius == FLT_MAX) ? FLT_MAX : radius * (1.f + stop_eps);
                s_rad[bb] = limit;
                const bool budget = (s_expb[bb] >= max_expansions) || (s_expb[bb] - s_exp0[bb] >= delta);
                int found = -1;
                if (!budget)
                    for (int i = 0; i < L; ++i)
                        if (qi[i] >= 0 && qe[i] == 0) { if (!early || qdd[i] <= limit) found = i; break; }
                if (found >= 0) {
                    qe[found] = 1; s_par[bb] = qi[found]; s_plin[bb] = s_l[bb * L + found];
                    s_expb[bb] += 1; atomicAdd(&s_alive, 1);
                } else {
                    s_done[bb] = 1;
                    if (!budget) s_exh[bb] = 1;
                }
            }
        }
        __syncthreads();
        if (s_alive == 0) break;
        const int p = s_par[b];
        const int plin = (p >= 0) ? s_plin[b] : 0;
        const bool have_rad = (p >= 0) && (s_rad[b] != FLT_MAX);

        // ---- phase 1: probe every neighbour of every branch's parent, one thread each
        if (p >= 0 && l64 < D) {
            const int v = G[(size_t)p * D + l64];
            if (v >= 0) {
                float al_v = 0.f;
                if (have_rad) {
                    if ((PIPE & 2) && cwords <= PIPE_MAXCW) {
                        const char* cp = reinterpret_cast<const char*>(codes + (size_t)v * cwords);
                        for (int o = 0; o < cwords * 4; o += 128) pf_l2(cp + o);
                    }
                    al_v = __ldg(alpha + v);
                }
                int isnew = 1;
                if (H > 1) isnew = hash_insert(visited + (size_t)s_flat[b] * H, H, v,
                                               &counters[(size_t)s_flat[b] * NCTR + 2]);
                if (isnew) {
                    int slot = -1, claimed = 0;
                    bool fresh = true;
                    if (Hc > 0) {
                        slot = cache_slot(cid, Hc, v, &claimed);
                        if (slot >= 0 && !claimed) {
                            atomicAdd(&s_c[b][4], 1);
                            if (exclusive) fresh = false;        // someone's claim: leave it to them
                            else {
                                const float d = ((volatile float*)cdd)[slot];
                                if (d != FLT_MAX) { fresh = false; c_id[tid] = v; c_d[tid] = d; c_l[tid] = plin; }
                            }
                        }
                    }
                    if (fresh) {   // estimated ones from the front, unestimated (no radius yet) from the back
                        const int k = have_rad ? atomicAdd(&s_nce, 1) : NT - 1 - atomicAdd(&s_ncx, 1);
                        k_v[k] = v; k_nidx[k] = tid; k_slot[k] = slot; k_clm[k] = claimed; k_al[k] = al_v;
                    }
                }
            }
        }
        __syncthreads();
        const int nce = s_nce, ncx = s_ncx;
        // ---- phase 2: one estimate over the fresh candidates of all NB branches
        if (nce > 0) score_codes<NT>(planes, pstride, codes, cwords, k_v, nce, k_S, k_pc, tid);
        __syncthreads();
        bool surv = false;
        if (tid < nce) {
            const float sset = s_qlo * (float)k_pc[tid] + s_qdel * (float)k_S[tid];
            const float est = 1.f - (k_al[tid] * (2.f * sset - s_qsum) + s_qmu);
            const int sl = k_nidx[tid], bb = sl / SEG;
            if (est > s_rad[bb] + cmargin) {
                atomicAdd(&s_c[bb][10], 1);
                c_id[sl] = k_v[tid]; c_d[sl] = FLT_MAX; c_l[sl] = s_plin[bb];
            } else surv = true;
        }
        __syncthreads();
        if (surv) k_S[atomicAdd(&s_ns, 1)] = tid;
        if (tid < ncx) k_S[atomicAdd(&s_ns, 1)] = NT - 1 - tid;
        __syncthreads();
        const int ns = s_ns;
        // ---- phase 3: exact distances of all survivors, packed onto the teams
        for (int r = team; r < ns; r += nteams) {
            const int k = k_S[r];
            const int vv = k_v[k], sl = k_nidx[k], slot = k_slot[k], claimed = k_clm[k];
            const float d = team_dist_ahead<TEAM, XT>(sq, X + (size_t)vv * dim, dim, metric, lane, tmask);
            if (lane == 0) {
                const int bb = sl / SEG;
                if (slot >= 0) { ((volatile float*)cdd)[slot] = d; atomicAdd(&s_c[bb][5], 1); }
                atomicAdd(&s_c[bb][1], 1);
                if (!(exclusive && slot >= 0 && !claimed)) { c_id[sl] = vv; c_d[sl] = d; c_l[sl] = s_plin[bb]; }
            }
        }
        __syncthreads();
        // ---- per branch: compaction (into k_v / k_al / k_pc), segmented bitonic sort, merge-path
        const float worst = (s_id[b * L + L - 1] >= 0) ? s_d[b * L + L - 1] : FLT_MAX;
        const int kv = c_id[tid]; const float kd = c_d[tid]; const int kl = c_l[tid];
        const bool keep = (kv >= 0) && (worst == FLT_MAX || kd <= worst);
        const int pos = keep ? atomicAdd(&s_nkeep[b], 1) : -1;
        __syncthreads();
        int mk = 0;
        #pragma unroll
        for (int x = 0; x < NB; ++x) mk = max(mk, s_nkeep[x]);
        int msort = 2; while (msort < mk) msort <<= 1;
        if (msort > SEG) msort = SEG;
        int* sid = k_v; float* sdd = k_al; int* slin = k_pc;
        if (keep) { sid[b * SEG + pos] = kv; sdd[b * SEG + pos] = kd; slin[b * SEG + pos] = kl; }
        if (l64 >= s_nkeep[b] && l64 < msort) { sid[b * SEG + l64] = -1; sdd[b * SEG + l64] = FLT_MAX; slin[b * SEG + l64] = 0; }
        if (tid < NB) { s_c[tid][8] += s_nkeep[tid]; s_c[tid][9] += (s_par[tid] >= 0); }
        __syncthreads();
        for (int k = 2; k <= msort; k <<= 1) {
            for (int s = k >> 1; s > 0; s >>= 1) {
                const int ixj = l64 ^ s;
                if (l64 < msort && ixj > l64) {
                    const int i0 = b * SEG + l64, i1 = b * SEG + ixj;
                    const bool asc = ((l64 & k) == 0);
                    const bool need = asc ? lt(sdd[i1], sid[i1], sdd[i0], sid[i0]) : lt(sdd[i0], sid[i0], sdd[i1], sid[i1]);
                    if (need) {
                        float td = sdd[i0]; sdd[i0] = sdd[i1]; sdd[i1] = td;
                        int ti = sid[i0]; sid[i0] = sid[i1]; sid[i1] = ti;
                        int tl = slin[i0]; slin[i0] = slin[i1]; slin[i1] = tl;
                    }
                }
                __syncthreads();
            }
        }
        {
            // merge with this branch's own run length (pow2 >= its kept count), as pack = 1
            // would: the shared msort only sizes the sort, and an extra padding empty
            // (-1, FLT_MAX) would order ahead of a queue entry whose distance is FLT_MAX
            int mb = 2; while (mb < s_nkeep[b]) mb <<= 1;
            const int msort = (mb < SEG) ? mb : SEG;
            const int* A_id = s_id + b * L; const float* A_d = s_d + b * L;
            const int* C_id = sid + b * SEG; const float* C_d = sdd + b * SEG;
            for (int o = l64; o < L; o += SEG) {
                int lo = max(0, o - msort), hi = min(o, L);
                while (lo < hi) {
                    const int i = (lo + hi) >> 1, j = o - i;
                    if (j > 0 && !lt(C_d[j - 1], C_id[j - 1], A_d[i], A_id[i])) lo = i + 1;
                    else hi = i;
                }
                const int i = lo, j = o - i;
                const bool takeA = (j >= msort) || (i < L && lt(A_d[i], A_id[i], C_d[j], C_id[j]));
                const int oo = b * L + o;
                if (takeA) { n_id[oo] = A_id[i]; n_d[oo] = A_d[i]; n_e[oo] = s_e[b * L + i]; n_l[oo] = s_l[b * L + i]; }
                else { n_id[oo] = C_id[j]; n_d[oo] = C_d[j]; n_e[oo] = 0; n_l[oo] = (unsigned char)slin[b * SEG + j]; }
                if (n_id[oo] < 0) { n_d[oo] = FLT_MAX; n_e[oo] = 1; n_l[oo] = 0; }
            }
        }
        __syncthreads();
        for (int i = tid; i < NB * L; i += NT) { s_id[i] = n_id[i]; s_d[i] = n_d[i]; s_e[i] = n_e[i]; s_l[i] = n_l[i]; }
        if (bound && tid < NB && s_par[tid] >= 0 && kr > 0 && n_id[tid * L + kr - 1] >= 0)
            bound_min(bound + q, n_d[tid * L + kr - 1]);
        __syncthreads();
        if (bound && tid == 0) gb_pref = ((volatile float*)bound)[q];
    }

    for (int i = tid; i < NB * L; i += NT) {
        const int f = s_flat[i / L];
        if (f < 0) continue;
        const size_t g = (size_t)f * L + i % L;
        ids[g] = s_id[i]; dist[g] = s_d[i]; expd[g] = s_e[i]; lin[g] = s_l[i];
    }
    __syncthreads();
    if (tid < NB && s_flat[tid] >= 0) {
        int* ctr = counters + (size_t)s_flat[tid] * NCTR;
        ctr[0] = s_expb[tid];
        if (s_exh[tid]) ctr[3] = 1;
        ctr[1] += s_c[tid][1]; ctr[4] += s_c[tid][4]; ctr[5] += s_c[tid][5];
        ctr[8] += s_c[tid][8]; ctr[9] += s_c[tid][9]; ctr[10] += s_c[tid][10];
    }
}

template <int TEAM, typename XT>
__global__ void __launch_bounds__(128) advance2p2_kernel(ADVANCE_PARAMS) { advance2p_body<TEAM, XT, 2>(ADVANCE_ARGS); }
template <int TEAM, typename XT>
__global__ void __launch_bounds__(256) advance2p4_kernel(ADVANCE_PARAMS) { advance2p_body<TEAM, XT, 4>(ADVANCE_ARGS); }

static inline size_t shmem_advance2p(int dim, int L, int cwords, int NB) {
    const int NT = 64 * NB;
    return (size_t)dim * 4 + (size_t)QPLANES * (cwords + 16) * 4
         + (size_t)NB * L * (4 + 4 + 4 + 4 + 1 + 1 + 1 + 1)
         + (size_t)NT * (3 + 7) * 4 + 16;
}

// Shared memory a block needs: the query vector, plus the queue and candidate
// buffers at their actual widths. Must match the carve-up in the kernels.
static inline size_t shmem_init(int dim, int V) {
    int nsort = 2; while (nsort < V && nsort < MAXD) nsort <<= 1;
    return (size_t)dim * sizeof(float) + (size_t)nsort * (4 + 4 + 1);
}
static inline size_t shmem_advance(int dim, int D, int L) {
    int nsort = 2; while (nsort < D && nsort < MAXD) nsort <<= 1;
    return (size_t)dim * sizeof(float)
         + (size_t)L * (4 + 4 + 1 + 1 + 4 + 4 + 1 + 1)   // s_* and n_*
         + (size_t)nsort * (4 + 4 + 1);                  // c_*
}
static inline size_t shmem_advance2(int dim, int D, int L, int cwords) {
    int nsort = 2; while (nsort < D && nsort < MAXD) nsort <<= 1;
    return shmem_advance(dim, D, L) + 16                 // alignment
         + (size_t)nsort * ((PIPE & 8) ? 8 : 6) * 4      // k_* (+ k_al, padded)
         + (size_t)QPLANES * (cwords + 16) * 4;          // query bit-planes
}

#define DISPATCH_T(T, TEAMVAR, KERNEL, GRID, SHMEM, STREAM, XPTR, ...)                 \
    do {                                                                               \
        switch (TEAMVAR) {                                                             \
            case 4:  KERNEL<4,  T><<<GRID, BLOCK, SHMEM, STREAM>>>(XPTR, __VA_ARGS__); break; \
            case 8:  KERNEL<8,  T><<<GRID, BLOCK, SHMEM, STREAM>>>(XPTR, __VA_ARGS__); break; \
            case 16: KERNEL<16, T><<<GRID, BLOCK, SHMEM, STREAM>>>(XPTR, __VA_ARGS__); break; \
            case 32: KERNEL<32, T><<<GRID, BLOCK, SHMEM, STREAM>>>(XPTR, __VA_ARGS__); break; \
            default: TORCH_CHECK(false, "team_size must be 4, 8, 16 or 32");           \
        }                                                                              \
    } while (0)

// X may be fp32 or fp16; everything else is identical and the result differs
// only by the rounding of the stored vectors.
#define DISPATCH_TEAM(TEAMVAR, KERNEL, GRID, SHMEM, STREAM, X, ...)                    \
    do {                                                                               \
        if ((X).scalar_type() == torch::kFloat32)                                      \
            DISPATCH_T(float, TEAMVAR, KERNEL, GRID, SHMEM, STREAM,                    \
                       (X).data_ptr<float>(), __VA_ARGS__);                            \
        else                                                                           \
            DISPATCH_T(__half, TEAMVAR, KERNEL, GRID, SHMEM, STREAM,                   \
                       (__half*)(X).data_ptr<at::Half>(), __VA_ARGS__);                \
    } while (0)

static void check_common(const torch::Tensor& X, const torch::Tensor& Qv,
                         const torch::Tensor& ids, const torch::Tensor& dist,
                         const torch::Tensor& expd, const torch::Tensor& visited,
                         const torch::Tensor& counters) {
    TORCH_CHECK(X.is_cuda() && X.is_contiguous() &&
                (X.scalar_type() == torch::kFloat32 || X.scalar_type() == torch::kHalf),
                "X: contiguous cuda float32 or float16");
    TORCH_CHECK(Qv.is_cuda() && Qv.scalar_type() == torch::kFloat32 && Qv.is_contiguous(), "Q: contiguous cuda float32");
    TORCH_CHECK(ids.scalar_type() == torch::kInt32 && ids.is_contiguous(), "ids: contiguous int32");
    TORCH_CHECK(dist.scalar_type() == torch::kFloat32 && dist.is_contiguous(), "dist: contiguous float32");
    TORCH_CHECK(expd.scalar_type() == torch::kUInt8 && expd.is_contiguous(), "expanded: contiguous uint8");
    TORCH_CHECK(visited.scalar_type() == torch::kInt32 && visited.is_contiguous(), "visited: contiguous int32");
    TORCH_CHECK(counters.scalar_type() == torch::kInt32 && counters.is_contiguous(), "counters: contiguous int32");
}

void init_states(torch::Tensor X, torch::Tensor Qv, torch::Tensor seeds,
                 torch::Tensor ids, torch::Tensor dist, torch::Tensor expd,
                 torch::Tensor lin, torch::Tensor visited, torch::Tensor counters,
                 int64_t metric, int64_t team_size,
                 torch::Tensor cache_id, torch::Tensor cache_d, torch::Tensor bound) {
    check_common(X, Qv, ids, dist, expd, visited, counters);
    TORCH_CHECK(lin.scalar_type() == torch::kUInt8 && lin.is_contiguous(), "lineage: contiguous uint8");
    const int dim = X.size(1), J = ids.size(1), L = ids.size(2), H = visited.size(2);
    const int V = seeds.dim() == 3 ? (int)seeds.size(2) : 1;
    TORCH_CHECK(V <= MAXD, "seeds per branch exceed MAXD (the init sort buffer)");
    TORCH_CHECK(V <= 256, "seeds per branch exceed 256 (lineage is a uint8)");
    TORCH_CHECK(L <= MAXL, "L exceeds MAXL");
    TORCH_CHECK((H & (H - 1)) == 0, "visited table size must be a power of two");
    TORCH_CHECK(counters.size(2) == NCTR, "counters last dim must be NCTR");
    const int Hc = (cache_id.numel() > 0) ? (int)cache_id.size(1) : 0;
    const size_t shm = shmem_init(dim, V);
    TORCH_CHECK(shm <= 48u * 1024u, "init needs ", shm, " B of shared memory; the "
                "per-block default is 48 KB. Lower L or the dimension.");
    // The query index is grid.y, and CUDA caps y at 65535. Without this the
    // launch fails with "invalid configuration argument", which says nothing
    // about which limit was hit.
    TORCH_CHECK(ids.size(0) <= 65535,
                "batch of ", ids.size(0), " queries exceeds the 65535 the grid's "
                "y dimension allows; split the batch");
    dim3 grid(J, ids.size(0));
    auto stream = at::cuda::getCurrentCUDAStream();
    DISPATCH_TEAM(team_size, init_kernel, grid, shm, stream,
                  X, Qv.data_ptr<float>(), seeds.data_ptr<int>(),
                  ids.data_ptr<int>(), dist.data_ptr<float>(), expd.data_ptr<unsigned char>(),
                  lin.data_ptr<unsigned char>(), visited.data_ptr<int>(), counters.data_ptr<int>(),
                  dim, J, V, L, H, (int)metric,
                  Hc ? cache_id.data_ptr<int>() : nullptr,
                  Hc ? cache_d.data_ptr<float>() : nullptr, Hc,
                  bound.numel() ? bound.data_ptr<float>() : nullptr);
    C10_CUDA_CHECK(cudaGetLastError());
}

void advance(torch::Tensor X, torch::Tensor G, torch::Tensor Qv,
             torch::Tensor ids, torch::Tensor dist, torch::Tensor expd,
             torch::Tensor lin, torch::Tensor visited, torch::Tensor counters,
             int64_t metric, int64_t team_size, int64_t delta, int64_t max_expansions,
             int64_t policy, int64_t V_in, double stop_eps, int64_t kstop,
             torch::Tensor cache_id, torch::Tensor cache_d, torch::Tensor bound,
             int64_t exclusive, int64_t stall_patience, double crowd_frac,
             torch::Tensor active, torch::Tensor codes, torch::Tensor alpha,
             torch::Tensor cmu, double code_margin, int64_t two_phase, double code_init,
             int64_t occ_mode, int64_t pack) {
    check_common(X, Qv, ids, dist, expd, visited, counters);
    TORCH_CHECK(lin.scalar_type() == torch::kUInt8 && lin.is_contiguous(), "lineage: contiguous uint8");
    TORCH_CHECK(G.is_cuda() && G.scalar_type() == torch::kInt32 && G.is_contiguous(), "G: contiguous cuda int32");
    const int dim = X.size(1), D = G.size(1);
    const int J = ids.size(1), L = ids.size(2), H = visited.size(2);
    TORCH_CHECK(D <= MAXD, "graph degree exceeds MAXD");
    TORCH_CHECK(V_in <= 256, "lineage count exceeds 256 (lineage is a uint8)");
    TORCH_CHECK(L <= MAXL, "L exceeds MAXL");
    TORCH_CHECK((H & (H - 1)) == 0, "visited table size must be a power of two");
    const int Hc = (cache_id.numel() > 0) ? (int)cache_id.size(1) : 0;
    if (Hc) {
        TORCH_CHECK(cache_id.scalar_type() == torch::kInt32 && cache_id.is_contiguous() &&
                    cache_d.scalar_type() == torch::kFloat32 && cache_d.is_contiguous(),
                    "cache: contiguous int32 / float32");
        TORCH_CHECK((Hc & (Hc - 1)) == 0, "cache size must be a power of two");
    }
    const int cw_for_shm = codes.numel() ? (int)codes.size(1) : 0;
    const size_t shm = two_phase ? shmem_advance2(dim, D, L, cw_for_shm) : shmem_advance(dim, D, L);
    TORCH_CHECK(shm <= 48u * 1024u, "advance needs ", shm, " B of shared memory; the "
                "per-block default is 48 KB. Lower L or the dimension.");
    TORCH_CHECK(!two_phase || D <= BLOCK, "two-phase probes one neighbour per thread");
    const int nact = (int)active.numel();
    if (nact) {
        TORCH_CHECK(active.scalar_type() == torch::kInt32 && active.is_contiguous(),
                    "active: contiguous int32");
    }
    int ncode = 0;
    if (codes.numel()) {
        TORCH_CHECK(metric == METRIC_IP, "the sign-code filter is written for the "
                    "normalised inner-product corpora; an unnormalised L2 corpus "
                    "needs int8 codes and a stored squared norm");
        TORCH_CHECK(codes.is_cuda() && codes.scalar_type() == torch::kInt32 &&
                    codes.is_contiguous(), "codes: contiguous cuda int32");
        TORCH_CHECK(alpha.numel() == codes.size(0) && cmu.numel() == dim,
                    "codes, alpha and mu must agree with the corpus");
        ncode = (int)codes.size(1);
        TORCH_CHECK(ncode * 32 >= dim, "code words do not cover the dimension");
        TORCH_CHECK(!two_phase || ncode % 16 == 0,
                    "the Tensor Core estimator needs code words in multiples of 16 (d % 512 == 0)");
    }
    dim3 grid = nact ? dim3(nact, 1) : dim3(J, ids.size(0));
    auto stream = at::cuda::getCurrentCUDAStream();
#define ADV_LAUNCH_ARGS \
                      G.data_ptr<int>(), Qv.data_ptr<float>(), \
                      ids.data_ptr<int>(), dist.data_ptr<float>(), expd.data_ptr<unsigned char>(), \
                      lin.data_ptr<unsigned char>(), visited.data_ptr<int>(), counters.data_ptr<int>(), \
                      dim, D, J, L, H, (int)metric, (int)delta, (int)max_expansions, \
                      (int)policy, (int)V_in, (float)stop_eps, (int)kstop, \
                      Hc ? cache_id.data_ptr<int>() : nullptr, \
                      Hc ? cache_d.data_ptr<float>() : nullptr, Hc, \
                      bound.numel() ? bound.data_ptr<float>() : nullptr, (int)exclusive, \
                      (int)stall_patience, (float)crowd_frac, \
                      nact ? active.data_ptr<int>() : nullptr, \
                      ncode ? codes.data_ptr<int>() : nullptr, \
                      ncode ? alpha.data_ptr<float>() : nullptr, \
                      ncode ? cmu.data_ptr<float>() : nullptr, \
                      ncode, (float)code_margin, (float)code_init
    if (pack > 1) {                       // V-pack: `pack` branches of one query per CTA
        TORCH_CHECK(pack == 2 || pack == 4, "pack must be 1, 2 or 4");
        TORCH_CHECK(two_phase && ncode, "pack needs the two-phase path and codes");
        TORCH_CHECK(D <= 64, "pack needs D <= 64 (64 threads, one per neighbour, per branch)");
        TORCH_CHECK(policy == POLICY_BEST && stall_patience == 0 && crowd_frac <= 0.0 && code_init < 0.0,
                    "pack supports POLICY_BEST without stall_patience, crowd_frac or cinit");
        TORCH_CHECK(dim % 4 == 0, "pack needs dim % 4 == 0");
        TORCH_CHECK(!nact || nact % pack == 0, "pack: active must be a pair list (pack entries per CTA)");
        const size_t shp = shmem_advance2p(dim, L, ncode, (int)pack);
        TORCH_CHECK(shp <= 48u * 1024u, "pack needs ", shp, " B of shared memory; lower L or pack");
        const dim3 gp = nact ? dim3(nact / pack, 1) : dim3((J + pack - 1) / pack, ids.size(0));
#define PACK_LAUNCH(KER, NT_, T, XP) \
        switch (team_size) { \
            case 4:  KER<4,  T><<<gp, NT_, shp, stream>>>(XP, ADV_LAUNCH_ARGS); break; \
            case 8:  KER<8,  T><<<gp, NT_, shp, stream>>>(XP, ADV_LAUNCH_ARGS); break; \
            case 16: KER<16, T><<<gp, NT_, shp, stream>>>(XP, ADV_LAUNCH_ARGS); break; \
            case 32: KER<32, T><<<gp, NT_, shp, stream>>>(XP, ADV_LAUNCH_ARGS); break; \
            default: TORCH_CHECK(false, "team_size must be 4, 8, 16 or 32"); }
        if (X.scalar_type() == torch::kFloat32) {
            if (pack == 2) { PACK_LAUNCH(advance2p2_kernel, 128, float, X.data_ptr<float>()); }
            else           { PACK_LAUNCH(advance2p4_kernel, 256, float, X.data_ptr<float>()); }
        } else {
            if (pack == 2) { PACK_LAUNCH(advance2p2_kernel, 128, __half, (__half*)X.data_ptr<at::Half>()); }
            else           { PACK_LAUNCH(advance2p4_kernel, 256, __half, (__half*)X.data_ptr<at::Half>()); }
        }
#undef PACK_LAUNCH
        C10_CUDA_CHECK(cudaGetLastError());
        return;
    }
    static int nsm = 0;
    if (!nsm) { int dev; cudaGetDevice(&dev); cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, dev); }
    const long long nblocks = (long long)grid.x * grid.y;
    // occ_mode: -1 auto (large grid and dim <= OCC_MAXDIM), 0 never, 1 always
    const bool occ = ADV2_MINB > 0 && (occ_mode > 0 ||
                     (occ_mode < 0 && nblocks > (long long)OCC_GRID * nsm && dim <= OCC_MAXDIM));
    if (two_phase && occ) {
        DISPATCH_TEAM(team_size, advance2o_kernel, grid, shm, stream, X, ADV_LAUNCH_ARGS);
    } else if (two_phase) {
        DISPATCH_TEAM(team_size, advance2_kernel, grid, shm, stream, X, ADV_LAUNCH_ARGS);
    } else {
        DISPATCH_TEAM(team_size, advance_kernel, grid, shm, stream, X, ADV_LAUNCH_ARGS);
    }
#undef ADV_LAUNCH_ARGS
    C10_CUDA_CHECK(cudaGetLastError());
}


// ---------------------------------------------------------------------------
// Merging the branches of one query into its answer.
//
// The Python path did this in six tensor operations -- argsort by id, gather,
// a shifted comparison for duplicates, masked_fill, topk, gather -- which at
// batch one cost a fifth of the whole search, because each is a launch over a
// few hundred elements. One block per query does it in one.
//
// Duplicates arise because branches share a distance table: a node two branches
// both hold was scored once, so its copies carry the same distance, and
// dropping all but one of them is a dedup and not a choice.

#define MERGE_BLOCK 256

__device__ __forceinline__ bool merge_less(float da, int ia, float db, int ib) {
    // (distance, id) order, so copies of one id land adjacent
    return (da < db) || (da == db && ia < ib);
}

__global__ void merge_branches_kernel(
        const int* __restrict__ bids,     // (Q, V, kk)
        const float* __restrict__ bdist,
        int* __restrict__ out_ids,        // (Q, k)
        float* __restrict__ out_dist,
        int V, int kk, int k, int padded) {
    extern __shared__ char smem_merge[];
    float* sd = reinterpret_cast<float*>(smem_merge);
    int*   si = reinterpret_cast<int*>(sd + padded);

    const int q = blockIdx.x;
    const int n = V * kk;
    const int base = q * n;

    for (int i = threadIdx.x; i < padded; i += MERGE_BLOCK) {
        bool real = i < n;
        int id = real ? bids[base + i] : -1;
        float d = (real && id >= 0) ? bdist[base + i] : INFINITY;
        si[i] = (id >= 0) ? id : INT_MAX;   // INT_MAX so invalids sort last
        sd[i] = d;
    }
    __syncthreads();

    // bitonic sort over the padded power of two
    for (int size = 2; size <= padded; size <<= 1) {
        for (int stride = size >> 1; stride > 0; stride >>= 1) {
            for (int i = threadIdx.x; i < padded; i += MERGE_BLOCK) {
                int j = i ^ stride;
                if (j > i) {
                    bool up = ((i & size) == 0);
                    bool lt = merge_less(sd[i], si[i], sd[j], si[j]);
                    if (up != lt) {
                        float td = sd[i]; sd[i] = sd[j]; sd[j] = td;
                        int   ti = si[i]; si[i] = si[j]; si[j] = ti;
                    }
                }
            }
            __syncthreads();
        }
    }

    // a run of equal ids is now contiguous; keep its first element only
    if (threadIdx.x == 0) {
        int w = 0;
        for (int i = 0; i < n && w < k; ++i) {
            if (si[i] == INT_MAX) break;               // nothing valid left
            if (i > 0 && si[i] == si[i - 1]) continue; // a copy of the previous
            out_ids[q * k + w] = si[i];
            out_dist[q * k + w] = sd[i];
            ++w;
        }
        for (; w < k; ++w) {
            out_ids[q * k + w] = -1;
            out_dist[q * k + w] = INFINITY;
        }
    }
}

static inline int next_pow2_int(int x) {
    int p = 1; while (p < x) p <<= 1; return p;
}

std::vector<at::Tensor> merge_branches(at::Tensor bids, at::Tensor bdist, int64_t k) {
    TORCH_CHECK(bids.is_cuda() && bdist.is_cuda(), "merge inputs must be on the GPU");
    TORCH_CHECK(bids.dim() == 3 && bdist.sizes() == bids.sizes(),
                "expected (Q, V, kk) for both ids and distances");
    TORCH_CHECK(bids.scalar_type() == at::kInt, "ids must be int32");
    TORCH_CHECK(bdist.scalar_type() == at::kFloat, "distances must be float32");
    bids = bids.contiguous(); bdist = bdist.contiguous();
    const int Q = (int)bids.size(0), V = (int)bids.size(1), kk = (int)bids.size(2);
    const int n = V * kk, padded = next_pow2_int(n);
    TORCH_CHECK(k > 0 && k <= n, "k must be in 1..V*kk");
    const size_t shm = (size_t)padded * (sizeof(float) + sizeof(int));
    TORCH_CHECK(shm <= 48u * 1024u, "merge needs ", shm, " B of shared memory for ",
                n, " candidates; lower V or the per-branch k");

    auto oi = at::empty({Q, (int64_t)k}, bids.options());
    auto od = at::empty({Q, (int64_t)k}, bdist.options());
    auto stream = at::cuda::getCurrentCUDAStream();
    merge_branches_kernel<<<Q, MERGE_BLOCK, shm, stream>>>(
        bids.data_ptr<int>(), bdist.data_ptr<float>(),
        oi.data_ptr<int>(), od.data_ptr<float>(), V, kk, (int)k, padded);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {oi, od};
}


static void set_code_engine(int64_t e) {
    const int v = (int)e;
    C10_CUDA_CHECK(cudaMemcpyToSymbol(d_code_engine, &v, sizeof(int)));
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, mod) {
    mod.def("init_states", &init_states, "initialise per-branch search states");
    mod.def("advance",     &advance,     "advance each branch by delta expansions");
    mod.def("set_code_engine", &set_code_engine, "two-phase code estimate: 0 = binary MMA where available, 1 = CUDA-core popc");
    mod.def("merge_branches", &merge_branches,
            "dedup by id and take the k nearest, one block per query");
}
