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
#include <vector>
#include <map>
#include <tuple>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_fp16.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <float.h>
#include <type_traits>

#define BLOCK   128
#define MAXL    512   // L, the queue width, may not exceed this
#define MAXD    128   // D, the graph out-degree, may not exceed this (== BLOCK)
#define NCTR   11     // [0] expansions, [1] distance evals, [2] hash failures,
                      // [3] exhausted, [4] cache hits, [5] cache slots claimed,
                      // [6] stopped because the k-th best stopped moving,
                      // [7] lineages retired for expanding into covered ground (and
                      //     duplicates kept out of a list),
                      // [8] candidates that beat the queue's worst (effective
                      //     fan-out: how much of an adjacency list can matter),
                      // [9] expansions those were counted over,
                      // [10] claim-table lookups
#define CPROBE  32    // bounded probe into the shared cache; a miss just recomputes

// Test-only event log (`SWANN_TRACE=1` builds a separate extension with
// -DSWANN_TRACE; engine.trace_*). Every seed evaluation, neighbour evaluation,
// cached read, refusal, expansion and failed claim probe of every branch is
// appended to a device buffer, so a test can rebuild each branch's list on the
// CPU from what the branch was actually offered. Without the flag every TRACE_*
// below expands to nothing and the kernels are the released ones.
#ifdef SWANN_TRACE
enum { TR_SEED = 0, TR_EVAL = 1, TR_READ = 2, TR_REFUSE = 3, TR_EXPAND = 4, TR_XREFUSE = 5,
       TR_PFAIL = 6, TR_SEEDCLAIM = 7, TR_DUPLIST = 8 };
__device__ int* g_trace = nullptr;               // [cap, 8] int32 records
__device__ unsigned* g_trace_n = nullptr;        // records written (may exceed cap: overflow)
__device__ int g_trace_cap = 0;
__device__ __noinline__ void trace_ev(int kind, int q, int j, int v, float d, int step, int aux) {
    int* b = g_trace;
    if (b == nullptr) return;
    const unsigned i = atomicAdd(g_trace_n, 1u);
    if (i >= (unsigned)g_trace_cap) return;
    int* r = b + (size_t)i * 8;
    r[0] = kind; r[1] = q; r[2] = j; r[3] = v; r[4] = __float_as_int(d); r[5] = step; r[6] = aux; r[7] = 0;
}
#define TRACE_EV(kind, v, d, step, aux) trace_ev((kind), q, j, (v), (d), (step), (aux))
#define TRACE_PARAMS , int q, int j
#define TRACE_ARGS , q, j
#else
#define TRACE_EV(kind, v, d, step, aux) ((void)0)
#define TRACE_PARAMS
#define TRACE_ARGS
#endif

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
//
// Claim modes (`exclusive`). 1 = claims at EVALUATION (the paper's default for
// whole-set batches): a branch claims a neighbour in the per-query table when it
// starts to evaluate it, so every node is evaluated at most once per query and
// only its owner keeps it; the table is probed for every neighbour of every
// expansion. 2 = claims at EXPANSION (the paper's choice at batches of 1 and
// 10): evaluations are not shared (each branch keeps its own visited table and
// computes its own distances), and a branch claims a node only when it selects
// it for expansion, skipping nodes another branch has already claimed -- one
// table lookup per expansion instead of one per neighbour.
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
// instead of mining a region that cannot contribute. Quantized distances can be
// negative, so a non-negative value takes an integer atomicMin and a negative
// one an unsigned atomicMax, which together order floats of either sign.
__device__ __forceinline__ void bound_min(float* bound, float v) {
    if (v >= 0.f) atomicMin((int*)bound, __float_as_int(v));
    else          atomicMax((unsigned int*)bound, __float_as_uint(v));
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
// A fourth storage width: two signed 4-bit values per byte, with a per-vector
// scale carried alongside. 16 bytes is then 32 values, so one lane's load covers
// four times what fp32 does. The query stays fp32 and the accumulation stays
// fp32 -- only the stored side is narrow (asymmetric scoring) -- and the corpus is
// rotated offline so a per-vector scale is not set by one outlier coordinate.
//
// The width is chosen for the hardware and not for the error. A nibble is two
// per byte and 32 per 16-byte load; 3 bits would save a further 25% and needs a
// shift-and-mask chain, and 7 bits saves 12.5% against a byte and needs the same
// chain. What the error costs is recovered by rescoring the queue (rerank).
struct nib4 { unsigned char b; };      // two 4-bit values a byte
struct nib2 { unsigned char b; };      // four 2-bit values a byte
// 1-bit format: one sign bit per dimension, uncentred, so the score is
// sc * <q, sign(x)> and the whole corpus costs d/8 bytes a vector. A set bit
// is +1 and a clear one -1; decoding is one XOR into the fp32 sign bit.
struct nib1 { unsigned char b; };      // eight 1-bit signs a byte
// One byte a value, offset-binary (q + 128). Read on the Tensor Core path by
// int8 MMAs as stored, with no widening; on CUDA cores by unpack_narrow.
struct nib8 { unsigned char b; };

template <typename T> struct Vec;
template <> struct Vec<float>  { static const int N = 4; };
template <> struct Vec<__half> { static const int N = 8; };
// Values per lane load. Both narrow types read one 32-bit word, which is 8
// values at 4 bits and 16 at 2. The width is a register decision and was
// measured: nib4 at 32 values a load (16 bytes) ran 29.1 ms where 8 runs 16.6,
// because buf[32] costs the occupancy the bytes were saving.
template <> struct Vec<nib4>   { static const int N = 8; };
template <> struct Vec<nib2>   { static const int N = 16; };
template <> struct Vec<nib1>   { static const int N = 32; };
template <> struct Vec<nib8>   { static const int N = 8; };

// Bits per stored value, and the offset the packing adds so the exponent trick
// below yields a signed value with one subtract.
template <typename T> struct Narrow { static const int BITS = 0, OFF = 0; };
template <> struct Narrow<nib4> { static const int BITS = 4, OFF = 8; };
template <> struct Narrow<nib2> { static const int BITS = 2, OFF = 2; };
template <> struct Narrow<nib1> { static const int BITS = 1, OFF = 0; };
template <> struct Narrow<nib8> { static const int BITS = 8, OFF = 128; };

// Elements per row differ from bytes per row once a value is narrower than a
// byte, so the two pointer steps are named rather than open-coded.
template <typename T>
__device__ __forceinline__ const T* row_ptr(const T* X, size_t v, int dim) {
    return X + v * (size_t)dim;
}
template <>
__device__ __forceinline__ const nib4* row_ptr<nib4>(const nib4* X, size_t v, int dim) {
    return X + v * (size_t)(dim >> 1);
}
template <>
__device__ __forceinline__ const nib2* row_ptr<nib2>(const nib2* X, size_t v, int dim) {
    return X + v * (size_t)(dim >> 2);
}
template <>
__device__ __forceinline__ const nib1* row_ptr<nib1>(const nib1* X, size_t v, int dim) {
    return X + v * (size_t)(dim >> 3);
}
template <typename T>
__device__ __forceinline__ const T* off_ptr(const T* p, int base) { return p + base; }
template <>
__device__ __forceinline__ const nib4* off_ptr<nib4>(const nib4* p, int base) {
    return p + (base >> 1);                    // base is a multiple of 8 here
}
template <>
__device__ __forceinline__ const nib2* off_ptr<nib2>(const nib2* p, int base) {
    return p + (base >> 2);                    // base is a multiple of 16 here
}
template <>
__device__ __forceinline__ const nib1* off_ptr<nib1>(const nib1* p, int base) {
    return p + (base >> 3);                    // base is a multiple of 32 here
}

// One lane's load, split from its unpacking so that team_dist can put several
// loads in flight before it converts any of them: BYTES per load (16 for fp32
// and fp16, Vec<T>::N * BITS / 8 for the narrow formats) held as 32-bit words.
// A 16-byte load is one uint4; narrower ones are read a word at a time, as
// before the split.
template <typename T> struct RawBytes { static const int N = 16; };
template <> struct RawBytes<nib4> { static const int N = 4; };
template <> struct RawBytes<nib2> { static const int N = 4; };
template <> struct RawBytes<nib1> { static const int N = 4; };
template <> struct RawBytes<nib8> { static const int N = 8; };
template <typename T> struct Raw { unsigned w[RawBytes<T>::N / 4]; };

template <typename T>
__device__ __forceinline__ Raw<T> load_raw(const T* p) {
    Raw<T> r;
    if constexpr (RawBytes<T>::N == 16) {
        const uint4 v = *reinterpret_cast<const uint4*>(p);
        r.w[0] = v.x; r.w[1] = v.y; r.w[2] = v.z; r.w[3] = v.w;
    } else {
        const unsigned* u = reinterpret_cast<const unsigned*>(p);
        #pragma unroll
        for (int j = 0; j < RawBytes<T>::N / 4; ++j) r.w[j] = u[j];
    }
    return r;
}

template <typename T>
__device__ __forceinline__ void unpack_vec(const Raw<T>& r, float* out);

template <>
__device__ __forceinline__ void unpack_vec<float>(const Raw<float>& r, float* out) {
    #pragma unroll
    for (int i = 0; i < 4; ++i) out[i] = __uint_as_float(r.w[i]);
}

template <>
__device__ __forceinline__ void unpack_vec<__half>(const Raw<__half>& r, float* out) {
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&r.w[i]));
        out[2 * i] = f.x; out[2 * i + 1] = f.y;
    }
}

// Unpacking is the whole cost of a narrow vector, so it is done with the
// exponent trick rather than with integer arithmetic and a conversion. The fp32
// bit pattern 0x4B400000 is 12582912.0 = 1.5 * 2^23, the value at which the
// mantissa's last bits are the integers: OR a nibble into it and the float
// reads 12582912 + n. One subtract of (12582912 + 8) then gives n - 8, which is
// the signed value, with no sign-extend and no int-to-float unit.
//
// Four instructions a value instead of about fifteen. Measured on MS MARCO at
// eps=0.11, the straightforward version ran 29.6 ms against fp16's 26.2 -- the
// bytes were a quarter and the arithmetic was not -- which is the same trap the
// sign-code filter fell into.
// The straightforward version -- shift, mask, sign-extend, convert -- ran 4-bit
// at 29.6 ms against fp16's 26.1: a quarter of the bytes and none of the
// arithmetic, which is the trap the sign-code filter fell into as well.
//
// NIB_MAGIC_F is 1.5 * 2^23 exactly; `unpack_narrow` adds Narrow<T>::OFF to it to
// get the bias it subtracts. Defining it with the offset already folded in and
// then adding OFF again maps 7 to -1 and -8 to 0 -- a kernel that runs clean and
// returns recall 0 -- so the offset belongs at the one place that knows T.
#define NIB_MAGIC_U 0x4B400000u
#define NIB_MAGIC_F 12582912.0f

template <typename T>
__device__ __forceinline__ void unpack_narrow(const Raw<T>& r, float* out) {
    constexpr int B = Narrow<T>::BITS;
    constexpr int PER = 32 / B;
    constexpr int W = RawBytes<T>::N / 4;
    constexpr unsigned MASK = (1u << B) - 1u;
    const float bias = NIB_MAGIC_F + (float)Narrow<T>::OFF;
    #pragma unroll
    for (int j = 0; j < W; ++j) {
        const unsigned w = r.w[j];
        #pragma unroll
        for (int i = 0; i < PER; ++i)
            out[j * PER + i] = __int_as_float(NIB_MAGIC_U | ((w >> (B * i)) & MASK)) - bias;
    }
}

template <>
__device__ __forceinline__ void unpack_vec<nib4>(const Raw<nib4>& r, float* out) {
    unpack_narrow<nib4>(r, out);
}

template <>
__device__ __forceinline__ void unpack_vec<nib2>(const Raw<nib2>& r, float* out) {
    unpack_narrow<nib2>(r, out);
}

template <>
__device__ __forceinline__ void unpack_vec<nib8>(const Raw<nib8>& r, float* out) {
    unpack_narrow<nib8>(r, out);
}

// -1.0f is 0xBF800000; XOR-ing bit i into the sign position flips it to +1.0f
// when the bit is set. Two integer ops a value, no conversion.
template <>
__device__ __forceinline__ void unpack_vec<nib1>(const Raw<nib1>& r, float* out) {
    const unsigned w = r.w[0];
    #pragma unroll
    for (int i = 0; i < 32; ++i)
        out[i] = __uint_as_float(0xBF800000u ^ (((w >> i) & 1u) << 31));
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
// A slot carries the generation that wrote it, so a table from an earlier search
// reads as empty without being written over. Clearing a per-query table costs
// 8 bytes a slot -- 8.4 GB a batch at V = 128 -- and this pays one compare per
// probe instead. Keys are node ids and use the low 24 bits; the generation runs
// 1..127, the caller clears once when it wraps, and a zeroed table (generation
// 0) is always stale.
//
// Not clearing the table removes the sentinel that used to make the race benign,
// so the slot carries its own ready bit. A cleared table held FLT_MAX in every
// distance, so a reader that arrived between a claim and the claimer's store
// read FLT_MAX and computed the distance itself; an uncleared table holds *an
// earlier search's distance* there, and that reader took it. Measured, that cost
// recall 0.9728 -> 0.7296 at V = 32 with claiming off, and it is what
// `test_shared_cache_is_free_of_consequence` was reporting.
//
// So a claim publishes in two steps. The claimer takes the slot with CRESV set,
// writes the distance, fences, and only then clears CRESV; a reader trusts the
// distance only when CRESV is clear, and the fence is what makes that safe. A
// reader that finds CRESV set learns that another branch owns the node without
// learning its distance, which is all exclusive mode needs and is a miss
// otherwise.
#define CKEY_BITS 24
#define CKEY_MASK ((1 << CKEY_BITS) - 1)
#define CEPOCH_MASK 0x7F                  // generation: 7 bits, 1..127
#define CRESV       (1 << 31)             // claimed, distance not yet written

// *state: 1 = this call claimed the slot and must compute, store and publish;
//         0 = the slot is ready and its distance may be read;
//         2 = another branch has claimed it and has not published yet.
static const int CACHE_MINE = 1, CACHE_READY = 0, CACHE_RESERVED = 2;

__device__ __forceinline__ int cache_slot(int* table, int H, int key, int epoch,
                                          int* state) {
    unsigned mask = (unsigned)(H - 1);
    unsigned pos = (2654435761u * (unsigned)key) & mask;
    const int ready = ((epoch & CEPOCH_MASK) << CKEY_BITS) | (key + 1);
    const int resv  = ready | CRESV;
    for (int probe = 0; probe < CPROBE; ++probe) {
        int cur = ((volatile int*)table)[pos];
        if (cur == ready) { *state = CACHE_READY;    return (int)pos; }
        if (cur == resv)  { *state = CACHE_RESERVED; return (int)pos; }
        if ((((unsigned)cur >> CKEY_BITS) & CEPOCH_MASK) != (unsigned)(epoch & CEPOCH_MASK)) {
            int old = atomicCAS(&table[pos], cur, resv);         // stale: take it
            if (old == cur)   { *state = CACHE_MINE;     return (int)pos; }
            if (old == ready) { *state = CACHE_READY;    return (int)pos; }
            if (old == resv)  { *state = CACHE_RESERVED; return (int)pos; }
        }
        pos = (pos + 1) & mask;
    }
    return -1;                       // give up and compute it; never a failure
}

// Order matters and is the whole point: the distance has to be visible before
// the key says it is there.
__device__ __forceinline__ void cache_publish(int* table, float* dist, int pos,
                                              int key, int epoch, float d) {
    ((volatile float*)dist)[pos] = d;
    __threadfence();
    ((volatile int*)table)[pos] = ((epoch & CEPOCH_MASK) << CKEY_BITS) | (key + 1);
}

// Duplicate-safe lists. With the visited table elided (H == 1), a node can reach
// a branch's list twice only if it was queued without a successful claim (the
// claim-table probe ran out of room). Such a candidate is checked against the
// list before it is kept; a claimed node is new to every list, so the scan is
// rare. Kept out of line so it does not change the expansion loop's registers.
__device__ __noinline__ bool in_list(const int* s_id, int L, int kv) {
    for (int i = 0; i < L; ++i) if (s_id[i] == kv) return true;
    return false;
}
// A branch claims its seeds (its unexpanded list entries before the first
// expansion) in claims-at-evaluation mode, so that no other branch evaluates
// and keeps them a second time.
__device__ __noinline__ void claim_seeds(const int* s_id, const float* s_d, const unsigned char* s_e, int L,
                                         int* cid, float* cdd, int Hc, int epoch, int tid, int* ctr
                                         TRACE_PARAMS) {
    for (int i = tid; i < L; i += BLOCK) {
        if (s_id[i] >= 0 && s_e[i] == 0) {
            int cst = CACHE_MINE;
            const int pos = cache_slot(cid, Hc, s_id[i], epoch, &cst);
            atomicAdd(&ctr[10], 1);
            TRACE_EV(pos >= 0 ? TR_SEEDCLAIM : TR_PFAIL, s_id[i], s_d[i], 0, pos >= 0 ? cst : -1);
            if (pos >= 0 && cst == CACHE_MINE) cache_publish(cid, cdd, pos, s_id[i], epoch, s_d[i]);
        }
    }
}

// r4: the probe loops of cache_slot / hash_insert from probe `p0` at `pos`, so a
// caller can issue the first probe of both tables at once and hand the rest here.
__device__ __forceinline__ int cache_slot_from(int* table, int H, int key, int epoch,
                                               int* state, unsigned pos, int p0) {
    const unsigned mask = (unsigned)(H - 1);
    const int ready = ((epoch & CEPOCH_MASK) << CKEY_BITS) | (key + 1);
    const int resv  = ready | CRESV;
    for (int probe = p0; probe < CPROBE; ++probe) {
        int cur = ((volatile int*)table)[pos];
        if (cur == ready) { *state = CACHE_READY;    return (int)pos; }
        if (cur == resv)  { *state = CACHE_RESERVED; return (int)pos; }
        if ((((unsigned)cur >> CKEY_BITS) & CEPOCH_MASK) != (unsigned)(epoch & CEPOCH_MASK)) {
            int old = atomicCAS(&table[pos], cur, resv);
            if (old == cur)   { *state = CACHE_MINE;     return (int)pos; }
            if (old == ready) { *state = CACHE_READY;    return (int)pos; }
            if (old == resv)  { *state = CACHE_RESERVED; return (int)pos; }
        }
        pos = (pos + 1) & mask;
    }
    return -1;
}
__device__ __forceinline__ int hash_insert_from(int* table, int H, int key, int* fail,
                                                unsigned pos, int p0) {
    const unsigned mask = (unsigned)(H - 1);
    for (int probe = p0; probe < H; ++probe) {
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

// The shared copy of the query. At d >= 1536 shared memory is what caps
// residency and the query is 70-86% of it, so its *copy* is the lever there --
// not the query itself, which stays fp32 in the asymmetric scheme and is what
// the stored side is scored against.
// Narrow stored formats take an fp16 copy; fp32 and fp16 keep an fp32 one, so
// the float path stays bit-for-bit equal to the CPU reference and the tests
// that assert that keep working. The query itself is fp32 in every case -- this
// is the *copy* the block scores against, and at 4 bits the stored side's error
// is two orders of magnitude larger than what fp16 adds here.
template <typename XT> struct QShared { typedef float  T; };
template <> struct QShared<nib4>      { typedef __half T; };
template <> struct QShared<nib8>      { typedef __half T; };
template <> struct QShared<nib2>      { typedef __half T; };
template <> struct QShared<nib1>      { typedef __half T; };
__device__ __forceinline__ float qval(float v)  { return v; }
__device__ __forceinline__ float qval(__half v) { return __half2float(v); }
__device__ __forceinline__ void  qstore(float*  p, float v) { *p = v; }
__device__ __forceinline__ void  qstore(__half* p, float v) { *p = __float2half(v); }

#ifndef TD_U
#define TD_U 4                      // loads in flight per lane in team_dist (fp32, fp16)
#endif
#ifndef TD_UN
#define TD_UN 4                     // the same for the packed formats
#endif
template <int TEAM, typename XT, typename QT>
__device__ __forceinline__ float team_dist(const QT* __restrict__ q,
                                           const XT* __restrict__ x,
                                           int dim, int metric, int lane, unsigned tmask,
                                           float sc = 1.f) {
    constexpr int V = Vec<XT>::N;
    // Memory-level parallelism: a lane's loads are independent of one another,
    // but a loop that loads and then accumulates keeps only one of them in
    // flight, so a 3072-d fp16 row was 12 dependent round trips a lane -- at
    // small batch, with few blocks resident, nothing else hides them. The main
    // loop issues U loads before it unpacks any and then accumulates them in
    // the order the plain loop would (the same bases, the same i), so every
    // distance is bit for bit what it was. It takes only groups whose U
    // vectors are all whole and in range; the plain loop finishes the rest.
    constexpr int U = Narrow<XT>::BITS ? TD_UN : TD_U;
    constexpr int STEP = TEAM * V;
    float acc = 0.f, buf[V];
    int base = lane * V;
    for (; base + (U - 1) * STEP + V <= dim; base += U * STEP) {
        Raw<XT> r[U];
        #pragma unroll
        for (int u = 0; u < U; ++u) r[u] = load_raw<XT>(off_ptr<XT>(x, base + u * STEP));
        #pragma unroll
        for (int u = 0; u < U; ++u) {
            unpack_vec<XT>(r[u], buf);
            #pragma unroll
            for (int i = 0; i < V; ++i) {
                const float qi = qval(q[base + u * STEP + i]);
                if (metric == METRIC_IP) acc += qi * buf[i];
                else { const float df = qi - sc * buf[i]; acc += df * df; }
            }
        }
    }
    for (; base < dim; base += STEP) {
        unpack_vec<XT>(load_raw<XT>(off_ptr<XT>(x, base)), buf);
        #pragma unroll
        for (int i = 0; i < V; ++i) {
            if (Narrow<XT>::BITS == 0 && base + i >= dim) break;   // nib4 needs d % 32 == 0
            const float qi = qval(q[base + i]);
            if (metric == METRIC_IP) acc += qi * buf[i];
            else { const float df = qi - sc * buf[i]; acc += df * df; }
        }
    }
    for (int off = TEAM / 2; off > 0; off >>= 1)
        acc += __shfl_down_sync(tmask, acc, off, TEAM);
    // `sc` is the stored vector's dequantisation scale and is 1 for fp32 and
    // fp16. For inner product it factors out of the sum, so it is applied once
    // here rather than V times in the loop above; for L2 it cannot and is
    // applied inside, which is why the narrow path is inner-product only.
    return (metric == METRIC_IP) ? (1.f - sc * acc) : acc;  // meaningful in lane 0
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
template <int TEAM, typename QT>
__device__ __forceinline__ float team_code_ip(const QT* __restrict__ q,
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
            if (bits & (1u << b)) acc += qval(q[i]);
        }
    }
    for (int off = TEAM / 2; off > 0; off >>= 1)
        acc += __shfl_down_sync(tmask, acc, off, TEAM);
    // meaningful in lane 0
    return 1.f - (alpha * (2.f * acc - qsum) + qmu);
}

// Sort the first `n` candidate slots by (distance, id); never-filled slots carry
// FLT_MAX / -1 and land at the end. `n` is the smallest power of two covering the
// graph's out-degree rather than MAXD: at D 64 that is 21 compare-exchange
// stages instead of 28, and 21 barriers instead of 28, on every expansion. In a
// wide fan-out -- many shallow branches -- that per-expansion fixed cost is what
// the kernel is actually spending its time on.
// Strided over the block, so the network does not assume one thread per
// element: with fewer threads than candidates each thread takes several
// positions, which is what lets the block size be chosen for occupancy rather
// than for the sort.
__device__ __forceinline__ void bitonic_sort(int* c_id, float* c_d,
                                             unsigned char* c_l, int tid, int n) {
    for (int k = 2; k <= n; k <<= 1) {
        for (int s = k >> 1; s > 0; s >>= 1) {
          for (int i = tid; i < n; i += BLOCK) {
            const int ixj = i ^ s;
            if (ixj > i) {
            const bool asc = ((i & k) == 0);
                const bool need = asc ? lt(c_d[ixj], c_id[ixj], c_d[i], c_id[i])
                                      : lt(c_d[i], c_id[i], c_d[ixj], c_id[ixj]);
                if (need) {
                    float td = c_d[i]; c_d[i] = c_d[ixj]; c_d[ixj] = td;
                    int   ti = c_id[i]; c_id[i] = c_id[ixj]; c_id[ixj] = ti;
                    unsigned char tl = c_l[i]; c_l[i] = c_l[ixj]; c_l[ixj] = tl;
                }
            }
          }
          __syncthreads();
        }
    }
}

// r4: bitonic network of n <= 32 E slots held by one warp, E per lane.
template <int E>
__device__ __forceinline__ void warp_bitonic(int* c_id, float* c_d, unsigned char* c_l, int lane, int n) {
    float d[E]; int id[E]; int l[E];
    #pragma unroll
    for (int r = 0; r < E; ++r) {
        const int i = r * 32 + lane;
        d[r] = FLT_MAX; id[r] = -1; l[r] = 0;
        if (i < n) { d[r] = c_d[i]; id[r] = c_id[i]; l[r] = c_l[i]; }
    }
    for (int k = 2; k <= n; k <<= 1)
        for (int s = k >> 1; s > 0; s >>= 1) {
            if (s >= 32) {
                // register pairs (r, r ^ s/32), indices fixed at compile time
#define R4_CSW(R, R2)                                                                   \
                {                                                                       \
                    const bool asc = ((((R) * 32 + lane) & k) == 0);                    \
                    const bool sw = asc ? lt(d[R2], id[R2], d[R], id[R]) : lt(d[R], id[R], d[R2], id[R2]); \
                    if (sw) {                                                           \
                        float td = d[R]; d[R] = d[R2]; d[R2] = td;                      \
                        int ti = id[R]; id[R] = id[R2]; id[R2] = ti;                    \
                        int tl = l[R]; l[R] = l[R2]; l[R2] = tl;                        \
                    }                                                                   \
                }
                if constexpr (E == 2) { R4_CSW(0, 1) }
                if constexpr (E == 4) {
                    if (s == 32) { R4_CSW(0, 1) R4_CSW(2, 3) }
                    else         { R4_CSW(0, 2) R4_CSW(1, 3) }
                }
#undef R4_CSW
            } else {
                #pragma unroll
                for (int r = 0; r < E; ++r) {
                    const float od = __shfl_xor_sync(0xffffffffu, d[r], s);
                    const int oid = __shfl_xor_sync(0xffffffffu, id[r], s);
                    const int ol = __shfl_xor_sync(0xffffffffu, l[r], s);
                    const int i = r * 32 + lane;
                    const bool wantmin = (((i & k) == 0) == ((i & s) == 0));
                    const bool take = wantmin ? lt(od, oid, d[r], id[r]) : lt(d[r], id[r], od, oid);
                    if (take) { d[r] = od; id[r] = oid; l[r] = ol; }
                }
            }
        }
    #pragma unroll
    for (int r = 0; r < E; ++r) {
        const int i = r * 32 + lane;
        if (i < n) { c_d[i] = d[r]; c_id[i] = id[r]; c_l[i] = (unsigned char)l[r]; }
    }
}

template <int TEAM, typename XT>
__global__ void init_kernel(const XT* __restrict__ X,
                            const float* __restrict__ Qv,
                            const int*   __restrict__ seeds,
                            int* ids, float* dist, unsigned char* expd,
                            unsigned char* lin, int* visited, int* counters,
                            int dim, int J, int V, int L, int H, int metric,
                            int* cache_id, float* cache_d, int Hc, float* bound,
                            int cache_clear, const float* __restrict__ xscale) {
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
    typedef typename QShared<XT>::T QT;
    QT* sq      = (QT*)(c_d + nsort);                // dim queries, QT wide
    unsigned char* c_l = (unsigned char*)(sq + dim);

    const size_t bid = (size_t)q * J + j;
    int*  vis = visited  + bid * H;
    int*  ctr = counters + bid * NCTR;
    int*  qid = ids      + bid * L;
    float* qd = dist     + bid * L;
    unsigned char* qe = expd + bid * L;
    unsigned char* ql = lin  + bid * L;

    for (int t = tid; t < dim; t += BLOCK) qstore(&sq[t], Qv[(size_t)q * dim + t]);
    for (int t = tid; t < H; t += BLOCK) vis[t] = 0;    // H == 1: one word, free
    // The per-query cache and bound belong to the query, not the branch, so the
    // J blocks of one query clear it between them. Doing it here rather than
    // from the host removes two full-tensor fills per search -- 3.6 GB at
    // Q = 3490, V = 128, which was most of the 7.8% spent initialising.
    // Only when the generation wrapped: otherwise the tag in each slot already
    // says the table belongs to an earlier search, and writing it over is the
    // cost this avoids.
    if (Hc > 0 && cache_clear) {
        int* cid0 = cache_id + (size_t)q * Hc;
        for (int t = j * BLOCK + tid; t < Hc; t += J * BLOCK) cid0[t] = 0;
    }
    if (bound && j == 0 && tid == 0) bound[q] = FLT_MAX;
    for (int i = tid; i < nsort; i += BLOCK) { c_id[i] = -1; c_d[i] = FLT_MAX; c_l[i] = 0; }
    for (int i = tid; i < NCTR; i += BLOCK) ctr[i] = 0;
    __syncthreads();

    // Every seed is evaluated and inserted; a seed repeated inside one branch is
    // kept once, as the lowest of its indices.
    //
    // That last clause used to be left to the visited table -- whichever team
    // won the atomicCAS for the repeated node kept its slot. The table dedups
    // the search itself correctly that way, but here the slot index *is* the
    // lineage (`c_l[si] = si`), so the label that survived was the one warp
    // scheduling happened to pick, and `lineage` came out different run to run
    // on any query holding a duplicate seed. Round-robin reads that label to
    // choose a parent, so the whole search then went somewhere else; nothing
    // else in the state moved, which is why it looked like a race in `advance`.
    // Deduping by index instead is deterministic and costs the duplicate's
    // distance rather than a wrong answer.
    for (int base = 0; base < V; base += nteams) {
        const int si = base + team;
        if (si < V) {
            const int v = seeds[(bid * (size_t)V) + si];
            if (v >= 0) {
                // Uniform across the team: every lane reads the same V ints out
                // of L1, so the shuffles inside team_dist below still see their
                // whole segment.
                bool dup = false;
                for (int t = 0; t < si; ++t)
                    if (seeds[(bid * (size_t)V) + t] == v) { dup = true; break; }
                if (!dup) {
                    if (H > 1 && lane == 0) hash_insert(vis, H, v, &ctr[2]);
                    float d = team_dist<TEAM, XT>(sq, row_ptr<XT>(X, (size_t)v, dim),
                                                 dim, metric, lane, tmask,
                                                 xscale ? xscale[v] : 1.f);
                    if (lane == 0) {
                        c_id[si] = v; c_d[si] = d; c_l[si] = (unsigned char)si;
                        atomicAdd(&ctr[1], 1);
                        TRACE_EV(TR_SEED, v, d, 0, si);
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

// Occupancy here is capped by registers and not by shared memory. The driver
// reports 10 blocks/SM at d = 1024 and L = 16, where the thread limit allows 12
// and shared memory allows 15 -- so the fp32 query vector is not the budget at
// this dimension, whatever the arithmetic suggests. Asking for 12 brings the
// compiler from 48 registers to 40 with no spill at all, and the narrow arm
// takes 4.6--9.5% off its time for it.
//
// The bound is per stored format because the two formats want different things.
// The narrow arm moves little per candidate and is latency-bound, so it wants
// blocks to hide with; fp16 moves four times the bytes, is already close to the
// bandwidth it can reach, and loses 1--3% to the tighter register budget. So
// the narrow path asks for 12 and the wide path keeps what the compiler chose.
// At d >= 3072 shared memory does bind -- 6 blocks against the register
// limit's 9 -- and the lever there is the query copy, not this.

// ---------------------------------------------------------------------------
// The 4-bit distance on the Tensor Cores.
//
// team_dist<nib4> spends its time unpacking: per value an OR, a subtract and an
// FMA, which is why the 4-bit traversal reads at a third of the bandwidth fp16
// does -- it is bound by per-candidate work, not by bytes. mma.m16n8k64.u4 takes
// the packed nibbles as they are stored, so the unpacking disappears: B is the
// candidates' codes straight from memory (offset-binary n in 0..15), and A is the
// query quantised to 12 bits and split into three nibble rows plus a row of ones:
//     q ~= lo + del * (256 r0 + 16 r1 + r2),      row 3 = 1
//     sum_i q_i (n_i - 8) = lo * (sum n - 8 d) + del * (S - 8 sum qq),
//     S = 256 C0 + 16 C1 + C2,  sum n = C3.
// Twelve bits cost the same MMAs as four -- the tile has sixteen rows and we use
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
// column 0 = qq >> 8 (high 4 bits), 1 = ones (sum of n), 2 = qq & 255; plane
// word 2w holds the even coordinates of code word w and 2w+1 the odd ones.
// m16n8k32 .u8: a0/a1 = rows g/g+8 k[4t,4t+4), a2/a3 = k[16+4t, ..); b0/b1 = col g
// the same k ranges; c0,c1 = row g cols 2t,2t+1, c2,c3 = row g+8.
#define TC8_COLS 3
__device__ __forceinline__ void mma_u8(int* c, unsigned a0, unsigned a1, unsigned a2, unsigned a3,
                                       unsigned b0, unsigned b1) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.u8.u8.s32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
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
__device__ __forceinline__ void tc8_step(int* c, const uint4& xa, const uint4& xb,
                                         const unsigned* brow, int k, int g, int t) {
    const uint4* qp = reinterpret_cast<const uint4*>(brow + 2 * (k * 16 + 4 * t));
    uint4 q0 = qp[0], q1 = qp[1];
    if (g >= TC8_COLS) { q0 = make_uint4(0, 0, 0, 0); q1 = q0; }
    const unsigned wa[4] = {xa.x, xa.y, xa.z, xa.w}, wb[4] = {xb.x, xb.y, xb.z, xb.w};
    const unsigned qq[8] = {q0.x, q0.y, q0.z, q0.w, q1.x, q1.y, q1.z, q1.w};
    #pragma unroll
    for (int j = 0; j < 4; ++j)
        mma_u8(c, wa[j] & 0x0F0F0F0Fu, wb[j] & 0x0F0F0F0Fu,
               (wa[j] >> 4) & 0x0F0F0F0Fu, (wb[j] >> 4) & 0x0F0F0F0Fu, qq[2 * j], qq[2 * j + 1]);
}
// Register software pipeline: the code words of k-iteration k+P are requested
// while iteration k is multiplied, so P KB per warp are in flight instead of
// the 2 KB of the plain loop (which ptxas unrolls by two). Needs nk % P == 0.
// NACC 2 splits even/odd k over two accumulators. Integer sums: the same
// result in any order, so this is bitwise the plain loop.
template <int P, int NACC>
__device__ __forceinline__ void tc8_loop(int* c, const uint4* pa, const uint4* pb,
                                         const unsigned* brow, int nk, int g, int t) {
    uint4 ra[P], rb[P];
    int acc[NACC][4];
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
            if (g >= TC8_COLS) { q0 = make_uint4(0, 0, 0, 0); q1 = q0; }
            const unsigned wa[4] = {xa.x, xa.y, xa.z, xa.w}, wb[4] = {xb.x, xb.y, xb.z, xb.w};
            const unsigned qq[8] = {q0.x, q0.y, q0.z, q0.w, q1.x, q1.y, q1.z, q1.w};
            #pragma unroll
            for (int j = 0; j < 4; ++j)   // MMA (s, j) goes to accumulator (4s + j) % NACC
                mma_u8(acc[(4 * s + j) % NACC], wa[j] & 0x0F0F0F0Fu, wb[j] & 0x0F0F0F0Fu,
                       (wa[j] >> 4) & 0x0F0F0F0Fu, (wb[j] >> 4) & 0x0F0F0F0Fu, qq[2 * j], qq[2 * j + 1]);
        }
    }
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        int v = acc[0][i];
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
template <int CFG> struct TcCfg;
template <> struct TcCfg<0> { static const int RES = 8, P = 0, NACC = 1, NW = 4, FAST = 0; };
template <> struct TcCfg<1> { static const int RES = 4, P = 8, NACC = 1, NW = 4, FAST = 1; };
template <> struct TcCfg<2> { static const int RES = 3, P = 8, NACC = 2, NW = 4, FAST = 1; };
template <> struct TcCfg<3> { static const int RES = 1, P = 8, NACC = 1, NW = 8, FAST = 1; };
// Higher-residency instances for GPUs whose DRAM needs more bytes in flight per SM than
// 4 blocks of cfg 1 keep (H100 / B200 class): more resident blocks overlap one block's
// control phases (rank sort, merge, parent selection) with the others' gathers. Same
// fast control loop as cfg 1 (advance_fast0); only the register budget and the depth
// of the code-row preload ring differ, so results are bit for bit those of cfg 1.
template <> struct TcCfg<4> { static const int RES = 6, P = 4, NACC = 1, NW = 4, FAST = 1; };
template <> struct TcCfg<5> { static const int RES = 8, P = 0, NACC = 1, NW = 4, FAST = 1; };
template <> struct TcCfg<6> { static const int RES = 8, P = 2, NACC = 1, NW = 4, FAST = 1; };
#define TC_NCFG 7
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
    const unsigned* brow = qb + (g < TC8_COLS ? g : 0) * qbstride + 32 * k0;
    int c[4] = {0, 0, 0, 0};
    if (nkc % 8 == 0)      tc8_loop<8, 1>(c, pa, pb, brow, nkc, g, t);
    else if (nkc % 4 == 0) tc8_loop<4, 1>(c, pa, pb, brow, nkc, g, t);
    else if (nkc % 2 == 0) tc8_loop<2, 1>(c, pa, pb, brow, nkc, g, t);
    else                   tc8_loop<1, 1>(c, pa, pb, brow, nkc, g, t);
    const int la = __shfl_down_sync(0xffffffffu, c[0], 1);
    const int lb = __shfl_down_sync(0xffffffffu, c[2], 1);
    hA = c[0]; nA = c[1]; lA = la; hB = c[2]; nB = c[3]; lB = lb;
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
    const unsigned* brow = qb + (g < TC8_COLS ? g : 0) * qbstride;
    int c[4] = {0, 0, 0, 0};
    const int nk = dim >> 7;
    if (C::P >= 2 && nk % (C::P >= 2 ? C::P : 1) == 0)
        tc8_loop<(C::P >= 2 ? C::P : 2), C::NACC>(c, pa, pb, brow, nk, g, t);
    else if (C::P >= 2 && nk % 2 == 0)
        tc8_loop<2, C::NACC>(c, pa, pb, brow, nk, g, t);
    else
        for (int k = 0; k < nk; ++k) {
            const uint4 xa = tc8_ld(pa + k * 4), xb = tc8_ld(pb + k * 4);
            tc8_step(c, xa, xb, brow, k, g, t);
        }
    const int la = __shfl_down_sync(0xffffffffu, c[0], 1);   // lane t=1, col 2: low plane
    const int lb = __shfl_down_sync(0xffffffffu, c[2], 1);
    hA = c[0]; nA = c[1]; lA = la; hB = c[2]; nB = c[3]; lB = lb;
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
    const uint4* qp = reinterpret_cast<const uint4*>(qb + (g < TC8_COLS ? g : 0) * qbstride) + t;
    int c[4] = {0, 0, 0, 0};
    const int nk = dim >> 6;
    for (int k = 0; k < nk; ++k) {
        const uint4 xa = __ldg(pa + k * 4), xb = __ldg(pb + k * 4);
        uint4 q = qp[k * 4];
        if (g >= TC8_COLS) q = make_uint4(0, 0, 0, 0);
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
// codes covers dims 8w..8w+7; qq[i] its 12-bit query values.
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

template <typename XT>
struct Resident { static const int BLOCKS = 10; };          // fp32 and fp16
#ifndef NIB4_RESIDENT
#define NIB4_RESIDENT 12
#endif
template <> struct Resident<nib4> { static const int BLOCKS = NIB4_RESIDENT; };
template <> struct Resident<nib2> { static const int BLOCKS = 12; };
template <> struct Resident<nib1> { static const int BLOCKS = 12; };
template <> struct Resident<nib8> { static const int BLOCKS = NIB4_RESIDENT; };

template <int TEAM, typename XT, bool TCK, int CFG = 0>
__device__ __forceinline__ void advance_body(const XT* __restrict__ X,
                               const int*   __restrict__ G,
                               const float* __restrict__ Qv,
                               int* ids, float* dist, unsigned char* expd,
                               unsigned char* lin, int* visited, int* counters,
                               int dim, int D, int J, int L, int H,
                               int metric, int delta, int max_expansions,
                               int policy, int V, float stop_eps, int kstop,
                               int* cache_id, float* cache_d, int Hc, float* bound,
                               int cache_epoch,
                               int exclusive, int stall_patience,
                               float crowd_frac, const int* active,
                               const int* __restrict__ codes,
                               const float* __restrict__ alpha,
                               const float* __restrict__ cmu,
                               int cwords, float cmargin,
                               const int* __restrict__ deg, int Dmax,
                               const float* __restrict__ xscale, int tc4) {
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
    constexpr int NWB = TCK ? TcCfg<CFG>::NW : 4;          // warps in this block
    const int rtid = threadIdx.x;
    const int tid = (NWB == 4 || rtid < BLOCK) ? rtid : (1 << 29);   // helpers skip control loops
    const int team = tid / TEAM, lane = tid % TEAM, nteams = BLOCK / TEAM;
    const unsigned tmask = team_mask<TEAM>(tid);
    // One dynamic block, carved to the L and D actually in use (see init_kernel).
    // `Dmax` and not the row width D: with a per-node degree the adjacency
    // matrix is as wide as the *widest* node, and sizing the candidate buffers
    // to that width would charge every node for it.
    extern __shared__ char smem[];
    int nsort = 2; while (nsort < Dmax && nsort < MAXD) nsort <<= 1;
    int*   s_id = (int*)smem;
    int*   n_id = s_id + L;
    int*   c_id = n_id + L;
    float* s_d  = (float*)(c_id + nsort);
    float* n_d  = s_d + L;
    float* c_d  = n_d + L;
    typedef typename QShared<XT>::T QT;
    QT* sq      = (QT*)(c_d + nsort);
    unsigned char* s_e = (unsigned char*)(sq + dim);
    unsigned char* s_l = s_e + L;
    unsigned char* n_e = s_l + L;
    unsigned char* n_l = n_e + L;
    unsigned char* c_l = n_l + L;
    // Where the probe phase leaves what the teams need: the slot a neighbour
    // hashed to, the distance already in it, and whether this block claimed it.
    int*   p_slot = (int*)(c_l + nsort);
    float* p_d    = (float*)(p_slot + nsort);
    unsigned char* p_claim = (unsigned char*)(p_d + nsort);
    // Tensor Core 4-bit path: the fresh candidates of one expansion and the
    // query's 12-bit nibble rows, 16-byte aligned for the uint4 loads.
    constexpr bool NIB4 = std::is_same<XT, nib4>::value;
    constexpr bool U8 = std::is_same<XT, nib8>::value;
    const bool TC = (NIB4 || U8) && TCK && tc4;   // compiled out of the CUDA-core instantiation
    int* k_v = nullptr; int* k_nidx = nullptr; int* k_slot = nullptr; int* k_st = nullptr;
    unsigned* qrow = nullptr;
    const int qstride = (dim >> 3) + 16;            // words a row, padded off the banks
    const int qbstride = (dim >> 2) + 8;            // int8 path: words a byte plane
    if (TC) {
        size_t off = (size_t)((p_claim + nsort) - (unsigned char*)smem);
        off = (off + 15) & ~(size_t)15;
        k_v = (int*)(smem + off);
        k_nidx = k_v + nsort; k_slot = k_nidx + nsort; k_st = k_slot + nsort;
        qrow = (unsigned*)(k_st + nsort);
    }
    __shared__ int s_nc;
    __shared__ int s_acc[3][(NWB > 4) ? MAXD : 1];   // wide block: split-K partial sums
    // agentC prefetch gate, using the residency of the TcCfg instance launched
    constexpr bool pfc = TCK && std::is_same<XT, nib4>::value && ((PFC_CFG >> CFG) & 1);
    bool pfon = false;
    if constexpr (pfc) {
        const long long nb = active ? (long long)gridDim.x : (long long)gridDim.x * gridDim.y;
        const long long rmax = (long long)TcCfg<CFG>::RES * c_pfc_nsm;
        const long long res = nb < rmax ? nb : rmax;
        pfon = ((c_pfc_mask >> CFG) & 1) && res * 64ll * (long long)(dim >> 1) <= c_pfc_bytes && nb >= PFC_MINB;
    }
    __shared__ float s_tlo, s_tdel, s_tred[2][BLOCK / 32];
    __shared__ unsigned long long s_tsum;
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

    const size_t bid = (size_t)q * J + j;
    int*  vis = visited  + bid * H;
    int*  ctr = counters + bid * NCTR;
    int*  qid = ids      + bid * L;
    float* qd = dist     + bid * L;
    unsigned char* qe = expd + bid * L;
    unsigned char* ql = lin  + bid * L;
    int*   cid = (Hc > 0) ? cache_id + (size_t)q * Hc : nullptr;
    float* cdd = (Hc > 0) ? cache_d  + (size_t)q * Hc : nullptr;
    // Claims at expansion: the table is consulted when a node is selected for
    // expansion, and evaluation never touches it (HcE == 0).
    const bool XCL = (exclusive >= 2) && (Hc > 0);
    const int HcE = XCL ? 0 : Hc;

    for (int t = tid; t < dim; t += BLOCK) qstore(&sq[t], Qv[(size_t)q * dim + t]);
    if (TC) {
        // q ~= lo + del * qq, qq in 0..4095, stored as three nibble rows (high,
        // mid, low) plus a row of ones; word w holds dimensions 8w..8w+7, low
        // nibble first, exactly as the corpus codes are packed.
        const int wid = tid >> 5, l32 = tid & 31;
        float lo = FLT_MAX, hi = -FLT_MAX;
        for (int t = tid; t < dim; t += BLOCK) {
            const float x = Qv[(size_t)q * dim + t]; lo = fminf(lo, x); hi = fmaxf(hi, x);
        }
        for (int o = 16; o > 0; o >>= 1) {
            lo = fminf(lo, __shfl_xor_sync(0xffffffffu, lo, o));
            hi = fmaxf(hi, __shfl_xor_sync(0xffffffffu, hi, o));
        }
        if (l32 == 0 && wid < BLOCK / 32) { s_tred[0][wid] = lo; s_tred[1][wid] = hi; }
        if (tid == 0) s_tsum = 0ull;
        __syncthreads();
        if (tid == 0) {
            for (int w = 1; w < BLOCK / 32; ++w) { lo = fminf(lo, s_tred[0][w]); hi = fmaxf(hi, s_tred[1][w]); }
            s_tlo = lo; s_tdel = (hi > lo) ? (hi - lo) / 4095.f : 1.f;
        }
        __syncthreads();
        const float qlo = s_tlo, qinv = 1.f / s_tdel;
        unsigned long long part = 0ull;
        if (U8) {
            // byte planes in dimension order: word j holds dimensions 4j..4j+3
            for (int w = tid; w < (dim >> 2); w += BLOCK) {
                unsigned h = 0u, l = 0u;
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const float x = Qv[(size_t)q * dim + w * 4 + i];
                    const int qq = min(4095, max(0, __float2int_rn((x - qlo) * qinv)));
                    part += (unsigned)qq;
                    h |= (unsigned)(qq >> 8) << (8 * i); l |= (unsigned)(qq & 255) << (8 * i);
                }
                qrow[0 * qbstride + w] = h; qrow[1 * qbstride + w] = 0x01010101u;
                qrow[2 * qbstride + w] = l;
            }
        } else
        for (int w = tid; w < (dim >> 3); w += BLOCK) {
            unsigned r0 = 0u, r1 = 0u, r2 = 0u;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const float x = Qv[(size_t)q * dim + w * 8 + i];
                const int qq = min(4095, max(0, __float2int_rn((x - qlo) * qinv)));
                part += (unsigned)qq;
                r0 |= (unsigned)(qq >> 8) << (4 * i);
                r1 |= (unsigned)((qq >> 4) & 15) << (4 * i);
                r2 |= (unsigned)(qq & 15) << (4 * i);
            }
            if (tc4 == 5) {      // SynQ on FP16 MMAs: fp16 hi / lo planes + the ones block
                int qq8[8];
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const float x = Qv[(size_t)q * dim + w * 8 + i];
                    qq8[i] = min(4095, max(0, __float2int_rn((x - qlo) * qinv)));
                }
                tc16_store_word(reinterpret_cast<uint4*>(qrow), dim, w, qq8);
            } else if (tc4 >= 2) {      // tc4 == 3 (SynQ on CUDA cores, __dp4a) reads the same planes
                // byte planes: word 2w = even coordinates, 2w+1 = odd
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
            } else {
                qrow[0 * qstride + w] = r0; qrow[1 * qstride + w] = r1;
                qrow[2 * qstride + w] = r2; qrow[3 * qstride + w] = 0x11111111u;
            }
        }
        atomicAdd(&s_tsum, part);
        __syncthreads();
    }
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
        atomicAdd(&s_qmu, a); atomicAdd(&s_qsum, b);
    }
    __syncthreads();                       // s_qmu / s_qsum are read below
    for (int i = tid; i < L; i += BLOCK) {
        s_id[i] = qid[i]; s_d[i] = qd[i]; s_e[i] = qe[i]; s_l[i] = ql[i];
    }
    // Retirement is re-derived every call rather than stored: it is a function
    // of the state, it is monotone, and a re-check costs no expansion.
    for (int i = tid; i < 8; i += BLOCK) s_retired[i] = 0u;
    if (tid == 0) { s_best_k = FLT_MAX; s_stall = 0; s_crowd_run = 0; }
    // r4: the block's own counters 0, 8 and 9 live in shared memory for the call:
    // only tid 0 of this block touches them, and a global read-modify-write on
    // the step's critical path is an L2 round trip each.
    __shared__ int s_c0, s_c8, s_c9;
    if (tid == 0) { s_c0 = ctr[0]; s_c8 = ctr[8]; s_c9 = ctr[9]; }
    __syncthreads();
    if (exclusive == 1 && Hc > 0 && ctr[0] == 0) {   // claims at evaluation: claim the seeds first
        claim_seeds(s_id, s_d, s_e, L, cid, cdd, Hc, cache_epoch, tid, ctr TRACE_ARGS);
        __syncthreads();
    }

    for (int step = 0; step < delta; ++step) {
        if (s_c0 >= max_expansions) break;            // uniform: s_c0 only moves in tid 0
        // The first unexpanded, unretired entry, found by one warp ballot per 32
        // slots instead of a serial scan in tid 0: the same index.
        int wfound = -1;
        if (tid < 32 && !(policy == POLICY_ROUND_ROBIN && V > 1) && !XCL) {
            for (int b0 = 0; b0 < L; b0 += 32) {
                const int i = b0 + tid;
                bool ok = false;
                if (i < L && s_id[i] >= 0 && s_e[i] == 0) {
                    const unsigned li = s_l[i];
                    ok = !(s_retired[li >> 5] & (1u << (li & 31)));
                }
                const unsigned m = __ballot_sync(0xffffffffu, ok);
                if (m) { wfound = b0 + __ffs(m) - 1; break; }
            }
        }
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
            if (bound && (early || codes)) {  // (r4: the radius is unused otherwise)
                const float gb = ((volatile float*)bound)[q];
                if (gb < radius) radius = gb;
            }
            const float limit = (radius == FLT_MAX) ? FLT_MAX : (radius >= 0.f ? radius * (1.f + stop_eps) : radius * (1.f - stop_eps));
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
                    const int want = (s_c0 + turn) % V;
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
                if (!XCL) {
                    if (wfound >= 0 && (!early || s_d[wfound] <= limit)) s_slot = wfound;
                } else
                for (int i = 0; i < L; ++i)
                    if (s_id[i] >= 0 && s_e[i] == 0) {
                        // s_retired is all zeros unless a crowd or round-robin
                        // retirement set it, so this is a no-op by default.
                        const unsigned li = s_l[i];
                        if (s_retired[li >> 5] & (1u << (li & 31))) continue;
                        if (!early || s_d[i] <= limit) {
                            if (XCL) {           // claims at expansion: skip a node another branch claimed
                                int cst = CACHE_MINE;
                                const int cpos = cache_slot(cid, Hc, s_id[i], cache_epoch, &cst);
                                ctr[10] += 1;
                                if (cpos >= 0 && cst != CACHE_MINE) {
                                    s_e[i] = 2; ctr[4] += 1;
                                    TRACE_EV(TR_XREFUSE, s_id[i], s_d[i], s_c0, cst);
                                    continue;
                                }
                                if (cpos >= 0) ctr[5] += 1;
                                else TRACE_EV(TR_PFAIL, s_id[i], s_d[i], s_c0 + 1, 1);
                            }
                            s_slot = i;
                        }
                        break;
                    }
            }
            if (s_slot >= 0) {
                s_e[s_slot] = 1; s_p = s_id[s_slot]; s_plin = s_l[s_slot]; s_c0 += 1;
                TRACE_EV(TR_EXPAND, s_id[s_slot], s_d[s_slot], s_c0, s_slot);
            } else {
                ctr[3] = 1;
            }
        }
        __syncthreads();
        if (s_slot < 0) break;
        const int p = s_p;
        const unsigned char plin = (unsigned char)s_plin;
        // How many of p's row are edges. Without a `deg` array the row is the
        // degree and this is the old behaviour exactly; with one, every bound
        // below is p's own degree, so a node the prune left short does not pay
        // for the slots it did not fill. p is uniform across the block and so
        // is this read, which the broadcast serves out of L1.
        constexpr bool FUSE = TCK;
        // r4: the row of G is read with deg[p], not after a barrier (D <= BLOCK).
        int gv = -1;
        if (FUSE && tid < D) gv = G[(size_t)p * D + tid];
        const int dp = deg ? deg[p] : D;
        int psort = 2; while (psort < dp && psort < MAXD) psort <<= 1;

        for (int i = tid; i < psort; i += BLOCK) { c_id[i] = -1; c_d[i] = FLT_MAX; c_l[i] = 0; }
        if (tid == 0) { s_nbr = 0; s_cov = 0; }
        if (FUSE && TC) {
            if (tid == 0) s_nc = 0;
            if constexpr (NWB > 4)
                for (int i = rtid; i < MAXD; i += NWB * 32) { s_acc[0][i] = 0; s_acc[1][i] = 0; s_acc[2][i] = 0; }
        }
        __syncthreads();

        // One thread per neighbour, so every table lookup is issued at once.
        // The lookup is a dependent random read that gates the vector read
        // behind it, and taken a team at a time it serialises into D/nteams
        // rounds with fifteen of sixteen lanes waiting on the shuffle. Here it
        // is one round and no shuffle, and nothing is computed that would not
        // have been: the teams below read the answers instead of fetching them.
        if (HcE > 0 && !(FUSE && TC)) {
            for (int i = tid; i < dp; i += BLOCK) {
                const int v = G[(size_t)p * D + i];
                int slot = -1, state = CACHE_MINE;
                float dd = FLT_MAX;
                if (v >= 0) {
                    slot = cache_slot(cid, Hc, v, cache_epoch, &state);
                    if (pfc && pfon && (slot < 0 || state == CACHE_MINE))
                        pfc_row(reinterpret_cast<const unsigned char*>(X) + (size_t)v * (dim >> 1), dim >> 1);
                    // Only a published slot carries a distance. A reserved one
                    // says "someone owns this" and nothing more.
                    dd = (slot >= 0 && state == CACHE_READY)
                             ? ((volatile float*)cdd)[slot] : FLT_MAX;
                }
                p_slot[i] = slot; p_d[i] = dd;
                p_claim[i] = (unsigned char)state;
            }
            __syncthreads();
        }

        if (TC) {
        // ---- Tensor Core 4-bit expansion: decide every neighbour at once, one
        // thread each, then score the fresh ones eight to a warp. Same decisions
        // as the team loop below, in the same order per neighbour.
        if constexpr (FUSE) {
        // r4: one pass per neighbour: the first probe of the shared cache and of
        // the visited table are read together, their claims issued together, and
        // only a collision walks on. Same per-neighbour operations as the two
        // phases (the tables are distinct, and nothing crosses threads here).
        if (tid < dp) {
            const int i = tid, v = gv;
            if (v >= 0) {
                atomicAdd(&s_nbr, 1);
                const unsigned hpos = 2654435761u * (unsigned)v;
                int slot = -1, state = CACHE_MINE;
                const unsigned cpos = HcE > 0 ? (hpos & (unsigned)(HcE - 1)) : 0u;
                const unsigned vpos = H > 1 ? (hpos & (unsigned)(H - 1)) : 0u;
                int ccur = 0, vcur = 0;
                if (HcE > 0) ccur = ((volatile int*)cid)[cpos];
                if (H > 1) vcur = vis[vpos];
                const int ready = ((cache_epoch & CEPOCH_MASK) << CKEY_BITS) | (v + 1);
                const int resv = ready | CRESV;
                int cres = 0;                 // 0 open, 1 resolved, 2 walk on
                bool ccas = false;
                if (HcE > 0) {
                    if (ccur == ready)      { state = CACHE_READY; slot = (int)cpos; cres = 1; }
                    else if (ccur == resv)  { state = CACHE_RESERVED; slot = (int)cpos; cres = 1; }
                    else if ((((unsigned)ccur >> CKEY_BITS) & CEPOCH_MASK) != (unsigned)(cache_epoch & CEPOCH_MASK)) ccas = true;
                    else cres = 2;
                }
                int isnew = 1, vres = 1;      // vres: 1 resolved, 0 CAS issued, 2 walk on
                if (H > 1) {
                    if (vcur == 0) vres = 0;
                    else if (vcur == v + 1) isnew = 0;
                    else vres = 2;
                }
                int cold = 0, vold = 0;
                if (ccas) cold = atomicCAS(&cid[cpos], ccur, resv);
                if (H > 1 && vres == 0) vold = atomicCAS(&vis[vpos], 0, v + 1);
                if (ccas) {
                    if (cold == ccur)       { state = CACHE_MINE; slot = (int)cpos; cres = 1; }
                    else if (cold == ready) { state = CACHE_READY; slot = (int)cpos; cres = 1; }
                    else if (cold == resv)  { state = CACHE_RESERVED; slot = (int)cpos; cres = 1; }
                    else cres = 2;
                }
                if (HcE > 0 && cres == 2) {
                    state = CACHE_MINE;
                    slot = cache_slot_from(cid, HcE, v, cache_epoch, &state, (cpos + 1) & (unsigned)(HcE - 1), 1);
                    if (slot < 0) state = CACHE_MINE;
                }
                if (H > 1 && vres == 0) {
                    if (vold == 0) isnew = 1;
                    else if (vold == v + 1) isnew = 0;
                    else vres = 2;
                }
                if (H > 1 && vres == 2)
                    isnew = hash_insert_from(vis, H, v, &ctr[2], (vpos + 1) & (unsigned)(H - 1), 1);
                if (pfc && pfon && HcE > 0 && (slot < 0 || state == CACHE_MINE))
                    pfc_row(reinterpret_cast<const unsigned char*>(X) + (size_t)v * (dim >> 1), dim >> 1);
                p_slot[i] = slot;            // read by the duplicate-list check (H == 1)
                if (!isnew) {
                    atomicAdd(&s_cov, 1);
                } else {
                    if (HcE > 0 && slot < 0) TRACE_EV(TR_PFAIL, v, 0.f, s_c0, 0);
                    if (pfc && pfon && HcE <= 0)
                        pfc_row(reinterpret_cast<const unsigned char*>(X) + (size_t)v * (dim >> 1), dim >> 1);
                    float d = (HcE > 0 && slot >= 0 && state == CACHE_READY) ? ((volatile float*)cdd)[slot] : FLT_MAX;
                    const bool others = (slot >= 0) && (state != CACHE_MINE);
                    if (exclusive && others) {
                        atomicAdd(&ctr[4], 1); atomicAdd(&s_cov, 1);
                        TRACE_EV(TR_REFUSE, v, 0.f, s_c0, state);
                    } else if (d == FLT_MAX) {
                        const int k = atomicAdd(&s_nc, 1);
                        k_v[k] = v; k_nidx[k] = i; k_slot[k] = slot; k_st[k] = state;
                    } else {
                        atomicAdd(&ctr[4], 1);
                        c_id[i] = v; c_d[i] = d; c_l[i] = plin;
                        TRACE_EV(TR_READ, v, d, s_c0, 0);
                    }
                }
            }
        }
        } else {
        if (tid == 0) s_nc = 0;
        if constexpr (NWB > 4)
            for (int i = rtid; i < MAXD; i += NWB * 32) { s_acc[0][i] = 0; s_acc[1][i] = 0; s_acc[2][i] = 0; }
        __syncthreads();
        for (int i = tid; i < dp; i += BLOCK) {
            const int v = G[(size_t)p * D + i];
            if (v < 0) continue;
            atomicAdd(&s_nbr, 1);
            int isnew = 1;
            if (H > 1) isnew = hash_insert(vis, H, v, &ctr[2]);
            if (!isnew) { atomicAdd(&s_cov, 1); continue; }
            if (pfc && pfon && Hc <= 0)
                pfc_row(reinterpret_cast<const unsigned char*>(X) + (size_t)v * (dim >> 1), dim >> 1);
            int slot = -1, state = CACHE_MINE;
            float d = FLT_MAX;
            if (HcE > 0) { slot = p_slot[i]; d = p_d[i]; state = (int)p_claim[i]; }
            if (HcE > 0 && slot < 0) TRACE_EV(TR_PFAIL, v, 0.f, s_c0, 0);
            const bool others = (slot >= 0) && (state != CACHE_MINE);
            if (exclusive && others) {
                atomicAdd(&ctr[4], 1); atomicAdd(&s_cov, 1);
                TRACE_EV(TR_REFUSE, v, 0.f, s_c0, state);
            } else if (d == FLT_MAX) {
                const int k = atomicAdd(&s_nc, 1);
                k_v[k] = v; k_nidx[k] = i; k_slot[k] = slot; k_st[k] = state;
            } else {
                atomicAdd(&ctr[4], 1);
                c_id[i] = v; c_d[i] = d; c_l[i] = plin;
                TRACE_EV(TR_READ, v, d, s_c0, 0);
            }
        }
        }  // FUSE
        __syncthreads();
        {
            const int nc = s_nc, wid = tid >> 5, l32 = tid & 31;
            const float qlo = s_tlo, qdel = s_tdel;
            constexpr long long OFF = U8 ? 128ll : 8ll;
            const long long qsum8 = OFF * (long long)s_tsum;
            auto finish = [&](int idx, long long S, long long sn_raw, float xsv) {
                const long long sn = sn_raw - OFF * dim;
                const float acc = qlo * (float)sn + qdel * (float)(S - qsum8);
                const int v = k_v[idx];
                const float d = 1.f - xsv * acc;
                const int slot = k_slot[idx];
                if (slot >= 0 && k_st[idx] == CACHE_MINE) {
                    cache_publish(cid, cdd, slot, v, cache_epoch, d);
                    atomicAdd(&ctr[5], 1);
                }
                atomicAdd(&ctr[1], 1);
                const int ni = k_nidx[idx];
                c_id[ni] = v; c_d[ni] = d; c_l[ni] = plin;
                TRACE_EV(TR_EVAL, v, d, s_c0, 0);
            };
            if (tc4 == 3) {
                // tc4 == 3: the SynQ score on CUDA cores. The same integers the
                // int8 MMA produces -- per candidate h = sum (qq>>8)*n, l = sum
                // (qq&255)*n, sn = sum n over the same byte planes and the same
                // nibble widening (w & 0x0F0F0F0F even, (w>>4) & 0x0F0F0F0F odd) --
                // each from __dp4a (4 u8 x u8 MACs a lane-instruction), then the
                // same finish(256 h + l, sn). Exact integer arithmetic, so the
                // distance is bitwise the MMA path's.
                // Mapping: a team of T lanes per candidate (T = the largest power
                // of two <= min(32, d/32): every lane owns whole 16-byte code
                // loads), teams take up to 4 candidates each and keep the query
                // words they loaded from shared memory in registers across them
                // (shared-load traffic / 4: without the reuse the 64 B of query
                // planes a lane reads per 16 B of code made the loop LDS-bound).
                // Partial sums are packed (S << 16 | sn) into one 64-bit value so
                // the butterfly reduction is one 64-bit shuffle a step, not three.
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
                        // S <= 4095 * 15 * d < 2^28 and sn <= 15 d < 2^16 for d <= 4096
                        // (host-checked), all partials >= 0: the packed sum is exact.
                        unsigned long long pk = ((unsigned long long)S[r] << 16) | (unsigned long long)N[r];
                        for (int off = T >> 1; off > 0; off >>= 1)
                            pk += __shfl_xor_sync(0xffffffffu, pk, off);
                        const int idx = cb + tm * rc + r;
                        if (ln == 0 && ok[r])
                            finish(idx, (long long)(pk >> 16), (long long)(pk & 0xFFFFull),
                                   xscale ? xscale[k_v[idx]] : 1.f);
                    }
                }
            } else if (tc4 == 5) {   // SynQ on FP16 MMAs: the same counts, the same finish()
                for (int base = wid * 16; base < nc; base += (BLOCK / 32) * 16) {
                    int hA, nA, lA, hB, nB, lB;
                    tc16_tile(reinterpret_cast<const unsigned char*>(X), dim, reinterpret_cast<const uint4*>(qrow),
                              k_v, base, nc, l32, hA, nA, lA, hB, nB, lB);
                    if ((l32 & 3) == 0) {
                        const int g = l32 >> 2;
                        if (base + g < nc)     finish(base + g, 256ll * hA + lA, nA, xscale ? xscale[k_v[base + g]] : 1.f);
                        if (base + g + 8 < nc) finish(base + g + 8, 256ll * hB + lB, nB, xscale ? xscale[k_v[base + g + 8]] : 1.f);
                    }
                }
            } else if (NWB > 4 && !U8 && tc4 == 2) {
                // Wide block: every warp of the block takes (tile, k-range) items.
                // S k-splits a tile so that ntile * S fills the warps.
                const int rw = rtid >> 5, rl = rtid & 31, g = rl >> 2;
                const int ntile = (nc + 15) >> 4, nk = dim >> 7;
                int S = 1;
                while (S * 2 * ntile <= NWB && nk % (S * 2) == 0) S <<= 1;
                const int nkc = nk / S;
                for (int it = rw; it < ntile * S; it += NWB) {
                    const int base = (it / S) * 16, k0 = (it % S) * nkc;
                    int hA, nA, lA, hB, nB, lB;
                    float sA = 1.f, sB = 1.f;
                    if (S == 1 && xscale && (rl & 3) == 0) {
                        if (base + g < nc)
                            asm volatile("ld.global.nc.f32 %0, [%1];" : "=f"(sA) : "l"(xscale + k_v[base + g]));
                        if (base + g + 8 < nc)
                            asm volatile("ld.global.nc.f32 %0, [%1];" : "=f"(sB) : "l"(xscale + k_v[base + g + 8]));
                    }
                    tc8_part<CFG>(reinterpret_cast<const unsigned char*>(X), dim, qrow, qbstride,
                                  k_v, base, nc, rl, k0, nkc, hA, nA, lA, hB, nB, lB);
                    if ((rl & 3) == 0) {
                        if (S == 1) {
                            if (base + g < nc)     finish(base + g, 256ll * hA + lA, nA, sA);
                            if (base + g + 8 < nc) finish(base + g + 8, 256ll * hB + lB, nB, sB);
                        } else {
                            if (base + g < nc) {
                                atomicAdd(&s_acc[0][base + g], hA); atomicAdd(&s_acc[1][base + g], nA);
                                atomicAdd(&s_acc[2][base + g], lA);
                            }
                            if (base + g + 8 < nc) {
                                atomicAdd(&s_acc[0][base + g + 8], hB); atomicAdd(&s_acc[1][base + g + 8], nB);
                                atomicAdd(&s_acc[2][base + g + 8], lB);
                            }
                        }
                    }
                }
                if (S > 1) {
                    __syncthreads();
                    for (int i = rtid; i < nc; i += NWB * 32)
                        finish(i, 256ll * s_acc[0][i] + s_acc[2][i], s_acc[1][i],
                               xscale ? xscale[k_v[i]] : 1.f);
                }
            } else if (tc4 == 2) {
                for (int base = wid * 16; base < nc; base += (BLOCK / 32) * 16) {
                    int hA, nA, lA, hB, nB, lB;
                    // The candidates' scales are requested before the tile so their
                    // latency hides under it (volatile: ptxas keeps it ahead of the MMAs).
                    const int g = l32 >> 2;
                    float sA = 1.f, sB = 1.f;
                    if (xscale && (l32 & 3) == 0) {
                        if (base + g < nc)
                            asm volatile("ld.global.nc.f32 %0, [%1];" : "=f"(sA) : "l"(xscale + k_v[base + g]));
                        if (base + g + 8 < nc)
                            asm volatile("ld.global.nc.f32 %0, [%1];" : "=f"(sB) : "l"(xscale + k_v[base + g + 8]));
                    }
                    if (U8)
                        tc8b_tile(reinterpret_cast<const unsigned char*>(X), dim, qrow, qbstride,
                                  k_v, base, nc, l32, hA, nA, lA, hB, nB, lB);
                    else
                        tc8_tile<CFG>(reinterpret_cast<const unsigned char*>(X), dim, qrow, qbstride,
                                      k_v, base, nc, l32, hA, nA, lA, hB, nB, lB);
                    const long long SA = 256ll * hA + lA, SB = 256ll * hB + lB;
                    if ((l32 & 3) == 0) {
                        if (base + g < nc)     finish(base + g, SA, nA, sA);
                        if (base + g + 8 < nc) finish(base + g + 8, SB, nB, sB);
                    }
                }
            } else {
                for (int base = wid * 8; base < nc; base += (BLOCK / 32) * 8) {
                    int r[8];
                    tc4_tile(reinterpret_cast<const unsigned char*>(X), dim, qrow, qstride,
                             k_v, base, nc, l32, r);
                    if (l32 < 4) {
                        #pragma unroll
                        for (int h = 0; h < 2; ++h) {
                            const int idx = base + 2 * l32 + h;
                            if (idx >= nc) continue;
                            const int* rr = r + 4 * h;
                            finish(idx, 256ll * rr[0] + 16ll * rr[1] + (long long)rr[2], rr[3],
                                   xscale ? xscale[k_v[idx]] : 1.f);
                        }
                    }
                }
            }
        }
        } else
        // Expand p. Candidate i keeps the fixed slot i of G[p], so which lane did
        // the work never changes the result, and it inherits p's lineage.
        for (int base = 0; base < dp; base += nteams) {
            const int nidx = base + team;
            if (nidx < dp) {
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
                        int slot = -1, state = CACHE_MINE;
                        float d = FLT_MAX;
                        if (HcE > 0) {
                            slot = p_slot[nidx];
                            d = p_d[nidx];
                            state = (int)p_claim[nidx];
                        }
                        if (HcE > 0 && slot < 0 && lane == 0) TRACE_EV(TR_PFAIL, v, 0.f, s_c0, 0);
                        // Another branch owns this node, published or not. In
                        // exclusive mode that is the claim and the node is left
                        // to them; a reserved slot counts the same way, which is
                        // the point of distinguishing it from a ready one.
                        const bool others = (slot >= 0) && (state != CACHE_MINE);
                        if (exclusive && others) {
                            if (lane == 0) atomicAdd(&ctr[4], 1);
                            if (lane == 0) TRACE_EV(TR_REFUSE, v, 0.f, s_c0, state);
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
                                if (skip && lane == 0) {
                                    atomicAdd(&ctr[3], 1);
                                    // A slot taken and then not evaluated would
                                    // stay reserved for the rest of the search,
                                    // closing a node nobody ever computed. Give
                                    // it back as stale instead.
                                    if (slot >= 0 && state == CACHE_MINE)
                                        ((volatile int*)cid)[slot] = 0;
                                }
                            }
                            if (!skip) {
                                d = team_dist<TEAM, XT>(sq, row_ptr<XT>(X, (size_t)v, dim),
                                                        dim, metric, lane, tmask,
                                                        xscale ? xscale[v] : 1.f);
                                if (lane == 0) {
                                    // Publish only the slot this branch took.
                                    // Writing one another branch reserved would
                                    // hand it a distance for a node it is still
                                    // computing.
                                    if (slot >= 0 && state == CACHE_MINE) {
                                        cache_publish(cid, cdd, slot, v,
                                                      cache_epoch, d);
                                        atomicAdd(&ctr[5], 1);
                                    }
                                    atomicAdd(&ctr[1], 1);
                                    TRACE_EV(TR_EVAL, v, d, s_c0, 0);
                                }
                            }
                        } else if (lane == 0) {
                            atomicAdd(&ctr[4], 1);
                            TRACE_EV(TR_READ, v, d, s_c0, 0);
                        }
                        const bool taken = exclusive && others;
                        if (lane == 0 && taken) atomicAdd(&s_cov, 1);
                        // d == FLT_MAX here means the code filter declined to
                        // score this candidate, so there is no distance to
                        // queue. Writing the slot anyway put a real id at
                        // FLT_MAX into the buffer, and the live-candidate test
                        // below admits anything while the queue is still short
                        // of L -- after which the entry can be selected as a
                        // parent and can reach the output.
                        if (lane == 0 && !taken && d != FLT_MAX) {
                            c_id[nidx] = v; c_d[nidx] = d; c_l[nidx] = plin;
                        }
                    }
                }
            }
        }
        // One barrier for the whole neighbour list, not one per round. The
        // rounds were independent once the table lookups moved to their own
        // phase: a team writes only its own candidate slot and reads only the
        // buffer that phase filled, so nothing a later round needs is produced
        // by an earlier one.
        __syncthreads();
        if (tid == 0 && HcE > 0) ctr[10] += s_nbr;     // claim-table lookups of the probe phase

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
            if (tid < psort) {
                kv = c_id[tid]; kd = c_d[tid]; kl = c_l[tid];
                keep = (kv >= 0) && (worst == FLT_MAX || kd <= worst);
                // Only a candidate queued without a successful claim can already be in this
                // list: with H > 1 the branch's visited table refuses repeats; with H == 1
                // (visited table elided) scan only when the claim-table probe failed.
                const bool unclaimed = (H == 1) && (Hc == 0 || p_slot[tid] < 0);
                if (keep && unclaimed && in_list(s_id, L, kv)) {
                    keep = false; atomicAdd(&ctr[7], 1);
                    TRACE_EV(TR_DUPLIST, kv, kd, s_c0, 0);
                }
            }
            if (tid == 0) s_nkeep = 0;
            __syncthreads();
            int pos = -1;
            if (keep) pos = atomicAdd(&s_nkeep, 1);
            __syncthreads();
            if (tid < psort) { c_id[tid] = -1; c_d[tid] = FLT_MAX; c_l[tid] = 0; }
            __syncthreads();
            if (keep) { c_id[pos] = kv; c_d[pos] = kd; c_l[pos] = kl; }
            if (tid == 0) { s_c8 += s_nkeep; s_c9 += 1; }
            __syncthreads();
        }
        int msort = 2; while (msort < s_nkeep) msort <<= 1;
        if (msort > psort) msort = psort;
        if (msort <= 128) {
            // The same bitonic network in one warp's registers (element
            // r * 32 + lane in register r): one barrier instead of one per stage,
            // and the same compare-exchange decisions.
            if (tid < 32) {
                if (msort <= 32)      warp_bitonic<1>(c_id, c_d, c_l, tid, msort);
                else if (msort <= 64) warp_bitonic<2>(c_id, c_d, c_l, tid, msort);
                else                  warp_bitonic<4>(c_id, c_d, c_l, tid, msort);
            }
            __syncthreads();
        } else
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
    if (tid == 0) { ctr[0] = s_c0; ctr[8] = s_c8; ctr[9] = s_c9; }
}

template <int TEAM, typename XT>
__global__ __launch_bounds__(BLOCK, Resident<XT>::BLOCKS)
void advance_kernel(const XT* __restrict__ X,
                               const int*   __restrict__ G,
                               const float* __restrict__ Qv,
                               int* ids, float* dist, unsigned char* expd,
                               unsigned char* lin, int* visited, int* counters,
                               int dim, int D, int J, int L, int H,
                               int metric, int delta, int max_expansions,
                               int policy, int V, float stop_eps, int kstop,
                               int* cache_id, float* cache_d, int Hc, float* bound,
                               int cache_epoch,
                               int exclusive, int stall_patience,
                               float crowd_frac, const int* active,
                               const int* __restrict__ codes,
                               const float* __restrict__ alpha,
                               const float* __restrict__ cmu,
                               int cwords, float cmargin,
                               const int* __restrict__ deg, int Dmax,
                               const float* __restrict__ xscale, int tc4) { advance_body<TEAM, XT, false>(X, G, Qv, ids, dist, expd, lin, visited, counters, dim, D, J, L, H, metric, delta, max_expansions, policy, V, stop_eps, kstop, cache_id, cache_d, Hc, bound, cache_epoch, exclusive, stall_patience, crowd_frac, active, codes, alpha, cmu, cwords, cmargin, deg, Dmax, xscale, tc4); }

// The Tensor Core 4-bit path wants registers more than blocks: at the narrow
// arm's 12 blocks (40 registers) its tile state spills to the stack, and at 8
// blocks (64 registers) the search runs 12-36% faster on an A100 while the
// CUDA-core nib4 path is fastest at 12. So it is its own instantiation.

// ---- r5: helpers for the fast control loops ----
// Warp bitonic of n (power of two, <= 32*E) slots of which the first nvalid hold
// candidates (src), the rest padding (-1, FLT_MAX, 0); sorted result to dst.
// The same network as warp_bitonic / bitonic_sort, so the same total order.
template <int E>
__device__ __forceinline__ void warp_bitonic_to(const int* s_idp, const float* s_dp, const unsigned char* s_lp,
                                                int* o_id, float* o_d, unsigned char* o_l,
                                                int lane, int nvalid, int n) {
    float d[E]; int id[E]; int l[E];
    #pragma unroll
    for (int r = 0; r < E; ++r) {
        const int i = r * 32 + lane;
        d[r] = FLT_MAX; id[r] = -1; l[r] = 0;
        if (i < nvalid) { d[r] = s_dp[i]; id[r] = s_idp[i]; l[r] = s_lp[i]; }
    }
    for (int k = 2; k <= n; k <<= 1)
        for (int s = k >> 1; s > 0; s >>= 1) {
            if (s >= 32) {
#define R5_CSW(R, R2)                                                                   \
                {                                                                       \
                    const bool asc = ((((R) * 32 + lane) & k) == 0);                    \
                    const bool sw = asc ? lt(d[R2], id[R2], d[R], id[R]) : lt(d[R], id[R], d[R2], id[R2]); \
                    if (sw) {                                                           \
                        float td = d[R]; d[R] = d[R2]; d[R2] = td;                      \
                        int ti = id[R]; id[R] = id[R2]; id[R2] = ti;                    \
                        int tl = l[R]; l[R] = l[R2]; l[R2] = tl;                        \
                    }                                                                   \
                }
                if constexpr (E == 2) { R5_CSW(0, 1) }
                if constexpr (E == 4) {
                    if (s == 32) { R5_CSW(0, 1) R5_CSW(2, 3) }
                    else         { R5_CSW(0, 2) R5_CSW(1, 3) }
                }
#undef R5_CSW
            } else {
                #pragma unroll
                for (int r = 0; r < E; ++r) {
                    const float od = __shfl_xor_sync(0xffffffffu, d[r], s);
                    const int oid = __shfl_xor_sync(0xffffffffu, id[r], s);
                    const int ol = __shfl_xor_sync(0xffffffffu, l[r], s);
                    const int i = r * 32 + lane;
                    const bool wantmin = (((i & k) == 0) == ((i & s) == 0));
                    const bool take = wantmin ? lt(od, oid, d[r], id[r]) : lt(d[r], id[r], od, oid);
                    if (take) { d[r] = od; id[r] = oid; l[r] = ol; }
                }
            }
        }
    #pragma unroll
    for (int r = 0; r < E; ++r) {
        const int i = r * 32 + lane;
        if (i < n) { o_d[i] = d[r]; o_id[i] = id[r]; o_l[i] = (unsigned char)l[r]; }
    }
}
// Cache probe + visited insert for one neighbour v, the first probe of both
// tables read together and both claims issued together (r4_conc R4_FUSE); only
// a collision walks on. Same per-table operations and results as cache_slot()
// followed by hash_insert().
__device__ __forceinline__ void r5_probe2(int* cid, int Hc, int* vis, int H, int v, int cache_epoch, int* fail,
                                          int& slot, int& state, int& isnew) {
    const unsigned hpos = 2654435761u * (unsigned)v;
    slot = -1; state = CACHE_MINE; isnew = 1;
    const unsigned cpos = Hc > 0 ? (hpos & (unsigned)(Hc - 1)) : 0u;
    const unsigned vpos = H > 1 ? (hpos & (unsigned)(H - 1)) : 0u;
    int ccur = 0, vcur = 0;
    if (Hc > 0) ccur = ((volatile int*)cid)[cpos];
    if (H > 1) vcur = vis[vpos];
    const int ready = ((cache_epoch & CEPOCH_MASK) << CKEY_BITS) | (v + 1);
    const int resv = ready | CRESV;
    int cres = 0; bool ccas = false;
    if (Hc > 0) {
        if (ccur == ready)      { state = CACHE_READY; slot = (int)cpos; cres = 1; }
        else if (ccur == resv)  { state = CACHE_RESERVED; slot = (int)cpos; cres = 1; }
        else if ((((unsigned)ccur >> CKEY_BITS) & CEPOCH_MASK) != (unsigned)(cache_epoch & CEPOCH_MASK)) ccas = true;
        else cres = 2;
    }
    int vres = 1;
    if (H > 1) {
        if (vcur == 0) vres = 0;
        else if (vcur == v + 1) isnew = 0;
        else vres = 2;
    }
    int cold = 0, vold = 0;
    if (ccas) cold = atomicCAS(&cid[cpos], ccur, resv);
    if (H > 1 && vres == 0) vold = atomicCAS(&vis[vpos], 0, v + 1);
    if (ccas) {
        if (cold == ccur)       { state = CACHE_MINE; slot = (int)cpos; cres = 1; }
        else if (cold == ready) { state = CACHE_READY; slot = (int)cpos; cres = 1; }
        else if (cold == resv)  { state = CACHE_RESERVED; slot = (int)cpos; cres = 1; }
        else cres = 2;
    }
    if (Hc > 0 && cres == 2) {
        state = CACHE_MINE;
        slot = cache_slot_from(cid, Hc, v, cache_epoch, &state, (cpos + 1) & (unsigned)(Hc - 1), 1);
        if (slot < 0) state = CACHE_MINE;
    }
    if (H > 1 && vres == 0) {
        if (vold == 0) isnew = 1;
        else if (vold == v + 1) isnew = 0;
        else vres = 2;
    }
    if (H > 1 && vres == 2)
        isnew = hash_insert_from(vis, H, v, fail, (vpos + 1) & (unsigned)(H - 1), 1);
}

template <int TEAM, typename XT, bool TCK, int CFG = 0>
__device__ __forceinline__ void advance_fast(const XT* __restrict__ X,
                               const int*   __restrict__ G,
                               const float* __restrict__ Qv,
                               int* ids, float* dist, unsigned char* expd,
                               unsigned char* lin, int* visited, int* counters,
                               int dim, int D, int J, int L, int H,
                               int metric, int delta, int max_expansions,
                               int policy, int V, float stop_eps, int kstop,
                               int* cache_id, float* cache_d, int Hc, float* bound,
                               int cache_epoch,
                               int exclusive, int stall_patience,
                               float crowd_frac, const int* active,
                               const int* __restrict__ codes,
                               const float* __restrict__ alpha,
                               const float* __restrict__ cmu,
                               int cwords, float cmargin,
                               const int* __restrict__ deg, int Dmax,
                               const float* __restrict__ xscale, int tc4) {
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
    constexpr int NWB = TCK ? TcCfg<CFG>::NW : 4;          // warps in this block
    const int rtid = threadIdx.x;
    const int tid = (NWB == 4 || rtid < BLOCK) ? rtid : (1 << 29);   // helpers skip control loops
    const int team = tid / TEAM, lane = tid % TEAM, nteams = BLOCK / TEAM;
    const unsigned tmask = team_mask<TEAM>(tid);
    // One dynamic block, carved to the L and D actually in use (see init_kernel).
    // `Dmax` and not the row width D: with a per-node degree the adjacency
    // matrix is as wide as the *widest* node, and sizing the candidate buffers
    // to that width would charge every node for it.
    extern __shared__ char smem[];
    int nsort = 2; while (nsort < Dmax && nsort < MAXD) nsort <<= 1;
    int*   s_id = (int*)smem;
    int*   n_id = s_id + L;
    int*   c_id = n_id + L;
    float* s_d  = (float*)(c_id + nsort);
    float* n_d  = s_d + L;
    float* c_d  = n_d + L;
    typedef typename QShared<XT>::T QT;
    QT* sq      = (QT*)(c_d + nsort);
    unsigned char* s_e = (unsigned char*)(sq + dim);
    unsigned char* s_l = s_e + L;
    unsigned char* n_e = s_l + L;
    unsigned char* n_l = n_e + L;
    unsigned char* c_l = n_l + L;
    // Where the probe phase leaves what the teams need: the slot a neighbour
    // hashed to, the distance already in it, and whether this block claimed it.
    int*   p_slot = (int*)(c_l + nsort);
    float* p_d    = (float*)(p_slot + nsort);
    unsigned char* p_claim = (unsigned char*)(p_d + nsort);
    // Tensor Core 4-bit path: the fresh candidates of one expansion and the
    // query's 12-bit nibble rows, 16-byte aligned for the uint4 loads.
    constexpr bool NIB4 = std::is_same<XT, nib4>::value;
    const bool TC = NIB4 && TCK && tc4;   // compiled out of the CUDA-core instantiation
    int* k_v = nullptr; int* k_nidx = nullptr; int* k_slot = nullptr; int* k_st = nullptr;
    unsigned* qrow = nullptr;
    const int qstride = (dim >> 3) + 16;            // words a row, padded off the banks
    const int qbstride = (dim >> 2) + 8;            // int8 path: words a byte plane
    if (TC) {
        size_t off = (size_t)((p_claim + nsort) - (unsigned char*)smem);
        off = (off + 15) & ~(size_t)15;
        k_v = (int*)(smem + off);
        k_nidx = k_v + nsort; k_slot = k_nidx + nsort; k_st = k_slot + nsort;
        qrow = (unsigned*)(k_st + nsort);
    }
    __shared__ int s_nc;
    __shared__ int s_acc[3][(NWB > 4) ? MAXD : 1];   // wide block: split-K partial sums
    // agentC prefetch gate, using the residency of the TcCfg instance launched
    constexpr bool pfc = TCK && std::is_same<XT, nib4>::value && ((PFC_CFG >> CFG) & 1);
    bool pfon = false;
    if constexpr (pfc) {
        const long long nb = active ? (long long)gridDim.x : (long long)gridDim.x * gridDim.y;
        const long long rmax = (long long)TcCfg<CFG>::RES * c_pfc_nsm;
        const long long res = nb < rmax ? nb : rmax;
        pfon = ((c_pfc_mask >> CFG) & 1) && res * 64ll * (long long)(dim >> 1) <= c_pfc_bytes && nb >= PFC_MINB;
    }
    __shared__ float s_tlo, s_tdel, s_tred[2][BLOCK / 32];
    __shared__ unsigned long long s_tsum;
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

    const size_t bid = (size_t)q * J + j;
    int*  vis = visited  + bid * H;
    int*  ctr = counters + bid * NCTR;
    int*  qid = ids      + bid * L;
    float* qd = dist     + bid * L;
    unsigned char* qe = expd + bid * L;
    unsigned char* ql = lin  + bid * L;
    int*   cid = (Hc > 0) ? cache_id + (size_t)q * Hc : nullptr;
    float* cdd = (Hc > 0) ? cache_d  + (size_t)q * Hc : nullptr;

    for (int t = tid; t < dim; t += BLOCK) qstore(&sq[t], Qv[(size_t)q * dim + t]);
    if (TC) {
        // q ~= lo + del * qq, qq in 0..4095, stored as three nibble rows (high,
        // mid, low) plus a row of ones; word w holds dimensions 8w..8w+7, low
        // nibble first, exactly as the corpus codes are packed.
        const int wid = tid >> 5, l32 = tid & 31;
        float lo = FLT_MAX, hi = -FLT_MAX;
        for (int t = tid; t < dim; t += BLOCK) {
            const float x = Qv[(size_t)q * dim + t]; lo = fminf(lo, x); hi = fmaxf(hi, x);
        }
        for (int o = 16; o > 0; o >>= 1) {
            lo = fminf(lo, __shfl_xor_sync(0xffffffffu, lo, o));
            hi = fmaxf(hi, __shfl_xor_sync(0xffffffffu, hi, o));
        }
        if (l32 == 0 && wid < BLOCK / 32) { s_tred[0][wid] = lo; s_tred[1][wid] = hi; }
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
            unsigned r0 = 0u, r1 = 0u, r2 = 0u;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const float x = Qv[(size_t)q * dim + w * 8 + i];
                const int qq = min(4095, max(0, __float2int_rn((x - qlo) * qinv)));
                part += (unsigned)qq;
                r0 |= (unsigned)(qq >> 8) << (4 * i);
                r1 |= (unsigned)((qq >> 4) & 15) << (4 * i);
                r2 |= (unsigned)(qq & 15) << (4 * i);
            }
            if (tc4 == 2) {
                // byte planes: word 2w = even coordinates, 2w+1 = odd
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
            } else {
                qrow[0 * qstride + w] = r0; qrow[1 * qstride + w] = r1;
                qrow[2 * qstride + w] = r2; qrow[3 * qstride + w] = 0x11111111u;
            }
        }
        atomicAdd(&s_tsum, part);
        __syncthreads();
    }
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
        atomicAdd(&s_qmu, a); atomicAdd(&s_qsum, b);
    }
    __syncthreads();                       // s_qmu / s_qsum are read below
    for (int i = tid; i < L; i += BLOCK) {
        s_id[i] = qid[i]; s_d[i] = qd[i]; s_e[i] = qe[i]; s_l[i] = ql[i];
    }
    // Retirement is re-derived every call rather than stored: it is a function
    // of the state, it is monotone, and a re-check costs no expansion.
    for (int i = tid; i < 8; i += BLOCK) s_retired[i] = 0u;
    if (tid == 0) { s_best_k = FLT_MAX; s_stall = 0; s_crowd_run = 0; }
    // r4: the block's own counters 0, 8 and 9 live in shared memory for the call:
    // only tid 0 of this block touches them, and a global read-modify-write on
    // the step's critical path is an L2 round trip each.
    __syncthreads();
    if (exclusive == 1 && Hc > 0 && ctr[0] == 0) {   // claims at evaluation: claim the seeds first
        claim_seeds(s_id, s_d, s_e, L, cid, cdd, Hc, cache_epoch, tid, ctr TRACE_ARGS);
        __syncthreads();
    }

    // ======================================================================
    // r4 fast control path (TC, tc4 == 2, POLICY_BEST or V <= 1).
    // Same decisions and the same arithmetic as advance_body's TC path; only
    // the control around them is restructured:
    //  - 4 barriers a step (merge | probe+decide | gather | rank) instead of ~25
    //  - parent select = ballot over the merge outputs (no tid0 scan), done in
    //    the merge phase; queue double-buffered (no copy-back)
    //  - deg[p] and the G row are loaded together; G kept in a register; the
    //    cache probe and the visited/fresh decision are one phase
    //  - keep-compaction folded into the producers (cached hits, finish);
    //    bitonic sort replaced by an exact rank sort of the kept candidates
    //  - counters in registers / shared, flushed once at exit
    //  - the shared bound is prefetched one phase ahead (min with own radius
    //    makes this equal to reading it at select time, up to other blocks'
    //    racing updates, which were never ordered anyway)
    // ======================================================================
    {
    const int wid = tid >> 5, l32 = tid & 31;
    const unsigned lt_mask = (1u << l32) - 1u;
    const int kr = (kstop < L) ? kstop : L;
    const bool early = (stop_eps >= 0.f);
    int*   c2_id = p_slot;
    float* c2_d  = p_d;
    unsigned char* c2_l = p_claim;
    __shared__ int s_first;
    __shared__ float s_gb;
    int nexp = ctr[0];
    int c1 = 0, c4 = 0, c5 = 0, c8 = 0, c9 = 0, c10 = 0;
    float best_k = FLT_MAX; int stall = 0;
    auto warp_append = [&](bool pred, int* counter) -> int {
        const unsigned b = __ballot_sync(0xffffffffu, pred);
        int basep = 0;
        if (b) {
            const int leader = __ffs(b) - 1;
            if (l32 == leader) basep = atomicAdd(counter, __popc(b));
            basep = __shfl_sync(0xffffffffu, basep, leader);
        }
        return basep + __popc(b & lt_mask);
    };
    auto not_retired = [&](unsigned li) -> bool { return !(s_retired[li >> 5] & (1u << (li & 31))); };
    // initial select scan over the loaded queue
    if (tid == 0) {
        s_first = L; s_nc = 0; s_nkeep = 0; s_nbr = 0; s_cov = 0;
        s_gb = (bound && early) ? ((volatile float*)bound)[q] : FLT_MAX;
    }
    if constexpr (TcCfg<CFG>::NW > 4)
        for (int i = rtid; i < MAXD; i += TcCfg<CFG>::NW * 32) { s_acc[0][i] = 0; s_acc[1][i] = 0; s_acc[2][i] = 0; }
    __syncthreads();
    for (int ob = 0; ob < L; ob += BLOCK) {
        const int o = ob + tid;
        bool pr = false;
        if (o < L) pr = s_id[o] >= 0 && s_e[o] == 0 && not_retired(s_l[o]);
        const unsigned b = __ballot_sync(0xffffffffu, pr);
        if (b && l32 == 0) atomicMin(&s_first, ob + wid * 32 + __ffs(b) - 1);
    }
    __syncthreads();
    int step = 0;
    while (true) {
        // ---- decide (uniform: shared values read after a barrier) ----
        if (step >= delta) break;
        if (nexp >= max_expansions) break;
        int slot = s_first;
        if (slot >= L) slot = -1;
        else if (early) {
            float radius = (kr > 0 && s_id[kr - 1] >= 0) ? s_d[kr - 1] : FLT_MAX;
            if (bound) { const float gb = s_gb; if (gb < radius) radius = gb; }
            const float limit = (radius == FLT_MAX) ? FLT_MAX : (radius >= 0.f ? radius * (1.f + stop_eps) : radius * (1.f - stop_eps));
            if (!(s_d[slot] <= limit)) slot = -1;
        }
        if (slot < 0) { if (tid == 0) ctr[3] = 1; break; }
        const int p = s_id[slot];
        const unsigned char plin = s_l[slot];
        nexp += 1;
        if (tid == 0) { s_e[slot] = 1; TRACE_EV(TR_EXPAND, p, s_d[slot], nexp, slot); }
        const float worst = (s_id[L - 1] >= 0) ? s_d[L - 1] : FLT_MAX;

        // ---- phase A: G row + deg together, cache probe, visited, decide ----
        int dp = D, v = -1;
        if (tid < D) v = __ldg(G + (size_t)p * D + tid);
        if (deg) dp = __ldg(deg + p);
        float gbn = FLT_MAX;
        if (tid == 0 && bound && early) gbn = ((volatile float*)bound)[q];   // consumed next step
        if (tid >= dp) v = -1;
        int psort = 2; while (psort < dp && psort < MAXD) psort <<= 1;
        const bool isv = v >= 0;
        int slotc = -1, state = CACHE_MINE;
        float dd = FLT_MAX;
        bool isnew = isv;
        if (isv) {
            int nw = 1;
            r5_probe2(cid, Hc, vis, H, v, cache_epoch, &ctr[2], slotc, state, nw);
            isnew = nw != 0;
            if (Hc > 0) {
                if (slotc >= 0 && state == CACHE_READY) dd = ((volatile float*)cdd)[slotc];
                if (pfc && pfon && (slotc < 0 || state == CACHE_MINE))
                    pfc_row(reinterpret_cast<const unsigned char*>(X) + (size_t)v * (dim >> 1), dim >> 1);
            }
        }
        if (isnew && pfc && pfon && Hc <= 0)
            pfc_row(reinterpret_cast<const unsigned char*>(X) + (size_t)v * (dim >> 1), dim >> 1);
        const bool others = (slotc >= 0) && (state != CACHE_MINE);
        const bool excl = isnew && exclusive && others;
        const bool fresh = isnew && !excl && dd == FLT_MAX;
        const bool cached = isnew && !excl && dd != FLT_MAX;
        if (isnew && Hc > 0 && slotc < 0) TRACE_EV(TR_PFAIL, v, 0.f, nexp, 0);
        if (excl) TRACE_EV(TR_REFUSE, v, 0.f, nexp, state);
        if (cached) TRACE_EV(TR_READ, v, dd, nexp, 0);
        c4 += (int)excl + (int)cached;
        c10 += (int)(Hc > 0 && isv);              // claim-table lookups
        const bool keepc = cached && (worst == FLT_MAX || dd <= worst);
        {
            const int kf = warp_append(fresh, &s_nc);
            if (fresh) { k_v[kf] = v; k_slot[kf] = slotc; k_st[kf] = state; }
            const int kk = warp_append(keepc, &s_nkeep);
            if (keepc) { c_id[kk] = v; c_d[kk] = dd; c_l[kk] = plin; }
        }
        if (crowd_frac > 0.f) {
            const unsigned bn = __ballot_sync(0xffffffffu, isv);
            const unsigned bc = __ballot_sync(0xffffffffu, (isv && !isnew) || excl);
            if (l32 == 0) { if (bn) atomicAdd(&s_nbr, __popc(bn)); if (bc) atomicAdd(&s_cov, __popc(bc)); }
        }
        __syncthreads();

        // ---- gather + MMA + finish (publish, keep-append) ----
        {
            const int nc = s_nc;
            const float qlo = s_tlo, qdel = s_tdel;
            const long long qsum8 = 8ll * (long long)s_tsum;
            if constexpr (TcCfg<CFG>::NW > 4) {
                // r5 wide block: every warp of the block takes (tile, k-range) items
                // (r4_conc cfg3 split-K, exact integer partial sums); finish and
                // keep-append as below, lane = rtid & 31.
                constexpr int NWW = TcCfg<CFG>::NW;
                const int rw = rtid >> 5, rl = rtid & 31, g = rl >> 2;
                const unsigned rlt = (1u << rl) - 1u;
                auto wapp = [&](bool pred) -> int {
                    const unsigned b = __ballot_sync(0xffffffffu, pred);
                    int basep = 0;
                    if (b) {
                        const int leader = __ffs(b) - 1;
                        if (rl == leader) basep = atomicAdd(&s_nkeep, __popc(b));
                        basep = __shfl_sync(0xffffffffu, basep, leader);
                    }
                    return basep + __popc(b & rlt);
                };
                auto fin = [&](bool ok, int idx, long long Sx, long long sn_raw, float xsv) {
                    float dv = FLT_MAX; int vv = -1, sl = -1; bool pub = false;
                    if (ok) {
                        const long long sn = sn_raw - 8ll * dim;
                        const float acc = qlo * (float)sn + qdel * (float)(Sx - qsum8);
                        dv = 1.f - xsv * acc; vv = k_v[idx];
                        sl = k_slot[idx]; pub = sl >= 0 && k_st[idx] == CACHE_MINE;
                    }
                    if (pub) cache_publish(cid, cdd, sl, vv, cache_epoch, dv);
                    c5 += (int)pub; c1 += (int)ok;
                    if (ok) TRACE_EV(TR_EVAL, vv, dv, nexp, 0);
                    bool kk = ok && (worst == FLT_MAX || dv <= worst);
                    if (kk && H == 1 && sl < 0 && in_list(s_id, L, vv)) {
                        kk = false; atomicAdd(&ctr[7], 1); TRACE_EV(TR_DUPLIST, vv, dv, nexp, 0);
                    }
                    const int pk = wapp(kk);
                    if (kk) { c_id[pk] = vv; c_d[pk] = dv; c_l[pk] = plin; }
                };
                const int ntile = (nc + 15) >> 4, nk = dim >> 7;
                int S = 1;
                while (S * 2 * ntile <= NWW && nk % (S * 2) == 0) S <<= 1;
                const int nkc = nk / S;
                for (int it = rw; it < ntile * S; it += NWW) {
                    const int base = (it / S) * 16, k0 = (it % S) * nkc;
                    int hA, nA, lA, hB, nB, lB;
                    float sA = 1.f, sB = 1.f;
                    if (S == 1 && xscale && (rl & 3) == 0) {
                        if (base + g < nc)
                            asm volatile("ld.global.nc.f32 %0, [%1];" : "=f"(sA) : "l"(xscale + k_v[base + g]));
                        if (base + g + 8 < nc)
                            asm volatile("ld.global.nc.f32 %0, [%1];" : "=f"(sB) : "l"(xscale + k_v[base + g + 8]));
                    }
                    tc8_part<CFG>(reinterpret_cast<const unsigned char*>(X), dim, qrow, qbstride,
                                  k_v, base, nc, rl, k0, nkc, hA, nA, lA, hB, nB, lB);
                    const bool okA = (rl & 3) == 0 && base + g < nc;
                    const bool okB = (rl & 3) == 0 && base + g + 8 < nc;
                    if (S == 1) {
                        fin(okA, base + g, 256ll * hA + lA, nA, sA);
                        fin(okB, base + g + 8, 256ll * hB + lB, nB, sB);
                    } else {
                        if (okA) { atomicAdd(&s_acc[0][base + g], hA); atomicAdd(&s_acc[1][base + g], nA); atomicAdd(&s_acc[2][base + g], lA); }
                        if (okB) { atomicAdd(&s_acc[0][base + g + 8], hB); atomicAdd(&s_acc[1][base + g + 8], nB); atomicAdd(&s_acc[2][base + g + 8], lB); }
                    }
                }
                if (S > 1) {
                    __syncthreads();
                    for (int i0 = rw * 32; i0 < nc; i0 += NWW * 32) {
                        const int i = i0 + rl;
                        const bool ok = i < nc;
                        long long Sx = 0, snx = 0; float xsv = 1.f;
                        if (ok) {
                            Sx = 256ll * s_acc[0][i] + s_acc[2][i]; snx = s_acc[1][i];
                            xsv = xscale ? xscale[k_v[i]] : 1.f;
                            s_acc[0][i] = 0; s_acc[1][i] = 0; s_acc[2][i] = 0;   // ready for the next step
                        }
                        fin(ok, i, Sx, snx, xsv);
                    }
                }
            } else
            for (int base = wid * 16; base < nc; base += (BLOCK / 32) * 16) {
                int hA, nA, lA, hB, nB, lB;
                const int g = l32 >> 2;
                float sA = 1.f, sB = 1.f;
                if (xscale && (l32 & 3) == 0) {
                    if (base + g < nc)
                        asm volatile("ld.global.nc.f32 %0, [%1];" : "=f"(sA) : "l"(xscale + k_v[base + g]));
                    if (base + g + 8 < nc)
                        asm volatile("ld.global.nc.f32 %0, [%1];" : "=f"(sB) : "l"(xscale + k_v[base + g + 8]));
                }
                tc8_tile<CFG>(reinterpret_cast<const unsigned char*>(X), dim, qrow, qbstride,
                              k_v, base, nc, l32, hA, nA, lA, hB, nB, lB);
                const long long SA = 256ll * hA + lA, SB = 256ll * hB + lB;
                const bool okA = (l32 & 3) == 0 && base + g < nc;
                const bool okB = (l32 & 3) == 0 && base + g + 8 < nc;
                float dA = FLT_MAX, dB = FLT_MAX;
                int vA = -1, vB = -1;
                bool pubA = false, pubB = false;
                int slA = -1, slB = -1;
                if (okA) {
                    const long long sn = (long long)nA - 8ll * dim;
                    const float acc = qlo * (float)sn + qdel * (float)(SA - qsum8);
                    dA = 1.f - sA * acc; vA = k_v[base + g];
                    slA = k_slot[base + g]; pubA = slA >= 0 && k_st[base + g] == CACHE_MINE;
                }
                if (okB) {
                    const long long sn = (long long)nB - 8ll * dim;
                    const float acc = qlo * (float)sn + qdel * (float)(SB - qsum8);
                    dB = 1.f - sB * acc; vB = k_v[base + g + 8];
                    slB = k_slot[base + g + 8]; pubB = slB >= 0 && k_st[base + g + 8] == CACHE_MINE;
                }
                if (pubA || pubB) {
                    // cache_publish, both slots under one fence: each distance is
                    // still visible before its key.
                    if (pubA) ((volatile float*)cdd)[slA] = dA;
                    if (pubB) ((volatile float*)cdd)[slB] = dB;
                    __threadfence();
                    if (pubA) ((volatile int*)cid)[slA] = ((cache_epoch & CEPOCH_MASK) << CKEY_BITS) | (vA + 1);
                    if (pubB) ((volatile int*)cid)[slB] = ((cache_epoch & CEPOCH_MASK) << CKEY_BITS) | (vB + 1);
                }
                c5 += (int)pubA + (int)pubB; c1 += (int)okA + (int)okB;
                if (okA) TRACE_EV(TR_EVAL, vA, dA, nexp, 0);
                if (okB) TRACE_EV(TR_EVAL, vB, dB, nexp, 0);
                bool kA = okA && (worst == FLT_MAX || dA <= worst);
                bool kB = okB && (worst == FLT_MAX || dB <= worst);
                // duplicate-safe lists (see in_list): with H == 1 a candidate queued
                // without a successful claim is checked against the list
                if (kA && H == 1 && slA < 0 && in_list(s_id, L, vA)) {
                    kA = false; atomicAdd(&ctr[7], 1); TRACE_EV(TR_DUPLIST, vA, dA, nexp, 0);
                }
                if (kB && H == 1 && slB < 0 && in_list(s_id, L, vB)) {
                    kB = false; atomicAdd(&ctr[7], 1); TRACE_EV(TR_DUPLIST, vB, dB, nexp, 0);
                }
                const int pa = warp_append(kA, &s_nkeep);
                const int pb = warp_append(kB, &s_nkeep);
                if (kA) { c_id[pa] = vA; c_d[pa] = dA; c_l[pa] = plin; }
                if (kB) { c_id[pb] = vB; c_d[pb] = dB; c_l[pb] = plin; }
            }
        }
        __syncthreads();

        // ---- rank sort of the kept candidates into c2 ----
        const int nkeep = s_nkeep;
        int msort = 2; while (msort < nkeep) msort <<= 1;
        if (msort > psort) msort = psort;
        if (CFG == 2 && msort <= 128) {
            if (tid < 32) {
                if (msort <= 32)      warp_bitonic_to<1>(c_id, c_d, c_l, c2_id, c2_d, c2_l, tid, nkeep, msort);
                else if (msort <= 64) warp_bitonic_to<2>(c_id, c_d, c_l, c2_id, c2_d, c2_l, tid, nkeep, msort);
                else                  warp_bitonic_to<4>(c_id, c_d, c_l, c2_id, c2_d, c2_l, tid, nkeep, msort);
            }
        } else
        if (tid < nkeep) {
            const float md = c_d[tid]; const int mi = c_id[tid]; const unsigned char ml = c_l[tid];
            int r = 0;
            for (int jx = 0; jx < nkeep; ++jx) {
                const float od = c_d[jx]; const int oi = c_id[jx];
                r += (od < md) || (od == md && (oi < mi || (oi == mi && jx < tid)));
            }
            c2_id[r] = mi; c2_d[r] = md; c2_l[r] = ml;
        } else if (tid < msort) {
            c2_id[tid] = -1; c2_d[tid] = FLT_MAX; c2_l[tid] = 0;
        }
        if (tid == 0) {
            c8 += nkeep; c9 += 1;
            s_nc = 0; s_first = L;
            if (bound && early) s_gb = gbn;
            if (crowd_frac > 0.f) {
                const float cov = (s_nbr > 0) ? ((float)s_cov / (float)s_nbr) : 0.f;
                if (cov >= crowd_frac) {
                    if (++s_crowd_run >= 2) {
                        const unsigned li = (unsigned)plin;
                        s_retired[li >> 5] |= (1u << (li & 31));
                        ctr[7] += 1;
                        s_crowd_run = 0;
                    }
                } else {
                    s_crowd_run = 0;
                }
            }
        }
        __syncthreads();

        // ---- merge-path (unchanged) + next-parent ballot ----
        for (int ob = 0; ob < L; ob += BLOCK) {
            const int o = ob + tid;
            bool pr = false;
            if (o < L) {
                int lo = max(0, o - msort), hi = min(o, L);
                while (lo < hi) {
                    const int i = (lo + hi) >> 1, jj = o - i;
                    if (jj > 0 && !lt(c2_d[jj - 1], c2_id[jj - 1], s_d[i], s_id[i])) lo = i + 1;
                    else                                                           hi = i;
                }
                const int i = lo, jj = o - i;
                const bool takeA = (jj >= msort) ||
                                   (i < L && lt(s_d[i], s_id[i], c2_d[jj], c2_id[jj]));
                int oid; float od; unsigned char oe, ol;
                if (takeA) { oid = s_id[i]; od = s_d[i]; oe = s_e[i]; ol = s_l[i]; }
                else       { oid = c2_id[jj]; od = c2_d[jj]; oe = 0; ol = c2_l[jj]; }
                if (oid < 0) { od = FLT_MAX; oe = 1; ol = 0; }
                n_id[o] = oid; n_d[o] = od; n_e[o] = oe; n_l[o] = ol;
                pr = oid >= 0 && oe == 0 && not_retired(ol);
            }
            const unsigned b = __ballot_sync(0xffffffffu, pr);
            if (b && l32 == 0) atomicMin(&s_first, ob + wid * 32 + __ffs(b) - 1);
        }
        if (tid == 0) { s_nkeep = 0; s_nbr = 0; s_cov = 0; }
        __syncthreads();
        { int* t1 = s_id; s_id = n_id; n_id = t1; }
        { float* t2 = s_d; s_d = n_d; n_d = t2; }
        { unsigned char* t3 = s_e; s_e = n_e; n_e = t3; }
        { unsigned char* t4 = s_l; s_l = n_l; n_l = t4; }
        if (bound && tid == 0) {
            if (kr > 0 && s_id[kr - 1] >= 0) bound_min(bound + q, s_d[kr - 1]);
        }
        step += 1;
        if (stall_patience > 0) {
            const float bk = (kr > 0 && s_id[kr - 1] >= 0) ? s_d[kr - 1] : FLT_MAX;
            if (bk < best_k) { best_k = bk; stall = 0; } else { stall += 1; }
            if (stall >= stall_patience) { if (tid == 0) ctr[6] = 1; break; }
        }
    }
    // counters, once
    if (tid == 0) { ctr[0] = nexp; ctr[8] += c8; ctr[9] += c9; }
    c1 = __reduce_add_sync(0xffffffffu, c1);
    c4 = __reduce_add_sync(0xffffffffu, c4);
    c5 = __reduce_add_sync(0xffffffffu, c5);
    c10 = __reduce_add_sync(0xffffffffu, c10);
    if ((rtid & 31) == 0) {
        if (c10) atomicAdd(&ctr[10], c10);
        if (c1) atomicAdd(&ctr[1], c1);
        if (c4) atomicAdd(&ctr[4], c4);
        if (c5) atomicAdd(&ctr[5], c5);
    }
    for (int i = tid; i < L; i += BLOCK) {
        qid[i] = s_id[i]; qd[i] = s_d[i]; qe[i] = s_e[i]; ql[i] = s_l[i];
    }
    }
}

template <int TEAM, typename XT, bool TCK, int CFG = 0>
__device__ __forceinline__ void advance_fast0(const XT* __restrict__ X,
                               const int*   __restrict__ G,
                               const float* __restrict__ Qv,
                               int* ids, float* dist, unsigned char* expd,
                               unsigned char* lin, int* visited, int* counters,
                               int dim, int D, int J, int L, int H,
                               int metric, int delta, int max_expansions,
                               int policy, int V, float stop_eps, int kstop,
                               int* cache_id, float* cache_d, int Hc, float* bound,
                               int cache_epoch,
                               int exclusive, int stall_patience,
                               float crowd_frac, const int* active,
                               const int* __restrict__ codes,
                               const float* __restrict__ alpha,
                               const float* __restrict__ cmu,
                               int cwords, float cmargin,
                               const int* __restrict__ deg, int Dmax,
                               const float* __restrict__ xscale, int tc4) {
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
    constexpr int NWB = TCK ? TcCfg<CFG>::NW : 4;          // warps in this block
    const int rtid = threadIdx.x;
    const int tid = (NWB == 4 || rtid < BLOCK) ? rtid : (1 << 29);   // helpers skip control loops
    const int team = tid / TEAM, lane = tid % TEAM, nteams = BLOCK / TEAM;
    const unsigned tmask = team_mask<TEAM>(tid);
    // One dynamic block, carved to the L and D actually in use (see init_kernel).
    // `Dmax` and not the row width D: with a per-node degree the adjacency
    // matrix is as wide as the *widest* node, and sizing the candidate buffers
    // to that width would charge every node for it.
    extern __shared__ char smem[];
    int nsort = 2; while (nsort < Dmax && nsort < MAXD) nsort <<= 1;
    int*   s_id = (int*)smem;
    int*   n_id = s_id + L;
    int*   c_id = n_id + L;
    float* s_d  = (float*)(c_id + nsort);
    float* n_d  = s_d + L;
    float* c_d  = n_d + L;
    typedef typename QShared<XT>::T QT;
    QT* sq      = (QT*)(c_d + nsort);
    unsigned char* s_e = (unsigned char*)(sq + dim);
    unsigned char* s_l = s_e + L;
    unsigned char* n_e = s_l + L;
    unsigned char* n_l = n_e + L;
    unsigned char* c_l = n_l + L;
    // Where the probe phase leaves what the teams need: the slot a neighbour
    // hashed to, the distance already in it, and whether this block claimed it.
    int*   p_slot = (int*)(c_l + nsort);
    float* p_d    = (float*)(p_slot + nsort);
    unsigned char* p_claim = (unsigned char*)(p_d + nsort);
    // Tensor Core 4-bit path: the fresh candidates of one expansion and the
    // query's 12-bit nibble rows, 16-byte aligned for the uint4 loads.
    constexpr bool NIB4 = std::is_same<XT, nib4>::value;
    const bool TC = NIB4 && TCK && tc4;   // compiled out of the CUDA-core instantiation
    int* k_v = nullptr; int* k_nidx = nullptr; int* k_slot = nullptr; int* k_st = nullptr;
    unsigned* qrow = nullptr;
    const int qstride = (dim >> 3) + 16;            // words a row, padded off the banks
    const int qbstride = (dim >> 2) + 8;            // int8 path: words a byte plane
    if (TC) {
        size_t off = (size_t)((p_claim + nsort) - (unsigned char*)smem);
        off = (off + 15) & ~(size_t)15;
        k_v = (int*)(smem + off);
        k_nidx = k_v + nsort; k_slot = k_nidx + nsort; k_st = k_slot + nsort;
        qrow = (unsigned*)(k_st + nsort);
    }
    __shared__ int s_nc;
    __shared__ int s_acc[3][(NWB > 4) ? MAXD : 1];   // wide block: split-K partial sums
    // agentC prefetch gate, using the residency of the TcCfg instance launched
    constexpr bool pfc = TCK && std::is_same<XT, nib4>::value && ((PFC_CFG >> CFG) & 1);
    bool pfon = false;
    if constexpr (pfc) {
        const long long nb = active ? (long long)gridDim.x : (long long)gridDim.x * gridDim.y;
        const long long rmax = (long long)TcCfg<CFG>::RES * c_pfc_nsm;
        const long long res = nb < rmax ? nb : rmax;
        pfon = ((c_pfc_mask >> CFG) & 1) && res * 64ll * (long long)(dim >> 1) <= c_pfc_bytes && nb >= PFC_MINB;
    }
    __shared__ float s_tlo, s_tdel, s_tred[2][BLOCK / 32];
    __shared__ unsigned long long s_tsum;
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

    const size_t bid = (size_t)q * J + j;
    int*  vis = visited  + bid * H;
    int*  ctr = counters + bid * NCTR;
    int*  qid = ids      + bid * L;
    float* qd = dist     + bid * L;
    unsigned char* qe = expd + bid * L;
    unsigned char* ql = lin  + bid * L;
    int*   cid = (Hc > 0) ? cache_id + (size_t)q * Hc : nullptr;
    float* cdd = (Hc > 0) ? cache_d  + (size_t)q * Hc : nullptr;

    for (int t = tid; t < dim; t += BLOCK) qstore(&sq[t], Qv[(size_t)q * dim + t]);
    if (TC) {
        // q ~= lo + del * qq, qq in 0..4095, stored as three nibble rows (high,
        // mid, low) plus a row of ones; word w holds dimensions 8w..8w+7, low
        // nibble first, exactly as the corpus codes are packed.
        const int wid = tid >> 5, l32 = tid & 31;
        float lo = FLT_MAX, hi = -FLT_MAX;
        for (int t = tid; t < dim; t += BLOCK) {
            const float x = Qv[(size_t)q * dim + t]; lo = fminf(lo, x); hi = fmaxf(hi, x);
        }
        for (int o = 16; o > 0; o >>= 1) {
            lo = fminf(lo, __shfl_xor_sync(0xffffffffu, lo, o));
            hi = fmaxf(hi, __shfl_xor_sync(0xffffffffu, hi, o));
        }
        if (l32 == 0 && wid < BLOCK / 32) { s_tred[0][wid] = lo; s_tred[1][wid] = hi; }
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
            unsigned r0 = 0u, r1 = 0u, r2 = 0u;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const float x = Qv[(size_t)q * dim + w * 8 + i];
                const int qq = min(4095, max(0, __float2int_rn((x - qlo) * qinv)));
                part += (unsigned)qq;
                r0 |= (unsigned)(qq >> 8) << (4 * i);
                r1 |= (unsigned)((qq >> 4) & 15) << (4 * i);
                r2 |= (unsigned)(qq & 15) << (4 * i);
            }
            if (tc4 == 2) {
                // byte planes: word 2w = even coordinates, 2w+1 = odd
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
            } else {
                qrow[0 * qstride + w] = r0; qrow[1 * qstride + w] = r1;
                qrow[2 * qstride + w] = r2; qrow[3 * qstride + w] = 0x11111111u;
            }
        }
        atomicAdd(&s_tsum, part);
        __syncthreads();
    }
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
        atomicAdd(&s_qmu, a); atomicAdd(&s_qsum, b);
    }
    __syncthreads();                       // s_qmu / s_qsum are read below
    for (int i = tid; i < L; i += BLOCK) {
        s_id[i] = qid[i]; s_d[i] = qd[i]; s_e[i] = qe[i]; s_l[i] = ql[i];
    }
    // Retirement is re-derived every call rather than stored: it is a function
    // of the state, it is monotone, and a re-check costs no expansion.
    for (int i = tid; i < 8; i += BLOCK) s_retired[i] = 0u;
    if (tid == 0) { s_best_k = FLT_MAX; s_stall = 0; s_crowd_run = 0; }
    // r4: the block's own counters 0, 8 and 9 live in shared memory for the call:
    // only tid 0 of this block touches them, and a global read-modify-write on
    // the step's critical path is an L2 round trip each.
    __syncthreads();
    if (exclusive == 1 && Hc > 0 && ctr[0] == 0) {   // claims at evaluation: claim the seeds first
        claim_seeds(s_id, s_d, s_e, L, cid, cdd, Hc, cache_epoch, tid, ctr TRACE_ARGS);
        __syncthreads();
    }

    // ======================================================================
    // r4 fast control path (TC, tc4 == 2, POLICY_BEST or V <= 1).
    // Same decisions and the same arithmetic as advance_body's TC path; only
    // the control around them is restructured:
    //  - 4 barriers a step (merge | probe+decide | gather | rank) instead of ~25
    //  - parent select = ballot over the merge outputs (no tid0 scan), done in
    //    the merge phase; queue double-buffered (no copy-back)
    //  - deg[p] and the G row are loaded together; G kept in a register; the
    //    cache probe and the visited/fresh decision are one phase
    //  - keep-compaction folded into the producers (cached hits, finish);
    //    bitonic sort replaced by an exact rank sort of the kept candidates
    //  - counters in registers / shared, flushed once at exit
    //  - the shared bound is prefetched one phase ahead (min with own radius
    //    makes this equal to reading it at select time, up to other blocks'
    //    racing updates, which were never ordered anyway)
    // ======================================================================
    {
    const int wid = tid >> 5, l32 = tid & 31;
    const unsigned lt_mask = (1u << l32) - 1u;
    const int kr = (kstop < L) ? kstop : L;
    const bool early = (stop_eps >= 0.f);
    int*   c2_id = p_slot;
    float* c2_d  = p_d;
    unsigned char* c2_l = p_claim;
    __shared__ int s_first;
    __shared__ float s_gb;
    int nexp = ctr[0];
    __shared__ int s_cc[6];          // c1 c4 c5 c8 c9 c10
    __shared__ float s_bk; __shared__ int s_stl;
    // queue double buffer by parity: s_* = buffer cur, n_* = buffer cur ^ 1
    int*   const id0 = s_id; float* const d0 = s_d; unsigned char* const e0 = s_e;
    int cur = 0;
#define R4_BUFS int* s_id = id0 + cur * L; int* n_id = id0 + (cur ^ 1) * L; \
    float* s_d = d0 + cur * L; float* n_d = d0 + (cur ^ 1) * L; \
    unsigned char* s_e = e0 + cur * 2 * L; unsigned char* s_l = s_e + L; \
    unsigned char* n_e = e0 + (cur ^ 1) * 2 * L; unsigned char* n_l = n_e + L; \
    (void)n_id; (void)n_d; (void)n_e; (void)n_l;
    auto warp_append = [&](bool pred, int* counter) -> int {
        const unsigned b = __ballot_sync(0xffffffffu, pred);
        int basep = 0;
        if (b) {
            const int leader = __ffs(b) - 1;
            if (l32 == leader) basep = atomicAdd(counter, __popc(b));
            basep = __shfl_sync(0xffffffffu, basep, leader);
        }
        return basep + __popc(b & lt_mask);
    };
    auto not_retired = [&](unsigned li) -> bool { return !(s_retired[li >> 5] & (1u << (li & 31))); };
    // initial select scan over the loaded queue
    if (tid == 0) {
        s_first = L; s_nc = 0; s_nkeep = 0; s_nbr = 0; s_cov = 0;
        for (int k = 0; k < 6; ++k) s_cc[k] = 0;
        s_bk = FLT_MAX; s_stl = 0;
        s_gb = (bound && early) ? ((volatile float*)bound)[q] : FLT_MAX;
    }
    __syncthreads();
    for (int ob = 0; ob < L; ob += BLOCK) {
        const int o = ob + tid;
        bool pr = false;
        if (o < L) pr = s_id[o] >= 0 && s_e[o] == 0 && not_retired(s_l[o]);
        const unsigned b = __ballot_sync(0xffffffffu, pr);
        if (b && l32 == 0) atomicMin(&s_first, ob + wid * 32 + __ffs(b) - 1);
    }
    __syncthreads();
    int step = 0;
    while (true) {
        R4_BUFS
        // ---- decide (uniform: shared values read after a barrier) ----
        if (step >= delta) break;
        if (nexp >= max_expansions) break;
        int slot = s_first;
        if (slot >= L) slot = -1;
        else if (early) {
            float radius = (kr > 0 && s_id[kr - 1] >= 0) ? s_d[kr - 1] : FLT_MAX;
            if (bound) { const float gb = s_gb; if (gb < radius) radius = gb; }
            const float limit = (radius == FLT_MAX) ? FLT_MAX : (radius >= 0.f ? radius * (1.f + stop_eps) : radius * (1.f - stop_eps));
            if (!(s_d[slot] <= limit)) slot = -1;
        }
        if (slot < 0) { if (tid == 0) ctr[3] = 1; break; }
        const int p = s_id[slot];
        const unsigned char plin = s_l[slot];
        nexp += 1;
        if (tid == 0) { s_e[slot] = 1; TRACE_EV(TR_EXPAND, p, s_d[slot], nexp, slot); }
        float worst = (s_id[L - 1] >= 0) ? s_d[L - 1] : FLT_MAX;

        // ---- phase A: G row + deg together, cache probe, visited, decide ----
        int dp = D, v = -1;
        if (tid < D) v = __ldg(G + (size_t)p * D + tid);
        if (deg) dp = __ldg(deg + p);
        float gbn = FLT_MAX;
        if (tid == 0 && bound && early) gbn = ((volatile float*)bound)[q];   // consumed next step
        if (tid >= dp) v = -1;
        int psort = 2; while (psort < dp && psort < MAXD) psort <<= 1;
        const bool isv = v >= 0;
        int slotc = -1, state = CACHE_MINE;
        float dd = FLT_MAX;
        bool isnew = isv;
        if (isv) {
            int nw = 1;
            r5_probe2(cid, Hc, vis, H, v, cache_epoch, &ctr[2], slotc, state, nw);
            isnew = nw != 0;
            if (Hc > 0) {
                if (slotc >= 0 && state == CACHE_READY) dd = ((volatile float*)cdd)[slotc];
                if (pfc && pfon && (slotc < 0 || state == CACHE_MINE))
                    pfc_row(reinterpret_cast<const unsigned char*>(X) + (size_t)v * (dim >> 1), dim >> 1);
            }
        }
        if (isnew && pfc && pfon && Hc <= 0)
            pfc_row(reinterpret_cast<const unsigned char*>(X) + (size_t)v * (dim >> 1), dim >> 1);
        const bool others = (slotc >= 0) && (state != CACHE_MINE);
        const bool excl = isnew && exclusive && others;
        const bool fresh = isnew && !excl && dd == FLT_MAX;
        const bool cached = isnew && !excl && dd != FLT_MAX;
        if (isnew && Hc > 0 && slotc < 0) TRACE_EV(TR_PFAIL, v, 0.f, nexp, 0);
        if (excl) TRACE_EV(TR_REFUSE, v, 0.f, nexp, state);
        if (cached) TRACE_EV(TR_READ, v, dd, nexp, 0);
        { const unsigned b4 = __ballot_sync(0xffffffffu, excl || cached);
          if (l32 == 0 && b4) atomicAdd(&s_cc[1], __popc(b4)); }
        if (Hc > 0) {                              // claim-table lookups
            const unsigned b10 = __ballot_sync(0xffffffffu, isv);
            if (l32 == 0 && b10) atomicAdd(&s_cc[5], __popc(b10));
        }
        const bool keepc = cached && (worst == FLT_MAX || dd <= worst);
        {
            const int kf = warp_append(fresh, &s_nc);
            if (fresh) { k_v[kf] = v; k_slot[kf] = slotc; k_st[kf] = state; }
            const int kk = warp_append(keepc, &s_nkeep);
            if (keepc) { c_id[kk] = v; c_d[kk] = dd; c_l[kk] = plin; }
        }
        if (crowd_frac > 0.f) {
            const unsigned bn = __ballot_sync(0xffffffffu, isv);
            const unsigned bc = __ballot_sync(0xffffffffu, (isv && !isnew) || excl);
            if (l32 == 0) { if (bn) atomicAdd(&s_nbr, __popc(bn)); if (bc) atomicAdd(&s_cov, __popc(bc)); }
        }
        __syncthreads();

        // ---- gather + MMA + finish (publish, keep-append) ----
        {
            const int nc = s_nc;
            const float qlo = s_tlo, qdel = s_tdel;
            const long long qsum8 = 8ll * (long long)s_tsum;
            for (int base = wid * 16; base < nc; base += (BLOCK / 32) * 16) {
                int hA, nA, lA, hB, nB, lB;
                const int g = l32 >> 2;
                float sA = 1.f, sB = 1.f;
                if (xscale && (l32 & 3) == 0) {
                    if (base + g < nc)
                        asm volatile("ld.global.nc.f32 %0, [%1];" : "=f"(sA) : "l"(xscale + k_v[base + g]));
                    if (base + g + 8 < nc)
                        asm volatile("ld.global.nc.f32 %0, [%1];" : "=f"(sB) : "l"(xscale + k_v[base + g + 8]));
                }
                tc8_tile<CFG>(reinterpret_cast<const unsigned char*>(X), dim, qrow, qbstride,
                              k_v, base, nc, l32, hA, nA, lA, hB, nB, lB);
                const long long SA = 256ll * hA + lA, SB = 256ll * hB + lB;
                const bool okA = (l32 & 3) == 0 && base + g < nc;
                const bool okB = (l32 & 3) == 0 && base + g + 8 < nc;
                float dA = FLT_MAX, dB = FLT_MAX;
                int vA = -1, vB = -1;
                bool pubA = false, pubB = false;
                int slA = -1, slB = -1;
                if (okA) {
                    const long long sn = (long long)nA - 8ll * dim;
                    const float acc = qlo * (float)sn + qdel * (float)(SA - qsum8);
                    dA = 1.f - sA * acc; vA = k_v[base + g];
                    slA = k_slot[base + g]; pubA = slA >= 0 && k_st[base + g] == CACHE_MINE;
                }
                if (okB) {
                    const long long sn = (long long)nB - 8ll * dim;
                    const float acc = qlo * (float)sn + qdel * (float)(SB - qsum8);
                    dB = 1.f - sB * acc; vB = k_v[base + g + 8];
                    slB = k_slot[base + g + 8]; pubB = slB >= 0 && k_st[base + g + 8] == CACHE_MINE;
                }
                if (pubA || pubB) {
                    // cache_publish, both slots under one fence: each distance is
                    // still visible before its key.
                    if (pubA) ((volatile float*)cdd)[slA] = dA;
                    if (pubB) ((volatile float*)cdd)[slB] = dB;
                    __threadfence();
                    if (pubA) ((volatile int*)cid)[slA] = ((cache_epoch & CEPOCH_MASK) << CKEY_BITS) | (vA + 1);
                    if (pubB) ((volatile int*)cid)[slB] = ((cache_epoch & CEPOCH_MASK) << CKEY_BITS) | (vB + 1);
                }
                { const unsigned b5 = __ballot_sync(0xffffffffu, pubA) , b5b = __ballot_sync(0xffffffffu, pubB);
                  const unsigned b1 = __ballot_sync(0xffffffffu, okA), b1b = __ballot_sync(0xffffffffu, okB);
                  if (l32 == 0) { atomicAdd(&s_cc[0], __popc(b1) + __popc(b1b)); if (b5 | b5b) atomicAdd(&s_cc[2], __popc(b5) + __popc(b5b)); } }
                worst = (s_id[L - 1] >= 0) ? s_d[L - 1] : FLT_MAX;
                if (okA) TRACE_EV(TR_EVAL, vA, dA, nexp, 0);
                if (okB) TRACE_EV(TR_EVAL, vB, dB, nexp, 0);
                bool kA = okA && (worst == FLT_MAX || dA <= worst);
                bool kB = okB && (worst == FLT_MAX || dB <= worst);
                // duplicate-safe lists (see in_list): with H == 1 a candidate queued
                // without a successful claim is checked against the list
                if (kA && H == 1 && slA < 0 && in_list(s_id, L, vA)) {
                    kA = false; atomicAdd(&ctr[7], 1); TRACE_EV(TR_DUPLIST, vA, dA, nexp, 0);
                }
                if (kB && H == 1 && slB < 0 && in_list(s_id, L, vB)) {
                    kB = false; atomicAdd(&ctr[7], 1); TRACE_EV(TR_DUPLIST, vB, dB, nexp, 0);
                }
                const int pa = warp_append(kA, &s_nkeep);
                const int pb = warp_append(kB, &s_nkeep);
                if (kA) { c_id[pa] = vA; c_d[pa] = dA; c_l[pa] = plin; }
                if (kB) { c_id[pb] = vB; c_d[pb] = dB; c_l[pb] = plin; }
            }
        }
        __syncthreads();

        // ---- rank sort of the kept candidates into c2 ----
        const int nkeep = s_nkeep;
        int msort = 2; while (msort < nkeep) msort <<= 1;
        if (msort > psort) msort = psort;
        if (CFG == 2 && msort <= 128) {
            if (tid < 32) {
                if (msort <= 32)      warp_bitonic_to<1>(c_id, c_d, c_l, c2_id, c2_d, c2_l, tid, nkeep, msort);
                else if (msort <= 64) warp_bitonic_to<2>(c_id, c_d, c_l, c2_id, c2_d, c2_l, tid, nkeep, msort);
                else                  warp_bitonic_to<4>(c_id, c_d, c_l, c2_id, c2_d, c2_l, tid, nkeep, msort);
            }
        } else
        if (tid < nkeep) {
            const float md = c_d[tid]; const int mi = c_id[tid]; const unsigned char ml = c_l[tid];
            int r = 0;
            for (int jx = 0; jx < nkeep; ++jx) {
                const float od = c_d[jx]; const int oi = c_id[jx];
                r += (od < md) || (od == md && (oi < mi || (oi == mi && jx < tid)));
            }
            c2_id[r] = mi; c2_d[r] = md; c2_l[r] = ml;
        } else if (tid < msort) {
            c2_id[tid] = -1; c2_d[tid] = FLT_MAX; c2_l[tid] = 0;
        }
        if (tid == 0) {
            s_cc[3] += nkeep; s_cc[4] += 1;
            s_nc = 0; s_first = L;
            if (bound && early) s_gb = gbn;
            if (crowd_frac > 0.f) {
                const float cov = (s_nbr > 0) ? ((float)s_cov / (float)s_nbr) : 0.f;
                if (cov >= crowd_frac) {
                    if (++s_crowd_run >= 2) {
                        const unsigned li = (unsigned)plin;
                        s_retired[li >> 5] |= (1u << (li & 31));
                        ctr[7] += 1;
                        s_crowd_run = 0;
                    }
                } else {
                    s_crowd_run = 0;
                }
            }
        }
        __syncthreads();

        // ---- merge-path (unchanged) + next-parent ballot ----
        for (int ob = 0; ob < L; ob += BLOCK) {
            const int o = ob + tid;
            bool pr = false;
            if (o < L) {
                int lo = max(0, o - msort), hi = min(o, L);
                while (lo < hi) {
                    const int i = (lo + hi) >> 1, jj = o - i;
                    if (jj > 0 && !lt(c2_d[jj - 1], c2_id[jj - 1], s_d[i], s_id[i])) lo = i + 1;
                    else                                                           hi = i;
                }
                const int i = lo, jj = o - i;
                const bool takeA = (jj >= msort) ||
                                   (i < L && lt(s_d[i], s_id[i], c2_d[jj], c2_id[jj]));
                int oid; float od; unsigned char oe, ol;
                if (takeA) { oid = s_id[i]; od = s_d[i]; oe = s_e[i]; ol = s_l[i]; }
                else       { oid = c2_id[jj]; od = c2_d[jj]; oe = 0; ol = c2_l[jj]; }
                if (oid < 0) { od = FLT_MAX; oe = 1; ol = 0; }
                n_id[o] = oid; n_d[o] = od; n_e[o] = oe; n_l[o] = ol;
                pr = oid >= 0 && oe == 0 && not_retired(ol);
                if (o == kr - 1) {
                    if (bound && oid >= 0) bound_min(bound + q, od);
                    if (stall_patience > 0) {
                        const float bk = (oid >= 0) ? od : FLT_MAX;
                        if (bk < s_bk) { s_bk = bk; s_stl = 0; } else { s_stl += 1; }
                    }
                }
            }
            const unsigned b = __ballot_sync(0xffffffffu, pr);
            if (b && l32 == 0) atomicMin(&s_first, ob + wid * 32 + __ffs(b) - 1);
        }
        if (tid == 0) { s_nkeep = 0; s_nbr = 0; s_cov = 0; if (kr == 0 && stall_patience > 0) s_stl += 1; }
        __syncthreads();
        cur ^= 1;
        step += 1;
        if (stall_patience > 0 && s_stl >= stall_patience) { if (tid == 0) ctr[6] = 1; break; }
    }
    // counters, once
    __syncthreads();
    if (tid == 0) { ctr[0] = nexp; ctr[8] += s_cc[3]; ctr[9] += s_cc[4];
        if (s_cc[0]) atomicAdd(&ctr[1], s_cc[0]); if (s_cc[1]) atomicAdd(&ctr[4], s_cc[1]); if (s_cc[2]) atomicAdd(&ctr[5], s_cc[2]);
        if (s_cc[5]) atomicAdd(&ctr[10], s_cc[5]); }
    { R4_BUFS
    for (int i = tid; i < L; i += BLOCK) {
        qid[i] = s_id[i]; qd[i] = s_d[i]; qe[i] = s_e[i]; ql[i] = s_l[i];
    }
    }
    }
#undef R4_BUFS
}


// advance_body out of line, the fallback of the fast instances
template <int TEAM, typename XT, bool TCK, int CFG>
__device__ __noinline__ void advance_body_ni(const XT* __restrict__ X,
                               const int*   __restrict__ G,
                               const float* __restrict__ Qv,
                               int* ids, float* dist, unsigned char* expd,
                               unsigned char* lin, int* visited, int* counters,
                               int dim, int D, int J, int L, int H,
                               int metric, int delta, int max_expansions,
                               int policy, int V, float stop_eps, int kstop,
                               int* cache_id, float* cache_d, int Hc, float* bound,
                               int cache_epoch,
                               int exclusive, int stall_patience,
                               float crowd_frac, const int* active,
                               const int* __restrict__ codes,
                               const float* __restrict__ alpha,
                               const float* __restrict__ cmu,
                               int cwords, float cmargin,
                               const int* __restrict__ deg, int Dmax,
                               const float* __restrict__ xscale, int tc4) {
    advance_body<TEAM, XT, TCK, CFG>(X, G, Qv, ids, dist, expd, lin, visited, counters, dim, D, J, L, H, metric, delta, max_expansions, policy, V, stop_eps, kstop, cache_id, cache_d, Hc, bound, cache_epoch, exclusive, stall_patience, crowd_frac, active, codes, alpha, cmu, cwords, cmargin, deg, Dmax, xscale, tc4);
}
template <int TEAM, typename XT, int CFG>
__global__ __launch_bounds__(TcCfg<CFG>::NW * 32, TcCfg<CFG>::RES)
void advance_tc_kernel(const XT* __restrict__ X,
                               const int*   __restrict__ G,
                               const float* __restrict__ Qv,
                               int* ids, float* dist, unsigned char* expd,
                               unsigned char* lin, int* visited, int* counters,
                               int dim, int D, int J, int L, int H,
                               int metric, int delta, int max_expansions,
                               int policy, int V, float stop_eps, int kstop,
                               int* cache_id, float* cache_d, int Hc, float* bound,
                               int cache_epoch,
                               int exclusive, int stall_patience,
                               float crowd_frac, const int* active,
                               const int* __restrict__ codes,
                               const float* __restrict__ alpha,
                               const float* __restrict__ cmu,
                               int cwords, float cmargin,
                               const int* __restrict__ deg, int Dmax,
                               const float* __restrict__ xscale, int tc4) {
    if constexpr (CFG != 0 && !std::is_same<XT, nib4>::value) {
        return;                          // cfg 1..3 exist for 4-bit codes only (host-checked)
    } else if constexpr (TcCfg<CFG>::FAST) {
        // The fast loops cover SynQ on int8 MMAs (tc4 == 2) with the nearest-first
        // policy and claims at evaluation (or no claims); claims at expansion probe
        // the table during selection and take advance_body, out of line so that it
        // does not cost the fast loop registers.
        if (tc4 == 2 && (policy != POLICY_ROUND_ROBIN || V <= 1) && !(exclusive >= 2 && Hc > 0)) {
            if constexpr (CFG == 1 || CFG >= 4) advance_fast0<TEAM, XT, true, CFG>(X, G, Qv, ids, dist, expd, lin, visited, counters, dim, D, J, L, H, metric, delta, max_expansions, policy, V, stop_eps, kstop, cache_id, cache_d, Hc, bound, cache_epoch, exclusive, stall_patience, crowd_frac, active, codes, alpha, cmu, cwords, cmargin, deg, Dmax, xscale, tc4);
            else                    advance_fast<TEAM, XT, true, CFG>(X, G, Qv, ids, dist, expd, lin, visited, counters, dim, D, J, L, H, metric, delta, max_expansions, policy, V, stop_eps, kstop, cache_id, cache_d, Hc, bound, cache_epoch, exclusive, stall_patience, crowd_frac, active, codes, alpha, cmu, cwords, cmargin, deg, Dmax, xscale, tc4);
        } else {
            advance_body_ni<TEAM, XT, true, CFG>(X, G, Qv, ids, dist, expd, lin, visited, counters, dim, D, J, L, H, metric, delta, max_expansions, policy, V, stop_eps, kstop, cache_id, cache_d, Hc, bound, cache_epoch, exclusive, stall_patience, crowd_frac, active, codes, alpha, cmu, cwords, cmargin, deg, Dmax, xscale, tc4);
        }
    } else {
        advance_body<TEAM, XT, true, CFG>(X, G, Qv, ids, dist, expd, lin, visited, counters, dim, D, J, L, H, metric, delta, max_expansions, policy, V, stop_eps, kstop, cache_id, cache_d, Hc, bound, cache_epoch, exclusive, stall_patience, crowd_frac, active, codes, alpha, cmu, cwords, cmargin, deg, Dmax, xscale, tc4);
    }
}


// Shared memory a block needs: the query vector, plus the queue and candidate
// buffers at their actual widths. Must match the carve-up in the kernels.
// The shared query copy is fp16 for the packed formats and fp32 otherwise;
// `QShared` in the kernel and this have to agree or the carve-up overruns.
static inline size_t qbytes(const torch::Tensor& X) {
    return X.scalar_type() == torch::kByte ? sizeof(short) : sizeof(float);
}

static inline size_t shmem_init(int dim, int V, size_t qb) {
    int nsort = 2; while (nsort < V && nsort < MAXD) nsort <<= 1;
    return (size_t)dim * qb + (size_t)nsort * (4 + 4 + 1);
}
static int g_tc4 = 0;                  // Tensor Core 4-bit expansion, set from Python
static void set_tc4(int64_t on) {
    TORCH_CHECK(on >= 0 && on <= 5 && on != 4, "set_tc4: 0 CUDA cores (float unpack), 1 int4 MMA, 2 int8 MMA (SynQ), "
                "3 SynQ on CUDA cores (__dp4a), 5 SynQ on FP16 MMAs");
    g_tc4 = (int)on;
}
// Tensor Core tile configuration of the int8-MMA 4-bit path: -1 auto (by grid size
// and d, in `advance`), else force one of TcCfg 0..3.
// L2 prefetch gate (see c_pfc_mask): mask = TcCfg instances that prefetch (bit c = cfg c);
// mb > 0 caps the footprint at mb MB, mb <= 0 at -mb x the device's L2 size (mb = 0: 1 x L2).
// set_pfc(1, 32) is the default. Returns the cap in bytes.
static int64_t set_pfc(int64_t mask, double mb) {
    TORCH_CHECK(mask >= 0 && mask < (1 << TC_NCFG), "set_pfc: mask 0..127 (bit c = TcCfg c)");
    long long cap;
    if (mb > 0) cap = (long long)(mb * 1024.0 * 1024.0);
    else {
        int dev = 0, l2 = 0; C10_CUDA_CHECK(cudaGetDevice(&dev));
        C10_CUDA_CHECK(cudaDeviceGetAttribute(&l2, cudaDevAttrL2CacheSize, dev));
        cap = (long long)((mb < 0 ? -mb : 1.0) * (double)l2);
    }
    const int m = (int)mask;
    C10_CUDA_CHECK(cudaMemcpyToSymbol(c_pfc_mask, &m, sizeof(int)));
    C10_CUDA_CHECK(cudaMemcpyToSymbol(c_pfc_bytes, &cap, sizeof(long long)));
    return (int64_t)cap;
}
static int g_tccfg = -1;
static int g_last_tccfg = -1;   // the TcCfg of the last 4-bit int8-MMA advance launch (last_tccfg)
static int64_t last_tccfg() { return g_last_tccfg; }
static void set_tccfg(int64_t c) { TORCH_CHECK(c >= -1 && c < TC_NCFG, "set_tccfg: -1 (auto) or 0..6"); g_tccfg = (int)c; }
static int device_sms() {
    static int cache[64] = {0};
    int dev = 0, n = 0;
    C10_CUDA_CHECK(cudaGetDevice(&dev));
    if (dev < 64 && cache[dev]) return cache[dev];
    C10_CUDA_CHECK(cudaDeviceGetAttribute(&n, cudaDevAttrMultiProcessorCount, dev));
    if (dev < 64) cache[dev] = n;
    return n;
}
// The prefetch gate's residency estimate needs the SM count in the kernel (c_pfc_nsm).
static void set_pfc_nsm() {
    static int done[64] = {0};
    int dev = 0; C10_CUDA_CHECK(cudaGetDevice(&dev));
    if (dev < 64 && done[dev]) return;
    const int n = device_sms();
    C10_CUDA_CHECK(cudaMemcpyToSymbol(c_pfc_nsm, &n, sizeof(int)));
    if (dev < 64) done[dev] = 1;
}
static inline size_t shmem_tc4(int dim, int Dmax) {
    int nsort = 2; while (nsort < Dmax && nsort < MAXD) nsort <<= 1;
    const size_t u4 = (size_t)TC4_ROWS * ((dim >> 3) + 16) * 4;
    const size_t u8 = (size_t)TC8_COLS * ((dim >> 2) + 8) * 4;
    const size_t f16 = g_tc4 == 5 ? (size_t)(2 * (dim >> 3) + 16) * 16 : 0;   // fp16 hi + lo planes + ones block
    const size_t m = u4 > u8 ? u4 : u8;
    return 16 + (size_t)nsort * 4 * 4 + (m > f16 ? m : f16);
}
static inline size_t shmem_advance(int dim, int Dmax, int L, size_t qb) {
    int nsort = 2; while (nsort < Dmax && nsort < MAXD) nsort <<= 1;
    return (size_t)dim * qb
         + (size_t)L * (4 + 4 + 1 + 1 + 4 + 4 + 1 + 1)   // s_* and n_*
         + (size_t)nsort * (4 + 4 + 1)                   // c_*
         + (size_t)nsort * (4 + 4 + 1);                  // the probe results
}

// Resident blocks an SM of the cfg 4 instance (6-block, 4-deep ring) for this team size
// and dynamic shared memory, cached per (device, team, smem).
#define TC4_MINRES 6
static int tc4_resident(int team, size_t shm) {
    static std::map<std::tuple<int, int, size_t>, int> memo;
    int dev = 0; C10_CUDA_CHECK(cudaGetDevice(&dev));
    const auto key = std::make_tuple(dev, team, shm);
    const auto it = memo.find(key);
    if (it != memo.end()) return it->second;
    const void* fn = team == 4 ? (const void*)advance_tc_kernel<4, nib4, 4> : team == 8 ? (const void*)advance_tc_kernel<8, nib4, 4>
                   : team == 16 ? (const void*)advance_tc_kernel<16, nib4, 4> : (const void*)advance_tc_kernel<32, nib4, 4>;
    int blocks = 0;
    if (shm > 48u * 1024u) C10_CUDA_CHECK(cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)shm));
    C10_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, fn, BLOCK, shm));
    memo[key] = blocks;
    return blocks;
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
#define DISPATCH_TEAM(TEAMVAR, KERNEL, GRID, SHMEM, STREAM, X, XBITS, ...)                    \
    do {                                                                               \
        if ((X).scalar_type() == torch::kFloat32)                                      \
            DISPATCH_T(float, TEAMVAR, KERNEL, GRID, SHMEM, STREAM,                    \
                       (X).data_ptr<float>(), __VA_ARGS__);                            \
        else if ((X).scalar_type() == torch::kHalf)                                    \
            DISPATCH_T(__half, TEAMVAR, KERNEL, GRID, SHMEM, STREAM,                   \
                       (__half*)(X).data_ptr<at::Half>(), __VA_ARGS__);                \
        else if ((XBITS) == 4)                                                         \
            DISPATCH_T(nib4, TEAMVAR, KERNEL, GRID, SHMEM, STREAM,                     \
                       (nib4*)(X).data_ptr<uint8_t>(), __VA_ARGS__);                   \
        else if ((XBITS) == 8)                                                         \
            DISPATCH_T(nib8, TEAMVAR, KERNEL, GRID, SHMEM, STREAM,                     \
                       (nib8*)(X).data_ptr<uint8_t>(), __VA_ARGS__);                   \
        else if ((XBITS) == 1)                                                         \
            DISPATCH_T(nib1, TEAMVAR, KERNEL, GRID, SHMEM, STREAM,                     \
                       (nib1*)(X).data_ptr<uint8_t>(), __VA_ARGS__);                   \
        else                                                                           \
            DISPATCH_T(nib2, TEAMVAR, KERNEL, GRID, SHMEM, STREAM,                     \
                       (nib2*)(X).data_ptr<uint8_t>(), __VA_ARGS__);                   \
    } while (0)

// The narrow path needs its dequantisation scales, and it is inner product
// only: for L2 the scale does not factor out of the sum and the stored norm
// would have to be carried too.
// A packed row holds 8 / bits values a byte, so the dimension is not the row.
static int narrow_dim(const torch::Tensor& X, int64_t xbits) {
    if (X.scalar_type() != torch::kByte) return (int)X.size(1);
    TORCH_CHECK(xbits == 1 || xbits == 2 || xbits == 4 || xbits == 8,
                "a uint8 corpus needs xbits of 1, 2, 4 or 8; got ", xbits);
    return (int)X.size(1) * (int)(8 / xbits);
}

static void check_scale(const torch::Tensor& X, const torch::Tensor& xscale,
                        int dim, int64_t metric, int64_t xbits) {
    if (X.scalar_type() != torch::kByte) {
        TORCH_CHECK(xscale.numel() == 0,
                    "xscale is only for the packed 4-bit corpus");
        return;
    }
    TORCH_CHECK(metric == METRIC_IP,
                "the packed narrow corpus is inner-product only");
    TORCH_CHECK(dim % 32 == 0,
                "a packed corpus needs the dimension a multiple of 32; got ", dim);
    TORCH_CHECK(xscale.is_cuda() && xscale.scalar_type() == torch::kFloat32 &&
                xscale.is_contiguous() && xscale.numel() == X.size(0),
                "xscale: contiguous cuda float32, one per corpus vector");
}

static void check_common(const torch::Tensor& X, const torch::Tensor& Qv,
                         const torch::Tensor& ids, const torch::Tensor& dist,
                         const torch::Tensor& expd, const torch::Tensor& visited,
                         const torch::Tensor& counters) {
    TORCH_CHECK(X.is_cuda() && X.is_contiguous() &&
                (X.scalar_type() == torch::kFloat32 || X.scalar_type() == torch::kHalf ||
                 X.scalar_type() == torch::kByte),
                "X: contiguous cuda float32, float16, or uint8 (packed 4-bit)");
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
                 torch::Tensor cache_id, torch::Tensor cache_d, torch::Tensor bound,
                 int64_t cache_clear, torch::Tensor xscale, int64_t xbits) {
    check_common(X, Qv, ids, dist, expd, visited, counters);
    TORCH_CHECK(lin.scalar_type() == torch::kUInt8 && lin.is_contiguous(), "lineage: contiguous uint8");
    // uint8 X is two 4-bit values per byte, so its row is half the dimension.
    const int dim = narrow_dim(X, xbits);
    const int J = ids.size(1), L = ids.size(2), H = visited.size(2);
    const int V = seeds.dim() == 3 ? (int)seeds.size(2) : 1;
    check_scale(X, xscale, dim, metric, xbits);
    TORCH_CHECK(V <= MAXD, "seeds per branch exceed MAXD (the init sort buffer)");
    TORCH_CHECK(V <= 256, "seeds per branch exceed 256 (lineage is a uint8)");
    TORCH_CHECK(L <= MAXL, "L exceeds MAXL");
    TORCH_CHECK((H & (H - 1)) == 0, "visited table size must be a power of two");
    TORCH_CHECK(counters.size(2) == NCTR, "counters last dim must be NCTR");
    const int Hc = (cache_id.numel() > 0) ? (int)cache_id.size(1) : 0;
    const size_t shm = shmem_init(dim, V, qbytes(X));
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
                  X, xbits, Qv.data_ptr<float>(), seeds.data_ptr<int>(),
                  ids.data_ptr<int>(), dist.data_ptr<float>(), expd.data_ptr<unsigned char>(),
                  lin.data_ptr<unsigned char>(), visited.data_ptr<int>(), counters.data_ptr<int>(),
                  dim, J, V, L, H, (int)metric,
                  Hc ? cache_id.data_ptr<int>() : nullptr,
                  Hc ? cache_d.data_ptr<float>() : nullptr, Hc,
                  bound.numel() ? bound.data_ptr<float>() : nullptr,
                  (int)cache_clear,
                  xscale.numel() ? xscale.data_ptr<float>() : nullptr);
    C10_CUDA_CHECK(cudaGetLastError());
}

void advance(torch::Tensor X, torch::Tensor G, torch::Tensor Qv,
             torch::Tensor ids, torch::Tensor dist, torch::Tensor expd,
             torch::Tensor lin, torch::Tensor visited, torch::Tensor counters,
             int64_t metric, int64_t team_size, int64_t delta, int64_t max_expansions,
             int64_t policy, int64_t V_in, double stop_eps, int64_t kstop,
             torch::Tensor cache_id, torch::Tensor cache_d, torch::Tensor bound,
             int64_t cache_epoch,
             int64_t exclusive, int64_t stall_patience, double crowd_frac,
             torch::Tensor active, torch::Tensor codes, torch::Tensor alpha,
             torch::Tensor cmu, double code_margin,
             torch::Tensor deg, int64_t Dmax_in, torch::Tensor xscale,
             int64_t xbits) {
    check_common(X, Qv, ids, dist, expd, visited, counters);
    TORCH_CHECK(lin.scalar_type() == torch::kUInt8 && lin.is_contiguous(), "lineage: contiguous uint8");
    TORCH_CHECK(G.is_cuda() && G.scalar_type() == torch::kInt32 && G.is_contiguous(), "G: contiguous cuda int32");
    const int dim = narrow_dim(X, xbits);
    const int D = G.size(1);
    const int J = ids.size(1), L = ids.size(2), H = visited.size(2);
    check_scale(X, xscale, dim, metric, xbits);
    TORCH_CHECK(D <= MAXD, "graph degree exceeds MAXD");
    // A per-node degree turns the row width into an upper bound and `Dmax` into
    // the real one. Everything the kernel sizes -- shared memory, the candidate
    // sort -- follows Dmax, so a wrong one is a buffer overrun and is refused
    // here rather than discovered as a wrong answer.
    int Dmax = D;
    if (deg.numel()) {
        TORCH_CHECK(deg.is_cuda() && deg.scalar_type() == torch::kInt32 &&
                    deg.is_contiguous(), "deg: contiguous cuda int32");
        TORCH_CHECK(deg.numel() == G.size(0),
                    "deg has ", deg.numel(), " entries for a graph of ", G.size(0),
                    " nodes");
        Dmax = (int)Dmax_in;
        TORCH_CHECK(Dmax > 0 && Dmax <= D,
                    "Dmax must be max(deg) and at most the row width ", D,
                    "; got ", Dmax);
    }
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
    int tc4 = ((xbits == 4 || xbits == 8) && X.scalar_type() == torch::kUInt8) ? g_tc4 : 0;
    if (xbits == 8 && tc4) tc4 = 2;          // 8-bit codes have only the int8 MMA form
    if (tc4) {
        TORCH_CHECK(dim % (xbits == 8 ? 64 : 128) == 0,
                    "the Tensor Core narrow path needs d % 128 == 0 (4-bit) or d % 64 == 0 (8-bit)");
        TORCH_CHECK(metric == METRIC_IP, "the Tensor Core 4-bit path is inner product only");
        TORCH_CHECK(codes.numel() == 0, "the Tensor Core 4-bit path does not take a sign-code filter");
        // the __dp4a scorer packs sn into 16 bits for its reduction
        TORCH_CHECK(tc4 != 3 || dim <= 4096, "set_tc4(3) (integer SynQ) supports d <= 4096");
        // FP16 MMAs: counts stay integers below 2^24 (exact in fp32): 255 * 15 * d < 2^24 <=> d <= 4096
        TORCH_CHECK(tc4 != 5 || dim <= 4096, "set_tc4(5) (SynQ on FP16 MMAs) supports d <= 4096");
    }
    const size_t shm = shmem_advance(dim, Dmax, L, qbytes(X)) + (tc4 ? shmem_tc4(dim, Dmax) : 0);
    TORCH_CHECK(shm <= 48u * 1024u, "advance needs ", shm, " B of shared memory; the "
                "per-block default is 48 KB. Lower L or the dimension.");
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
    }
    dim3 grid = nact ? dim3(nact, 1) : dim3(J, ids.size(0));
    auto stream = at::cuda::getCurrentCUDAStream();
    if (tc4) {
        // Tile configuration (see TcCfg), SynQ on int8 MMAs over 4-bit codes only;
        // every other Tensor Core form runs cfg 0. A grid of at most one block an
        // SM at d >= 2048 takes the wide block; a grid that fits in three blocks an
        // SM loses nothing to the deep 3-block kernel; past that, wide rows take the
        // 4-block one -- or, where shared memory and registers let the 6-block cfg 4
        // keep at least TC4_MINRES blocks an SM resident (228 KB-smem parts: H100,
        // B200), cfg 4, whose extra resident blocks overlap one block's control phases
        // with the others' gathers (measured on H100 at d = 3072/4096: 4-11% faster;
        // on a part whose smem holds 5 blocks it only ties cfg 1, which stays) -- and
        // narrow rows keep 8 blocks. Every cfg computes the same values.
        int cfg = 0;
        if (tc4 == 2 && xbits == 4) {
            cfg = g_tccfg;
            if (cfg < 0) {
                const long long blocks = (long long)grid.x * grid.y;
                cfg = (blocks <= (long long)device_sms() && blocks >= TC3_MINB && dim >= TC3_MIND
                       && shm + sizeof(int) * 3 * MAXD + 1024 <= 48u * 1024u) ? 3
                    : blocks <= 3ll * device_sms() ? 2 : (dim >= 2048 ? 1 : 0);
                if (cfg == 1 && blocks > 4ll * device_sms() && tc4_resident((int)team_size, shm) >= TC4_MINRES) cfg = 4;
            }
            g_last_tccfg = cfg;
        }
        TORCH_CHECK(team_size == 4 || team_size == 8 || team_size == 16 || team_size == 32,
                    "team_size must be 4, 8, 16 or 32");
        typedef decltype(&advance_tc_kernel<16, nib4, 0>) KernNib4;
        typedef decltype(&advance_tc_kernel<16, nib8, 0>) KernNib8;
#define TC_PICK(T, C) (team_size == 4 ? &advance_tc_kernel<4, T, C> : team_size == 8 ? &advance_tc_kernel<8, T, C> \
                       : team_size == 16 ? &advance_tc_kernel<16, T, C> : &advance_tc_kernel<32, T, C>)
        KernNib4 k4 = nullptr; KernNib8 k8 = nullptr;
        if (xbits == 8) k8 = TC_PICK(nib8, 0);
        else k4 = cfg == 6 ? TC_PICK(nib4, 6) : cfg == 5 ? TC_PICK(nib4, 5) : cfg == 4 ? TC_PICK(nib4, 4)
                : cfg == 3 ? TC_PICK(nib4, 3) : cfg == 2 ? TC_PICK(nib4, 2) : cfg == 1 ? TC_PICK(nib4, 1) : TC_PICK(nib4, 0);
#undef TC_PICK
        const int nthr = cfg == 3 ? TcCfg<3>::NW * 32 : BLOCK;
        set_pfc_nsm();
#define TC_ARGS G.data_ptr<int>(), Qv.data_ptr<float>(), \
            ids.data_ptr<int>(), dist.data_ptr<float>(), expd.data_ptr<unsigned char>(), \
            lin.data_ptr<unsigned char>(), visited.data_ptr<int>(), counters.data_ptr<int>(), \
            dim, D, J, L, H, (int)metric, (int)delta, (int)max_expansions, \
            (int)policy, (int)V_in, (float)stop_eps, (int)kstop, \
            Hc ? cache_id.data_ptr<int>() : nullptr, \
            Hc ? cache_d.data_ptr<float>() : nullptr, Hc, \
            bound.numel() ? bound.data_ptr<float>() : nullptr, \
            (int)cache_epoch, (int)exclusive, \
            (int)stall_patience, (float)crowd_frac, \
            nact ? active.data_ptr<int>() : nullptr, \
            ncode ? codes.data_ptr<int>() : nullptr, \
            ncode ? alpha.data_ptr<float>() : nullptr, \
            ncode ? cmu.data_ptr<float>() : nullptr, \
            ncode, (float)code_margin, \
            deg.numel() ? deg.data_ptr<int>() : nullptr, Dmax, \
            xscale.numel() ? xscale.data_ptr<float>() : nullptr, tc4
        if (k8) k8<<<grid, nthr, shm, stream>>>((const nib8*)X.data_ptr<uint8_t>(), TC_ARGS);
        else    k4<<<grid, nthr, shm, stream>>>((const nib4*)X.data_ptr<uint8_t>(), TC_ARGS);
#undef TC_ARGS
    } else {
        DISPATCH_TEAM(team_size, advance_kernel, grid, shm, stream,
                      X, xbits, G.data_ptr<int>(), Qv.data_ptr<float>(),
                      ids.data_ptr<int>(), dist.data_ptr<float>(), expd.data_ptr<unsigned char>(),
                      lin.data_ptr<unsigned char>(), visited.data_ptr<int>(), counters.data_ptr<int>(),
                      dim, D, J, L, H, (int)metric, (int)delta, (int)max_expansions,
                      (int)policy, (int)V_in, (float)stop_eps, (int)kstop,
                      Hc ? cache_id.data_ptr<int>() : nullptr,
                      Hc ? cache_d.data_ptr<float>() : nullptr, Hc,
                      bound.numel() ? bound.data_ptr<float>() : nullptr,
                      (int)cache_epoch, (int)exclusive,
                      (int)stall_patience, (float)crowd_frac,
                      nact ? active.data_ptr<int>() : nullptr,
                      ncode ? codes.data_ptr<int>() : nullptr,
                      ncode ? alpha.data_ptr<float>() : nullptr,
                      ncode ? cmu.data_ptr<float>() : nullptr,
                      ncode, (float)code_margin,
                      deg.numel() ? deg.data_ptr<int>() : nullptr, Dmax,
                      xscale.numel() ? xscale.data_ptr<float>() : nullptr, tc4);
    }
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
// Duplicates arise because several branches can hold one node (claims at
// expansion, "share" and "none" never stop it; claims at evaluation only after a
// lost seed-registration race or a failed probe). Its copies carry the same
// distance except in the 4-bit Tensor Core path, where a seed holds its seed score
// (float unpack, fp16 query copy) in the branch it seeded and the SynQ score
// elsewhere; the merge keeps the smallest.


// ---------------------------------------------------------------------------
// The rescore in one launch, one block per query.
//
// engine.rerank does it in torch, 256 queries a chunk: a sort for the dedup, a
// scatter, a top-k by the narrow score, a gather of the fp16 rows, a product,
// a second top-k -- ten-odd launches a chunk, forty chunks at a batch of 10^4.
// Measured on MS MARCO 1M at V = 8: 20 ms against the int8 search's own 20.
// The work itself is 32 fp16 rows a query. Same definition as engine.rerank: a
// node held by several branches counts once, the `depth` best by the narrow
// score are rescored against Xf, the k best of those are returned.
#define RR_BLOCK 128
#define RR_MAXN  2048
__device__ __forceinline__ void rr_sort(unsigned long long* key, int n, int tid) {
    for (int k = 2; k <= n; k <<= 1)
        for (int j = k >> 1; j > 0; j >>= 1) {
            for (int i = tid; i < n; i += RR_BLOCK) {
                const int ixj = i ^ j;
                if (ixj > i) {
                    const bool asc = (i & k) == 0;
                    const unsigned long long a = key[i], b = key[ixj];
                    if ((a > b) == asc) { key[i] = b; key[ixj] = a; }
                }
            }
            __syncthreads();
        }
}
// distances are >= 0 for IP on normalised data only up to rounding, so order the
// float bits monotonically before packing them over the id
__device__ __forceinline__ unsigned fkey(float f) {
    const unsigned u = __float_as_uint(f);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}
__global__ void __launch_bounds__(RR_BLOCK)
rerank_kernel(const int* __restrict__ ids, const float* __restrict__ dist, int n,
              const __half* __restrict__ Xf, const float* __restrict__ Qv, int dim,
              int depth, int k, int* __restrict__ out_ids, float* __restrict__ out_d) {
    __shared__ unsigned long long key[RR_MAXN];
    __shared__ float rd[64];
    __shared__ int   ri[64];
    const int q = blockIdx.x, tid = threadIdx.x;
    int np = 1; while (np < n) np <<= 1;
    // 1) by id, so copies of a node are adjacent; key = id | narrow-dist bits
    for (int i = tid; i < np; i += RR_BLOCK) {
        unsigned long long kk = ~0ull;
        if (i < n) {
            const int id = ids[(size_t)q * n + i];
            if (id >= 0) kk = ((unsigned long long)(unsigned)id << 32) | fkey(dist[(size_t)q * n + i]);
        }
        key[i] = kk;
    }
    __syncthreads();
    rr_sort(key, np, tid);
    // 2) keep the first copy of each id (its smallest narrow distance), re-key by
    //    (distance, id) and sort again: the head is the `depth` best distinct nodes
    unsigned long long nk[RR_MAXN / RR_BLOCK];
    #pragma unroll
    for (int r = 0; r < RR_MAXN / RR_BLOCK; ++r) {
        const int i = tid + r * RR_BLOCK;
        nk[r] = ~0ull;
        if (i < np) {
            const unsigned long long a = key[i];
            const bool live = (a != ~0ull) && (i == 0 || (key[i - 1] >> 32) != (a >> 32));
            if (live) nk[r] = ((a & 0xffffffffull) << 32) | (a >> 32);
        }
    }
    __syncthreads();
    #pragma unroll
    for (int r = 0; r < RR_MAXN / RR_BLOCK; ++r) {
        const int i = tid + r * RR_BLOCK;
        if (i < np) key[i] = nk[r];
    }
    __syncthreads();
    rr_sort(key, np, tid);
    const int nd = min(depth, min(np, 64));
    // 3) exact distance of the head, one warp a candidate, 16-byte loads
    const int wid = tid >> 5, lane = tid & 31;
    for (int c = wid; c < nd; c += RR_BLOCK / 32) {
        const unsigned long long a = key[c];
        float acc = 0.f;
        int id = -1;
        if (a != ~0ull) {
            id = (int)(a & 0xffffffffull);
            const __half* x = Xf + (size_t)id * dim;
            for (int b = lane * 8; b < dim; b += 256) {
                const uint4 raw = __ldg(reinterpret_cast<const uint4*>(x + b));
                const __half2* h = reinterpret_cast<const __half2*>(&raw);
                const float4 q0 = __ldg(reinterpret_cast<const float4*>(Qv + (size_t)q * dim + b));
                const float4 q1 = __ldg(reinterpret_cast<const float4*>(Qv + (size_t)q * dim + b + 4));
                float2 f;
                f = __half22float2(h[0]); acc += q0.x * f.x + q0.y * f.y;
                f = __half22float2(h[1]); acc += q0.z * f.x + q0.w * f.y;
                f = __half22float2(h[2]); acc += q1.x * f.x + q1.y * f.y;
                f = __half22float2(h[3]); acc += q1.z * f.x + q1.w * f.y;
            }
            for (int o = 16; o > 0; o >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, o);
        }
        if (lane == 0) { rd[c] = (id >= 0) ? 1.f - acc : FLT_MAX; ri[c] = id; }
    }
    __syncthreads();
    // 4) k best of the head by exact distance (ties by id). Thread 0 used to select them
    //    one at a time (k scans of the head: half of a batch-1 rerank); here thread c ranks
    //    candidate c among the valid ones in the same order -- (distance, id), ids distinct
    //    after the dedup -- which is the scan's output for every finite distance.
    if (tid < nd) {
        const float dc = rd[tid]; const int ic = ri[tid];
        const bool valid = ic >= 0 && dc != FLT_MAX;
        int r = 0, nv = 0;
        for (int c = 0; c < nd; ++c) {
            const float dj = rd[c]; const int ij = ri[c];
            if (ij < 0 || dj == FLT_MAX) continue;
            nv += 1;
            r += (dj < dc) || (dj == dc && ij < ic);
        }
        if (valid && r < k) { out_ids[(size_t)q * k + r] = ic; out_d[(size_t)q * k + r] = dc; }
        if (tid == 0)
            for (int o = nv; o < k; ++o) { out_ids[(size_t)q * k + o] = -1; out_d[(size_t)q * k + o] = FLT_MAX; }
    } else if (nd == 0 && tid == 0) {
        for (int o = 0; o < k; ++o) { out_ids[(size_t)q * k + o] = -1; out_d[(size_t)q * k + o] = FLT_MAX; }
    }
}

std::vector<at::Tensor> rerank_fused(at::Tensor ids, at::Tensor dist, at::Tensor Xf,
                                     at::Tensor Qv, int64_t depth, int64_t k) {
    TORCH_CHECK(ids.is_cuda() && ids.scalar_type() == at::kInt && ids.dim() == 2, "ids: cuda int32 [Q, n]");
    TORCH_CHECK(dist.scalar_type() == at::kFloat && dist.sizes() == ids.sizes(), "dist: float [Q, n]");
    TORCH_CHECK(Xf.scalar_type() == at::kHalf && Xf.is_contiguous(), "Xf: contiguous fp16");
    TORCH_CHECK(Qv.scalar_type() == at::kFloat && Qv.is_contiguous(), "Qv: contiguous fp32");
    const int Q = ids.size(0), n = ids.size(1), dim = Xf.size(1);
    TORCH_CHECK(n <= RR_MAXN, "rerank_fused: at most ", RR_MAXN, " queue entries a query");
    TORCH_CHECK(depth <= 64 && k <= depth, "rerank_fused: k <= depth <= 64");
    TORCH_CHECK(dim % 256 == 0, "rerank_fused: d % 256 == 0");
    ids = ids.contiguous(); dist = dist.contiguous();
    auto oi = at::empty({Q, k}, ids.options());
    auto od = at::empty({Q, k}, dist.options());
    rerank_kernel<<<Q, RR_BLOCK, 0, at::cuda::getCurrentCUDAStream()>>>(
        ids.data_ptr<int>(), dist.data_ptr<float>(), n,
        (const __half*)Xf.data_ptr<at::Half>(), Qv.data_ptr<float>(), dim,
        (int)depth, (int)k, oi.data_ptr<int>(), od.data_ptr<float>());
    C10_CUDA_CHECK(cudaGetLastError());
    return {oi, od};
}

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

    // Keep the first copy of each id in (distance, id) order, i.e. its smallest
    // distance. Copies of an id are adjacent only when they carry the same
    // distance; in the 4-bit Tensor Core path a seed node can carry its seed score
    // in one branch and its SynQ score in another, so an id is checked against
    // everything already emitted (at most k entries), not just its predecessor.
    if (threadIdx.x == 0) {
        int w = 0;
        for (int i = 0; i < n && w < k; ++i) {
            if (si[i] == INT_MAX) break;               // nothing valid left
            bool seen = false;
            for (int o = 0; o < w; ++o) if (out_ids[q * k + o] == si[i]) { seen = true; break; }
            if (seen) continue;                        // a copy of an emitted id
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



// Install (or remove, with empty tensors) the trace buffer of a SWANN_TRACE build.
// A normal build refuses a non-empty buffer, so a test cannot silently log nothing.
static void set_trace(torch::Tensor buf, torch::Tensor counter) {
#ifdef SWANN_TRACE
    int* p = nullptr; unsigned* n = nullptr; int cap = 0;
    if (buf.numel()) {
        TORCH_CHECK(buf.is_cuda() && buf.scalar_type() == torch::kInt32 && buf.is_contiguous() &&
                    buf.dim() == 2 && buf.size(1) == 8, "trace buffer: contiguous cuda int32 [cap, 8]");
        TORCH_CHECK(counter.is_cuda() && counter.scalar_type() == torch::kInt32 && counter.numel() == 1,
                    "trace counter: cuda int32 [1]");
        p = buf.data_ptr<int>(); n = reinterpret_cast<unsigned*>(counter.data_ptr<int>());
        cap = (int)buf.size(0);
    }
    C10_CUDA_CHECK(cudaMemcpyToSymbol(g_trace, &p, sizeof(p)));
    C10_CUDA_CHECK(cudaMemcpyToSymbol(g_trace_n, &n, sizeof(n)));
    C10_CUDA_CHECK(cudaMemcpyToSymbol(g_trace_cap, &cap, sizeof(int)));
#else
    TORCH_CHECK(buf.numel() == 0, "set_trace: this build has no event log (load it with SWANN_TRACE=1)");
    (void)counter;
#endif
}

// Which limit actually caps the kernel's residency, reported by the driver
// rather than inferred. The background section's claim that the fp32 query
// vector is the occupancy budget is a claim about *which* of three limits binds
// -- threads (1536 / BLOCK), shared memory (the SM's carveout / shmem_advance)
// or registers (regs_per_SM / (numRegs * BLOCK)) -- and only
// cudaOccupancyMaxActiveBlocksPerMultiprocessor settles it.
// Resident blocks per SM of the 4-bit Tensor Core search kernel (team 32) for one TcCfg at
// (dim, Dmax, L): [blocks/SM, registers/thread, local (spill) bytes/thread, static smem, dynamic smem].
static std::vector<int64_t> tc_occupancy(int64_t cfg, int64_t dim, int64_t Dmax, int64_t L) {
    TORCH_CHECK(cfg >= 0 && cfg < TC_NCFG, "tc_occupancy: cfg 0..6");
    const void* fn = cfg == 6 ? (const void*)advance_tc_kernel<32, nib4, 6> : cfg == 5 ? (const void*)advance_tc_kernel<32, nib4, 5>
                   : cfg == 4 ? (const void*)advance_tc_kernel<32, nib4, 4> : cfg == 3 ? (const void*)advance_tc_kernel<32, nib4, 3>
                   : cfg == 2 ? (const void*)advance_tc_kernel<32, nib4, 2> : cfg == 1 ? (const void*)advance_tc_kernel<32, nib4, 1>
                   : (const void*)advance_tc_kernel<32, nib4, 0>;
    const size_t shm = shmem_advance((int)dim, (int)Dmax, (int)L, sizeof(short)) + shmem_tc4((int)dim, (int)Dmax);
    const int nthr = cfg == 3 ? TcCfg<3>::NW * 32 : BLOCK;
    // only raise the opt-in limit (never lower it below what a later launch with a longer L needs)
    if (shm > 48u * 1024u) C10_CUDA_CHECK(cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)shm));
    cudaFuncAttributes at{};
    C10_CUDA_CHECK(cudaFuncGetAttributes(&at, fn));
    int blocks = 0;
    C10_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, fn, nthr, shm));
    return {blocks, at.numRegs, (int64_t)at.localSizeBytes, (int64_t)at.sharedSizeBytes, (int64_t)shm};
}
static std::vector<int64_t> occupancy(int64_t dim, int64_t Dmax, int64_t L,
                                      int64_t team_size, int64_t xbits,
                                      const std::string& dtype) {
    const size_t shm = shmem_advance((int)dim, (int)Dmax, (int)L,
        (dtype == "float" || dtype == "half") ? sizeof(float) : sizeof(short));
    const void* fn = nullptr;
#define PICK(T)                                                                \
    switch (team_size) {                                                       \
        case 4:  fn = (const void*)advance_kernel<4,  T>; break;               \
        case 8:  fn = (const void*)advance_kernel<8,  T>; break;               \
        case 16: fn = (const void*)advance_kernel<16, T>; break;               \
        case 32: fn = (const void*)advance_kernel<32, T>; break;               \
        default: TORCH_CHECK(false, "team_size must be 4, 8, 16 or 32");       \
    }
    if (dtype == "float")       { PICK(float) }
    else if (dtype == "half")   { PICK(__half) }
    else if (xbits == 4)        { PICK(nib4) }
    else if (xbits == 8)        { PICK(nib8) }
    else if (xbits == 1)        { PICK(nib1) }
    else                        { PICK(nib2) }
#undef PICK
    cudaFuncAttributes at{};
    C10_CUDA_CHECK(cudaFuncGetAttributes(&at, fn));
    int blocks = 0;
    C10_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
        &blocks, fn, BLOCK, shm));
    int dev = 0; C10_CUDA_CHECK(cudaGetDevice(&dev));
    int smem_per_sm = 0, thr_per_sm = 0, regs_per_sm = 0, nsm = 0;
    C10_CUDA_CHECK(cudaDeviceGetAttribute(&smem_per_sm,
        cudaDevAttrMaxSharedMemoryPerMultiprocessor, dev));
    C10_CUDA_CHECK(cudaDeviceGetAttribute(&thr_per_sm,
        cudaDevAttrMaxThreadsPerMultiProcessor, dev));
    C10_CUDA_CHECK(cudaDeviceGetAttribute(&regs_per_sm,
        cudaDevAttrMaxRegistersPerMultiprocessor, dev));
    C10_CUDA_CHECK(cudaDeviceGetAttribute(&nsm,
        cudaDevAttrMultiProcessorCount, dev));
    const int64_t by_threads = thr_per_sm / BLOCK;
    const int64_t by_regs = at.numRegs > 0
        ? regs_per_sm / ((int64_t)at.numRegs * BLOCK) : 0;
    const int64_t by_shm = (shm + at.sharedSizeBytes) > 0
        ? (int64_t)(smem_per_sm / (shm + at.sharedSizeBytes)) : 0;
    return {blocks, by_threads, by_shm, by_regs, (int64_t)at.numRegs,
            (int64_t)at.sharedSizeBytes, (int64_t)shm, (int64_t)at.localSizeBytes,
            (int64_t)smem_per_sm, (int64_t)nsm, BLOCK};
}

// ---------------------------------------------------------------------------
// r6: the distances of engine.rerank's tensor path (L2 corpora, depth > 64), in
// the exact arithmetic torch uses for
//     L2: ((Xf[Ik].float() - q) ** 2).sum(-1)      IP: 1 - (Xf[Ik].float() * q).sum(-1)
// then where(alive, dd, inf) -- without materialising the [n, nd, d] gather.
// torch's inner-dim sum (ATen Reduce.cuh, fp32, d > 128, d % 4 == 0, d < 8192,
// >= 16 outputs): 32 lanes an output, input vectorised by 4, lane l folds vectors
// l, l+32, ... into four partials, partials combined 0+1+2+3, then a shfl_down
// tree with offsets 1, 2, 4, 8, 16. At d = 128 torch does not vectorise the input
// (it does so only past 128): lane l holds elements l, l+32, l+64, l+96 in its
// four partials (vt0 = 4), the same combine and the same tree (rr_dd128_kernel).
// The host side only takes these paths for shapes where that config is the one
// torch picks; the engine checks the first use of each shape bit for bit, and so
// does the test.
__device__ __forceinline__ float rr_term(float x, float q, int metric) {
    if (metric == 1) { const float t = __fsub_rn(x, q); return __fmul_rn(t, t); }
    return __fmul_rn(x, q);
}
__global__ void rr_dd128_kernel(const long long* __restrict__ Ik, const bool* __restrict__ alive,
                                const __half* __restrict__ Xf, const float* __restrict__ Qv,
                                int nrow, int nd, int metric, float* __restrict__ out) {
    const int lane = threadIdx.x & 31;
    const long long w = (long long)blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (w >= (long long)nrow * nd) return;
    if (!alive[w]) { if (lane == 0) out[w] = __int_as_float(0x7f800000); return; }
    const int r = (int)(w / nd);
    const __half* x = Xf + (size_t)Ik[w] * 128;
    const float* q = Qv + (size_t)r * 128;
    float a0 = rr_term(__half2float(x[lane]),      __ldg(q + lane),      metric);
    float a1 = rr_term(__half2float(x[lane + 32]), __ldg(q + lane + 32), metric);
    float a2 = rr_term(__half2float(x[lane + 64]), __ldg(q + lane + 64), metric);
    float a3 = rr_term(__half2float(x[lane + 96]), __ldg(q + lane + 96), metric);
    a0 = __fadd_rn(__fadd_rn(__fadd_rn(a0, a1), a2), a3);
    #pragma unroll
    for (int o = 1; o < 32; o <<= 1) a0 = __fadd_rn(a0, __shfl_down_sync(0xffffffffu, a0, o));
    if (lane == 0) out[w] = metric == 1 ? a0 : __fsub_rn(1.f, a0);
}
__global__ void rr_dd_kernel(const long long* __restrict__ Ik, const bool* __restrict__ alive,
                             const __half* __restrict__ Xf, const float* __restrict__ Qv,
                             int nrow, int nd, int dim, int metric, float* __restrict__ out) {
    const int lane = threadIdx.x & 31;
    const long long w = (long long)blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (w >= (long long)nrow * nd) return;
    if (!alive[w]) { if (lane == 0) out[w] = __int_as_float(0x7f800000); return; }
    const int r = (int)(w / nd);
    const __half* x = Xf + (size_t)Ik[w] * dim;
    const float* q = Qv + (size_t)r * dim;
    float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
    const int nv = dim >> 2;
    #pragma unroll 4
    for (int v = lane; v < nv; v += 32) {
        const uint2 raw = __ldg(reinterpret_cast<const uint2*>(x) + v);
        const float2 f01 = __half22float2(*reinterpret_cast<const __half2*>(&raw.x));
        const float2 f23 = __half22float2(*reinterpret_cast<const __half2*>(&raw.y));
        const float4 qq = __ldg(reinterpret_cast<const float4*>(q) + v);
        float s0, s1, s2, s3;
        if (metric == 1) {
            const float d0 = __fsub_rn(f01.x, qq.x), d1 = __fsub_rn(f01.y, qq.y);
            const float d2 = __fsub_rn(f23.x, qq.z), d3 = __fsub_rn(f23.y, qq.w);
            s0 = __fmul_rn(d0, d0); s1 = __fmul_rn(d1, d1); s2 = __fmul_rn(d2, d2); s3 = __fmul_rn(d3, d3);
        } else {
            s0 = __fmul_rn(f01.x, qq.x); s1 = __fmul_rn(f01.y, qq.y);
            s2 = __fmul_rn(f23.x, qq.z); s3 = __fmul_rn(f23.y, qq.w);
        }
        a0 = __fadd_rn(a0, s0); a1 = __fadd_rn(a1, s1); a2 = __fadd_rn(a2, s2); a3 = __fadd_rn(a3, s3);
    }
    a0 = __fadd_rn(__fadd_rn(__fadd_rn(a0, a1), a2), a3);
    #pragma unroll
    for (int o = 1; o < 32; o <<= 1) a0 = __fadd_rn(a0, __shfl_down_sync(0xffffffffu, a0, o));
    if (lane == 0) out[w] = metric == 1 ? a0 : __fsub_rn(1.f, a0);
}

at::Tensor rerank_dd(at::Tensor Ik, at::Tensor alive, at::Tensor Xf, at::Tensor Qv, int64_t metric) {
    TORCH_CHECK(Ik.is_cuda() && Ik.scalar_type() == at::kLong && Ik.dim() == 2 && Ik.is_contiguous(), "Ik: contiguous int64 [n, nd]");
    TORCH_CHECK(alive.scalar_type() == at::kBool && alive.sizes() == Ik.sizes() && alive.is_contiguous(), "alive: contiguous bool [n, nd]");
    TORCH_CHECK(Xf.scalar_type() == at::kHalf && Xf.is_contiguous(), "Xf: contiguous fp16");
    TORCH_CHECK(Qv.scalar_type() == at::kFloat && Qv.is_contiguous() && Qv.size(0) == Ik.size(0) && Qv.size(1) == Xf.size(1), "Qv: contiguous fp32 [n, d]");
    const int n = Ik.size(0), nd = Ik.size(1), dim = Xf.size(1);
    TORCH_CHECK(dim % 4 == 0 && dim >= 128 && dim <= 8160, "rerank_dd: d = 128 or 128 < d <= 8160, d % 4 == 0");
    auto out = at::empty({n, nd}, Qv.options());
    const long long nw = (long long)n * nd;
    if (nw && dim == 128) {
        rr_dd128_kernel<<<(unsigned)((nw + 7) / 8), 256, 0, at::cuda::getCurrentCUDAStream()>>>(
            (const long long*)Ik.data_ptr<int64_t>(), alive.data_ptr<bool>(), (const __half*)Xf.data_ptr<at::Half>(),
            Qv.data_ptr<float>(), n, nd, (int)metric, out.data_ptr<float>());
        C10_CUDA_CHECK(cudaGetLastError());
        return out;
    }
    if (nw) rr_dd_kernel<<<(unsigned)((nw + 7) / 8), 256, 0, at::cuda::getCurrentCUDAStream()>>>(
        (const long long*)Ik.data_ptr<int64_t>(), alive.data_ptr<bool>(), (const __half*)Xf.data_ptr<at::Half>(),
        Qv.data_ptr<float>(), n, nd, dim, (int)metric, out.data_ptr<float>());
    C10_CUDA_CHECK(cudaGetLastError());
    return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, mod) {
    mod.def("rerank_dd", &rerank_dd, "r6: tensor-path rescore distances in torch's exact arithmetic");
    mod.def("init_states", &init_states, "initialise per-branch search states");
    mod.def("advance",     &advance,     "advance each branch by delta expansions");
    mod.def("rerank_fused", &rerank_fused, "dedup + narrow top-depth + fp16 rescore + top-k, one block per query");
    mod.def("set_pfc",     &set_pfc,     "L2 prefetch gate: set_pfc(mask, mb); mask bit c = TcCfg c prefetches, mb > 0 cap in MB, <= 0 a multiple of the L2 size; default (1, 32)");
    mod.def("set_tccfg",   &set_tccfg,   "Tensor Core tile configuration of the 4-bit int8-MMA path: -1 auto (by grid and d), 0..6 force one (TcCfg)");
    mod.def("last_tccfg",  &last_tccfg,  "TcCfg of the last 4-bit int8-MMA advance launch (-1: none yet)");
    mod.def("tc_occupancy", &tc_occupancy, "[blocks/SM, regs, spill bytes, static smem, dynamic smem] of the 4-bit TC search kernel (team 32) for one TcCfg");
    mod.def("set_tc4",     &set_tc4,     "4-bit expansion on Tensor Cores: 0 off, 1 int4 MMA (native on sm_80), 2 int8 MMA (native on sm_80/90/120), 3 SynQ with __dp4a, 5 SynQ on FP16 MMAs");
    mod.def("merge_branches", &merge_branches,
            "dedup by id and take the k nearest, one block per query");
    mod.def("set_trace", &set_trace,
            "test-only event log (SWANN_TRACE=1 build): int32 [cap, 8] buffer + int32 [1] counter, or empty tensors (off)");
    mod.def("occupancy", &occupancy,
            "blocks/SM and which of threads, shared memory or registers caps it");
}
