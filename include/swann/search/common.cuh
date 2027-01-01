// Limits, trace hooks, claim modes, ordering and the visited table.
#pragma once

#include <torch/extension.h>
#include <vector>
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
                      // [7] lineages retired for expanding into covered ground,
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
enum { TR_SEED = 0, TR_EVAL = 1, TR_READ = 2, TR_EXPAND = 3, TR_XREFUSE = 4,
       TR_PFAIL = 5 };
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

// Claims (`exclusive`). A branch claims a node in the query's shared table when it
// selects the node for expansion, and passes over nodes another branch has already
// claimed (claim_next in node_claims.cuh), so a node is expanded at most once per
// query and branches are pushed into territory nobody has. Measured reason: among a
// query's 64 nearest candidate entries, 94% of pairs end up recovering overlapping
// fragments -- the entries funnel into one basin, so diversity has to come from the
// trajectories rather than from where they start. Evaluations are not shared: each
// branch keeps its own visited table and computes its own distances, and the claim
// costs one table lookup per expansion. With `exclusive` off the same table, when
// there is one, shares distances instead and is probed for every neighbour.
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
