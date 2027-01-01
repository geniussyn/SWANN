// Team distances on CUDA cores and the shared copy of the query.
#pragma once

#include "swann/search/node_claims.cuh"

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
