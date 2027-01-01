// Bitonic sorts of the candidate buffer.
#pragma once

#include "swann/search/distance.cuh"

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
