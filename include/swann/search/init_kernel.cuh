// Seeding the branches.
#pragma once

#include "swann/search/sort.cuh"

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
    for (int t = tid; t < H; t += BLOCK) vis[t] = 0;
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
                    if (lane == 0) hash_insert(vis, H, v, &ctr[2]);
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
