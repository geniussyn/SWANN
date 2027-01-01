// The traversal kernel with the restructured control loop (4-bit Tensor Core path).
#pragma once

#include "swann/search/multi_entry_search.cuh"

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
    const unsigned vpos = hpos & (unsigned)(H - 1);
    int ccur = 0, vcur = 0;
    if (Hc > 0) ccur = ((volatile int*)cid)[cpos];
    vcur = vis[vpos];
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
    if (vcur == 0) vres = 0;
    else if (vcur == v + 1) isnew = 0;
    else vres = 2;
    int cold = 0, vold = 0;
    if (ccas) cold = atomicCAS(&cid[cpos], ccur, resv);
    if (vres == 0) vold = atomicCAS(&vis[vpos], 0, v + 1);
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
    if (vres == 0) {
        if (vold == 0) isnew = 1;
        else if (vold == v + 1) isnew = 0;
        else vres = 2;
    }
    if (vres == 2)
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
    // query's nibble rows / byte planes, 16-byte aligned for the uint4 loads.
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
        // W = 8 on the byte-plane paths: no high plane is stored; planes 1 (ones) and 2 (low)
        // sit at the front, so the base moves back by one plane and plane 0 is never touched.
        if (!TcCfg<CFG>::FP8 && c_qmax < 256 && (tc4 == 2 || tc4 == 3)) qrow -= qbstride;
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
        pfon = ((c_pfc_mask >> TcCfg<CFG>::BASE) & 1) && res * 64ll * (long long)(dim >> 1) <= c_pfc_bytes && nb >= PFC_MINB;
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
    // How much of an expansion landed on ground already covered by this branch's
    // own visited set. It says "you are retreading" directly, where stop_eps can
    // only ask "are you far". A branch whose neighbours are all already taken has
    // nowhere to go.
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
        // q ~= lo + del * qq, qq in 0..c_qmax (2^W - 1), stored as three nibble rows (high,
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
            s_tlo = lo; s_tdel = (hi > lo) ? (hi - lo) / (float)c_qmax : 1.f;
        }
        __syncthreads();
        const float qlo = s_tlo, qinv = 1.f / s_tdel;
        unsigned long long part = 0ull;
        for (int w = tid; w < (dim >> 3); w += BLOCK) {
            unsigned r0 = 0u, r1 = 0u, r2 = 0u;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const float x = Qv[(size_t)q * dim + w * 8 + i];
                const int qq = min(c_qmax, max(0, __float2int_rn((x - qlo) * qinv)));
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
                    const int qq = min(c_qmax, max(0, __float2int_rn((x - qlo) * qinv)));
                    const int sh = 8 * (i >> 1);
                    if (i & 1) { h1 |= (unsigned)(qq >> TcCfg<CFG>::HB) << sh; l1 |= (unsigned)(qq & TcCfg<CFG>::LM) << sh; }
                    else       { h0 |= (unsigned)(qq >> TcCfg<CFG>::HB) << sh; l0 |= (unsigned)(qq & TcCfg<CFG>::LM) << sh; }
                }
                if (TcCfg<CFG>::FP8 || c_qmax > 255) { qrow[0 * qbstride + 2 * w] = h0; qrow[0 * qbstride + 2 * w + 1] = h1; }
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

    // ======================================================================
    // r4 fast control path (TC, tc4 == 2, POLICY_BEST or V <= 1).
    // Same decisions and the same arithmetic as advance_body's TC path; only
    // the control around them is restructured:
    //  - 4 barriers a step (merge | probe+decide | gather | rank) instead of ~25,
    //    and one more when tid 0 claims the parent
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
    // Claims at expansion: the table is read once per selection, and the
    // evaluations of the step never touch it (HcE == 0).
    const bool XCL = exclusive && (Hc > 0);
    const int HcE = XCL ? 0 : Hc;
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
        else {
            float limit = FLT_MAX;
            if (early) {
                float radius = (kr > 0 && s_id[kr - 1] >= 0) ? s_d[kr - 1] : FLT_MAX;
                if (bound) { const float gb = s_gb; if (gb < radius) radius = gb; }
                limit = (radius == FLT_MAX) ? FLT_MAX : (radius >= 0.f ? radius * (1.f + stop_eps) : radius * (1.f - stop_eps));
                if (!(s_d[slot] <= limit)) slot = -1;
            }
            if (XCL && slot >= 0) {      // one more barrier: tid 0 claims, the block follows
                if (tid == 0)
                    s_slot = claim_next(s_id, s_d, s_e, s_l, s_retired, slot, L, early, limit, cid, Hc,
                                        cache_epoch, nexp, c4, c5, c10 TRACE_ARGS);
                __syncthreads();
                slot = s_slot;
            }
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
            r5_probe2(cid, HcE, vis, H, v, cache_epoch, &ctr[2], slotc, state, nw);
            isnew = nw != 0;
            if (HcE > 0) {
                if (slotc >= 0 && state == CACHE_READY) dd = ((volatile float*)cdd)[slotc];
                if (pfc && pfon && (slotc < 0 || state == CACHE_MINE))
                    pfc_row(reinterpret_cast<const unsigned char*>(X) + (size_t)v * (dim >> 1), dim >> 1);
            }
        }
        if (isnew && pfc && pfon && HcE <= 0)
            pfc_row(reinterpret_cast<const unsigned char*>(X) + (size_t)v * (dim >> 1), dim >> 1);
        const bool fresh = isnew && dd == FLT_MAX;
        const bool cached = isnew && dd != FLT_MAX;
        if (isnew && HcE > 0 && slotc < 0) TRACE_EV(TR_PFAIL, v, 0.f, nexp, 0);
        if (cached) TRACE_EV(TR_READ, v, dd, nexp, 0);
        c4 += (int)cached;
        c10 += (int)(HcE > 0 && isv);              // claim-table lookups
        const bool keepc = cached && (worst == FLT_MAX || dd <= worst);
        {
            const int kf = warp_append(fresh, &s_nc);
            if (fresh) { k_v[kf] = v; k_slot[kf] = slotc; k_st[kf] = state; }
            const int kk = warp_append(keepc, &s_nkeep);
            if (keepc) { c_id[kk] = v; c_d[kk] = dd; c_l[kk] = plin; }
        }
        if (crowd_frac > 0.f) {
            const unsigned bn = __ballot_sync(0xffffffffu, isv);
            const unsigned bc = __ballot_sync(0xffffffffu, isv && !isnew);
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
                        fin(okA, base + g, (1ll << TcCfg<CFG>::HB) * hA + lA, nA, sA);
                        fin(okB, base + g + 8, (1ll << TcCfg<CFG>::HB) * hB + lB, nB, sB);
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
                            Sx = (1ll << TcCfg<CFG>::HB) * s_acc[0][i] + s_acc[2][i]; snx = s_acc[1][i];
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
                const long long SA = (1ll << TcCfg<CFG>::HB) * hA + lA, SB = (1ll << TcCfg<CFG>::HB) * hB + lB;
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
        if (TcCfg<CFG>::BASE == 2 && msort <= 128) {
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
    // query's nibble rows / byte planes, 16-byte aligned for the uint4 loads.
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
        // W = 8 on the byte-plane paths: no high plane is stored; planes 1 (ones) and 2 (low)
        // sit at the front, so the base moves back by one plane and plane 0 is never touched.
        if (!TcCfg<CFG>::FP8 && c_qmax < 256 && (tc4 == 2 || tc4 == 3)) qrow -= qbstride;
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
        pfon = ((c_pfc_mask >> TcCfg<CFG>::BASE) & 1) && res * 64ll * (long long)(dim >> 1) <= c_pfc_bytes && nb >= PFC_MINB;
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
    // How much of an expansion landed on ground already covered by this branch's
    // own visited set. It says "you are retreading" directly, where stop_eps can
    // only ask "are you far". A branch whose neighbours are all already taken has
    // nowhere to go.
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
        // q ~= lo + del * qq, qq in 0..c_qmax (2^W - 1), stored as three nibble rows (high,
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
            s_tlo = lo; s_tdel = (hi > lo) ? (hi - lo) / (float)c_qmax : 1.f;
        }
        __syncthreads();
        const float qlo = s_tlo, qinv = 1.f / s_tdel;
        unsigned long long part = 0ull;
        for (int w = tid; w < (dim >> 3); w += BLOCK) {
            unsigned r0 = 0u, r1 = 0u, r2 = 0u;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const float x = Qv[(size_t)q * dim + w * 8 + i];
                const int qq = min(c_qmax, max(0, __float2int_rn((x - qlo) * qinv)));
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
                    const int qq = min(c_qmax, max(0, __float2int_rn((x - qlo) * qinv)));
                    const int sh = 8 * (i >> 1);
                    if (i & 1) { h1 |= (unsigned)(qq >> TcCfg<CFG>::HB) << sh; l1 |= (unsigned)(qq & TcCfg<CFG>::LM) << sh; }
                    else       { h0 |= (unsigned)(qq >> TcCfg<CFG>::HB) << sh; l0 |= (unsigned)(qq & TcCfg<CFG>::LM) << sh; }
                }
                if (TcCfg<CFG>::FP8 || c_qmax > 255) { qrow[0 * qbstride + 2 * w] = h0; qrow[0 * qbstride + 2 * w + 1] = h1; }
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

    // ======================================================================
    // r4 fast control path (TC, tc4 == 2, POLICY_BEST or V <= 1).
    // Same decisions and the same arithmetic as advance_body's TC path; only
    // the control around them is restructured:
    //  - 4 barriers a step (merge | probe+decide | gather | rank) instead of ~25,
    //    and one more when tid 0 claims the parent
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
    // Claims at expansion: the table is read once per selection, and the
    // evaluations of the step never touch it (HcE == 0).
    const bool XCL = exclusive && (Hc > 0);
    const int HcE = XCL ? 0 : Hc;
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
        else {
            float limit = FLT_MAX;
            if (early) {
                float radius = (kr > 0 && s_id[kr - 1] >= 0) ? s_d[kr - 1] : FLT_MAX;
                if (bound) { const float gb = s_gb; if (gb < radius) radius = gb; }
                limit = (radius == FLT_MAX) ? FLT_MAX : (radius >= 0.f ? radius * (1.f + stop_eps) : radius * (1.f - stop_eps));
                if (!(s_d[slot] <= limit)) slot = -1;
            }
            if (XCL && slot >= 0) {      // one more barrier: tid 0 claims, the block follows
                if (tid == 0)
                    s_slot = claim_next(s_id, s_d, s_e, s_l, s_retired, slot, L, early, limit, cid, Hc,
                                        cache_epoch, nexp, s_cc[1], s_cc[2], s_cc[5] TRACE_ARGS);
                __syncthreads();
                slot = s_slot;
            }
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
            r5_probe2(cid, HcE, vis, H, v, cache_epoch, &ctr[2], slotc, state, nw);
            isnew = nw != 0;
            if (HcE > 0) {
                if (slotc >= 0 && state == CACHE_READY) dd = ((volatile float*)cdd)[slotc];
                if (pfc && pfon && (slotc < 0 || state == CACHE_MINE))
                    pfc_row(reinterpret_cast<const unsigned char*>(X) + (size_t)v * (dim >> 1), dim >> 1);
            }
        }
        if (isnew && pfc && pfon && HcE <= 0)
            pfc_row(reinterpret_cast<const unsigned char*>(X) + (size_t)v * (dim >> 1), dim >> 1);
        const bool fresh = isnew && dd == FLT_MAX;
        const bool cached = isnew && dd != FLT_MAX;
        if (isnew && HcE > 0 && slotc < 0) TRACE_EV(TR_PFAIL, v, 0.f, nexp, 0);
        if (cached) TRACE_EV(TR_READ, v, dd, nexp, 0);
        { const unsigned b4 = __ballot_sync(0xffffffffu, cached);
          if (l32 == 0 && b4) atomicAdd(&s_cc[1], __popc(b4)); }
        if (HcE > 0) {                             // table lookups of the neighbours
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
            const unsigned bc = __ballot_sync(0xffffffffu, isv && !isnew);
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
                const long long SA = (1ll << TcCfg<CFG>::HB) * hA + lA, SB = (1ll << TcCfg<CFG>::HB) * hB + lB;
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
        if (TcCfg<CFG>::BASE == 2 && msort <= 128) {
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
        // policy; the rest takes advance_body, out of line so that it does not cost
        // the fast loop registers.
        if (tc4 == 2 && (policy != POLICY_ROUND_ROBIN || V <= 1)) {
            if constexpr (TcCfg<CFG>::BASE == 1 || TcCfg<CFG>::BASE >= 4) advance_fast0<TEAM, XT, true, CFG>(X, G, Qv, ids, dist, expd, lin, visited, counters, dim, D, J, L, H, metric, delta, max_expansions, policy, V, stop_eps, kstop, cache_id, cache_d, Hc, bound, cache_epoch, exclusive, stall_patience, crowd_frac, active, codes, alpha, cmu, cwords, cmargin, deg, Dmax, xscale, tc4);
            else                    advance_fast<TEAM, XT, true, CFG>(X, G, Qv, ids, dist, expd, lin, visited, counters, dim, D, J, L, H, metric, delta, max_expansions, policy, V, stop_eps, kstop, cache_id, cache_d, Hc, bound, cache_epoch, exclusive, stall_patience, crowd_frac, active, codes, alpha, cmu, cwords, cmargin, deg, Dmax, xscale, tc4);
        } else {
            advance_body_ni<TEAM, XT, true, CFG>(X, G, Qv, ids, dist, expd, lin, visited, counters, dim, D, J, L, H, metric, delta, max_expansions, policy, V, stop_eps, kstop, cache_id, cache_d, Hc, bound, cache_epoch, exclusive, stall_patience, crowd_frac, active, codes, alpha, cmu, cwords, cmargin, deg, Dmax, xscale, tc4);
        }
    } else {
        advance_body<TEAM, XT, true, CFG>(X, G, Qv, ids, dist, expd, lin, visited, counters, dim, D, J, L, H, metric, delta, max_expansions, policy, V, stop_eps, kstop, cache_id, cache_d, Hc, bound, cache_epoch, exclusive, stall_patience, crowd_frac, active, codes, alpha, cmu, cwords, cmargin, deg, Dmax, xscale, tc4);
    }
}
