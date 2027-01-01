// The traversal kernel.
#pragma once

#include "swann/search/synq.cuh"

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
    // query's nibble rows / byte planes, 16-byte aligned for the uint4 loads.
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
    // Claims at expansion: the table is consulted when a node is selected for
    // expansion, and evaluation never touches it (HcE == 0).
    const bool XCL = exclusive && (Hc > 0);
    const int HcE = XCL ? 0 : Hc;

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
        if (U8) {
            // byte planes in dimension order: word j holds dimensions 4j..4j+3
            for (int w = tid; w < (dim >> 2); w += BLOCK) {
                unsigned h = 0u, l = 0u;
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const float x = Qv[(size_t)q * dim + w * 4 + i];
                    const int qq = min(c_qmax, max(0, __float2int_rn((x - qlo) * qinv)));
                    part += (unsigned)qq;
                    h |= (unsigned)(qq >> 8) << (8 * i); l |= (unsigned)(qq & 255) << (8 * i);
                }
                if (c_qmax > 255) qrow[0 * qbstride + w] = h;
                qrow[1 * qbstride + w] = 0x01010101u;
                qrow[2 * qbstride + w] = l;
            }
        } else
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
            if (tc4 == 5) {      // SynQ on FP16 MMAs: fp16 hi / lo planes + the ones block
                int qq8[8];
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const float x = Qv[(size_t)q * dim + w * 8 + i];
                    qq8[i] = min(c_qmax, max(0, __float2int_rn((x - qlo) * qinv)));
                }
                tc16_store_word(reinterpret_cast<uint4*>(qrow), dim, w, qq8);
            } else if (tc4 >= 2) {      // tc4 == 3 (SynQ on CUDA cores, __dp4a) reads the same planes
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
    __shared__ int s_c0, s_c8, s_c9;
    if (tid == 0) { s_c0 = ctr[0]; s_c8 = ctr[8]; s_c9 = ctr[9]; }
    __syncthreads();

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
                if (XCL) {
                    int refused = 0, claimed = 0, lookups = 0;
                    s_slot = claim_next(s_id, s_d, s_e, s_l, s_retired, 0, L, early, limit, cid, Hc,
                                        cache_epoch, s_c0, refused, claimed, lookups TRACE_ARGS);
                    ctr[4] += refused; ctr[5] += claimed; ctr[10] += lookups;
                } else if (wfound >= 0 && (!early || s_d[wfound] <= limit)) s_slot = wfound;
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
                const unsigned vpos = hpos & (unsigned)(H - 1);
                int ccur = 0, vcur = 0;
                if (HcE > 0) ccur = ((volatile int*)cid)[cpos];
                vcur = vis[vpos];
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
                if (HcE > 0 && cres == 2) {
                    state = CACHE_MINE;
                    slot = cache_slot_from(cid, HcE, v, cache_epoch, &state, (cpos + 1) & (unsigned)(HcE - 1), 1);
                    if (slot < 0) state = CACHE_MINE;
                }
                if (vres == 0) {
                    if (vold == 0) isnew = 1;
                    else if (vold == v + 1) isnew = 0;
                    else vres = 2;
                }
                if (vres == 2)
                    isnew = hash_insert_from(vis, H, v, &ctr[2], (vpos + 1) & (unsigned)(H - 1), 1);
                if (pfc && pfon && HcE > 0 && (slot < 0 || state == CACHE_MINE))
                    pfc_row(reinterpret_cast<const unsigned char*>(X) + (size_t)v * (dim >> 1), dim >> 1);
                if (!isnew) {
                    atomicAdd(&s_cov, 1);
                } else {
                    if (HcE > 0 && slot < 0) TRACE_EV(TR_PFAIL, v, 0.f, s_c0, 0);
                    if (pfc && pfon && HcE <= 0)
                        pfc_row(reinterpret_cast<const unsigned char*>(X) + (size_t)v * (dim >> 1), dim >> 1);
                    float d = (HcE > 0 && slot >= 0 && state == CACHE_READY) ? ((volatile float*)cdd)[slot] : FLT_MAX;
                    if (d == FLT_MAX) {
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
            isnew = hash_insert(vis, H, v, &ctr[2]);
            if (!isnew) { atomicAdd(&s_cov, 1); continue; }
            if (pfc && pfon && Hc <= 0)
                pfc_row(reinterpret_cast<const unsigned char*>(X) + (size_t)v * (dim >> 1), dim >> 1);
            int slot = -1, state = CACHE_MINE;
            float d = FLT_MAX;
            if (HcE > 0) { slot = p_slot[i]; d = p_d[i]; state = (int)p_claim[i]; }
            if (HcE > 0 && slot < 0) TRACE_EV(TR_PFAIL, v, 0.f, s_c0, 0);
            if (d == FLT_MAX) {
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
                const bool hiq = c_qmax > 255;                    // W = 8 stores no high plane
                const uint4* hp = reinterpret_cast<const uint4*>(hiq ? qrow : qrow + 2 * qbstride);   // plane 0: qq >> 8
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
                        const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
                        const uint4 h0 = hiq ? hp[2 * u] : z4, h1 = hiq ? hp[2 * u + 1] : z4;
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
                                if (hiq) { h = __dp4a(e, hw[2 * j2], h); h = __dp4a(o, hw[2 * j2 + 1], h); }
                                l = __dp4a(e, lw[2 * j2], l); l = __dp4a(o, lw[2 * j2 + 1], l);
                                sb += e + o;                      // bytes <= 4 * 30: no carry
                            }
                            S[r] += 256u * h + l;
                            N[r] = __dp4a(sb, 0x01010101u, N[r]);
                        }
                    }
                    #pragma unroll
                    for (int r = 0; r < 4; ++r) {
                        // S <= 65535 * 15 * d < 2^32 (unsigned) and sn <= 15 d < 2^16 for d <= 4096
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
                        if (base + g < nc)     finish(base + g, (1ll << TcCfg<CFG>::HB) * hA + lA, nA, xscale ? xscale[k_v[base + g]] : 1.f);
                        if (base + g + 8 < nc) finish(base + g + 8, (1ll << TcCfg<CFG>::HB) * hB + lB, nB, xscale ? xscale[k_v[base + g + 8]] : 1.f);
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
                            if (base + g < nc)     finish(base + g, (1ll << TcCfg<CFG>::HB) * hA + lA, nA, sA);
                            if (base + g + 8 < nc) finish(base + g + 8, (1ll << TcCfg<CFG>::HB) * hB + lB, nB, sB);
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
                        finish(i, (1ll << TcCfg<CFG>::HB) * s_acc[0][i] + s_acc[2][i], s_acc[1][i],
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
                    const long long SA = (1ll << TcCfg<CFG>::HB) * hA + lA, SB = (1ll << TcCfg<CFG>::HB) * hB + lB;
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
                    if (lane == 0) isnew = hash_insert(vis, H, v, &ctr[2]);
                    isnew = __shfl_sync(tmask, isnew, 0, TEAM);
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
                        if (d == FLT_MAX) {               // not cached yet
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
                        // d == FLT_MAX here means the code filter declined to
                        // score this candidate, so there is no distance to
                        // queue. Writing the slot anyway put a real id at
                        // FLT_MAX into the buffer, and the live-candidate test
                        // below admits anything while the queue is still short
                        // of L -- after which the entry can be selected as a
                        // parent and can reach the output.
                        if (lane == 0 && d != FLT_MAX) {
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
