// The table that the branches of one query share: distances and claims.
#pragma once

#include "swann/search/formats.cuh"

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
// learning its distance: a miss when distances are shared. A claim at expansion
// carries no distance, so its slot keeps CRESV.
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

// Claims at expansion: the branch's next parent, selected and claimed in one step.
// Walks the list from `first`, nearest first, and returns the first unexpanded,
// unretired entry within `limit` that no other branch of the query has claimed, or
// -1. Entries another branch holds are flagged 2 (never expanded here, still part
// of the answer). One table lookup per entry tried. A failed probe lets the branch
// expand the node unclaimed: extra work, never a wrong answer. One thread calls it.
// Adds to n_refused, n_claimed and n_lookup.
__device__ __forceinline__ int claim_next(const int* s_id, const float* s_d, unsigned char* s_e,
                                          const unsigned char* s_l, const unsigned* s_retired,
                                          int first, int L, bool early, float limit,
                                          int* cid, int Hc, int epoch, int nexp,
                                          int& n_refused, int& n_claimed, int& n_lookup
                                          TRACE_PARAMS) {
    for (int i = first; i < L; ++i) {
        if (s_id[i] < 0 || s_e[i] != 0) continue;
        const unsigned li = s_l[i];
        if (s_retired[li >> 5] & (1u << (li & 31))) continue;
        if (early && !(s_d[i] <= limit)) return -1;
        int cst = CACHE_MINE;
        const int pos = cache_slot(cid, Hc, s_id[i], epoch, &cst);
        n_lookup += 1;
        if (pos >= 0 && cst != CACHE_MINE) {
            s_e[i] = 2; n_refused += 1;
            TRACE_EV(TR_XREFUSE, s_id[i], s_d[i], nexp, cst);
            continue;
        }
        if (pos >= 0) n_claimed += 1;
        else TRACE_EV(TR_PFAIL, s_id[i], s_d[i], nexp + 1, 1);
        return i;
    }
    return -1;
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
