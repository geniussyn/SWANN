"""The search engine: explicit seeds, a resumable per-branch state, one kernel.

`search` runs V branches of every query, one thread block each, from given seed
nodes, and merges their queues into the top-k (Section 4 of the paper). The
branches of one query share a distance table with claims (`shared_cache`,
`exclusive`), a bound on the answer (`shared_bound`), and stop by the slack
`stop_eps` against the query's current k-th distance.

Claims come in two modes (`claim`, Section 4 of the paper):

  "evaluation"  a branch claims a neighbour when it starts to evaluate it; each
                node is evaluated at most once per query and kept only by its
                owner. The table is probed for every neighbour of every
                expansion. Faster when shared evaluations dominate: large
                batches and high recall (the whole-set results of the paper).
  "expansion"   a branch claims a node only when it selects it for expansion
                and skips nodes another branch has claimed; evaluations are not
                shared (each branch keeps its own visited table). One table
                lookup per expansion: faster at batches of 1 and 10 (Table 3).

The coordination ablation (Table 5) adds two variants without claims, "share"
(the table shares distances only) and "none" (no table), and turns the shared
bound tau on and off (`shared_bound`); see `COORDINATION`.

The semantics are fixed here so that every caller searches the same way:

  queue      best-L over everything evaluated so far, sorted by (distance, id),
             with the `expanded` flag carried along by every merge.
  stop       budget spent, or no retained candidate left unexpanded, or the
             best unexpanded candidate is beyond (1 + stop_eps) x the k-th.
  budget     node expansions, counted per branch. Distance evaluations are a
             separate counter and are never conflated with it.
  resume     advance(a) then advance(b) == advance(a+b). Nothing is recomputed
             and nothing is thrown away between calls.

Stored formats: fp32, fp16, and 4-bit codes of the rotated vectors
(`pack_narrow`), which are reranked against an fp16 copy (`rerank`). How the
4-bit codes are scored is a process-wide switch, `set_scoring`:

  "mma"    SynQ on int8 Tensor Core MMAs (the paper's SWANN; needs d % 128 == 0)
  "dp4a"   the same 12-bit integer score with __dp4a on CUDA cores (bit-identical)
  "float"  unpack the codes to floats on CUDA cores (the 4-bit CUDA-core variant)
  "int4"   SynQ on int4 MMAs (sm_80/sm_86/sm_89/sm_90 only)
  "fp16mma" the same integer counts on FP16 MMAs with fp32 accumulation
           (bit-identical; for parts whose int8 Tensor Core rate is cut)
"""
from __future__ import annotations

from dataclasses import dataclass

import torch

POLICY_BEST = 0          # expand the nearest unexpanded candidate, always
POLICY_ROUND_ROBIN = 1   # give each seed lineage its turn

METRIC_IP = 0   # distance = 1 - dot. Vectors must be L2-normalised.
METRIC_L2 = 1   # distance = ||q - x||^2
NCTR = 11        # expansions, distance evals, hash failures, exhausted,
                # cache hits, cache slots claimed, ..., claim-table lookups
CLAIM_MODES = {"evaluation": 1, "expansion": 2}
# The coordination variants of the paper's ablation (Table "coord"): `claim` may also name
# the two variants without claims, which then set the shared table on their own.
#   "none"   no shared table: branches independent (private visited tables, no sharing)
#   "share"  the shared table shares distances only: a node another branch has scored is
#            not scored again, but it is queued and may be expanded by several branches
COORDINATION = ("none", "share", "evaluation", "expansion")

_TRACE_BUILD = False


def ext():
    """The compiled search extension (built on first use, then cached)."""
    from ._ext import search_ext
    return search_ext(trace=_TRACE_BUILD)


def use_trace_build(on: bool) -> bool:
    """Test-only: route every later call to the SWANN_TRACE build (a separate module with the
    event log, `Trace`) or back to the normal one. Returns the old setting. The scoring mode is
    per module, so call `set_scoring` again after switching. Never time the trace build."""
    global _TRACE_BUILD
    was, _TRACE_BUILD = _TRACE_BUILD, bool(on)
    return was


# Event kinds of the trace build's log (csrc/local_search.cu, TR_*). A record is int32
# [kind, query, branch, node, score (float bits), step, aux, 0]; `step` is the branch's
# expansion count when the event happened (0 = init / before the first expansion).
TRACE_KINDS = {0: "seed",        # seed evaluated at init (score = seed score)
               1: "eval",        # neighbour evaluated by this branch (score)
               2: "read",        # neighbour's distance read from the shared table (score)
               3: "refuse",      # neighbour refused: claimed by another branch (aux = slot state)
               4: "expand",      # node selected for expansion (score = its list score, aux = slot)
               5: "xrefuse",     # claims at expansion: selection refused (claimed by another)
               6: "probe_fail",  # claim-table probe gave up after 32 slots (aux 0 = neighbour,
                                 # 1 = selection-time claim; seed claims carry aux -1)
               7: "seed_claim",  # claims at evaluation: seed claimed (aux = slot state, 1 = mine)
               8: "dup_list"}    # unclaimed candidate kept out of a list that holds it


class Trace:
    """The event log of the trace build: `with Trace(cap) as tr: ...; ev = tr.events()`.

    Needs `use_trace_build(True)` first. Records past `cap` are dropped and counted
    (`overflowed`)."""

    def __init__(self, cap: int = 1 << 20, device="cuda"):
        self.buf = torch.zeros((cap, 8), dtype=torch.int32, device=device)
        self.n = torch.zeros(1, dtype=torch.int32, device=device)

    def __enter__(self):
        ext().set_trace(self.buf, self.n)
        return self

    def __exit__(self, *exc):
        torch.cuda.synchronize()
        e = torch.empty(0, dtype=torch.int32, device=self.buf.device)
        ext().set_trace(e, e)
        return False

    @property
    def overflowed(self) -> int:
        return max(0, int(self.n.item()) - self.buf.shape[0])

    def events(self):
        """numpy structured array: kind, q, j, v, d (float32), step, aux."""
        import numpy as np
        m = min(int(self.n.item()), self.buf.shape[0])
        r = self.buf[:m].cpu().numpy()
        out = np.zeros(m, dtype=[("kind", "i4"), ("q", "i4"), ("j", "i4"), ("v", "i4"),
                                 ("d", "f4"), ("step", "i4"), ("aux", "i4")])
        for c, f in enumerate(("kind", "q", "j", "v")):
            out[f] = r[:, c]
        out["d"] = r[:, 4].view(np.float32)
        out["step"], out["aux"] = r[:, 5], r[:, 6]
        return out


SCORING = {"float": 0, "int4": 1, "mma": 2, "dp4a": 3, "fp16mma": 5}


def set_scoring(mode: str) -> None:
    """How 4-bit codes are scored, for every later search in this process
    (see the module docstring). The default of a fresh process is "float";
    swann.Index sets it per search."""
    if mode not in SCORING:
        raise ValueError(f"scoring must be one of {sorted(SCORING)}")
    ext().set_tc4(SCORING[mode])


def set_prefetch(mask: int = 1, mb: float = 32.0) -> int:
    """L2 prefetch of fresh code rows in the 4-bit Tensor Core search, for every later
    search in this process. `mask` bit c lets TcCfg instance c prefetch; the footprint
    (resident blocks x 64 rows x row bytes) must stay within `mb` MB (mb > 0) or within
    -mb x the device's L2 size (mb <= 0; 0 means 1 x L2). The default (1, 32) is the
    previous fixed gate: cfg 0 only, 32 MB. A prefetch changes no result. Returns the cap
    in bytes."""
    return int(ext().set_pfc(int(mask), float(mb)))


def next_pow2(x: int) -> int:
    n = 1
    while n < x:
        n <<= 1
    return n


@torch.no_grad()
def _best_clip(X, rot, lvl=7.0, n=20000,
               grid=(1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0, 6.0)):
    """The clip point in standard deviations that minimises reconstruction MSE.

    max|x| is the wrong scale this far down. It puts the outermost level at the
    single largest coordinate, so the step is too coarse for the bulk: measured
    on MS MARCO, max-abs gave raw recall 0.9164 at 4 bits where a fitted clip
    gives 0.9235, and at 2 bits max-abs collapses to 0.2375 because the levels
    become {-max, 0, +max} and almost everything rounds to zero. A rotated
    vector's coordinates are near-Gaussian, so the scale is a multiple of sigma
    with the tails clipped, and the multiple is fitted here against
    reconstruction error -- no queries and no ground truth.
    """
    g = torch.Generator(device="cpu").manual_seed(3)
    sel = torch.randperm(X.shape[0], generator=g)[:n].to(X.device)
    v = X[sel] @ rot
    sd = v.std(1, keepdim=True).clamp(min=1e-12)
    best, bc = float("inf"), grid[0]
    for c in grid:
        sc = (c * sd) / lvl
        q = torch.round(v / sc).clamp(-lvl - 1, lvl) * sc
        err = ((v - q) ** 2).mean().item()
        if err < best:
            best, bc = err, c
    return bc


def pack_narrow(X: torch.Tensor, bits: int = 4, rot: torch.Tensor = None,
                chunk: int = 200_000, clip: float = None):
    """(uint8 [N, d/2], scale [N], rot) -- the corpus as two 4-bit values a byte.

    Asymmetric: only the stored side is quantised to 4 bits (the query is
    quantised to 12 bits inside the kernel). A fixed random rotation is applied
    first and is what makes a per-vector scale fit: without it the scale is set
    by one outlier coordinate and the error roughly doubles at every width.

    The rotation has to reach the query too, which `rotate_queries` does once a
    batch -- one d x d multiply, 0.03 ms for 2000 queries at d = 1024.

    Values land in [-8, 7] and the scale is a fitted multiple of the per-vector
    standard deviation over 7, not max|x| / 7: see `_best_clip`, which is worth
    0.007 of raw recall here and is the difference between working and not at 2
    bits.

    The nibble is stored **offset-binary**, q + 8 in 0..15, and not in two's
    complement. That is not cosmetic: the kernel unpacks with the exponent trick
    -- OR the nibble into the fp32 pattern for 1.5 * 2^23 and subtract -- which
    yields the raw nibble minus a constant and therefore needs the offset form.
    In two's complement the same trick maps 7 to -1 and -8 to 0, which reads as
    a working kernel returning recall 0.
    """
    assert X.is_cuda and X.dtype == torch.float32 and X.is_contiguous()
    if bits not in (2, 4, 8):
        raise ValueError(f"bits must be 2, 4 or 8; got {bits}")
    N, d = X.shape
    if d % 32:
        raise ValueError(f"a packed corpus needs d % 32 == 0; got {d}")
    per = 8 // bits                      # values a byte
    lvl = float(2 ** (bits - 1) - 1)     # 7 at 4 bits, 1 at 2
    off = 2 ** (bits - 1)                # offset-binary shift
    if rot is None:
        g = torch.Generator(device="cpu").manual_seed(0)
        rot = torch.linalg.qr(torch.randn(d, d, generator=g).to(X.device))[0]
    if clip is None:
        clip = _best_clip(X, rot, lvl=lvl)
    out = torch.empty((N, d // per), dtype=torch.uint8, device=X.device)
    scale = torch.empty(N, dtype=torch.float32, device=X.device)
    for s0 in range(0, N, chunk):
        e = min(s0 + chunk, N)
        v = X[s0:e] @ rot
        sc = (clip * v.std(1, keepdim=True).clamp(min=1e-12)) / lvl
        q = (torch.round(v / sc).clamp(-lvl - 1, lvl) + off).to(torch.uint8)
        packed = q[:, 0::per]
        for i in range(1, per):
            packed = packed | (q[:, i::per] << (bits * i))
        out[s0:e] = packed
        scale[s0:e] = sc.squeeze(1)
        del v, q, packed
    return out.contiguous(), scale.contiguous(), rot


def pack4(X, rot=None, chunk=200_000, clip=None):
    """`pack_narrow` at 4 bits, kept because callers name it."""
    return pack_narrow(X, 4, rot, chunk, clip)


def rotate_queries(Qv: torch.Tensor, rot: torch.Tensor):
    """Queries into the basis `pack4` quantised in. Charged to the search.

    A TF32 GEMM: the rotated query is quantized to 12 bits right after, so TF32's 10-bit
    mantissa with fp32 accumulation does not change it beyond that quantization, and the final order is
    set by the fp16 rerank, which does not use the rotation. In fp32 this GEMM was ~44% of the time at
    d = 4096 on the A100. allow_tf32 is process-global, so it is scoped here."""
    prev = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = True
    try:
        return (Qv @ rot).contiguous()
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev


def graph_degrees(G: torch.Tensor):
    """(deg[N] int32, max degree) for a padded adjacency matrix, or None if full.

    A pruned graph does not fill its rows: the prune keeps what is navigable and
    leaves the rest at -1, and a degree-allocated build widens the matrix to its
    *widest* node, so on GIST a 96-wide row carries 37 edges. Handed this, the
    kernel bounds every per-expansion loop by the node's own degree instead of
    by the row width, which is what makes a variable-degree graph cost what its
    edges cost rather than what its widest node costs.

    Returns None when every row is full, because then the array would be a
    pointless indirection and the kernel's `deg == nullptr` path is the same
    code with one fewer load.

    The kernel reads slots `0 .. deg[p)` and no others, so the edges have to sit
    at the front of the row. Every builder here compacts them there; a graph
    that does not is refused rather than silently searched with holes in it.
    """
    assert G.is_cuda and G.dtype == torch.int32
    valid = G >= 0
    deg = valid.sum(1).to(torch.int32)
    dmax = int(deg.max())
    if dmax == G.shape[1] and bool(valid.all()):
        return None
    # front-compacted: a row's valid slots are exactly its first deg[i]
    pos = torch.arange(G.shape[1], device=G.device).view(1, -1)
    if not bool((valid == (pos < deg.view(-1, 1))).all()):
        raise ValueError(
            "graph rows are not front-compacted: some node has a -1 before its "
            "last edge, and the kernel reads only the first deg[p] slots")
    return deg.contiguous(), dmax


def visited_size(B: int, D: int) -> int:
    """Load factor <= 0.5 at the worst case of every expansion inserting deg new
    nodes, plus the seed. Overflow is a reported failure, not a silent miss, so
    this bound is a correctness argument and not just a performance one."""
    return next_pow2(2 * (1 + B * D))


@dataclass
class SearchState:
    """Everything a branch needs to be stopped and resumed, and nothing else."""
    ids: torch.Tensor        # int32  [Q, J, L]  -1 = empty slot
    dist: torch.Tensor       # float32[Q, J, L]
    expanded: torch.Tensor   # uint8  [Q, J, L]
    lineage: torch.Tensor    # uint8  [Q, J, L]  which seed this entry descends from
    visited: torch.Tensor    # int32  [Q, J, H]  per branch: keeps its queue unique
    counters: torch.Tensor   # int32  [Q, J, 6]
    B: int                   # expansion budget per branch
    metric: int
    team_size: int
    V: int = 1               # entries (seeds) per branch; lineage ids run 0..V-1
    policy: int = POLICY_BEST
    stop_eps: float = -1.0   # < 0 disables early stopping (run the queue out)
    # Steps a branch may go without improving its k-th best before it gives up.
    # 0 disables it. Independent of stop_eps: that one tests distance, this one
    # tests progress, and a hard query can fail the second while passing the first.
    stall_patience: int = 0
    # Retire a lineage whose expansion lands on ground already covered -- its own
    # visited set, or nodes another branch has claimed. 0 disables it. This reads
    # the cache rather than the distances, so it fires on branches that are
    # retreading even while their frontier still looks close.
    crowd_frac: float = 0.0
    kstop: int = 10          # the k whose current best distance sets the radius
    # One distance table per *query*, shared by all its branches. Empty tensors
    # disable it. It changes what is computed, never what is returned.
    cache_id: torch.Tensor = None
    cache_d: torch.Tensor = None
    # Which generation this search tagged into the table's slots. A slot from an
    # earlier generation reads as empty, which is what lets the table be kept
    # between searches instead of cleared.
    cache_epoch: int = 1
    # The query's best k-th distance so far, across all of its branches. Sharing
    # it couples the CTAs, so results stop being reproducible bit for bit: which
    # branch retires depends on which CTA got there first. Off by default.
    bound: torch.Tensor = None
    # Exclusive: a node claimed by one branch is off limits to the others, which
    # forces their trajectories apart. Needs the shared cache to be on.
    # 0 = off, 1 = claims at evaluation, 2 = claims at expansion (CLAIM_MODES).
    exclusive: int = 0

    @property
    def shape(self):
        return tuple(self.ids.shape)          # (Q, J, L)

    @property
    def expansions(self) -> torch.Tensor:     # [Q, J]
        return self.counters[..., 0]

    @property
    def dist_evals(self) -> torch.Tensor:     # [Q, J]
        return self.counters[..., 1]

    @property
    def hash_failures(self) -> torch.Tensor:  # [Q, J]
        return self.counters[..., 2]

    @property
    def exhausted(self) -> torch.Tensor:      # [Q, J] stopped for lack of candidates
        return self.counters[..., 3]

    @property
    def stalled(self) -> torch.Tensor:        # [Q, J] stopped because k-th stopped moving
        return self.counters[..., 6]

    @property
    def crowded(self) -> torch.Tensor:        # [Q, J] lineages retired for retreading
        return self.counters[..., 7]

    @property
    def fanout(self):
        """Mean candidates per expansion that beat the queue's worst -- the part
        of the out-degree that was ever in play. Returns (sum, expansions)."""
        return self.counters[..., 8], self.counters[..., 9]

    @property
    def cache_hits(self) -> torch.Tensor:     # [Q, J] distances another branch had done
        return self.counters[..., 4]           # (claims at expansion: expansions refused)

    @property
    def claim_probes(self) -> torch.Tensor:   # [Q, J] claim-table lookups
        return self.counters[..., 10]

    def check(self):
        """Raise if the visited table overflowed, which means nodes were dropped.

        This reads a counter back to the host, so it synchronises: at a batch of
        one that is a tenth of the whole search, and inside a CUDA graph capture
        it is illegal outright. `search` therefore defers it -- see
        `overflow_guard` -- and this method remains for the caller who wants the
        answer now.
        """
        nf = int(self.hash_failures.sum())
        if nf:
            raise RuntimeError(
                f"visited table overflowed on {int((self.hash_failures > 0).sum())} branches "
                f"({nf} failed inserts): raise max_expansions used for sizing, or the table size"
            )

    def overflow(self) -> torch.Tensor:
        """The overflow count, left on the device. Free, and asynchronous."""
        return self.hash_failures.sum()

    def clone(self) -> "SearchState":
        """A deep copy. Every field is passed by name: the positional form
        silently shifted when fields were added in the middle -- `cache_d`
        landed in `kstop` and the next `advance` raised on it -- and a dataclass
        gives no warning for that."""
        def cp(t):
            return None if t is None else t.clone()
        return SearchState(
            ids=self.ids.clone(), dist=self.dist.clone(),
            expanded=self.expanded.clone(), lineage=self.lineage.clone(),
            visited=self.visited.clone(), counters=self.counters.clone(),
            B=self.B, metric=self.metric, team_size=self.team_size,
            V=self.V, policy=self.policy, stop_eps=self.stop_eps,
            stall_patience=self.stall_patience, crowd_frac=self.crowd_frac,
            kstop=self.kstop,
            cache_id=cp(self.cache_id), cache_d=cp(self.cache_d),
            cache_epoch=self.cache_epoch, bound=cp(self.bound),
            exclusive=self.exclusive)


def cache_size(J, B, D, share=4.0, cap=1 << 20):
    """Slots for the shared table.

    Sized for what the branches actually touch together, not for the worst case
    they could: measured on this corpus, 100 branches of 16 expansions reach
    about an eighth of the nodes their budgets allow, because that overlap is the
    entire point of sharing. `share` is the assumed overlap factor. Getting it
    wrong costs nothing but recomputation -- a bounded probe that finds no room
    just computes the distance -- while sizing for the worst case means clearing
    a table eight times larger than anything will be written into, every search.
    """
    want = 2 * (1 + J * (1 + B * D) / share)
    return min(next_pow2(int(want)), cap)




# Whether `search` verifies, on the host and therefore synchronously, that no
# branch overflowed its visited table. The check is cheap in work and expensive
# in latency: it reads one integer back, which drains the pipeline and costs a
# tenth of a single-query search. On by default because a silent overflow
# silently loses results; turn it off for a serving loop that has already
# validated its configuration, and read `state.overflow()` when convenient.
_OVERFLOW_GUARD = True


def overflow_guard(on: bool) -> bool:
    """Turn the per-search overflow check on or off. Returns the old setting."""
    global _OVERFLOW_GUARD
    was, _OVERFLOW_GUARD = _OVERFLOW_GUARD, bool(on)
    return was


# Deferred overflow check (off by default). With it on, `search` does not read the
# overflow count back right after the advance: it copies the count to pinned host
# memory behind the advance, records an event, and the test -- the same test, with
# the same error -- runs when the engine next needs the host anyway: at the end of
# `rerank` (after its kernels are queued), at the next `init_states`, or in
# `flush_overflow_check()`. What changes is only *where* an overflow is raised:
# after the rerank of the search that overflowed instead of before it, or at the
# next search when no rerank follows. Saves one host round trip per search.
_DEFER_CHECK = False
_PENDING = []


def defer_overflow_check(on: bool) -> bool:
    """Defer the per-search overflow check (see above). Returns the old setting.
    Turning it off flushes what is pending."""
    global _DEFER_CHECK
    was, _DEFER_CHECK = _DEFER_CHECK, bool(on)
    if not _DEFER_CHECK:
        flush_overflow_check()
    return was


def _defer_check(st):
    cnt = st.hash_failures.sum().to(torch.int32)
    host = torch.empty((), dtype=torch.int32, pin_memory=True)
    host.copy_(cnt, non_blocking=True)
    ev = torch.cuda.Event()
    ev.record()
    _PENDING.append((host, ev, st))


def flush_overflow_check():
    """Run the overflow checks deferred so far; raises as `SearchState.check` does."""
    global _PENDING
    pend, _PENDING = _PENDING, []
    for host, ev, st in pend:
        ev.synchronize()
        if int(host):
            st.check()            # raises with the full message


# The shared distance table is the one piece of state worth keeping between
# searches. Clearing it costs 8 bytes a slot -- 8.4 GB for a 2000-query batch at
# V = 128, which measured as the whole of the init stage -- and a generation tag
# in each slot makes the clear unnecessary: a slot written by an earlier search
# reads as empty. The tag has 7 bits, so every 127th search clears for real (in
# init_kernel, on the same stream, before the advance that follows it).
#
# Call model. A workspace is keyed by (batch, table size, device, current CUDA
# stream), so searches on different streams never share slots and may run
# concurrently. On one stream, calls are ordered by the stream and each one-shot
# `search` is complete before the next one's init runs. What is not supported is
# interleaving two live states of the same key: `init_states` of a second search
# advances the generation under the first, whose later `advance` calls then find
# their claims stale (extra work and duplicates, never a wrong distance). Resume a
# state only while no other `init_states` of the same shape has run on that stream.
# Ids are 24-bit keys in the table, so a shared table needs n < 2^24 - 1.
_CACHE_WS = {}
_CACHE_EPOCH_MAX = 127   # the kernel keeps 7 bits for it (CEPOCH_MASK)
_CACHE_MAX_N = (1 << 24) - 1   # node id + 1 must fit the 24-bit key (CKEY_BITS)


def _cache_workspace(Q, Hc, dev):
    """(cache_id, cache_d, epoch, clear) for this shape and the current stream, reused
    across calls on that stream."""
    di = dev.index if dev.index is not None else torch.cuda.current_device()
    key = (int(Q), int(Hc), str(dev), torch._C._cuda_getCurrentRawStream(di))
    ws = _CACHE_WS.get(key)
    if ws is None:
        ws = {"id": torch.empty((Q, Hc), dtype=torch.int32, device=dev),
              "d": torch.empty((Q, Hc), dtype=torch.float32, device=dev),
              "epoch": 0}
        _CACHE_WS[key] = ws
    ws["epoch"] += 1
    clear = ws["epoch"] > _CACHE_EPOCH_MAX or ws["epoch"] == 1
    if clear:
        ws["epoch"] = 1
    return ws["id"], ws["d"], ws["epoch"], clear


def reset_cache_workspace():
    """Drop the kept tables (one per batch size, table size, device and stream). Only
    needed when the memory is wanted back, e.g. after searching on many streams."""
    _CACHE_WS.clear()


def auto_team(dim, dtype):
    """Lanes per vector, when the caller has not fixed it.

    A lane reads 16 bytes, so one pass over a vector covers team * 4 dimensions
    in fp32 and team * 8 in fp16, and a team that covers a vector in one pass
    leaves only BLOCK/team loads in flight from the block. Where a distance is
    cheap the limit is how many of those loads are outstanding rather than how
    wide they are, and halving the team doubles them.

    The boundaries are measured, not derived: over six corpora and three branch
    counts, team 8 beats team 16 by 1.07--1.15x in fp16 at d = 104, 128 and 256,
    by 1.01x at d = 960, and by nothing at d >= 1024. In fp32 a lane covers half
    as much, so team 16 is already several passes at those widths and wins
    everywhere below d = 2048, above which the wider team wins back addressing.
    Between d = 256 and d = 960 in fp16 nothing was measured; the rule takes the
    conservative side of that gap.
    """
    import torch as _t
    half = dtype in (_t.float16, _t.half)
    if half and dim <= 256:
        return 8
    return 32 if dim >= 2048 else 16


def init_states(X, Qv, seeds, L=16, B=16, D=None,
                metric=METRIC_IP, team_size=32, policy=POLICY_BEST,
                stop_eps=-1.0, kstop=10, shared_cache=False,
                shared_bound=False, exclusive=False, stall_patience=0,
                crowd_frac=0.0, elide_visited=False, xscale=None,
                xbits=4, claim="evaluation", cache_slots=None) -> SearchState:
    """One state per (query, branch).

    `seeds` is int32 [Q, J] for one entry per branch, or [Q, J, V] for V entries
    sharing one branch's queue, visited table and budget. -1 is an empty slot.
    The S form is the one that matters: several entries in one state cost barely
    more than one, where several branches cost several times as much.

    `claim` ("evaluation" or "expansion") is the claim mode used when
    `exclusive` is on (see the module docstring). "none" and "share" select the
    variants without claims and override `shared_cache` / `exclusive`
    (`COORDINATION`); `shared_bound` stays the caller's.

    `cache_slots` overrides the shared table's size (a power of two; default
    `cache_size(J, B, D)`). For tests: a tiny table makes the 32-slot claim probe fail.
    """
    if _PENDING:
        flush_overflow_check()
    if claim not in COORDINATION:
        raise ValueError(f"claim must be one of {COORDINATION}")
    if claim == "none":
        shared_cache, exclusive, claim = False, False, "evaluation"
    elif claim == "share":
        shared_cache, exclusive, claim = True, False, "evaluation"
    assert X.is_cuda and X.is_contiguous() and X.dtype in (
        torch.float32, torch.float16, torch.uint8)
    assert Qv.is_cuda and Qv.dtype == torch.float32 and Qv.is_contiguous()
    seeds = seeds.to(device=X.device, dtype=torch.int32).contiguous()
    if seeds.dim() == 2:
        seeds = seeds.unsqueeze(-1)
    Q, J, V = seeds.shape
    if D is None:
        raise ValueError("D (the graph out-degree) is required: it sizes the visited table")
    # In exclusive mode the per-query cache already refuses a node anyone has
    # claimed, so the per-branch visited table is redundant: H = 1 switches it
    # off, dropping a global probe per candidate and the clear before every
    # search. Only with one seed per branch -- otherwise init needs it to dedup
    # repeated seeds -- and only with claims at evaluation: claims at expansion
    # do not share evaluations, so every branch needs its own table.
    elide = bool(elide_visited and exclusive and shared_cache and J > 1 and V == 1
                 and claim == "evaluation")
    H = 1 if elide else visited_size(B, D)
    dev = X.device
    # Everything below is written in full by init_kernel before it is read --
    # the queue's L slots, the visited table's H words, the counters -- so
    # filling it here first was six whole-tensor writes thrown away. The cache
    # and the bound are cleared by the same kernel for the same reason.
    st = SearchState(
        ids=torch.empty((Q, J, L), dtype=torch.int32, device=dev),
        dist=torch.empty((Q, J, L), dtype=torch.float32, device=dev),
        expanded=torch.empty((Q, J, L), dtype=torch.uint8, device=dev),
        lineage=torch.empty((Q, J, L), dtype=torch.uint8, device=dev),
        visited=torch.empty((Q, J, H), dtype=torch.int32, device=dev),
        counters=torch.empty((Q, J, NCTR), dtype=torch.int32, device=dev),
        B=B, metric=metric, team_size=team_size,
        V=V, policy=policy, stop_eps=float(stop_eps), kstop=int(kstop),
        stall_patience=int(stall_patience), crowd_frac=float(crowd_frac),
    )
    if shared_cache and J > 1:
        if X.shape[0] > _CACHE_MAX_N:
            raise ValueError(f"the shared claim table keys node ids in 24 bits: n must be "
                             f"<= {_CACHE_MAX_N:,} (got {X.shape[0]:,}); search without it")
        Hc = cache_size(J, B, D) if cache_slots is None else int(cache_slots)
        if Hc < 1 or Hc & (Hc - 1):
            raise ValueError(f"cache_slots must be a power of two; got {Hc}")
        # FLT_MAX, not inf, is the kernel's "nothing cached here" sentinel, and
        # the kernel writes it; inf would read back as a perfectly good distance.
        st.cache_id, st.cache_d, st.cache_epoch, cache_clear = \
            _cache_workspace(Q, Hc, dev)
    else:
        st.cache_id = torch.empty((0, 0), dtype=torch.int32, device=dev)
        st.cache_d = torch.empty((0, 0), dtype=torch.float32, device=dev)
        st.cache_epoch, cache_clear = 1, False
    st.exclusive = CLAIM_MODES[claim] if (exclusive and shared_cache and J > 1) else 0
    st.bound = (torch.empty((Q,), dtype=torch.float32, device=dev)
                if (shared_bound and J > 1)
                else torch.empty((0,), dtype=torch.float32, device=dev))
    ext().init_states(X, Qv, seeds, st.ids, st.dist, st.expanded, st.lineage,
                      st.visited, st.counters, metric, team_size,
                      st.cache_id, st.cache_d, st.bound, int(cache_clear),
                      xscale if xscale is not None
                      else torch.empty(0, dtype=torch.float32, device=dev),
                      int(xbits))
    return st


def advance(X, G, Qv, state: SearchState, delta_expansions: int,
            active=None, codes=None, deg=None, xscale=None,
            xbits=4) -> SearchState:
    """Advance every branch by up to delta more expansions, in place.

    `active` is an int32 list of flattened (query, branch) indices; when given,
    the grid covers only those and the rest are left untouched. That is what
    makes chunked advancing worthwhile: branches finish at very different times,
    so after a few expansions most of the rectangle is blocks that will exit on
    their first test.

    `codes` is an optional (codes, alpha, mu, margin) sign-code prefilter for
    fp32/fp16 corpora: an expansion estimates each neighbour's distance from its
    1-bit code and reads the full vector only when the estimate leaves it able
    to enter the queue. The paper's configurations do not use it (None).

    `deg` is an optional (deg[N], max_deg) from `graph_degrees(G)`. Given it,
    an expansion costs the node's own degree rather than the matrix width: the
    graph read, the cache probes, the expansion rounds and the candidate sort
    all stop at deg[p]. It changes no answer -- the slots it skips are the -1
    ones the kernel was already rejecting -- so the result is bitwise identical
    either way, and that is a test.
    """
    assert G.is_cuda and G.dtype == torch.int32 and G.is_contiguous()
    dev = state.ids.device
    empty_i = torch.empty(0, dtype=torch.int32, device=dev)
    empty_f = torch.empty(0, dtype=torch.float32, device=dev)
    if codes is None:
        cd, al, cm, mg = empty_i, empty_f, empty_f, 0.0
    else:
        cd, al, cm, mg = codes
        assert cd.dtype == torch.int32 and al.dtype == torch.float32
    if deg is None:
        dg, dmax = empty_i, 0
    else:
        dg, dmax = deg
    ext().advance(X, G, Qv, state.ids, state.dist, state.expanded, state.lineage,
                  state.visited, state.counters, state.metric, state.team_size,
                  int(delta_expansions), int(state.B),
                  int(state.policy), int(state.V),
                  float(state.stop_eps), int(state.kstop),
                  state.cache_id, state.cache_d, state.bound,
                  int(state.cache_epoch), int(state.exclusive),
                  int(state.stall_patience), float(state.crowd_frac),
                  active if active is not None else empty_i,
                  cd, al, cm, float(mg), dg, int(dmax),
                  xscale if xscale is not None else empty_f, int(xbits))
    return state


@torch.no_grad()
def rerank(state: SearchState, Xf, Qv, k=10, depth=32, metric=METRIC_IP,
           chunk=256, fused=True):
    """Best k of the queue, rescored against the full-precision corpus.

    A narrow stored vector loses recall by mis-ordering what it reaches, not by
    failing to reach it: on MS MARCO the 4-bit search returns 0.9185 where fp16
    returns 0.9949, and rescoring the queue takes it back to 0.9949. So the narrow corpus is a traversal format and
    the full-precision one is the ranking format, and only `depth` of the
    queue's entries ever need the second.

    `depth` is the number of queue entries kept by the *narrow* score before any
    full vector is read, which is what an implementation has available. The knee
    is at 24 and it is saturated by 32: measured at 4 bits over three eps on MS
    MARCO 1M, FEVER 1M and NQ 500K, depth 24/32/64/128 give 0.9947/0.9948/0.9948/
    0.9948, 0.9865/0.9866/0.9866/0.9866 and 0.9985 four times. Depth 16 is
    0.0019--0.0023 short and depth 8 collapses to 0.785, because the narrow
    score's top eight does not contain the answer.

    The default was 64 and is now 32, which halves the bytes this stage reads --
    65 KB a query at d = 1024 rather than 131 -- for at most 0.0001 of recall.
    The time it saves is smaller than that suggests (2.2 ms to 1.5) because the
    stage is dominated by the dedup and sort over the whole queue rather than by
    the gather; only past depth 64 does the gather take over, and depth 128
    costs 4.7 ms.
    """
    ids = state.ids.reshape(state.ids.shape[0], -1)
    dist = state.dist.reshape(state.dist.shape[0], -1)
    # One launch, one block per query (csrc rerank_fused): same definition, and
    # at a batch of 10^4 it is 20 ms of torch launches against well under one.
    if (fused and metric == METRIC_IP and Xf.dtype == torch.float16 and depth
            and depth <= 64 and ids.shape[1] <= 2048 and Xf.shape[1] % 256 == 0):
        r = ext().rerank_fused(ids.to(torch.int32).contiguous(), dist.float().contiguous(),
                               Xf.contiguous(), Qv.float().contiguous(), int(depth), int(k))[0]
    elif (_RERANK_GRAPHS and ids.is_cuda and Xf.is_cuda and ids.numel() <= _RR_GRAPH_MAX_IDS
            and not torch.cuda.is_current_stream_capturing()):
        r = _rerank_graphed(ids, dist, Xf, Qv, k, depth, metric, chunk)
    else:
        r = _rerank_tensor(ids, dist, Xf, Qv, k, depth, metric, chunk)
    if _PENDING:
        flush_overflow_check()
    return r


# The tensor path below is ~15 small launches per 256-query chunk; at GIST's batch
# of 1000 they cost more host time than GPU time. It is captured once per shape
# into a CUDA graph and replayed as one launch: the same kernels on the same
# shapes, so the same bits. Keyed by everything the captured work depends on,
# including the corpus (held by a weak reference, so a dropped corpus is never
# read) and the current stream (the graph's input/output buffers are its own).
# Only for queues of at most _RR_GRAPH_MAX_IDS entries in all: past that the GPU
# work hides the launches, and each graph keeps copies of its inputs.
_RERANK_GRAPHS = True
_RR_GRAPHS = {}
_RR_GRAPHS_MAX = 8
_RR_GRAPH_MAX_IDS = 1 << 23


def rerank_graphs(on: bool) -> bool:
    """Replay the rerank's tensor path from CUDA graphs (default on). Returns the
    old setting; turning it off drops the captured graphs."""
    global _RERANK_GRAPHS
    was, _RERANK_GRAPHS = _RERANK_GRAPHS, bool(on)
    if not _RERANK_GRAPHS:
        _RR_GRAPHS.clear()
    return was


def _rerank_graphed(ids, dist, Xf, Qv, k, depth, metric, chunk):
    import weakref
    dev = ids.device
    key = (tuple(ids.shape), ids.dtype, tuple(dist.shape), dist.dtype, tuple(Qv.shape), Qv.dtype,
           Xf.data_ptr(), tuple(Xf.shape), Xf.dtype, int(k), depth, int(metric), int(chunk),
           dev.index, torch.cuda.current_stream(dev).cuda_stream)
    ent = _RR_GRAPHS.get(key)
    if ent is not None and ent[0]() is not Xf:
        del _RR_GRAPHS[key]
        ent = None
    if ent is None:
        if len(_RR_GRAPHS) >= _RR_GRAPHS_MAX:
            _RR_GRAPHS.pop(next(iter(_RR_GRAPHS)))
        si, sd, sq = ids.clone(), dist.clone(), Qv.clone()
        cur = torch.cuda.current_stream(dev)
        side = torch.cuda.Stream(device=dev)
        side.wait_stream(cur)
        with torch.cuda.stream(side):                       # warm-up outside the capture
            _rerank_tensor(si, sd, Xf, sq, k, depth, metric, chunk)
        cur.wait_stream(side)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            so = _rerank_tensor(si, sd, Xf, sq, k, depth, metric, chunk)
        ent = _RR_GRAPHS[key] = (weakref.ref(Xf), g, si, sd, sq, so)
    _, g, si, sd, sq, so = ent
    si.copy_(ids); sd.copy_(dist); sq.copy_(Qv)
    g.replay()
    return so.clone()


# rerank_dd (csrc) computes the tensor path's distances in the exact order of
# torch's own reduction, without materialising the [n, depth, d] gather; it is
# used only where that reduction's configuration is the one it reproduces, and the
# first use of each (d, metric, output count) is checked bit for bit against torch
# (a torch whose reduction differs then keeps the torch path).
_RR_DD = True
_RR_DD_OK = {}


def _rerank_dists(Ik, alive, Xf, q, metric):
    """[n, nd] exact distances of rows Ik of Xf to the queries q, inf where not alive."""
    if (_RR_DD and Xf.dtype == torch.float16 and Xf.is_contiguous() and q.dtype == torch.float32
            and Xf.shape[1] % 4 == 0 and (Xf.shape[1] == 128 or 128 < Xf.shape[1] <= 8160)
            and Ik.numel() >= 16):
        ck = (int(Xf.shape[1]), int(metric), int(Ik.numel()))
        ok = _RR_DD_OK.get(ck)
        if ok is None and torch.cuda.is_current_stream_capturing():
            ok = False                          # unchecked shape inside a capture: torch path
        if ok is not False:
            dd = ext().rerank_dd(Ik.contiguous(), alive.contiguous(), Xf, q.contiguous(), int(metric))
            if ok is None:
                ref = _rerank_dists_torch(Ik, alive, Xf, q, metric)
                ok = _RR_DD_OK[ck] = bool(torch.equal(dd.view(torch.int32), ref.view(torch.int32)))
                if not ok:
                    return ref
            return dd
    return _rerank_dists_torch(Ik, alive, Xf, q, metric)


def _rerank_dists_torch(Ik, alive, Xf, q, metric):
    V = Xf[Ik.clamp(min=0)]
    qq = q.unsqueeze(1)
    dd = (1.0 - (V.float() * qq).sum(-1)) if metric == METRIC_IP else \
         ((V.float() - qq) ** 2).sum(-1)
    return torch.where(alive, dd, torch.full_like(dd, float("inf")))


# The tensor path is ~50 launches per chunk, and at 256 queries a chunk that was half
# of the whole-set search time on the 128-dimensional corpora (batch 5000: 1.9 ms of
# 3.4). Chunks are therefore groups of 256-row chunks, as many as keep the int64 sort
# key within the bytes one 256-row chunk of the widest queue (V = L = 128) took, so
# no tensor in the captured graph grows past what it was. Every operation is per
# row -- the sort, the two top-k, the gathers, the distances (rerank_dd, or torch's
# reduction, whose configuration depends on the row length only while d <= 8160; past
# that torch may split a row over CTAs by grid size, so wider corpora keep 256) -- so
# a row gets the same bits in any chunk; tests/test_kernel_paths.py checks it with
# ties on every key. The trailing partial chunk is kept as it was.
_RR_CHUNK_BYTES = 256 * 128 * 128 * 8
_RR_GROUP_MAX_ROWS = None      # optional cap on the rows of a grouped chunk


def _rerank_chunks(n, width, chunk, dim):
    """[(start, end)] of the rerank's chunks for n queries of `width` queue entries."""
    full = n - n % chunk
    g = max(1, _RR_CHUNK_BYTES // max(1, width * 8 * chunk)) if dim <= 8160 else 1
    if _RR_GROUP_MAX_ROWS:
        g = max(1, min(g, _RR_GROUP_MAX_ROWS // chunk))
    step = chunk * g
    bounds = [(s, min(s + step, full)) for s in range(0, full, step)]
    return bounds + [(s, min(s + chunk, n)) for s in range(full, n, chunk)]


@torch.no_grad()
def _rerank_tensor(ids, dist, Xf, Qv, k, depth, metric, chunk):
    out = torch.full((ids.shape[0], k), -1, dtype=torch.int32, device=ids.device)
    for s, e in _rerank_chunks(ids.shape[0], ids.shape[1], chunk, Xf.shape[1]):
        I, D = ids[s:e].long(), dist[s:e]
        ok = I >= 0
        # one node can sit in several branches, and in the 4-bit Tensor Core path with
        # two scores (its seed score in the branch it seeded, SynQ elsewhere): keep the
        # copy with the smallest score, as the fused kernel does
        srt, order = torch.sort(_id_dist_key(I, D), dim=1)
        srt = srt >> 32
        dup = torch.zeros_like(srt, dtype=torch.bool)
        dup[:, 1:] = srt[:, 1:] == srt[:, :-1]
        bad = torch.zeros_like(dup)
        bad.scatter_(1, order, dup)
        live = ok & ~bad
        D = torch.where(live, D, torch.full_like(D, float("inf")))
        # Narrow the candidate set *before* touching a full vector. Gathering the
        # whole queue and masking afterwards reads eight times the bytes and cost
        # 17 ms against the 4-bit search's own 17; the point of the narrow format
        # is not to spend it back here.
        nd = min(depth, D.shape[1]) if depth is not None else D.shape[1]
        keep = torch.topk(D, nd, dim=1, largest=False).indices
        Ik = torch.gather(I, 1, keep)
        alive = torch.gather(live, 1, keep)
        dd = _rerank_dists(Ik, alive, Xf, Qv[s:e], metric)
        sel = torch.topk(dd, min(k, nd), dim=1, largest=False).indices
        got = torch.gather(Ik, 1, sel)
        got = torch.where(torch.gather(dd, 1, sel).isinf(),
                          torch.full_like(got, -1), got)
        out[s:e, : got.shape[1]] = got.to(torch.int32)
        del dd
    return out


def _id_dist_key(I: torch.Tensor, D: torch.Tensor) -> torch.Tensor:
    """int64 sort key (id, distance): id in the high word, the float's bits mapped to an
    order-preserving unsigned value in the low word (the fused kernels' fkey)."""
    u = D.float().contiguous().view(torch.int32).to(torch.int64) & 0xFFFFFFFF
    u = torch.where(u >= 0x80000000, u ^ 0xFFFFFFFF, u | 0x80000000)
    return (I.to(torch.int64) << 32) | u


def branch_topk(state: SearchState, k: int):
    """Per-branch best-k, straight off the queue (it is already sorted).

    L < k is allowed and is not a degenerate case: the answer is assembled by
    merging V branches, so a branch holding fewer than k results is only
    contributing its share. At L = 1 each branch is a greedy descent that stops
    at its own local minimum -- the queue runs out of unexpanded entries by
    itself -- and V of them merged is V candidates for the k best.

    Note what L < kstop costs inside the kernel: the stop_eps radius is read from
    the queue's kstop-th entry, which no longer exists, so eps goes inert and the
    shared bound is never written. Termination is then by local minimum or by
    budget, which is the natural rule for a narrow queue anyway.
    """
    kk = min(k, state.ids.shape[-1])
    return state.ids[..., :kk].clone(), state.dist[..., :kk].clone()


def merge_branches(ids: torch.Tensor, dist: torch.Tensor, k: int,
                   fused: bool = True):
    """Branch results -> one top-k per query, duplicates removed by id.

    The fused path is one kernel, one block per query. The tensor path below it
    is kept because it is the definition the kernel is tested against, and
    because the kernel asks for shared memory proportional to V*kk and will
    refuse a configuration the tensor path still serves.
    """
    if fused and ids.is_cuda and ids.dim() == 3:
        try:
            oi, od = ext().merge_branches(ids.contiguous().to(torch.int32),
                                          dist.contiguous().float(), k)
            return oi, od
        except Exception:
            pass          # shared memory refusal, or an unsupported shape
    return _merge_branches_tensor(ids, dist, k)


def _merge_branches_tensor(ids: torch.Tensor, dist: torch.Tensor, k: int):
    """Branch results -> one top-k per query, duplicates removed by id.

    Every branch contributes its best-k and every contributed id keeps its own
    exact distance, so the merge is a pure selection: no branch result is
    discarded before the dedup, including a probe branch that lost its selection.
    """
    Q = ids.shape[0]
    flat_i = ids.reshape(Q, -1).to(torch.int64)
    flat_d = dist.reshape(Q, -1).clone()
    flat_d[flat_i < 0] = float("inf")

    # (id, distance) order, then drop the second and later copies of an id: each id
    # keeps its smallest distance (copies differ in the 4-bit Tensor Core path, where a
    # seed carries its seed score in one branch and its SynQ score in another).
    order = torch.argsort(_id_dist_key(flat_i, flat_d), dim=1)
    sd = torch.gather(flat_d, 1, order)
    si = torch.gather(flat_i, 1, order)
    dup = torch.zeros_like(si, dtype=torch.bool)
    dup[:, 1:] = (si[:, 1:] == si[:, :-1]) & (si[:, 1:] >= 0)
    sd = sd.masked_fill(dup, float("inf"))
    si = si.masked_fill(dup, -1)

    kk = min(k, sd.shape[1])
    best_d, pos = torch.topk(sd, kk, dim=1, largest=False, sorted=True)
    best_i = torch.gather(si, 1, pos)
    best_i = best_i.masked_fill(torch.isinf(best_d), -1)
    return best_i.to(torch.int32), best_d


def advance_chunked(X, G, Qv, state: SearchState, total: int, chunk: int,
                    codes=None, deg=None, xscale=None, xbits=4) -> int:
    """Advance in chunks, re-forming the grid over the branches still running.

    Returns the number of kernel launches. A branch is done when it reports no
    candidate left or has spent its budget; dropping it from the grid frees its
    block slot for another query's branch instead of leaving it to exit on its
    first test while the slowest block in flight drains.
    """
    launches, spent = 0, 0
    while spent < total:
        alive = ((state.exhausted == 0) &
                 (state.expansions < state.B)).reshape(-1).nonzero().squeeze(1)
        if alive.numel() == 0:
            break
        step = min(chunk, total - spent)
        advance(X, G, Qv, state, step, active=alive.to(torch.int32).contiguous(),
                codes=codes, deg=deg, xscale=xscale, xbits=xbits)
        spent += step
        launches += 1
    return launches


def search(X, G, Qv, seeds, k=10, L=16, B=16, metric=METRIC_IP, team_size=None,
           policy=POLICY_BEST, stop_eps=-1.0, shared_cache=False,
           shared_bound=False, exclusive=False, stall_patience=0, crowd_frac=0.0,
           elide_visited=False, chunk=0, codes=None, deg=None, xscale=None,
           xbits=4, claim="evaluation", cache_slots=None, merge=True):
    """init -> advance(budget) -> per-branch best-k -> merged top-k. One shot.

    `merge=False` skips the per-branch best-k and the merge and returns
    (None, None, state): for callers that rerank the state's queues and would
    throw the merged top-k away (the 4-bit path), it is two to three launches
    less per search, and the rerank reads the same state either way.

    `deg` is (deg[N], max_deg) from `graph_degrees(G)`; pass `deg="auto"` to
    derive it here. It is a cost, not an answer: the top-k is identical with and
    without it. `claim` selects the claim mode when `exclusive` is on, or one of
    the variants without claims ("none", "share"; see `COORDINATION`).

    The paper's SWANN: shared_cache=True, shared_bound=True, exclusive=True,
    elide_visited=True, claim "evaluation" (whole query set) or "expansion"
    (batches of 1 and 10). The coordination ablation varies `claim` over
    COORDINATION and `shared_bound` (the bound tau) with everything else fixed.
    """
    if deg == "auto":
        deg = graph_degrees(G)
    if team_size is None:
        team_size = auto_team(
            X.shape[1] * ((8 // xbits) if X.dtype == torch.uint8 else 1), X.dtype)

    st = init_states(X, Qv, seeds, L=L, B=B, D=G.shape[1],
                     metric=metric, team_size=team_size, policy=policy,
                     stop_eps=stop_eps, kstop=k, shared_cache=shared_cache,
                     shared_bound=shared_bound, exclusive=exclusive,
                     stall_patience=stall_patience, crowd_frac=crowd_frac,
                     elide_visited=elide_visited, xscale=xscale, xbits=xbits,
                     claim=claim, cache_slots=cache_slots)
    if chunk:
        advance_chunked(X, G, Qv, st, B, chunk, codes=codes, deg=deg,
                        xscale=xscale, xbits=xbits)
    else:
        advance(X, G, Qv, st, B, codes=codes, deg=deg, xscale=xscale, xbits=xbits)
    if _OVERFLOW_GUARD:
        if _DEFER_CHECK:
            _defer_check(st)
        else:
            st.check()
    if not merge:
        return None, None, st
    bi, bd = branch_topk(st, k)
    ids, dist = merge_branches(bi, bd, k)
    return ids, dist, st
