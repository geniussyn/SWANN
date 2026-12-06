"""Coordination between branches, where "at most once" has exceptions (review items 13.4, 13.5).

  seed rediscovery   a seed of one branch reached as a neighbour of another before or after
                     its owner registered it (claims at evaluation and at expansion)
  probe overflow     a claim table too small for the 32-slot probe: lists stay duplicate-free,
                     the answer stays distinct, duplicate work is bounded by the failed probes
  generation wrap    >= 2 x 127 searches on one workspace reproduce the first search exactly
  evaluation log     every evaluation and offer of every branch (trace build), its score
                     recomputed on the CPU (seed score and SynQ score, bit for bit), each final
                     list rebuilt on the CPU as the best L distinct offers (R3), the merge and
                     the rerank checked against CPU definitions
  streams            searches interleaved on two CUDA streams equal the same searches run
                     one after the other
  variants           every coordination variant ("none", "share", claims, tau off) through
                     swann.Index

Deterministic by construction where an exact comparison is made: branches of one query are run
one after another with `advance(active=...)`, so no CTA races another of its query (queries are
independent; each has its own table). The trace build (SWANN_TRACE) is a separate extension,
compiled on first use (a minute or two).

Run: pytest tests/test_coordination.py        (needs an sm_80+ GPU; skipped without one)
"""
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from swann import engine as E                                        # noqa: E402

pytestmark = pytest.mark.skipif(not (torch.cuda.is_available()
                                     and torch.cuda.get_device_capability() >= (8, 0)),
                                reason="needs an sm_80+ CUDA device")
F32 = np.float32
DEV = "cuda"
TEAM = 16
SEED, EVAL, READ, REFUSE, EXPAND, XREFUSE, PFAIL, SEEDCLAIM, DUPLIST = range(9)


# ------------------------------------------------------------------ fixtures
def corpus(n=2000, d=256, deg=32, nq=6, seed=0):
    """Clustered unit vectors, the exact kNN graph by inner product, queries, 4-bit codes."""
    rng = np.random.default_rng(seed)
    cent = rng.standard_normal((40, d), dtype=np.float32)
    X = cent[rng.integers(0, 40, n)] + 0.7 * rng.standard_normal((n, d), dtype=np.float32)
    X /= np.linalg.norm(X, axis=1, keepdims=True)
    Q = cent[rng.integers(0, 40, nq)] + 0.7 * rng.standard_normal((nq, d), dtype=np.float32)
    Q /= np.linalg.norm(Q, axis=1, keepdims=True)
    sim = X @ X.T
    np.fill_diagonal(sim, -np.inf)
    G = np.ascontiguousarray(np.argsort(-sim, axis=1)[:, :deg].astype(np.int32))
    Xg = torch.from_numpy(np.ascontiguousarray(X)).to(DEV)
    P, sc, rot = E.pack_narrow(Xg, 4)
    Qg = torch.from_numpy(np.ascontiguousarray(Q)).to(DEV)
    Qr = E.rotate_queries(Qg, rot)
    return dict(X=X, G=G, Q=Q, Xg=Xg, Gg=torch.from_numpy(G).to(DEV), Qg=Qg, P=P, sc=sc, Qr=Qr,
                X16=Xg.half().contiguous(), Pn=P.cpu().numpy(), scn=sc.cpu().numpy(),
                Qrn=Qr.cpu().numpy())


@pytest.fixture(scope="module")
def C():
    E.set_scoring("mma")
    return corpus()


@pytest.fixture
def trace_build():
    was = E.use_trace_build(True)
    yield
    E.use_trace_build(was)


def nibbles(Pn, v):
    b = Pn[v]
    out = np.empty(b.size * 2, dtype=np.int64)
    out[0::2], out[1::2] = b & 15, b >> 4
    return out


def seed_score(qr, Pn, sc, v, team=TEAM):
    """init_kernel's team_dist<TEAM, nib4>: fp16 query copy, nibble - 8, lane-strided fp32 sums
    with separately rounded products, the shuffle tree, 1 - sc * acc."""
    q = qr.astype(np.float16).astype(F32)
    x = (nibbles(Pn, v) - 8).astype(F32)
    d, vec = len(q), 8
    lanes = []
    for lane in range(team):
        acc, base = F32(0), lane * vec
        while base < d:
            for i in range(vec):
                acc = F32(acc + F32(q[base + i] * x[base + i]))
            base += team * vec
        lanes.append(acc)
    off = team // 2
    while off:
        for l in range(off):
            lanes[l] = F32(lanes[l] + lanes[l + off])
        off >>= 1
    return F32(F32(1) - F32(F32(sc[v]) * lanes[0]))


def synq_score(qr, Pn, sc, v):
    """advance_tc_kernel's SynQ score: 12-bit query, exact integer counts, finish()."""
    q = qr.astype(F32)
    lo, hi = F32(q.min()), F32(q.max())
    dl = F32(F32(hi - lo) / F32(4095)) if hi > lo else F32(1)
    inv = F32(F32(1) / dl)
    qq = np.clip(np.rint((q - lo).astype(F32) * inv).astype(np.int64), 0, 4095)
    n = nibbles(Pn, v)
    sn = int(n.sum()) - 8 * len(q)
    S, qsum8 = int((qq * n).sum()), 8 * int(qq.sum())
    acc = F32(F32(lo * F32(sn)) + F32(dl * F32(S - qsum8)))
    return F32(F32(1) - F32(F32(sc[v]) * acc))


def run_sequential(C, seeds, claim, L=24, B=16, eps=-1.0, bound=True, cache_slots=None, order=None,
                   steps=None):
    """init, then each branch of every query on its own (branch order `order`), so no two CTAs
    of a query overlap: a deterministic schedule of the real kernel."""
    Q, J = seeds.shape[:2]
    st = E.init_states(C["P"], C["Qr"], seeds, L=L, B=B, D=C["G"].shape[1], metric=E.METRIC_IP,
                       team_size=TEAM, stop_eps=eps, kstop=10, shared_cache=True, shared_bound=bound,
                       exclusive=True, elide_visited=True, xscale=C["sc"], xbits=4, claim=claim,
                       cache_slots=cache_slots)
    for j in (order if order is not None else range(J)):
        act = torch.tensor([q * J + j for q in range(Q)], dtype=torch.int32, device=DEV)
        E.advance(C["P"], C["Gg"], C["Qr"], st, B if steps is None else steps, active=act,
                  xscale=C["sc"], xbits=4)
    torch.cuda.synchronize()
    return st


def list_of(st, q, j):
    ids = st.ids[q, j].cpu().numpy()
    return ids[ids >= 0]


def assert_lists_unique(st):
    ids = st.ids.cpu().numpy()
    for q in range(ids.shape[0]):
        for j in range(ids.shape[1]):
            live = ids[q, j][ids[q, j] >= 0]
            assert len(live) == len(set(live.tolist())), f"q{q} branch {j} holds a node twice: {live}"


def assert_answers_distinct(st, C, k=10):
    bi, bd = E.branch_topk(st, k)
    for fused in (True, False):
        oi, _ = E.merge_branches(bi, bd, k, fused=fused)
        for r in oi.cpu().numpy():
            live = r[r >= 0]
            assert len(live) == len(set(live.tolist())), f"merge (fused={fused}) returned {r}"
    for fused in (True, False):
        ri = E.rerank(st, C["X16"], C["Qg"], k=k, depth=32, fused=fused).cpu().numpy()
        for r in ri:
            live = r[r >= 0]
            assert len(live) == len(set(live.tolist())), f"rerank (fused={fused}) returned {r}"


def two_seed_pairs(C, nq):
    """Per query, seeds (a, b) with b a neighbour of a."""
    rng = np.random.default_rng(5)
    a = rng.choice(C["X"].shape[0], nq, replace=False)
    b = C["G"][a, 3]
    return torch.from_numpy(np.stack([a, b], 1).astype(np.int32)).to(DEV)


# ------------------------------------------------------------------ (i) seed rediscovery
def test_seed_rediscovery_claims_at_evaluation(C, trace_build):
    """Branch 0 runs (one expansion, of its seed a) before branch 1 has registered its seed b,
    a neighbour of a: 0 claims b, scores it with SynQ and keeps it; 1's claim_seeds then finds b
    taken, keeps its seed copy (seed score) and expands it. b is evaluated twice and two lists
    hold it with two different scores; the answer holds b once, with its smaller score. In the
    other order 0 refuses b."""
    E.set_scoring("mma")
    nq = C["Q"].shape[0]
    seeds = two_seed_pairs(C, nq)
    with E.Trace(1 << 20) as tr:
        st = run_sequential(C, seeds, "evaluation", L=48, B=8, steps=1)
    ev = tr.events()
    assert_lists_unique(st)
    assert_answers_distinct(st, C)
    sn = seeds.cpu().numpy()
    for q in range(nq):
        a, b = int(sn[q, 0]), int(sn[q, 1])
        assert b in list_of(st, q, 0), f"q{q}: branch 0 did not keep the rediscovered seed"
        assert b in list_of(st, q, 1), f"q{q}: branch 1 lost its own seed"
        d0 = st.dist[q, 0].cpu().numpy()[st.ids[q, 0].cpu().numpy() == b][0]
        d1 = st.dist[q, 1].cpu().numpy()[st.ids[q, 1].cpu().numpy() == b][0]
        assert d0 == synq_score(C["Qrn"][q], C["Pn"], C["scn"], b), "branch 0 holds b with its SynQ score"
        assert d1 == seed_score(C["Qrn"][q], C["Pn"], C["scn"], b), "branch 1 holds b with its seed score"
        claim = ev[(ev["kind"] == SEEDCLAIM) & (ev["q"] == q) & (ev["j"] == 1) & (ev["v"] == b)]
        assert len(claim) == 1 and claim["aux"][0] != 1, "branch 1 found its seed already claimed"
        evals = ev[np.isin(ev["kind"], (SEED, EVAL)) & (ev["q"] == q) & (ev["v"] == b)]
        assert len(evals) == 2, f"q{q}: b evaluated {len(evals)} times (seed + rediscovery)"
        x = ev[(ev["kind"] == EXPAND) & (ev["q"] == q) & (ev["j"] == 1) & (ev["v"] == b)]
        assert len(x) == 1, "the owner expands its seed although another branch claimed it"
        # merged answer: b once, with min(d0, d1)
        bi, bd = E.branch_topk(st, 48)
        oi, od = E.merge_branches(bi[q:q + 1], bd[q:q + 1], 20)
        oi, od = oi.cpu().numpy()[0], od.cpu().numpy()[0]
        if b in oi:
            assert od[list(oi).index(b)] == min(d0, d1)

    # the other order: branch 1 registers b first, branch 0 refuses it
    with E.Trace(1 << 20) as tr:
        st = run_sequential(C, seeds, "evaluation", L=48, B=8, order=[1, 0], steps=1)
    ev = tr.events()
    assert_lists_unique(st)
    for q in range(nq):
        a, b = int(sn[q, 0]), int(sn[q, 1])
        assert b not in list_of(st, q, 0)
        ref = ev[(ev["kind"] == REFUSE) & (ev["q"] == q) & (ev["j"] == 0) & (ev["v"] == b)]
        assert len(ref) >= 1, f"q{q}: branch 0 did not refuse the registered seed"


def test_seed_rediscovery_claims_at_expansion(C, trace_build):
    """Claims at expansion: evaluations are private, so branch 0 evaluates b too, and whichever
    branch selects b first expands it; the other's selection is refused. b is expanded once."""
    E.set_scoring("mma")
    nq = C["Q"].shape[0]
    seeds = two_seed_pairs(C, nq)
    sn = seeds.cpu().numpy()
    for order in ([0, 1], [1, 0]):
        with E.Trace(1 << 20) as tr:
            st = run_sequential(C, seeds, "expansion", L=48, B=8, order=order)
        ev = tr.events()
        assert_lists_unique(st)
        assert_answers_distinct(st, C)
        for q in range(nq):
            b = int(sn[q, 1])
            x = ev[(ev["kind"] == EXPAND) & (ev["q"] == q) & (ev["v"] == b)]
            assert len(x) <= 1, f"q{q}: b expanded {len(x)} times"
            if order == [0, 1] and b in list_of(st, q, 0):
                assert b in list_of(st, q, 1)               # still listed by its owner


# ------------------------------------------------------------------ (ii) probe overflow
@pytest.mark.parametrize("claim", ["evaluation", "expansion"])
def test_probe_overflow_normal_build(C, claim):
    """A 16-slot table cannot hold a query's claims: the 32-slot probe fails for most nodes.
    Lists stay duplicate-free, answers distinct, nothing overflows, recall stays close."""
    E.set_scoring("mma")
    nq, J = C["Q"].shape[0], 8
    rng = np.random.default_rng(9)
    seeds = torch.from_numpy(np.stack([rng.choice(C["X"].shape[0], J, replace=False)
                                       for _ in range(nq)]).astype(np.int32)).to(DEV)
    common = dict(k=10, L=32, B=32, metric=E.METRIC_IP, team_size=TEAM, stop_eps=0.1,
                  shared_cache=True, shared_bound=True, exclusive=True, elide_visited=True,
                  xscale=C["sc"], xbits=4, claim=claim)
    ids_s, _, st_s = E.search(C["P"], C["Gg"], C["Qr"], seeds, cache_slots=16, **common)
    ids_b, _, st_b = E.search(C["P"], C["Gg"], C["Qr"], seeds, **common)
    assert int(st_s.hash_failures.sum()) == 0
    assert_lists_unique(st_s)
    assert_answers_distinct(st_s, C)
    truth = np.argsort(-(C["Q"] @ C["X"].T), axis=1)[:, :10]
    r = lambda ids: np.mean([len(set(a) & set(t)) / 10 for a, t in zip(ids.cpu().numpy(), truth)])
    assert r(ids_s) >= r(ids_b) - 0.15, (r(ids_s), r(ids_b))
    # more evaluations or expansions, never fewer: lost claims only add work
    assert int(st_s.dist_evals.sum()) >= 0.8 * int(st_b.dist_evals.sum())


@pytest.mark.parametrize("claim", ["evaluation", "expansion"])
def test_probe_overflow_duplicates_are_bounded(C, claim, trace_build):
    """With failed probes logged: claims at evaluation evaluate a node again only after a failed
    probe (evaluations of v <= 1 + failed neighbour probes of v, per query); claims at expansion
    expand it again only after a failed selection-time probe."""
    E.set_scoring("mma")
    nq, J = C["Q"].shape[0], 8
    rng = np.random.default_rng(9)
    seeds = torch.from_numpy(np.stack([rng.choice(C["X"].shape[0], J, replace=False)
                                       for _ in range(nq)]).astype(np.int32)).to(DEV)
    with E.Trace(1 << 21) as tr:
        st = run_sequential(C, seeds, claim, L=32, B=32, cache_slots=16)
    ev = tr.events()
    assert not tr.overflowed
    assert_lists_unique(st)
    assert_answers_distinct(st, C)
    assert (ev["kind"] == PFAIL).sum() > 0, "the tiny table did not make any probe fail"
    cnt = defaultdict(lambda: np.zeros(9, dtype=np.int64))
    pf_sel, pf_nbr = defaultdict(int), defaultdict(int)
    for e in ev:
        cnt[(e["q"], e["v"])][e["kind"]] += 1
        if e["kind"] == PFAIL:
            (pf_sel if e["aux"] == 1 else pf_nbr)[(e["q"], e["v"])] += 1
    dup_evals = dup_exp = 0
    for key, c in cnt.items():
        if claim == "evaluation":
            assert c[EVAL] <= 1 + pf_nbr[key], f"{key}: {c[EVAL]} neighbour evaluations, {pf_nbr[key]} failed probes"
            # expanded only by branches that were offered it
            assert c[EXPAND] <= c[SEED] + c[EVAL] + c[READ], f"{key}: expanded more often than listed"
        else:
            assert c[EXPAND] <= 1 + pf_sel[key], f"{key}: {c[EXPAND]} expansions, {pf_sel[key]} failed claims"
        dup_evals += max(0, c[SEED] + c[EVAL] - 1)
        dup_exp += max(0, c[EXPAND] - 1)
    # the counters see the same work
    assert int(st.dist_evals.sum()) == int(np.isin(ev["kind"], (SEED, EVAL)).sum())
    assert int(st.expansions.sum()) == int((ev["kind"] == EXPAND).sum())
    print(f"{claim}: {int((ev['kind'] == PFAIL).sum())} failed probes, {dup_evals} duplicate "
          f"evaluations, {dup_exp} duplicate expansions")


# ------------------------------------------------------------------ (iii) generation wrap
@pytest.mark.parametrize("claim", ["evaluation", "expansion"])
def test_generation_wrap_leaves_no_stale_claims(C, claim):
    """300 searches (two wraps of the 7-bit generation) alternating two query sets on one
    workspace: every search reproduces the first search of its set exactly (ids, distances,
    flags, counters). A stale claim would show as a refusal and change the counters."""
    E.set_scoring("mma")
    E.reset_cache_workspace()
    nq, J = C["Q"].shape[0], 4
    rng = np.random.default_rng(13)
    sets = []
    for _ in range(2):
        seeds = torch.from_numpy(np.stack([rng.choice(C["X"].shape[0], J, replace=False)
                                           for _ in range(nq)]).astype(np.int32)).to(DEV)
        sets.append(seeds)
    first = {}
    epochs = []
    for i in range(300):
        s = i % 2
        st = run_sequential(C, sets[s], claim, L=24, B=16, eps=0.05)
        epochs.append(st.cache_epoch)
        got = (st.ids.clone(), st.dist.clone(), st.expanded.clone(), st.counters.clone())
        if s not in first:
            first[s] = got
        else:
            for a, b, name in zip(first[s], got, ("ids", "dist", "expanded", "counters")):
                assert torch.equal(a, b), f"search {i} (epoch {st.cache_epoch}): {name} differ"
    assert max(epochs) == E._CACHE_EPOCH_MAX and epochs.count(1) >= 3, "the generation did not wrap twice"


# ------------------------------------------------------------------ (iv) full evaluation log
def rebuild_lists(ev, q, j, L):
    """R3 on the CPU: start from the seeds, and at every expansion step take the best L by
    (score, id) of the list and the step's offers that are not already listed. Also checks the
    selection: the expanded node is the first unexpanded entry left after the step's refusals."""
    e = ev[(ev["q"] == q) & (ev["j"] == j)]
    seeds = sorted({int(r["v"]): F32(r["d"]) for r in e[e["kind"] == SEED]}.items(), key=lambda t: (t[1], t[0]))
    lst = [[v, d, 0] for v, d in seeds[:L]]
    nexp = int((e["kind"] == EXPAND).sum())

    def refuse(step):
        for r in e[(e["kind"] == XREFUSE) & (e["step"] == step)]:
            hit = [x for x in lst if x[0] == r["v"]]
            assert hit and hit[0][2] == 0, f"refused {r['v']} is not an unexpanded entry"
            hit[0][2] = 2

    for s in range(1, nexp + 1):
        refuse(s - 1)
        x = e[(e["kind"] == EXPAND) & (e["step"] == s)]
        assert len(x) == 1
        first = next(t for t in lst if t[2] == 0)
        assert first[0] == x["v"][0] and first[1] == x["d"][0], \
            f"q{q} j{j} step {s}: expanded {x['v'][0]}, the list's first unexpanded is {first[0]}"
        first[2] = 1
        offers = e[np.isin(e["kind"], (EVAL, READ)) & (e["step"] == s)]
        have = {t[0] for t in lst}
        assert len(set(offers["v"].tolist())) == len(offers), "one offer per neighbour"
        dropped = set(e[(e["kind"] == DUPLIST) & (e["step"] == s)]["v"].tolist())
        new = [[int(r["v"]), F32(r["d"]), 0] for r in offers if int(r["v"]) not in have]
        assert dropped <= {int(r["v"]) for r in offers if int(r["v"]) in have}
        lst = sorted(lst + new, key=lambda t: (t[1], t[0]))[:L]
    refuse(nexp)
    return lst


@pytest.mark.parametrize("claim", ["evaluation", "expansion", "share", "none"])
@pytest.mark.parametrize("scoring", ["mma", "float"])
def test_full_evaluation_log_matches_reference(C, claim, scoring, trace_build):
    """Every evaluation of every branch, logged, against the CPU:
      scores  each seed's score is the float-unpack score with the fp16 query copy and each
              neighbour's is SynQ ("mma") or the same float-unpack score ("float"), bit for bit;
              a node has one neighbour score per query (shared reads included)
      lists   each final list is the best L distinct offers, rebuilt step by step (R3), with
              the same flags; the expansion order is the list order
      merge   the merged top-k is the best k distinct ids of the branch top-k by smallest score
      rerank  the fp16 rerank returns the k best (exact) of the best `depth` distinct ids by
              smallest 4-bit score (fused and torch paths)."""
    E.set_scoring(scoring)
    nq, J, L, B, k, depth = C["Q"].shape[0], 4, 24, 16, 10, 32
    rng = np.random.default_rng(21)
    seeds = torch.from_numpy(np.stack([rng.choice(C["X"].shape[0], J, replace=False)
                                       for _ in range(nq)]).astype(np.int32)).to(DEV)
    with E.Trace(1 << 21) as tr:
        if claim in ("share", "none"):
            st = E.init_states(C["P"], C["Qr"], seeds, L=L, B=B, D=C["G"].shape[1], metric=E.METRIC_IP,
                               team_size=TEAM, stop_eps=-1.0, kstop=k, shared_bound=True,
                               xscale=C["sc"], xbits=4, claim=claim)
            for j in range(J):
                act = torch.tensor([q * J + j for q in range(nq)], dtype=torch.int32, device=DEV)
                E.advance(C["P"], C["Gg"], C["Qr"], st, B, active=act, xscale=C["sc"], xbits=4)
            torch.cuda.synchronize()
        else:
            st = run_sequential(C, seeds, claim, L=L, B=B)
    ev = tr.events()
    assert not tr.overflowed
    assert_lists_unique(st)
    ids, dist, expd = st.ids.cpu().numpy(), st.dist.cpu().numpy(), st.expanded.cpu().numpy()
    seen_n = {}
    for r in ev[np.isin(ev["kind"], (SEED, EVAL, READ))]:
        q, v, d = int(r["q"]), int(r["v"]), F32(r["d"])
        want_seed = seed_score(C["Qrn"][q], C["Pn"], C["scn"], v)
        if r["kind"] == SEED:
            assert d == want_seed, f"seed {v}: {d} != {want_seed}"
            continue
        want = synq_score(C["Qrn"][q], C["Pn"], C["scn"], v) if scoring == "mma" else want_seed
        assert d == want, f"q{q} node {v} ({'eval' if r['kind'] == EVAL else 'read'}): {d} != {want}"
        assert seen_n.setdefault((q, v), d) == d
    for q in range(nq):
        for j in range(J):
            ref = rebuild_lists(ev, q, j, L)
            n = len(ref)
            assert ids[q, j, :n].tolist() == [t[0] for t in ref], f"q{q} j{j} ids"
            assert (ids[q, j, n:] == -1).all()
            assert dist[q, j, :n].tolist() == [float(t[1]) for t in ref], f"q{q} j{j} scores"
            assert expd[q, j, :n].tolist() == [t[2] for t in ref], f"q{q} j{j} expanded flags"
            ctr = st.counters[q, j].cpu().numpy()
            mine = ev[(ev["q"] == q) & (ev["j"] == j)]
            assert ctr[1] == np.isin(mine["kind"], (SEED, EVAL)).sum()
            assert ctr[0] == (mine["kind"] == EXPAND).sum()
    # merge: best k distinct ids of the branch top-k, each at its smallest score
    bi, bd = E.branch_topk(st, k)
    for fused in (True, False):
        oi, od = E.merge_branches(bi, bd, k, fused=fused)
        oi, od = oi.cpu().numpy(), od.cpu().numpy()
        for q in range(nq):
            best = {}
            for v, d in zip(bi[q].cpu().numpy().ravel(), bd[q].cpu().numpy().ravel()):
                if v >= 0:
                    best[int(v)] = min(best.get(int(v), np.inf), F32(d))
            want = sorted(best.items(), key=lambda t: (t[1], t[0]))[:k]
            assert oi[q, :len(want)].tolist() == [v for v, _ in want], f"merge fused={fused} q{q}"
            assert od[q, :len(want)].tolist() == [float(d) for _, d in want]
    # rerank: the `depth` best distinct ids by smallest 4-bit score, then exact fp16 distance
    X16 = C["X16"].float().cpu().numpy().astype(np.float64)
    for fused in (True, False):
        ri = E.rerank(st, C["X16"], C["Qg"], k=k, depth=depth, fused=fused).cpu().numpy()
        for q in range(nq):
            best = {}
            for v, d in zip(ids[q].ravel(), dist[q].ravel()):
                if v >= 0:
                    best[int(v)] = min(best.get(int(v), np.inf), F32(d))
            head = [v for v, _ in sorted(best.items(), key=lambda t: (t[1], t[0]))[:depth]]
            ex = 1.0 - X16[head] @ C["Q"][q].astype(np.float64)
            order = np.argsort(ex, kind="stable")
            got = ri[q][ri[q] >= 0].tolist()
            assert set(got) <= set(head), f"rerank fused={fused} q{q} returned a node outside the head"
            kth = ex[order[min(k, len(head)) - 1]]
            must = {head[i] for i in order[:k] if ex[i] < kth - 1e-5}
            assert must <= set(got), f"rerank fused={fused} q{q}: {sorted(must - set(got))} missing"


# ------------------------------------------------------------------ (v) two streams
@pytest.mark.parametrize("claim", ["evaluation", "expansion"])
def test_two_streams_equal_sequential(C, claim):
    """Two searches of the same shape, their launches interleaved on two streams, against the
    same two searches one after the other. With a workspace shared across streams the second
    init advances the generation under the first and its claims go stale; keyed by stream the
    two never meet and both results are exactly the sequential ones."""
    E.set_scoring("mma")
    E.reset_cache_workspace()
    nq, J = C["Q"].shape[0], 4
    rng = np.random.default_rng(17)
    sets = [torch.from_numpy(np.stack([rng.choice(C["X"].shape[0], J, replace=False)
                                       for _ in range(nq)]).astype(np.int32)).to(DEV) for _ in range(2)]
    seq = [run_sequential(C, s, claim, L=24, B=16, eps=0.05) for s in sets]
    s1, s2 = torch.cuda.Stream(), torch.cuda.Stream()
    torch.cuda.synchronize()
    sts = []
    for s, stream in zip(sets, (s1, s2)):
        with torch.cuda.stream(stream):
            sts.append(E.init_states(C["P"], C["Qr"], s, L=24, B=16, D=C["G"].shape[1], metric=E.METRIC_IP,
                                     team_size=TEAM, stop_eps=0.05, kstop=10, shared_cache=True,
                                     shared_bound=True, exclusive=True, elide_visited=True,
                                     xscale=C["sc"], xbits=4, claim=claim))
    for j in range(J):                                   # interleave the branch launches
        for st, stream in zip(sts, (s1, s2)):
            with torch.cuda.stream(stream):
                act = torch.tensor([q * J + j for q in range(nq)], dtype=torch.int32, device=DEV)
                E.advance(C["P"], C["Gg"], C["Qr"], st, 16, active=act, xscale=C["sc"], xbits=4)
    torch.cuda.synchronize()
    keys = [k for k in E._CACHE_WS if k[0] == nq]
    assert len({k[3] for k in keys}) >= 2, "the two streams did not get separate workspaces"
    for a, b in zip(seq, sts):
        for name in ("ids", "dist", "expanded", "counters"):
            assert torch.equal(getattr(a, name), getattr(b, name)), f"{name} differ from the sequential run"


def test_two_threads_index_search():
    """Index.search from two threads, one stream each, returns valid distinct answers with the
    recall of the same calls made sequentially (claim races make single runs differ slightly)."""
    import threading
    import swann
    D = corpus(n=4000, d=256, nq=200, seed=3)
    index = swann.Index(D["X"], D["G"], metric="ip")
    Q = D["Q"]
    truth = np.argsort(-(Q @ D["X"].T), axis=1)[:, :10]
    rec = lambda ids: np.mean([len(set(a) & set(t)) / 10 for a, t in zip(ids, truth)])
    base = index.search(Q, k=10, branches=8, queue=32, claim="evaluation")[0]
    out = [None, None]

    def work(i):
        with torch.cuda.stream(torch.cuda.Stream()):
            out[i] = index.search(Q, k=10, branches=8, queue=32, claim="evaluation")[0]
            torch.cuda.current_stream().synchronize()
    th = [threading.Thread(target=work, args=(i,)) for i in range(2)]
    for t in th:
        t.start()
    for t in th:
        t.join()
    for o in out:
        assert all(len(set(r[r >= 0].tolist())) == len(r[r >= 0]) for r in o)
        assert rec(o) >= rec(base) - 0.01, (rec(o), rec(base))


# ------------------------------------------------------------------ the variants through Index
@pytest.mark.parametrize("claim", ["none", "share", "evaluation", "expansion"])
@pytest.mark.parametrize("bound", [True, False])
def test_coordination_variants_through_index(claim, bound):
    import swann
    D = corpus(n=4000, d=256, nq=100, seed=4)
    index = swann.Index(D["X"], D["G"], metric="ip")
    truth = np.argsort(-(D["Q"] @ D["X"].T), axis=1)[:, :10]
    for fmt in ("4bit", "fp16"):
        ids, dist = index.search(D["Q"], k=10, branches=8, queue=32, claim=claim, bound=bound, format=fmt)
        assert all(len(set(r[r >= 0].tolist())) == len(r[r >= 0]) for r in ids)
        r = np.mean([len(set(a) & set(t)) / 10 for a, t in zip(ids, truth)])
        assert r > 0.8, (claim, bound, fmt, r)
