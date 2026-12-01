"""Graph construction: exact candidates, then a prune that keeps detours short.

Two builders share the same contract -- an (n, degree) int32 table, -1 padded at
the end of a row, no self loops, no duplicate edges.

"phi" (the default) gets the same exact top-128 candidates in seconds instead of
minutes, and spends them better:

  candidates   exact top-C per row (swann/_knn.py): a quantised integer Tensor
               Core sweep with a per-row threshold keeps a shortlist, which is then
               rescored with exact distances. Exact means the same lists as the
               fp32 brute force (recall@128 >= 0.9999 in tests/test_build.py).
  prune        RobustPrune with an alpha *ladder* (1.0, 1.05, ..., 1.2): a strict
               pass keeps only the edges no kept neighbour can stand in for, and
               looser passes fill the remaining degree. Edges are kept in the order
               they were admitted, so the strictest come first.
  reverse      CAGRA's merge: the first half of the forward list, then the reverse
               edges by their rank in the source's list, then the rest of the
               forward list; the first `degree` distinct ids.
  hub cap      in-degree capped at 1.5 x degree (keeping the nearest sources); the
               freed slots are refilled from each row's 64 nearest candidates whose
               target is under the cap, twice.

It needs an sm_80+ GPU for the integer MMA; below that it runs the fp32 sweep
(knn_candidates) and a torch implementation of the same ladder, merge and cap,
which is slower and gives the same graph up to fp16 rounding in the prune.

"legacy" is the build the paper measures: the fp32 exact sweep, one RobustPrune
at alpha = 1.2, and a reverse pass that re-prunes the union. It is kept unchanged.
"""
import time
from pathlib import Path
import numpy as np
import torch


def pairwise(A, B, metric, bn=None):
    """Distances from every row of A to every row of B, in the corpus's metric.

    An inner-product corpus is normalised, so 1 - <a,b> is a distance; an L2 one
    is not, and ranking it by inner product sorts by length instead of by
    proximity -- which on GIST left almost every node with out-degree one.
    """
    if metric == "ip":
        return 1.0 - (A @ B.T)
    if bn is None:
        bn = (B * B).sum(1)
    return (bn.view(1, -1) - 2.0 * (A @ B.T) + (A * A).sum(1).view(-1, 1)).clamp(min=0)


@torch.no_grad()

def knn_candidates(Xg, C, chunk=4096, metric="ip"):
    """Exact top-C neighbours by the corpus's metric, self excluded."""
    n = Xg.shape[0]
    idx = torch.empty((n, C), dtype=torch.int32, device=Xg.device)
    dst = torch.empty((n, C), dtype=torch.float32, device=Xg.device)
    xn = None if metric == "ip" else (Xg * Xg).sum(1)
    for s in range(0, n, chunk):
        e = min(s + chunk, n)
        d = pairwise(Xg[s:e], Xg, metric, xn)
        d[torch.arange(e - s, device=Xg.device), torch.arange(s, e, device=Xg.device)] = 3.4e38
        v, i = torch.topk(d, C, dim=1, largest=False)
        idx[s:e], dst[s:e] = i.to(torch.int32), v
        del d
    return idx, dst


@torch.no_grad()

def robust_prune(Xg, cand, cdist, deg, alpha=1.2, chunk=4096, deg_per_node=None,
                 metric="ip", protect=None):
    """Keep a candidate only when no nearer kept neighbour detours to it.

    Vectorised over nodes and sequential over the candidate list, which is the
    order the rule is defined in. DiskANN's RobustPrune drops candidate i when
    an already-kept w satisfies alpha * d(w, i) <= d(u, i): a larger alpha makes
    that condition harder to meet, so it keeps *more* edges, not fewer.
    """
    n, C = cand.shape
    width = int(deg if deg_per_node is None else int(deg_per_node.max()))
    out = torch.full((n, width), -1, dtype=torch.int32, device=Xg.device)
    for s in range(0, n, chunk):
        e = min(s + chunk, n)
        B = e - s
        V = Xg[cand[s:e].reshape(-1).long()].reshape(B, C, -1)        # [B, C, D]
        if metric == "ip":
            pair = 1.0 - torch.bmm(V, V.transpose(1, 2))              # [B, C, C]
        else:
            vn = (V * V).sum(-1)
            pair = (vn.unsqueeze(1) - 2.0 * torch.bmm(V, V.transpose(1, 2))
                    + vn.unsqueeze(2)).clamp(min=0)
        du = cdist[s:e]                                               # [B, C]
        kept = torch.zeros((B, C), dtype=torch.bool, device=Xg.device)
        nkept = torch.zeros(B, dtype=torch.long, device=Xg.device)
        cap = (torch.full((B,), deg, device=Xg.device, dtype=torch.long)
               if deg_per_node is None else deg_per_node[s:e].long())
        for i in range(C):
            room = nkept < cap
            viol = ((alpha * pair[:, :, i] <= du[:, i].view(B, 1)) & kept).any(dim=1)
            if protect is not None:
                viol = viol & ~protect[s:e, i]      # a mutual pair survives the detour test
            take = room & ~viol & (cand[s:e, i] >= 0)
            kept[:, i] = take
            nkept += take.long()
            if bool((nkept >= cap).all()):
                break
        # compact the kept flags into a fixed-width row
        order = torch.argsort((~kept).to(torch.int8), dim=1, stable=True)[:, :width]
        sel = torch.gather(cand[s:e], 1, order)
        valid = torch.gather(kept, 1, order)
        out[s:e] = torch.where(valid, sel, torch.full_like(sel, -1))
        del V, pair
    return out


@torch.no_grad()

def add_reverse(Xg, G, deg, chunk=2048, alpha=1.2, max_in=64, deg_per_node=None,
                metric="ip"):
    """Offer every edge back to its target, then re-prune the union per node."""
    n = G.shape[0]
    src = torch.arange(n, device=G.device, dtype=torch.int32).view(-1, 1).expand_as(G)
    mask = G >= 0
    tgt = G[mask].long()
    rev = src[mask]
    order = torch.argsort(tgt, stable=True)
    tgt, rev = tgt[order], rev[order]
    counts = torch.bincount(tgt, minlength=n)
    starts = torch.cumsum(counts, 0) - counts

    merged = torch.full((n, G.shape[1] + max_in), -1, dtype=torch.int32, device=G.device)
    merged[:, : G.shape[1]] = G
    pos = torch.arange(max_in, device=G.device).view(1, -1)
    take = pos < counts.view(-1, 1).clamp(max=max_in)
    gidx = (starts.view(-1, 1) + pos).clamp(max=max(tgt.numel() - 1, 0))
    merged[:, G.shape[1]:] = torch.where(take, rev[gidx], torch.full_like(rev[gidx], -1))

    # de-duplicate, drop self, then re-prune by distance
    width = int(deg if deg_per_node is None else int(deg_per_node.max()))
    out = torch.full((n, width), -1, dtype=torch.int32, device=G.device)
    for s in range(0, n, chunk):
        e = min(s + chunk, n)
        B = e - s
        row = merged[s:e]
        selfid = torch.arange(s, e, device=G.device, dtype=torch.int32).view(-1, 1)
        row = torch.where(row == selfid, torch.full_like(row, -1), row)
        big = torch.where(row >= 0, row, torch.full_like(row, 2 ** 30)).long()
        srt, _ = torch.sort(big, dim=1)
        dup = torch.zeros_like(srt, dtype=torch.bool)
        dup[:, 1:] = srt[:, 1:] == srt[:, :-1]
        srt = torch.where(dup, torch.full_like(srt, 2 ** 30), srt)
        valid = srt < 2 ** 30
        ids = torch.where(valid, srt, torch.zeros_like(srt))
        V = Xg[ids.reshape(-1)].reshape(B, -1, Xg.shape[1])
        if metric == "ip":
            d = 1.0 - torch.bmm(V, Xg[s:e].unsqueeze(-1)).squeeze(-1)
        else:
            d = ((V - Xg[s:e].unsqueeze(1)) ** 2).sum(-1)
        d = torch.where(valid, d, torch.full_like(d, float("inf")))
        o = torch.argsort(d, dim=1)
        cand = torch.gather(ids.to(torch.int32), 1, o)
        cdist = torch.gather(d, 1, o)
        keepn = min(cand.shape[1], 128)
        sub = None if deg_per_node is None else deg_per_node[s:e]
        kept = robust_prune(Xg, cand[:, :keepn].contiguous(), cdist[:, :keepn].contiguous(),
                            deg, alpha=alpha, chunk=B, deg_per_node=sub, metric=metric)
        # The inner call sizes its output by the widest degree *in this chunk*,
        # which with a pool boost need not be the widest in the corpus; the
        # rest of the row stays -1.
        out[s:e, : min(kept.shape[1], width)] = kept[:, :width]
        del V, d
    return out



LADDER = (1.0, 1.05, 1.1, 1.15, 1.2)
PRUNE_POOL = 128        # the prune kernel's candidate width


def _sync_time():
    torch.cuda.synchronize()
    return time.perf_counter()


# ------------------------------------------------------------------ candidates
@torch.no_grad()
def exact_candidates(X, C, metric="ip"):
    """Exact top-C by the fp32 sweep. An fp32 corpus goes straight to knn_candidates;
    an fp16 one is cast a block at a time, never as a whole."""
    if X.dtype == torch.float32:
        return knn_candidates(X, C, metric=metric)
    from ._knn import rows_for
    n, dev = X.shape[0], X.device
    idx = torch.empty((n, C), dtype=torch.int32, device=dev)
    dst = torch.empty((n, C), dtype=torch.float32, device=dev)
    cb = rows_for(X.shape[1] * 4 + 4096 * 8, frac=0.25, lo=4096, hi=n, mult=1)
    xn = None
    if metric == "l2":                              # n floats, cast a block at a time
        xn = torch.cat([(X[s:s + 65536].float() ** 2).sum(1) for s in range(0, n, 65536)])
    for s in range(0, n, 4096):
        e = min(s + 4096, n)
        A = X[s:e].float()
        bv = bi = None
        for c0 in range(0, n, cb):
            c1 = min(c0 + cb, n)
            d = pairwise(A, X[c0:c1].float(), metric, None if xn is None else xn[c0:c1])
            r = torch.arange(s, e, device=dev)
            m = (r >= c0) & (r < c1)
            d[torch.nonzero(m).squeeze(1), (r[m] - c0)] = 3.4e38
            k = min(C, c1 - c0)
            v, i = torch.topk(d, k, dim=1, largest=False)
            i = (i + c0).to(torch.int32)
            if bv is not None:
                v, o = torch.topk(torch.cat([bv, v], 1), min(C, bv.shape[1] + k), dim=1, largest=False)
                i = torch.gather(torch.cat([bi, i], 1), 1, o)
            bv, bi = v, i
            del d
        idx[s:e], dst[s:e] = bi, bv
    return idx, dst


# ------------------------------------------------------------------ distances
def _half_rows(X):
    """X as fp16 with rows a multiple of 8 elements (the prune kernel's 16-byte loads).
    An fp16 corpus that already qualifies is used as is; otherwise one fp16 copy,
    zero-padded, which changes no distance."""
    n, d = X.shape
    dp = -(-d // 8) * 8
    if X.dtype == torch.float16 and dp == d:
        return X.contiguous()
    Xh = torch.zeros((n, dp), dtype=torch.float16, device=X.device)
    for s in range(0, n, 65536):
        Xh[s:s + 65536, :d] = X[s:s + 65536]
    return Xh


def _dist_rows(X, row0, ids, metric, cuda):
    """dist(X[row0 + b], X[ids[b, k]]) in fp32; ids < 0 give inf."""
    B = ids.shape[0]
    rows = torch.arange(row0, row0 + B, device=ids.device)
    if cuda:
        from . import _engine as E
        return E.build_ext().gather_dist(X, rows, ids.contiguous(), int(metric == "ip"))
    u = X[rows].float()
    V = X[ids.clamp(min=0).long()].float()
    if metric == "ip":
        d = 1.0 - torch.bmm(V, u.unsqueeze(-1)).squeeze(-1)
    else:
        d = ((V - u.unsqueeze(1)) ** 2).sum(-1)
    return torch.where(ids >= 0, d, torch.full_like(d, float("inf")))


@torch.no_grad()
def edge_dist(X, G, metric, cuda=True):
    from ._knn import rows_for
    n, W = G.shape
    D = torch.empty(G.shape, dtype=torch.float32, device=G.device)
    ch = rows_for(W * (8 if cuda else X.shape[1] * 8), lo=256, hi=131072)
    for s in range(0, n, ch):
        e = min(s + ch, n)
        D[s:e] = _dist_rows(X, s, G[s:e], metric, cuda)
    return D


# ------------------------------------------------------------------ ladder prune
def _pad_pool(cand, du):
    B, C = cand.shape
    if C < PRUNE_POOL:
        cand = torch.cat([cand, cand.new_full((B, PRUNE_POOL - C), -1)], 1)
        du = torch.cat([du, du.new_full((B, PRUNE_POOL - C), float("inf"))], 1)
    return cand.to(torch.int32).contiguous(), du.float().contiguous()


@torch.no_grad()
def ladder_prune(X, cand, du, deg, ladder=LADDER, metric="ip", keep_order=True, cuda=True):
    """RobustPrune with an alpha ladder over each row's candidates (nearest first, at
    most 128, -1 padded). Stage s rescans the candidates, skipping kept ones, and keeps
    i iff there is room and no kept j has ladder[s] * d(j, i) <= d(u, i). Output (n,
    deg) in admission order (keep_order) or distance order, -1 padded.

    cuda: the fused kernel (fp16 Tensor Core Gram of the candidate offsets; X must be
    fp16 with rows a multiple of 8, see _half_rows). Otherwise torch, pair distances
    in fp32 from X as given -- the same rule, a row at a time per step."""
    from ._knn import rows_for
    n = cand.shape[0]
    out = torch.full((n, deg), -1, dtype=torch.int32, device=cand.device)
    if cuda:
        from . import _engine as E
        ext = E.build_ext()
        ch = rows_for(PRUNE_POOL * 16 + deg * 4, lo=4096, hi=65536)
        for s in range(0, n, ch):
            e = min(s + ch, n)
            c, d = _pad_pool(cand[s:e], du[s:e])
            out[s:e] = ext.ladder_prune(X, c, d, deg, [float(a) for a in ladder],
                                        int(metric == "ip"), s, int(keep_order))
        return out
    P = cand.shape[1]
    scale = 0.5 if metric == "ip" else 1.0
    ch = rows_for(P * P * 4 * 4 + P * X.shape[1] * 4 * 2, lo=64, hi=8192)
    ar = torch.arange(P, device=cand.device)
    for s in range(0, n, ch):
        e = min(s + ch, n)
        c, d = cand[s:e], du[s:e].float()
        B = e - s
        valid = c >= 0
        V = X[c.clamp(min=0).long()].float()                           # [B, P, d]
        u = X[s:e].float()
        V = V - u.unsqueeze(1)                                         # offsets, as the kernel
        Gm = torch.bmm(V, V.transpose(1, 2))
        dg = torch.diagonal(Gm, dim1=1, dim2=2)
        pair = ((dg.unsqueeze(2) + dg.unsqueeze(1) - 2.0 * Gm).clamp(min=0) * scale)
        del V, Gm
        kept = torch.zeros((B, P), dtype=torch.bool, device=c.device)
        rank = torch.full((B, P), 1 << 20, dtype=torch.long, device=c.device)
        nk = torch.zeros(B, dtype=torch.long, device=c.device)
        for a in ladder:
            for i in range(P):
                viol = (kept & (a * pair[:, :, i] <= d[:, i:i + 1])).any(1)
                take = (nk < deg) & valid[:, i] & ~kept[:, i] & ~viol
                rank[:, i] = torch.where(take, nk, rank[:, i])
                kept[:, i] |= take
                nk += take.long()
            if bool((nk >= deg).all()):
                break
        key = rank if keep_order else torch.where(kept, ar.expand(B, P), torch.full_like(rank, 1 << 20))
        o = torch.argsort(key, dim=1, stable=True)[:, :deg]
        sel = torch.gather(c, 1, o)
        ok = torch.gather(kept, 1, o)
        out[s:e, :o.shape[1]] = torch.where(ok, sel, torch.full_like(sel, -1)).to(torch.int32)
    return out


# ------------------------------------------------------------------ reverse merge
@torch.no_grad()
def reverse_lists(G, max_in, order_by_rank=False):
    """In-neighbours of every node, -1 padded; order_by_rank: by the edge's slot in the
    source's row (CAGRA), else by source id."""
    n, W = G.shape
    src = torch.arange(n, device=G.device, dtype=torch.int32).view(-1, 1).expand_as(G)
    mask = G >= 0
    tgt = G[mask].long(); rev = src[mask]
    if order_by_rank:
        rk = torch.arange(W, device=G.device).view(1, -1).expand_as(G)[mask]
        key = tgt * W + rk
    else:
        key = tgt
    order = torch.argsort(key, stable=True); tgt, rev = tgt[order], rev[order]
    del key, order
    counts = torch.bincount(tgt, minlength=n); starts = torch.cumsum(counts, 0) - counts
    pos = torch.arange(max_in, device=G.device).view(1, -1)
    take = pos < counts.view(-1, 1).clamp(max=max_in)
    gidx = (starts.view(-1, 1) + pos).clamp(max=max(tgt.numel() - 1, 0))
    if rev.numel() == 0:
        return torch.full((n, max_in), -1, dtype=torch.int32, device=G.device)
    return torch.where(take, rev[gidx], torch.full_like(rev[gidx], -1))


def first_unique(seq, deg):
    """First occurrence of each id in priority order, front-compacted to deg."""
    B, W = seq.shape
    big = torch.where(seq >= 0, seq, torch.full_like(seq, 2 ** 30)).long()
    srt, o = torch.sort(big, dim=1, stable=True)
    dup = torch.zeros_like(srt, dtype=torch.bool); dup[:, 1:] = srt[:, 1:] == srt[:, :-1]
    bad = torch.zeros_like(dup); bad.scatter_(1, o, dup | (srt >= 2 ** 30))
    pos = torch.where(bad, torch.full_like(o, W + 1), torch.arange(W, device=seq.device).expand(B, W))
    po = torch.argsort(pos, dim=1, stable=True)[:, :deg]
    sel = torch.gather(seq, 1, po)
    ok = ~torch.gather(bad, 1, po)
    out = torch.where(ok, sel, torch.full_like(sel, -1)).to(torch.int32)
    if out.shape[1] < deg:
        out = torch.cat([out, out.new_full((B, deg - out.shape[1]), -1)], 1)
    return out


@torch.no_grad()
def cagra_merge(F, deg, half=None):
    """F[:, :half], reverse edges ordered by their rank in the source's list, the rest
    of F; the first deg distinct ids."""
    from ._knn import rows_for
    n = F.shape[0]
    h = deg // 2 if half is None else half
    R = reverse_lists(F, deg, order_by_rank=True)
    out = torch.empty((n, deg), dtype=torch.int32, device=F.device)
    ch = rows_for((F.shape[1] + deg) * 8 * 8, lo=4096, hi=131072)
    for s in range(0, n, ch):
        e = min(s + ch, n)
        out[s:e] = first_unique(torch.cat([F[s:e, :h], R[s:e], F[s:e, h:]], 1), deg)
    return out


# ------------------------------------------------------------------ hub control
@torch.no_grad()
def hub_cap(G, D, cap):
    """Drop in-edges beyond cap per target, keeping the nearest sources (D = edge
    distances); rows re-compacted with their order kept."""
    n, W = G.shape
    m = G >= 0
    flat = torch.nonzero(m.view(-1)).squeeze(1)
    tgt = G.view(-1)[flat].long()
    dbits = D.view(-1)[flat].clamp(min=0).view(torch.int32).long()      # monotone for d >= 0
    o = torch.argsort((tgt << 31) | dbits)
    ts = tgt[o]
    cnt = torch.bincount(ts, minlength=n); st = torch.cumsum(cnt, 0) - cnt
    rank = torch.arange(ts.numel(), device=G.device) - st[ts]
    dropf = flat[o[rank >= cap]]
    del o, ts, rank, tgt, dbits
    G2 = G.clone().view(-1); G2[dropf] = -1; G2 = G2.view(n, W)
    D2 = D.clone().view(-1); D2[dropf] = float("inf"); D2 = D2.view(n, W)
    o2 = torch.argsort((G2 < 0).to(torch.int8), dim=1, stable=True)
    return torch.gather(G2, 1, o2), torch.gather(D2, 1, o2)


@torch.no_grad()
def hub_refill(G, D, cand, cdist, cap, rounds=2, kref=64):
    """hub_cap, then fill free slots from the candidate list (nearest first) with
    targets under the cap; re-cap; `rounds` times."""
    from ._knn import rows_for
    G, D = hub_cap(G, D, cap)
    n, W = G.shape
    cand = cand[:, :kref]; cdist = cdist[:, :kref]
    k = cand.shape[1]
    ch = rows_for(k * W + (W + k) * 40, lo=1024, hi=65536)
    for _ in range(rounds):
        indeg = torch.bincount(G[G >= 0].long(), minlength=n)
        Gn, Dn = G.clone(), D.clone()
        for s in range(0, n, ch):
            e = min(s + ch, n)
            g = G[s:e]; c = cand[s:e]
            free = W - (g >= 0).sum(1)
            ok = (c >= 0) & (indeg[c.long().clamp(min=0)] < cap)
            ok &= ~(c.unsqueeze(2) == g.unsqueeze(1)).any(2)
            ok &= torch.cumsum(ok.int(), 1) <= free.view(-1, 1)
            seq = torch.cat([g, torch.where(ok, c, torch.full_like(c, -1))], 1)
            dseq = torch.cat([D[s:e], cdist[s:e]], 1)
            o = torch.argsort((seq < 0).to(torch.int8), dim=1, stable=True)[:, :W]
            Gn[s:e] = torch.gather(seq, 1, o); Dn[s:e] = torch.gather(dseq, 1, o)
        G, D = hub_cap(Gn, Dn, cap)
    return G, D


# ------------------------------------------------------------------ builders
@torch.no_grad()
def phi_graph(X, metric="ip", degree=64, C=128, ladder=LADDER, cap=None, sym=True,
              engine="auto", timings=None):
    """The phi build. X: (n, d) fp32 or fp16 on the GPU (fp16 is never widened as a
    whole). See the module docstring for the stages and build_graph for the knobs."""
    from . import _engine as E
    from ._knn import knn_candidates_tc
    if engine not in ("auto", "cuda", "torch"):
        raise ValueError("engine must be auto, cuda or torch")
    if engine == "auto":
        engine = "cuda" if E.has_build_ext() else "torch"
    if engine == "cuda" and not E.has_build_ext():
        raise RuntimeError("engine='cuda' needs an sm_80 or newer GPU")
    cuda = engine == "cuda"
    n, d = X.shape
    if n < 2:
        return torch.full((n, degree), -1, dtype=torch.int32, device=X.device)
    if not 1 <= degree <= PRUNE_POOL:
        raise ValueError(f"degree must be in 1..{PRUNE_POOL}")
    if len(ladder) < 1 or len(ladder) > 8:
        raise ValueError("the ladder takes 1..8 alphas")
    cap = int(round(1.5 * degree)) if cap is None else int(cap)
    C = min(int(C), n - 1)
    T = timings if timings is not None else {}
    t0 = _sync_time()
    # The quantised sweep needs a sample several times its shortlist; tiny corpora
    # take the plain sweep, which at that size costs nothing.
    extra = 128 if d >= 2048 else 32
    if cuda and n >= 4 * (C + extra) + 1024:
        cand, cdist = knn_candidates_tc(X, C, metric, sym=sym, stats=T.setdefault("knn", {}))
    else:
        cand, cdist = exact_candidates(X, C, metric)
    t1 = _sync_time(); T["candidates"] = t1 - t0
    P = min(C, PRUNE_POOL)
    Xp = _half_rows(X) if cuda else X
    F = ladder_prune(Xp, cand[:, :P], cdist[:, :P], degree, ladder, metric, keep_order=True, cuda=cuda)
    if Xp is not X:
        del Xp
    t2 = _sync_time(); T["prune"] = t2 - t1
    G = cagra_merge(F, degree)
    del F
    t3 = _sync_time(); T["reverse"] = t3 - t2
    if cap > 0:
        Dg = edge_dist(X.contiguous(), G, metric, cuda=cuda)
        G, _ = hub_refill(G, Dg, cand, cdist, cap, rounds=2, kref=min(64, C))
    T["hub"] = _sync_time() - t3
    T["total"] = _sync_time() - t0
    return G.to(torch.int32).contiguous()


@torch.no_grad()
def build_graph(X, metric: str = "ip", degree: int | None = None, method: str = "phi", *,
                C: int = 128, ladder=LADDER, cap: int | None = None, sym: bool = True,
                engine: str = "auto", candidates: int | None = None, alpha: float = 1.2,
                timings: dict | None = None):
    """Return an (n, degree) int32 neighbour table on the GPU, -1 padded at row ends.

    method   "phi" (default) or "legacy" (the paper's build, unchanged).
    degree   out-degree; default 64 for phi, 96 for legacy (what each was tuned at).

    phi knobs
      C        candidates per row from the exact sweep (the prune reads the nearest
               min(C, 128), the hub refill the nearest 64). `candidates` is an alias.
      ladder   the alpha ladder, strictest first; 1..8 stages.
      cap      in-degree cap; None means round(1.5 * degree), 0 disables the cap.
      sym      symmetric candidate filter: half the GEMM, but an n x 1024 x 8-byte
               survivor buffer (8 GB per million rows). Falls back to the row-chunked
               filter by itself when that does not fit.
      engine   "auto": the CUDA kernels on sm_80+, torch below; "cuda" / "torch" force.
      timings  a dict to receive stage times in seconds.

    legacy knobs: `candidates` (default 128) and `alpha` (1.2), as before.
    """
    if method not in ("phi", "legacy"):
        raise ValueError("method must be 'phi' or 'legacy'")
    if X.device.type != "cuda":
        X = X.cuda()
    if method == "legacy":
        return _legacy_graph(X, metric, 96 if degree is None else degree,
                             128 if candidates is None else candidates, alpha)
    if X.dtype not in (torch.float16, torch.float32):
        X = X.float()
    return phi_graph(X.contiguous(), metric=metric, degree=64 if degree is None else degree,
                     C=C if candidates is None else candidates, ladder=tuple(ladder), cap=cap,
                     sym=sym, engine=engine, timings=timings)


@torch.no_grad()
def _legacy_graph(X, metric, degree, candidates, alpha):
    """The paper's build, exactly as it was: fp32 sweep, prune, reverse re-prune."""
    Xg = X.float().contiguous()
    cand, cdist = knn_candidates(Xg, candidates, metric=metric)
    G = robust_prune(Xg, cand, cdist, degree, alpha=alpha, metric=metric)
    G = add_reverse(Xg, G, degree, alpha=alpha, metric=metric)
    return G.to(torch.int32).contiguous()
