"""Ablation of SWANN's coordination mechanisms in fp16 (Figure "ablate").

Same kernel, graph, seed pool and protocol as swann_sweep.py, on the fp16 variant. Arms, each
adding one mechanism to the previous one:
  single     one block per query (V = 1) from the GEMM-selected seed, queue width L swept,
             no expansion budget (4096) and no early stop: the "single walk"
  indep      V independent branches, results merged (no sharing)
  +cache     shared distance table (distance sharing without claims)
  +claim     claims: the table doubles as the claim map; per-branch visited tables elided
  swann      + shared upper bound and early stop (= SWANN's coordination)
  randseed   swann with V seeds drawn at random from the same pool instead of the V nearest
Every multi-branch arm sweeps V and the stop slack eps; the figure plots each arm's frontier.
Seed selection is inside the timer.

usage: python bench/ablate.py --data $DATA/gist-960 --graph G_swann.npy --out results/ablate_gist-960.json
"""
import argparse
import time
from pathlib import Path

import numpy as np
import torch

from common import Dataset, recall, write_json
from swann import engine as E, seeds as S

#              cache  excl   bound  elide  seeds
ARMS = {
    "indep":    (False, False, False, False, "near"),
    "+cache":   (True,  False, False, False, "near"),
    "+claim":   (True,  True,  False, True,  "near"),
    "swann":    (True,  True,  True,  True,  "near"),
    "randseed": (True,  True,  True,  True,  "rand"),
}


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--graph", default="G_swann.npy")
    ap.add_argument("--P", type=int, default=4096)
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--L", type=int, default=12)
    ap.add_argument("--B", type=int, default=64)
    ap.add_argument("--V", type=int, nargs="+", default=[2, 4, 8, 16, 32, 64, 128])
    ap.add_argument("--eps", type=float, nargs="+", default=[0, 0.01, 0.02, 0.05, 0.1, 0.2, 0.3, -1])
    ap.add_argument("--single-L", type=int, nargs="+", default=[16, 32, 64, 128, 256, 512])
    ap.add_argument("--arms", nargs="+", default=["single"] + list(ARMS))
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()

    ds = Dataset(a.data)
    metric = E.METRIC_IP if ds.ip else E.METRIC_L2
    nq, k = ds.nq, a.k
    X = ds.X()
    Q = ds.Q()
    G = ds.graph(a.graph)
    deg = E.graph_degrees(G)
    kth = ds.kth(k, X=X, Q=Q)
    pool = np.sort(np.random.default_rng(0).choice(X.shape[0], size=a.P, replace=False))
    pt = torch.from_numpy(pool.astype(np.int64)).cuda()
    Vp = S.pool_vectors(X, pt)
    Xs = X.half().contiguous()
    del X
    torch.cuda.empty_cache()
    gen = torch.Generator(device="cuda")

    def run(V, L, B, eps, cache, excl, bound, elide, seeds_mode):
        H = 1 if (elide and excl and cache and V > 1) else E.visited_size(B, G.shape[1])
        cq = max(1, min(nq, int(8e9 // (V * H * 4))))
        best = None
        for rep in range(a.repeats + 1):
            gen.manual_seed(1)
            sel = srch = 0.0
            outs = []
            de = ex = 0.0
            for s in range(0, nq, cq):
                Qs = Q[s:s + cq]
                torch.cuda.synchronize(); t0 = time.perf_counter()
                if seeds_mode == "near":
                    ent = S.select_nearest(Qs, Vp, V, metric=metric)
                else:
                    ent = torch.argsort(torch.rand((Qs.shape[0], a.P), device="cuda", generator=gen), dim=1)[:, :V]
                seeds = pt[ent].to(torch.int32).contiguous()
                torch.cuda.synchronize(); t1 = time.perf_counter()
                ids, _, st = E.search(Xs, G, Qs, seeds, k=k, L=L, B=B, metric=metric, stop_eps=eps,
                                      shared_cache=cache, shared_bound=bound, exclusive=excl,
                                      elide_visited=elide, deg=deg)
                torch.cuda.synchronize(); t2 = time.perf_counter()
                sel += t1 - t0
                srch += t2 - t1
                if rep == a.repeats:
                    outs.append(ids.cpu().numpy())
                    de += float(st.dist_evals.sum().item())
                    ex += float(st.expansions.sum().item())
                del st, ids, seeds
            if rep and (best is None or sel + srch < sum(best)):
                best = (sel, srch)
        torch.cuda.empty_cache()
        got = np.concatenate(outs)
        return dict(V=V, L=L, B=B, eps=eps, chunk=cq, recall_tie=recall(ds, got, kth, k),
                    dist_per_q=de / nq, exp_per_q=ex / nq, sel_ms=best[0] * 1e3,
                    search_ms=best[1] * 1e3, qps_total=nq / sum(best))

    rows = []
    for arm in a.arms:
        if arm == "single":
            for L in a.single_L:
                r = run(1, L, 4096, -1.0, False, False, False, False, "near")
                r["arm"] = arm
                rows.append(r)
                print(f"single   L={L:4d} rec={r['recall_tie']:.4f} dist={r['dist_per_q']:8.0f} "
                      f"qps={r['qps_total']:9.0f}", flush=True)
            continue
        cache, excl, bound, elide, sm = ARMS[arm]
        for V in a.V:
            for eps in a.eps:
                r = run(V, a.L, a.B, eps, cache, excl, bound, elide, sm)
                r["arm"] = arm
                rows.append(r)
                print(f"{arm:9s} V={V:3d} eps={eps:5.2f} rec={r['recall_tie']:.4f} "
                      f"dist={r['dist_per_q']:8.0f} qps={r['qps_total']:9.0f}", flush=True)
    write_json(a.out, corpus=ds.name, n=int(Xs.shape[0]), d=ds.d, nq=nq, P=a.P, graph=a.graph,
               prec="fp16", rows=rows)


if __name__ == "__main__":
    main()
