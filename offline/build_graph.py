"""Our own graph builder, on the GPU, with degree spent where it is needed.

Three stages, none of which needs cuVS:

  candidates   exact top-C by one chunked sweep of the corpus -- every vector
               against every other. It is O(N^2) and it is the bulk of the build
               (55 s of 66 s at 1M), which is affordable because the build is
               offline and because the prune then chooses from the true
               neighbours rather than from a guess at them. An approximate
               candidate stage was tried and is not here: see README.
  prune        a Vamana-style robust prune: walk a node's candidates nearest
               first and keep v only when no already-kept w is close enough to
               serve as a detour (d(w,v) <= alpha * d(u,v)). This is the step
               that makes a graph navigable rather than merely correct, and the
               measured difference between a kNN graph and a pruned one is about
               8 recall points at equal search time.
  reverse      every kept edge is offered back to its target, and each node
               re-prunes the union. Without this a node that nothing points at
               is unreachable however good its own edges are.

Degree is uniform. Allocating it by local intrinsic dimension (the
Levina-Bickel / Amsaleg MLE off a node's own candidate distances) was built and
measured against a fixed-degree graph at matched edge count -- 52.1M against
51.6M on MS MARCO 1M -- and moved recall by +0.0005, inside the measurement
noise. That path is gone. What degree does buy is monotone and dull: 48.0M
edges reach 0.9903 and 51.6M reach 0.9929 at V=128.

The entry pool can be widened instead (--pool-boost). Every branch starts at a
pool node, so a pool node's reach is the resource the search actually spends,
and widening only those few thousand nodes costs a fraction of a percent of the
edges.
"""
import argparse, json, sys, time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from swann.build import (pairwise, knn_candidates, candidates_from_graph, mutual_rank,  # noqa: E402,F401
                         fill_degree, robust_prune, add_reverse, enforce_min_in)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=Path("/dev/shm/swann/msmarco-1m-100k"))
    ap.add_argument("--D", type=int, default=64, help="target graph out-degree")
    ap.add_argument("--cand", type=int, default=128)
    ap.add_argument("--fill", default=None, choices=["near", "far", "bridge"],
                    help="spend the degree slots the prune left empty on the "
                         "candidates it refused, chosen by this rule")
    ap.add_argument("--cand-graph", default=None,
                    help="take candidates from this graph inside --data instead of "
                         "the exact O(N^2) sweep (e.g. G_cagra_d96.npy)")
    ap.add_argument("--pool-boost", type=int, default=0,
                    help="extra out-degree for the entry-pool nodes: every branch "
                         "starts at one, so their reach is the scarce resource")
    ap.add_argument("--pool-name", default="random4k")
    ap.add_argument("--mutual", type=int, default=0,
                    help="protect pairs that are mutual within this rank from the "
                         "prune's detour test; 0 disables it")
    ap.add_argument("--min-in", type=int, default=0,
                    help="floor on a node's in-degree; 0 disables the repair")
    ap.add_argument("--min-in-rounds", type=int, default=6)
    ap.add_argument("--alpha", type=float, default=1.2)
    ap.add_argument("--cand-precision", default="tf32",
                    choices=["fp32", "tf32", "fp16"],
                    help="precision of the O(N^2) candidate sweep only; tf32 is "
                         "the default because it halves the sweep and leaves "
                         "99.5%% of the graph's edges and the search's recall "
                         "where fp32 put them")
    ap.add_argument("--metric", default=None, choices=["ip", "l2"],
                    help="default: read it from the corpus manifest")
    ap.add_argument("--out", default="G_ours.npy")
    a = ap.parse_args()

    man = json.loads((a.data / "manifest.json").read_text())
    metric = a.metric or ("ip" if man["metric"].startswith("ip") else "l2")
    X = np.load(a.data / "X.npy")
    Xg = torch.from_numpy(X).cuda()
    torch.cuda.synchronize(); t0 = time.perf_counter()
    if a.cand_graph:
        Gc = torch.from_numpy(np.load(a.data / a.cand_graph)).cuda()
        cand, cdist = candidates_from_graph(Xg, Gc, a.cand, metric=metric)
        del Gc
        print(f"candidates from {a.cand_graph}: {cand.shape[1]} per node")
    else:
        cand, cdist = knn_candidates(Xg, a.cand, metric=metric,
                                     precision=a.cand_precision)
    torch.cuda.synchronize(); t1 = time.perf_counter()
    dpn = None
    if a.pool_boost:
        pool = np.load(a.data / "pools" / f"pool_{a.pool_name}.npy")
        dpn = torch.full((Xg.shape[0],), a.D, dtype=torch.int32, device=Xg.device)
        pi = torch.from_numpy(pool.astype(np.int64)).cuda()
        dpn[pi] = min(a.D + a.pool_boost, min(a.cand, 128))
        extra = 100.0 * len(pool) * a.pool_boost / (Xg.shape[0] * a.D)
        print(f"pool boost: {len(pool)} entry nodes at degree {int(dpn[pi][0])}, "
              f"the rest at {a.D}  (+{extra:.2f}% edges)")

    prot = None
    if a.mutual:
        prot = mutual_rank(cand, a.mutual)
        print(f"mutual within rank {a.mutual}: {int(prot.sum()):,} protected pairs "
              f"({100.0 * prot.float().mean():.2f}% of the candidate matrix)")
    G = robust_prune(Xg, cand, cdist, a.D, alpha=a.alpha, deg_per_node=dpn,
                     metric=metric, protect=prot)
    torch.cuda.synchronize(); t2 = time.perf_counter()
    G = add_reverse(Xg, G, a.D, alpha=a.alpha, deg_per_node=dpn, metric=metric)
    if a.min_in:
        G = enforce_min_in(Xg, G, cand, a.min_in, metric=metric, rounds=a.min_in_rounds)
    if a.fill:
        before = int((G >= 0).sum())
        G = fill_degree(G, cand, rule=a.fill)
        after = int((G >= 0).sum())
        print(f"fill '{a.fill}': {before:,} -> {after:,} edges "
              f"(+{100.0 * (after - before) / max(before, 1):.1f}%), "
              f"degree now {100.0 * after / (G.shape[0] * G.shape[1]):.0f}% full")
    torch.cuda.synchronize(); t3 = time.perf_counter()

    Gc = G.cpu().numpy().astype(np.int32)
    filled = (Gc >= 0).sum(1)
    print(f"candidates {t1-t0:.2f}s  prune {t2-t1:.2f}s  reverse {t3-t2:.2f}s  "
          f"total {t3-t0:.2f}s")
    print(f"out-degree: min/med/max {filled.min()}/{int(np.median(filled))}/{filled.max()}")
    np.save(a.data / a.out, Gc)
    np.save(a.data / (Path(a.out).stem + "_deg.npy"), filled.astype(np.int32))
    (a.data / (Path(a.out).stem + ".json")).write_text(json.dumps(
        dict(deg=a.D, cand=a.cand, candidates=("graph" if a.cand_graph else "exact"), alpha=a.alpha,
             metric=metric, candidate_graph=a.cand_graph,
             pool_boost=a.pool_boost, min_in=a.min_in, mutual=a.mutual,
             fill=a.fill,
             seconds=round(t3 - t0, 2),
             stage_seconds=dict(candidates=round(t1 - t0, 2), prune=round(t2 - t1, 2),
                                reverse=round(t3 - t2, 2))), indent=2))
    print(f"wrote {a.data / a.out}")


if __name__ == "__main__":
    main()
