r"""Builder ablation: the same pruning (stages 2--4) fed with exact or with NN-descent candidates.

Paper: Section 6.3, "Candidates versus pruning": recall@64 / recall@128 / rank-64..128 recall
of the two candidate sets, their build times, and the two graphs (the NN-descent graph is
written as <data>/G_swann_nnd.npy; search it with bench/swann_sweep.py --graph G_swann_nnd.npy).

  (i)  our candidates: stage 1 of the builder (swann.knn.knn_candidates_tc, exact top-128)
  (ii) cuVS NN-descent 128-NN candidates from build_candidates_nnd.py (run that first, in the
       cuVS environment); exact distances are recomputed here and each row sorted ascending,
       self / duplicate / invalid ids dropped.
Both go through the builder's stages 2--4 exactly as swann.build.phi_graph runs them after its
candidate stage (ladder_prune on the nearest min(C, 128), cagra_merge, edge_dist + hub_refill
with cap round(1.5 degree), 2 rounds, kref 64), stage-timed. Arm (i) is pruned twice
(determinism check) and compared row by row with an existing <data>/G_swann.npy; if they differ
it is written as <data>/G_swann_rebuild.npy (the JSON's "arm_i_graph" says which graph is arm (i)).
Candidate recall is measured on --sample rows against an exact fp32 brute force on the GPU.

usage: python bench/build_candidates_ablation.py --data $DATA/msmarco-oai3072 \
           --nnd results/nnd128_msmarco-oai3072.npy --out results/build_candidates_msmarco-oai3072.json
"""
import argparse, json, os, time
from pathlib import Path
import numpy as np
import torch

from swann import _ext as E
from swann import build as B
from swann.knn import knn_candidates_tc, rows_for
from common import write_json


def sync_t():
    torch.cuda.synchronize(); return time.perf_counter()


@torch.no_grad()
def prune(X, cand, cdist, degree, metric, C=128):
    """phi_graph after its candidate stage (cuda engine), stage-timed."""
    T = {}
    t1 = sync_t()
    P = min(C, B.PRUNE_POOL)
    Xp = B._half_rows(X)
    F = B.ladder_prune(Xp, cand[:, :P].contiguous(), cdist[:, :P].contiguous(), degree, B.LADDER, metric,
                       keep_order=True, cuda=True)
    if Xp is not X:
        del Xp
    t2 = sync_t(); T["prune"] = t2 - t1
    G = B.cagra_merge(F, degree); del F
    t3 = sync_t(); T["reverse"] = t3 - t2
    cap = int(round(1.5 * degree))
    Dg = B.edge_dist(X.contiguous(), G, metric, cuda=True)
    G, _ = B.hub_refill(G, Dg, cand, cdist, cap, rounds=2, kref=min(64, C))
    T["hub"] = sync_t() - t3
    T["total"] = T["prune"] + T["reverse"] + T["hub"]
    return G.to(torch.int32).contiguous(), T


@torch.no_grad()
def prep_nnd(X, Gn, metric):
    """NN-descent lists -> (ids ascending by exact distance, distances); self/dup/invalid -> -1/inf."""
    n, W = Gn.shape
    ext = E.build_ext()
    idx = torch.empty((n, W), dtype=torch.int32, device=X.device)
    dst = torch.empty((n, W), dtype=torch.float32, device=X.device)
    ch = rows_for(W * 40, lo=1024, hi=65536)
    for s in range(0, n, ch):
        e = min(s + ch, n)
        ids = Gn[s:e].contiguous()
        rows = torch.arange(s, e, device=X.device)
        ids = torch.where(ids == rows[:, None].int(), torch.full_like(ids, -1), ids)
        srt, o = torch.sort(ids.long(), dim=1)
        dup = torch.zeros_like(srt, dtype=torch.bool); dup[:, 1:] = (srt[:, 1:] == srt[:, :-1]) & (srt[:, 1:] >= 0)
        bad = torch.zeros_like(dup); bad.scatter_(1, o, dup)
        ids = torch.where(bad, torch.full_like(ids, -1), ids)
        d = ext.gather_dist(X, rows, ids, int(metric == "ip"))
        dv, o = torch.sort(d, dim=1)
        ii = torch.gather(ids, 1, o)
        ii = torch.where(torch.isinf(dv), torch.full_like(ii, -1), ii)
        idx[s:e], dst[s:e] = ii, dv
    return idx, dst


@torch.no_grad()
def cand_recall(idx, X, rows, metric, C=128):
    A = X[rows]
    d = B.pairwise(A, X, metric)
    d[torch.arange(len(rows), device=X.device), rows] = float("inf")
    ev, ei = torch.topk(d, C, dim=1, largest=False)
    got = idx[rows].long()
    gd = torch.gather(d, 1, got.clamp(min=0)); gd[got < 0] = float("inf")
    out = {}
    for k in (10, 64, 128):
        ex = ei[:, :k]
        out[f"recall@{k}"] = float(((got[:, :k, None] == ex[:, None, :]).any(2).float().sum(1) / k).mean())
        out[f"recall_tie@{k}"] = float(((gd[:, :k] <= ev[:, k - 1:k] + 1e-6).float().sum(1) / k).clamp(max=1).mean())
    band = ei[:, 64:128]
    out["band64_128"] = float((got[:, :, None] == band[:, None, :]).any(1).float().mean())
    out["valid_per_row"] = float((got >= 0).sum(1).float().mean())
    return out


def gstats(G, n):
    Gc = G.cpu().numpy()
    v = Gc >= 0
    indeg = np.bincount(Gc[v].ravel(), minlength=n)
    return dict(mean_outdeg=float(v.sum(1).mean()), min_outdeg=int(v.sum(1).min()), max_indeg=int(indeg.max()),
                zero_indeg=int((indeg == 0).sum()), self_loops=int((Gc == np.arange(n)[:, None]).sum()))


def save_graph(G, path):
    if path.exists():
        print(path, "exists; not overwriting", flush=True); return False
    tmp = path.with_name(path.stem + ".tmp.npy")
    np.save(tmp, G.cpu().numpy()); os.replace(tmp, path); return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--nnd", type=Path, required=True)
    ap.add_argument("--degree", type=int, default=64)
    ap.add_argument("--C", type=int, default=128)
    ap.add_argument("--sample", type=int, default=2000)
    ap.add_argument("--smoke", action="store_true", help="no graph files written; 100k prefix")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    man = json.loads((a.data / "manifest.json").read_text())
    metric = "ip" if man["metric"].startswith("ip") else "l2"
    n = 100000 if a.smoke else man["n"]
    Xm = np.load(a.data / "X.npy", mmap_mode="r")
    X = torch.empty((n, Xm.shape[1]), dtype=torch.float32, device="cuda")
    for s in range(0, n, 262144):
        X[s:s + 262144] = torch.from_numpy(np.ascontiguousarray(Xm[s:min(s + 262144, n)], dtype=np.float32)).cuda()
    res = dict(corpus=man["corpus"], n=n, d=int(X.shape[1]), metric=metric, degree=a.degree, C=a.C,
               smoke=a.smoke)
    # warm-up (compile / cuBLAS), as build_graph.py
    W = X[:20000].contiguous(); B.build_graph(W, metric=metric, degree=a.degree); del W
    torch.cuda.synchronize(); torch.cuda.empty_cache()
    rows = torch.from_numpy(np.sort(np.random.default_rng(0).choice(n, min(a.sample, n), replace=False))).cuda()

    # ---- (i) exact candidates
    st = {}
    t0 = sync_t(); cand, cdist = knn_candidates_tc(X, a.C, metric, sym=True, stats=st); tc = sync_t() - t0
    G1, T1 = prune(X, cand, cdist, a.degree, metric, a.C)
    G1b, _ = prune(X, cand, cdist, a.degree, metric, a.C)
    det = bool(torch.equal(G1, G1b)); del G1b
    ex = dict(candidates_s=tc, knn_stats=st, **{f"{k}_s": v for k, v in T1.items()})
    ex["build_s"] = tc + T1["total"]
    ex.update(cand_recall(cand, X, rows, metric, a.C)); ex["graph"] = gstats(G1, n); ex["prune_deterministic"] = det
    gp = a.data / "G_swann.npy"
    same = None
    if gp.exists() and not a.smoke:
        Gp = torch.from_numpy(np.load(gp)).cuda().to(torch.int32)
        if Gp.shape == G1.shape:
            same = float((Gp == G1).all(1).float().mean())
        del Gp
    ex["rows_identical_to_G_swann"] = same
    reuse = det and same is not None and same >= 0.999
    res["arm_i_graph"] = "G_swann.npy" if (reuse or a.smoke) else "G_swann_rebuild.npy"
    if not reuse and not a.smoke:
        save_graph(G1, a.data / "G_swann_rebuild.npy")
    res["exact"] = ex
    print("exact", json.dumps({k: v for k, v in ex.items() if k != "knn_stats"}), flush=True)
    del cand, cdist, G1; torch.cuda.empty_cache()

    # ---- (ii) NN-descent candidates
    ninfo = json.loads(a.nnd.with_suffix(".json").read_text()) if a.nnd.with_suffix(".json").exists() else {}
    Gn = torch.from_numpy(np.load(a.nnd)[:n]).cuda().to(torch.int32)
    if a.smoke:
        Gn = torch.where(Gn < n, Gn, torch.full_like(Gn, -1))
    t0 = sync_t(); cand, cdist = prep_nnd(X, Gn, metric); tp = sync_t() - t0; del Gn
    if cand.shape[1] < a.C:
        pad = a.C - cand.shape[1]
        cand = torch.cat([cand, cand.new_full((n, pad), -1)], 1); cdist = torch.cat([cdist, cdist.new_full((n, pad), float("inf"))], 1)
    G2, T2 = prune(X, cand, cdist, a.degree, metric, a.C)
    nd = dict(nnd=ninfo, nnd_build_s=ninfo.get("build_s"), prep_s=tp, **{f"{k}_s": v for k, v in T2.items()})
    nd["build_s"] = (ninfo.get("build_s") or 0.0) + tp + T2["total"]
    nd.update(cand_recall(cand, X, rows, metric, a.C)); nd["graph"] = gstats(G2, n)
    if not a.smoke:
        nd["written"] = save_graph(G2, a.data / "G_swann_nnd.npy")
    res["nnd"] = nd
    print("nnd", json.dumps(nd), flush=True)
    write_json(a.out, **res)


if __name__ == "__main__":
    main()
