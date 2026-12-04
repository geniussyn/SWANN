r"""Stage 1 of the builder (exact top-128 candidates) on Tensor Cores, on CUDA cores, and by cuBLAS.

Paper: Section 3.1 (build time of the candidate stage at 1M, d = 3072: int8 MMA filter vs the
same filter with __dp4a on CUDA cores, identical candidates, vs exact fp32 top-128 from cuBLAS
multiplies), on MS MARCO-OpenAI and DBPedia-OpenAI.

Arms (same data, fp32 corpus on the GPU):
  tc    swann.knn.knn_candidates_tc as the builder runs it (rotation + global int8 quantisation,
        sampled thresholds, int8-MMA fused filter (symmetric), top-(C+extra) select, repair,
        exact fp32 rescore -> top C)
  dp4a  the same call with dp4a=True (same thresholds, buffers, repair and rescoring)
  lib   plain exact kNN-C: fp32 torch.mm (cuBLAS, TF32 off) of 4096-row tiles against the whole
        corpus + topk (swann.build.knn_candidates)
Per arm: stage-1 wall time (synchronised; a warm-up on a 20k slice compiles/initialises first),
the filter-kernel time alone (tc/dp4a: a second run with every knn_filter launch synchronised
and timed), candidate recall@10/@64/@128 on --sample rows against an exact fp32 brute force
(set overlap, and tie-aware), and the fraction of identical entries of the tc and dp4a lists.
All arms first run on a --prefix (200k) row prefix; the full run follows for every arm unless
the dp4a prefix time scaled by (n/prefix)^2 exceeds --max-dp4a-s (then dp4a is prefix-only).

usage: PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
       python bench/build_ablation.py --data $DATA/msmarco-oai3072 --out results/build_ablation_msmarco-oai3072.json
"""
import argparse, json, time
from pathlib import Path
import numpy as np
import torch

from swann import build as B, knn as K
from common import write_json


def sync_t():
    torch.cuda.synchronize(); return time.perf_counter()


class TimedExt:
    """Proxy for the build extension: every knn_filter launch synchronised and timed."""

    def __init__(self, ext):
        self.ext, self.t, self.n = ext, 0.0, 0

    def __getattr__(self, k):
        return getattr(self.ext, k)

    def knn_filter(self, *a):
        t0 = sync_t(); self.ext.knn_filter(*a); self.t += sync_t() - t0; self.n += 1


def run_arm(arm, X, metric, C, breakdown):
    dp4a = arm == "dp4a"
    st = {}
    torch.cuda.empty_cache()
    t0 = sync_t()
    if arm == "lib":
        idx, dst = B.knn_candidates(X, C, metric=metric)
    else:
        idx, dst = K.knn_candidates_tc(X, C, metric, sym=True, stats=st, dp4a=dp4a)
    t = sync_t() - t0
    r = dict(arm=arm, stage1_s=t, knn_stats=st)
    if breakdown and arm != "lib":
        real = K.E.build_ext; px = TimedExt(real())
        K.E.build_ext = lambda: px
        try:
            t0 = sync_t(); K.knn_candidates_tc(X, C, metric, sym=True, dp4a=dp4a); r["stage1_s_instrumented"] = sync_t() - t0
            r["filter_kernel_s"] = px.t; r["filter_launches"] = px.n
        finally:
            K.E.build_ext = real
    return r, idx


def recall(idx, X, rows, metric, C):
    """exact fp32 top-C of the sampled rows; set and tie-aware recall at 10 / 64 / 128."""
    A = X[rows]
    d = B.pairwise(A, X, metric)
    d[torch.arange(len(rows), device=X.device), rows] = float("inf")
    ev, ei = torch.topk(d, C, dim=1, largest=False)
    got = idx[rows].long()
    gd = torch.gather(d, 1, got.clamp(min=0)); gd[got < 0] = float("inf")
    out = {}
    for k in (10, 64, 128):
        if k > C:
            continue
        ex = ei[:, :k]
        hit = (got[:, :k, None] == ex[:, None, :]).any(2).float().sum(1) / k
        thr = ev[:, k - 1:k] + 1e-6
        tie = ((gd[:, :k] <= thr).float().sum(1) / k).clamp(max=1)
        out[f"recall@{k}"] = float(hit.mean()); out[f"recall_tie@{k}"] = float(tie.mean())
    band = ei[:, 64:128]
    out["band64_128"] = float((got[:, :, None] == band[:, None, :]).any(1).float().mean())
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--C", type=int, default=128)
    ap.add_argument("--prefix", type=int, default=200000)
    ap.add_argument("--sample", type=int, default=2000)
    ap.add_argument("--arms", nargs="+", default=["tc", "dp4a", "lib"])
    ap.add_argument("--max-dp4a-s", type=float, default=3600.0)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    man = json.loads((a.data / "manifest.json").read_text())
    metric = "ip" if man["metric"].startswith("ip") else "l2"
    n = man["n"]
    if a.smoke:
        n = 60000; a.prefix = 30000; a.sample = 200
    Xm = np.load(a.data / "X.npy", mmap_mode="r")
    X = torch.empty((n, Xm.shape[1]), dtype=torch.float32, device="cuda")
    for s in range(0, n, 262144):
        X[s:s + 262144] = torch.from_numpy(np.ascontiguousarray(Xm[s:min(s + 262144, n)], dtype=np.float32)).cuda()
    res = dict(corpus=man["corpus"], n=n, d=int(X.shape[1]), metric=metric, C=a.C, gpu=torch.cuda.get_device_name(),
               allow_tf32=bool(torch.backends.cuda.matmul.allow_tf32), runs=[])
    # warm-up: compile, cuBLAS, both filter variants
    W = X[:20000].contiguous()
    for arm in ("tc", "dp4a"):
        K.knn_candidates_tc(W, a.C, metric, sym=True, dp4a=arm == "dp4a")
    B.knn_candidates(W, a.C, metric=metric); del W; torch.cuda.synchronize(); torch.cuda.empty_cache()
    sizes = [a.prefix, n] if a.prefix < n else [n]
    rng = np.random.default_rng(0)
    full_dp4a = True
    for m in sizes:
        Xs = X[:m] if m < n else X
        rows = torch.from_numpy(np.sort(rng.choice(m, min(a.sample, m), replace=False))).cuda()
        ids = {}
        for arm in a.arms:
            if m == n and arm == "dp4a" and not full_dp4a:
                res["runs"].append(dict(arm=arm, n=m, skipped="prefix time x (n/prefix)^2 > --max-dp4a-s"))
                continue
            r, idx = run_arm(arm, Xs, metric, a.C, breakdown=True)
            r.update(n=m, **recall(idx, Xs, rows, metric, a.C))
            ids[arm] = idx
            res["runs"].append(r)
            print(json.dumps({k: v for k, v in r.items() if k != "knn_stats"}), flush=True)
            if m < n and arm == "dp4a":
                est = r["stage1_s"] * (n / m) ** 2
                res["dp4a_full_estimate_s"] = est
                full_dp4a = est <= a.max_dp4a_s
        if "tc" in ids and "dp4a" in ids:
            same = (ids["tc"] == ids["dp4a"]).float().mean().item()
            res.setdefault("tc_vs_dp4a_identical_frac", {})[str(m)] = same
        del ids; torch.cuda.empty_cache()
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.with_suffix(".partial.json").write_text(json.dumps(res, indent=1))
    res["dp4a_at_full_n"] = full_dp4a
    write_json(a.out, **res)
    a.out.with_suffix(".partial.json").unlink(missing_ok=True)


if __name__ == "__main__":
    main()
