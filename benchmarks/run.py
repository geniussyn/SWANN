"""Recall@k and throughput of SWANN on one dataset directory, over a grid of search settings.

    python benchmarks/run.py --data data/gist-960 --out gist.csv

The dataset directory comes from ann_benchmarks.py: X.npy, Q_test.npy, gt_test_ids.npy and
manifest.json. The graph is built once and kept there as swann_index/. Every setting searches
the whole query set in one call; the time is the best of --repeats after one warm-up and
includes seed selection, the query rotation, the search and the rerank. Recall accepts ties:
an id counts when its exact distance is no larger than the k-th true one.
"""
import argparse
import csv
import itertools
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

import swann


def exact_dist(X, Q, ids, ip):
    x = np.asarray(X[np.clip(ids, 0, None).ravel()], dtype=np.float64).reshape(ids.shape + (-1,))
    q = Q.astype(np.float64)[:, None, :]
    d = 1.0 - (q * x).sum(-1) if ip else ((q - x) ** 2).sum(-1)
    d[ids < 0] = np.inf
    return d


def in_chunks(X, Q, ids, ip, step=512):
    return np.concatenate([exact_dist(X, Q[s:s + step], ids[s:s + step], ip) for s in range(0, len(Q), step)])


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--branches", type=int, nargs="+", default=[1, 2, 4, 8, 16, 32, 64, 128])
    ap.add_argument("--queue", type=int, nargs="+", default=[10, 16, 32, 64])
    ap.add_argument("--stop-eps", type=float, nargs="+", default=[0.05])
    ap.add_argument("--rerank", type=int, nargs="+", default=[32, 128])
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--out", type=Path, help="CSV file (default: standard output)")
    a = ap.parse_args()

    ip = json.loads((a.data / "manifest.json").read_text())["metric"].startswith("ip")
    X = np.load(a.data / "X.npy", mmap_mode="r")
    Q = np.load(a.data / "Q_test.npy").astype(np.float32)
    gt = np.load(a.data / "gt_test_ids.npy")[:, :a.k]
    kth = in_chunks(X, Q, gt, ip).max(1)
    kth += 1e-9 + 1e-7 * np.abs(kth)

    saved = a.data / "swann_index"
    if (saved / "index.json").exists():
        index = swann.Index.load(saved, np.asarray(X))
    else:
        t = time.perf_counter()
        index = swann.Index.build(np.asarray(X), metric="ip" if ip else "l2")
        print(f"built in {time.perf_counter() - t:.1f} s", file=sys.stderr)
        index.save(saved)

    Qg = torch.from_numpy(Q).cuda()
    out = open(a.out, "w", newline="") if a.out else sys.stdout
    w = csv.writer(out)
    w.writerow(["branches", "queue", "stop_eps", "rerank", "recall", "qps"])
    for V, L, eps, depth in itertools.product(a.branches, a.queue, a.stop_eps, a.rerank):
        if L < a.k:
            continue
        best = float("inf")
        for r in range(a.repeats + 1):                       # the first run is the warm-up
            torch.cuda.synchronize(); t = time.perf_counter()
            ids, _ = index.search(Qg, k=a.k, branches=V, queue=L, stop_eps=eps, rerank=depth, numpy=False)
            torch.cuda.synchronize()
            if r:
                best = min(best, time.perf_counter() - t)
        recall = float((in_chunks(X, Q, ids.cpu().numpy(), ip) <= kth[:, None]).mean())
        w.writerow([V, L, eps, depth, f"{recall:.4f}", f"{len(Q) / best:.0f}"]); out.flush()


if __name__ == "__main__":
    main()
