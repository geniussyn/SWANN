"""Stage 1 of the graph build (filtered GEMM) by code format: time, and recall@C of the candidates.

    python benchmarks/candidates.py X.npy --metric ip --modes int8 fp8 --extra 32 64

Recall is measured on --rows random rows against exact fp32 distances. `filter` is the shortlist stage
(thresholds, GEMM, selection, repair), `total` adds the quantisation and the exact rescoring. Each time is the
median of --repeat runs after one warm-up.
"""
import argparse
import statistics
import time

import numpy as np
import torch

from swann import filtered_gemm as K


def truth(X, rows, C, metric):
    """Exact fp32 distance of each row's C-th neighbour, and the C ids."""
    ids = []
    for r in rows.split(256):
        A = X[r].float(); best = None
        for c in range(0, X.shape[0], 65536):
            B = X[c:c + 65536].float()
            d = 1 - A @ B.T if metric == "ip" else (A ** 2).sum(1)[:, None] - 2 * A @ B.T + (B ** 2).sum(1)[None]
            d[r[:, None] == torch.arange(c, c + B.shape[0], device=X.device)[None]] = float("inf")
            v, i = torch.topk(d, C, dim=1, largest=False); i += c
            if best is not None:
                v, o = torch.topk(torch.cat([best[0], v], 1), C, dim=1, largest=False)
                i = torch.gather(torch.cat([best[1], i], 1), 1, o)
            best = (v, i)
        ids.append(best[1])
    return torch.cat(ids)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("x"); ap.add_argument("--metric", default="ip"); ap.add_argument("--C", type=int, default=128)
    ap.add_argument("--modes", nargs="+", default=["int8", "fp8", "dp4a"])
    ap.add_argument("--extra", nargs="+", type=int, help="shortlist lengths beyond C (default: each mode's own)")
    ap.add_argument("--rows", type=int, default=2000); ap.add_argument("--repeat", type=int, default=3)
    a = ap.parse_args()
    X = torch.from_numpy(np.load(a.x)).cuda()
    if a.metric == "ip":
        X = X / X.norm(dim=1, keepdim=True)
    X = X.contiguous()
    rows = torch.randperm(X.shape[0], device="cuda", generator=torch.Generator("cuda").manual_seed(0))[:a.rows]
    T = truth(X, rows, a.C, a.metric)
    print("mode,extra,total_s,filter_s,recall,survivors_per_row,repaired,gemm_fallback")
    own = dict(K.EXTRA)
    inner = K.shortlist

    def clocked(*args, **kw):
        torch.cuda.synchronize(); t = time.perf_counter()
        r = inner(*args, **kw)
        torch.cuda.synchronize(); clocked.t = time.perf_counter() - t
        return r
    K.shortlist = clocked
    for m in a.modes:
        fmt = "int8" if m == "dp4a" else m
        for ex in a.extra or [own[fmt]]:
            K.EXTRA[fmt] = ex
            tot, fil = [], []
            for _ in range(a.repeat + 1):
                s = {}; torch.cuda.synchronize(); t = time.perf_counter()
                idx, _d = K.knn_candidates_tc(X, a.C, a.metric, mode=fmt, dp4a=m == "dp4a", stats=s)
                torch.cuda.synchronize(); tot.append(time.perf_counter() - t); fil.append(clocked.t)
            g = idx[rows].long()
            rec = (g[:, :, None] == T[:, None, :]).any(2).float().mean().item()
            print(f"{m},{ex},{statistics.median(tot[1:]):.3f},{statistics.median(fil[1:]):.3f},{rec:.6f},"
                  f"{s['mean_count']:.0f},{s['nbad']},{s['nfallback']}", flush=True)
            del idx, _d, g
        K.EXTRA[fmt] = own[fmt]


if __name__ == "__main__":
    main()
