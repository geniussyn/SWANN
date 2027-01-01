"""Throughput of the 4-bit scorers on one synthetic clustered corpus, same graph and settings for all.

    python benchmarks/scoring.py --dims 1024 3072 --scoring mma fp8mma fp16mma dp4a

Compares the MMA types on a GPU (int8, FP8, FP16 Tensor Cores and __dp4a on CUDA cores). The scorers
return the same distances, so recall is the same and QPS is the comparison. The scorers are timed in turn
within every repeat, so drift hits all of them; the median and the range over the repeats are printed.
"""
import argparse
import time

import numpy as np
import torch

import swann


def corpus(n, d, nq, seed=0):
    g = torch.Generator(device="cuda").manual_seed(seed)
    cent = torch.randn((max(200, n // 500), d), device="cuda", generator=g)
    def draw(m):
        x = cent[torch.randint(0, len(cent), (m,), device="cuda", generator=g)]
        x = x + 0.8 * torch.randn((m, d), device="cuda", generator=g)
        return x / x.norm(dim=1, keepdim=True)
    return draw(n), draw(nq)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--n", type=int, default=100_000)
    ap.add_argument("--dims", type=int, nargs="+", default=[1024, 3072])
    ap.add_argument("--queries", type=int, default=10_000)
    ap.add_argument("--scoring", nargs="+", default=["mma", "fp8mma", "fp16mma", "dp4a"])
    ap.add_argument("--settings", nargs="+", default=["1,32", "4,16"], help="branches,queue")
    ap.add_argument("--repeats", type=int, default=15)
    a = ap.parse_args()
    print(torch.cuda.get_device_name(), torch.cuda.get_device_capability())
    print("d,branches,queue,scoring,recall,qps_median,qps_min,qps_max,vs_first")
    for d in a.dims:
        X, Q = corpus(a.n, d, a.queries)
        truth = torch.cat([torch.topk(q @ X.T, 10, dim=1).indices for q in Q.split(1000)]).cpu().numpy()
        index = swann.Index.build(X, metric="ip")
        del X
        for s in a.settings:
            V, L = map(int, s.split(","))
            t, rec = {m: [] for m in a.scoring}, {}
            for r in range(a.repeats + 1):                  # the first round warms up
                for m in a.scoring:
                    torch.cuda.synchronize()
                    t0 = time.perf_counter()
                    ids, _ = index.search(Q, k=10, branches=V, queue=L, scoring=m, numpy=False)
                    torch.cuda.synchronize()
                    if r:
                        t[m].append(len(Q) / (time.perf_counter() - t0))
                    else:
                        i = ids.cpu().numpy()
                        rec[m] = np.mean([len(set(x) & set(y)) / 10 for x, y in zip(i, truth)])
            base = np.median(t[a.scoring[0]])
            for m in a.scoring:
                q = np.median(t[m])
                print(f"{d},{V},{L},{m},{rec[m]:.4f},{q:.0f},{min(t[m]):.0f},{max(t[m]):.0f},{q / base:.3f}", flush=True)


if __name__ == "__main__":
    main()
