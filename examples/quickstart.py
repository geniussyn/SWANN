"""Build an index over clustered random vectors and query it in all three formats.

Runs in a minute or two on any CUDA GPU from sm_70. Recall is measured against
exact search on the same vectors. Judge the library on your own embeddings:
synthetic data says little about real recall/throughput trade-offs.
"""
import time

import numpy as np
import torch

import swann

n, d, nq, k = 200_000, 512, 2_000, 10
rng = np.random.default_rng(0)
centres = rng.standard_normal((2_000, d), dtype=np.float32)
X = centres[rng.integers(0, len(centres), n)] + 1.0 * rng.standard_normal((n, d), dtype=np.float32)
Q = centres[rng.integers(0, len(centres), nq)] + 1.0 * rng.standard_normal((nq, d), dtype=np.float32)
X /= np.linalg.norm(X, axis=1, keepdims=True)
Q /= np.linalg.norm(Q, axis=1, keepdims=True)

Xg, Qg = torch.from_numpy(X).cuda(), torch.from_numpy(Q).cuda()
truth = torch.topk(Qg @ Xg.T, k, dim=1).indices.cpu().numpy()
recall = lambda ids: np.mean([len(set(a) & set(b)) / k for a, b in zip(ids, truth)])

print(f"building over {n:,} vectors of {d} dimensions")
t = time.perf_counter()
G = swann.build_graph(Xg, metric="ip")
print(f"graph built in {time.perf_counter() - t:.1f}s")

for storage in ["fp16", "fp32", "4bit"]:
    index = swann.Index(Xg, G, metric="ip", storage=storage)
    print(index)
    for V in [4, 8, 16, 32]:
        index.search(Q, k=k, branches=V)                     # warm-up (and build on first use)
        torch.cuda.synchronize(); t = time.perf_counter()
        ids, _ = index.search(Q, k=k, branches=V)
        torch.cuda.synchronize(); dt = time.perf_counter() - t
        print(f"  branches={V:3d}  recall@{k} {recall(ids):.4f}  {nq / dt:,.0f} QPS")
