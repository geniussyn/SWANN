"""Build an index over clustered random vectors and search it.

Runs in about a minute on an sm_80+ GPU. Recall is measured against exact
search on the same vectors; synthetic data says little about real recall and
throughput, so judge the method on your own embeddings (bench/ reproduces the
paper's corpora).
"""
import time

import numpy as np
import torch

import swann

n, d, nq, k = 200_000, 512, 2_000, 10
rng = np.random.default_rng(0)
centres = rng.standard_normal((2_000, d), dtype=np.float32)
X = centres[rng.integers(0, len(centres), n)] + rng.standard_normal((n, d), dtype=np.float32)
Q = centres[rng.integers(0, len(centres), nq)] + rng.standard_normal((nq, d), dtype=np.float32)
X /= np.linalg.norm(X, axis=1, keepdims=True)
Q /= np.linalg.norm(Q, axis=1, keepdims=True)

Xg, Qg = torch.from_numpy(X).cuda(), torch.from_numpy(Q).cuda()
truth = torch.topk(Qg @ Xg.T, k, dim=1).indices.cpu().numpy()
recall = lambda ids: np.mean([len(set(a) & set(b)) / k for a, b in zip(ids, truth)])

t = time.perf_counter()
index = swann.Index.build(X, metric="ip")
print(f"{index} built in {time.perf_counter() - t:.1f} s")

for V in [1, 4, 8, 16]:
    index.search(Q, k=k, branches=V)                         # warm-up
    torch.cuda.synchronize(); t = time.perf_counter()
    ids, _ = index.search(Q, k=k, branches=V, queue=16, stop_eps=0.05)
    torch.cuda.synchronize(); dt = time.perf_counter() - t
    print(f"branches={V:3d}  recall@{k} {recall(ids):.4f}  {nq / dt:,.0f} QPS")
