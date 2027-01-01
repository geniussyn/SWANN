"""Exact ground truth for a dataset directory, and the shared writer of the prepare scripts.

The top-k is exact in fp64: fp32 scores on the GPU (TF32 off) select k + 64
candidates per query, which are rescored in fp64 and sorted. Writes
gt_<split>_ids.npy (int32, nq x k) and gt_<split>_sim.npy (fp64 inner product
for "ip" corpora, fp64 squared L2 distance for "l2").

usage: python benchmarks/groundtruth.py DIR [--queries Q_test.npy] [--split test] [--k 10]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch


@torch.no_grad()
def exact_topk(Q: np.ndarray, X: np.ndarray, k: int = 10, ip: bool = True, n: int | None = None,
               extra: int = 64, rows: int = 250_000, qchunk: int = 4096):
    """(ids int32 [nq, k], fp64 sim/dist [nq, k]) over X[:n] (X may be a memmap)."""
    torch.backends.cuda.matmul.allow_tf32 = False
    n = X.shape[0] if n is None else n
    kk = min(k + extra, n)
    Qg = torch.from_numpy(np.ascontiguousarray(Q, dtype=np.float32)).cuda()
    bs = torch.full((len(Q), kk), -float("inf"), device="cuda")
    bi = torch.zeros((len(Q), kk), dtype=torch.long, device="cuda")
    for s in range(0, n, rows):
        Xb = torch.from_numpy(np.ascontiguousarray(X[s:min(s + rows, n)], dtype=np.float32)).cuda()
        xn = None if ip else (Xb * Xb).sum(1)[None]
        for q0 in range(0, len(Q), qchunk):
            q = Qg[q0:q0 + qchunk]
            sc = q @ Xb.T if ip else 2 * (q @ Xb.T) - xn          # larger = nearer
            v, i = torch.topk(sc, min(kk, sc.shape[1]), dim=1)
            v = torch.cat([bs[q0:q0 + qchunk], v], 1); i = torch.cat([bi[q0:q0 + qchunk], i + s], 1)
            v, o = torch.topk(v, kk, dim=1)
            bs[q0:q0 + qchunk], bi[q0:q0 + qchunk] = v, torch.gather(i, 1, o)
        del Xb
    cand = bi.cpu().numpy()
    ids = np.empty((len(Q), k), dtype=np.int32)
    val = np.empty((len(Q), k), dtype=np.float64)
    for q0 in range(0, len(Q), 64):
        c = cand[q0:q0 + 64]
        u, pos = np.unique(c, return_inverse=True)          # sorted ids: sequential memmap reads
        xs = np.asarray(X[u], dtype=np.float64)[pos.reshape(c.shape)]
        q = np.asarray(Q[q0:q0 + 64], dtype=np.float64)[:, None, :]
        f = (q * xs).sum(-1) if ip else -((q - xs) ** 2).sum(-1)
        o = np.argsort(-f, axis=1, kind="stable")[:, :k]
        ids[q0:q0 + 64] = np.take_along_axis(c, o, 1)
        fv = np.take_along_axis(f, o, 1)
        val[q0:q0 + 64] = fv if ip else -fv
    return ids, val


def write_gt(out: Path, split: str, Q, X, k: int, ip: bool, n: int | None = None):
    ids, val = exact_topk(Q, X, k, ip, n)
    np.save(out / f"gt_{split}_ids.npy", ids)
    np.save(out / f"gt_{split}_sim.npy", val)
    print(f"  gt_{split}: {ids.shape}", flush=True)


def write_manifest(out: Path, **fields):
    fields.setdefault("corpus", out.name)
    (out / "manifest.json").write_text(json.dumps(fields, indent=2))


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("dir", type=Path)
    ap.add_argument("--queries", default="Q_test.npy")
    ap.add_argument("--split", default="test")
    ap.add_argument("--k", type=int, default=10)
    a = ap.parse_args()
    man = json.loads((a.dir / "manifest.json").read_text())
    X = np.load(a.dir / "X.npy", mmap_mode="r")
    write_gt(a.dir, a.split, np.load(a.dir / a.queries), X, a.k, man["metric"].startswith("ip"), int(man["n"]))


if __name__ == "__main__":
    main()
