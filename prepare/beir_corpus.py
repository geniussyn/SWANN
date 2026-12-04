"""A dataset directory from BEIR corpus and query embeddings (beir_texts.py + embed_*.py).

  X        the first --rows rows of the corpus embeddings minus 2,000 rows held out
           of the first 10^6 (seed 0), L2-normalised: n = rows - 2,000. The held-out
           rows are the same for every encoder and size, so the size series
           (--rows 1M < 2M < 5M < 6M) is nested; they are kept as Q_heldout.npy.
  Q_test   the BEIR evaluation queries, embedded by the same model (Qwen: with its
           query instruction), L2-normalised.
  --dim    keeps the first d coordinates of both and renormalises (Matryoshka
           truncation, the dimension study).
Ground truth: exact top-k by fp64 inner product (groundtruth.py).

The paper's embedding corpora (E = embeddings from embed_openai.py / embed_qwen.py):
  python prepare/beir_corpus.py --corpus E/msmarco_oai_corpus.npy --queries E/msmarco_oai_queries.npy --out data/msmarco-oai3072
  python prepare/beir_corpus.py --corpus E/msmarco_qwen_corpus.npy --queries E/msmarco_qwen_queries.npy --out data/msmarco-qwen4096
  (likewise nq-*, dbpedia-*)
  python prepare/beir_corpus.py --corpus E/msmarco_qwen_corpus.npy --queries E/msmarco_qwen_queries.npy --dim 256 --out data/msmarco-qwen256
  python prepare/beir_corpus.py --corpus E/msmarco_qwen_full.npy --queries E/msmarco_qwen_queries.npy --rows 2000000 --out data/msmarco-qwen4096-2M
"""
import argparse
from pathlib import Path

import numpy as np

from groundtruth import write_gt, write_manifest

HELD = 2000


class Rows:
    """Row-concatenation of several .npy files, read lazily (memmap)."""

    def __init__(self, paths):
        self.p = [np.load(p, mmap_mode="r") for p in paths]
        self.o = np.cumsum([0] + [len(x) for x in self.p])
        self.shape = (int(self.o[-1]), self.p[0].shape[1])

    def __getitem__(self, k):
        if isinstance(k, slice):
            a, b = k.start, min(k.stop, self.shape[0])
            return np.concatenate([x[max(a - o, 0):max(min(b - o, len(x)), 0)]
                                   for x, o in zip(self.p, self.o)])
        k = np.asarray(k)
        assert k.max() < len(self.p[0])
        return self.p[0][k]


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--corpus", nargs="+", required=True, help="corpus embeddings (.npy, row-concatenated)")
    ap.add_argument("--queries", required=True, help="query embeddings (.npy)")
    ap.add_argument("--rows", type=int, default=1_000_000)
    ap.add_argument("--dim", type=int, default=0, help="truncate to the first d coordinates (0 = all)")
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()

    C = Rows(a.corpus)
    N = min(a.rows, C.shape[0])
    d = a.dim or C.shape[1]
    held = np.sort(np.random.default_rng(0).choice(min(1_000_000, C.shape[0]), size=HELD, replace=False))
    keep = np.ones(N, bool); keep[held] = False

    def norm(A):
        A = np.array(A[:, :d], dtype=np.float32, order="C")
        return A / np.linalg.norm(A, axis=1, keepdims=True).clip(1e-12)

    a.out.mkdir(parents=True, exist_ok=True)
    X = np.lib.format.open_memmap(a.out / "X.npy.tmp", mode="w+", dtype=np.float32, shape=(int(keep.sum()), d))
    o = 0
    for s in range(0, N, 500_000):
        e = min(N, s + 500_000)
        blk = norm(C[s:e])[keep[s:e]]
        X[o:o + len(blk)] = blk
        o += len(blk)
    X.flush(); del X
    (a.out / "X.npy.tmp").rename(a.out / "X.npy")
    np.save(a.out / "Q_heldout.npy", norm(C[held]))
    Q = norm(np.load(a.queries))
    np.save(a.out / "Q_test.npy", Q)
    X = np.load(a.out / "X.npy", mmap_mode="r")
    write_gt(a.out, "test", Q, X, a.k, ip=True)
    write_manifest(a.out, n=int(X.shape[0]), d=int(d), d_original=int(C.shape[1]), k=a.k, seed=0,
                   metric="ip_on_l2_normalised", rows=int(N),
                   queries=f"{len(Q)} BEIR evaluation queries; {HELD} held-out corpus rows in Q_heldout.npy")
    print(f"{a.out}: n {X.shape[0]}, d {d}, {len(Q)} queries")


if __name__ == "__main__":
    main()
