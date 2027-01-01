"""SIFT, GIST, GloVe and NYTimes as dataset directories.

  HDF5 (ann-benchmarks, http://ann-benchmarks.com):  --h5 sift-128-euclidean.hdf5
  fvecs (TEXMEX, http://corpus-texmex.irisa.fr):     --base gist_base.fvecs --query gist_query.fvecs

"angular" files are searched by inner product on L2-normalised vectors (zero-length
rows dropped: cosine does not define their neighbours; 7 NYTimes queries, 239
documents); "euclidean" ones by squared L2 at their own scale. The dimension is
zero-padded to a multiple of --pad (the 4-bit codes need d % 32 == 0; zeros change
no distance). The HDF5 test queries are split in halves by a fixed permutation
(seed 0) and the second half is the query set (Q_test; the first is Q_val); an
fvecs query file is used whole. Ground truth: benchmarks/groundtruth.py (fp64).

Examples:
  python benchmarks/ann_benchmarks.py --h5 sift-128-euclidean.hdf5   --out data/sift-128
  python benchmarks/ann_benchmarks.py --base gist_base.fvecs --query gist_query.fvecs --out data/gist-960
  python benchmarks/ann_benchmarks.py --h5 glove-100-angular.hdf5    --pad 128 --out data/glove-100
  python benchmarks/ann_benchmarks.py --h5 nytimes-256-angular.hdf5  --out data/nytimes-256
"""
import argparse
from pathlib import Path

import numpy as np

from groundtruth import write_gt, write_manifest


def read_fvecs(path):
    d = int(np.fromfile(path, dtype=np.int32, count=1)[0])
    return np.fromfile(path, dtype=np.float32).reshape(-1, d + 1)[:, 1:].copy()


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--h5", type=Path, help="ann-benchmarks HDF5 file")
    ap.add_argument("--base", type=Path, help="fvecs corpus")
    ap.add_argument("--query", type=Path, help="fvecs queries")
    ap.add_argument("--metric", choices=["ip", "l2"], help="default: angular -> ip, else l2")
    ap.add_argument("--pad", type=int, default=32, help="pad d to a multiple of this")
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()

    if a.h5:
        import h5py
        with h5py.File(a.h5, "r") as f:
            X = np.asarray(f["train"], dtype=np.float32)
            Q = np.asarray(f["test"], dtype=np.float32)
        src = a.h5.name
    else:
        X, Q = read_fvecs(a.base), read_fvecs(a.query)
        src = f"{a.base.name} {a.query.name}"
    metric = a.metric or ("ip" if "angular" in src else "l2")
    d0 = X.shape[1]
    pad = (-d0) % a.pad
    X = np.pad(X, ((0, 0), (0, pad))); Q = np.pad(Q, ((0, 0), (0, pad)))
    if metric == "ip":
        xn = np.linalg.norm(X, axis=1, keepdims=True); qn = np.linalg.norm(Q, axis=1, keepdims=True)
        kx, kq = xn[:, 0] > 1e-12, qn[:, 0] > 1e-12
        print(f"dropped {int((~kx).sum())} zero-length documents and {int((~kq).sum())} queries")
        X = X[kx] / xn[kx]; Q = Q[kq] / qn[kq]
    X = np.ascontiguousarray(X, dtype=np.float32); Q = np.ascontiguousarray(Q, dtype=np.float32)
    a.out.mkdir(parents=True, exist_ok=True)
    np.save(a.out / "X.npy", X)
    splits = {"test": Q}
    if a.h5:
        perm = np.random.default_rng(a.seed).permutation(len(Q)); h = len(Q) // 2
        splits = {"val": Q[np.sort(perm[:h])], "test": Q[np.sort(perm[h:])]}
    for split, Qs in splits.items():
        np.save(a.out / f"Q_{split}.npy", Qs)
        write_gt(a.out, split, Qs, X, a.k, metric == "ip")
    write_manifest(a.out, n=int(X.shape[0]), d=int(X.shape[1]), d_original=int(d0), k=a.k, seed=a.seed,
                   metric="ip_on_l2_normalised" if metric == "ip" else "sqeuclidean", source=src)
    print(f"{a.out}: X {X.shape}, Q_test {splits['test'].shape}, metric {metric}")


if __name__ == "__main__":
    main()
