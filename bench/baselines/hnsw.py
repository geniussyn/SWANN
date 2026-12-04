"""hnswlib on the CPU (M 32, efConstruction 200): built on every core, searched on
--threads host threads (32 in the paper), the whole query set per call, best of
--repeats after a warm-up, tie-aware recall@10. (Section "Graph and seeds": SWANN
against hnswlib on 32 CPU threads.)

The built index is cached as <cache>/hnsw_<corpus>_M<M>_efc<efc>.bin (default: the
dataset directory). Main environment (hnswlib, numpy; torch only if the k-th score
cache is absent and no CuPy is installed).

usage: python hnsw.py --data $DATA/<c> --threads 32 --out results/hnsw32_<c>.json
"""
import argparse
import os
import sys
import time
from pathlib import Path

import hnswlib
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _util import Data, recall, write_json     # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--M", type=int, default=32)
    ap.add_argument("--efc", type=int, default=200)
    ap.add_argument("--efs", type=int, nargs="+",
                    default=[10, 16, 24, 32, 48, 64, 96, 128, 192, 256, 384, 512, 768, 1024])
    ap.add_argument("--threads", type=int, default=32)
    ap.add_argument("--repeats", type=int, default=2)
    ap.add_argument("--cache", type=Path, default=None, help="directory for the built index (default: --data)")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    ds = Data(a.data)
    kth = ds.kth(10)
    Xc = ds.X()
    cache = (a.cache or a.data) / f"hnsw_{ds.name}_M{a.M}_efc{a.efc}.bin"
    idx = hnswlib.Index(space="ip" if ds.ip else "l2", dim=ds.d)
    t = time.perf_counter()
    if cache.exists():
        idx.load_index(str(cache), max_elements=ds.n)
        build_s = None
    else:
        idx.init_index(max_elements=ds.n, ef_construction=a.efc, M=a.M)
        idx.set_num_threads(os.cpu_count()); idx.add_items(Xc, np.arange(ds.n))
        build_s = time.perf_counter() - t
        idx.save_index(str(cache))
    print("hnsw ready", round(time.perf_counter() - t, 1), "s", flush=True)
    idx.set_num_threads(a.threads)
    rows = []
    for ef in a.efs:
        idx.set_ef(max(ef, 10)); best = None
        for r in range(a.repeats + 1):
            t0 = time.perf_counter(); lab, _ = idx.knn_query(ds.Qc, k=10, num_threads=a.threads)
            dt = time.perf_counter() - t0
            if r:
                best = dt if best is None else min(best, dt)
        rows.append(dict(algo="HNSW (CPU)", ef=ef, recall=recall(ds, lab.astype(np.int64), kth, 10),
                         qps=ds.nq / best, ms=best * 1e3, threads=a.threads))
        print(f"ef={ef:5d} rec={rows[-1]['recall']:.4f} qps={rows[-1]['qps']:9.0f}", flush=True)
    write_json(a.out, corpus=ds.name, method="hnswlib", M=a.M, efc=a.efc, build_s=build_s, nq=ds.nq, rows=rows)


if __name__ == "__main__":
    main()
