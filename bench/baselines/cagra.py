"""cuVS CAGRA search on a given graph: CAGRA on its own graph, and the tuned GPiPNN graph
searched with the CAGRA kernel. fp32 or fp16 (--fp16) vectors and queries.

  sweep     Pareto sweep: algo (single_cta, multi_cta) x itopk_size x search_width,
            the whole query set as one batch, best of --repeats after a warm-up.
            (Figure frontier, Figure scale, Figure mrl, Table attr row 1, and the
            "graph and seeds" comparisons.)
  batch     settings pinned per recall target (--pin), throughput and latency at
            batch sizes 1..10^4, the median of several drawn batches each best of
            --repeats. (Figure batch.)
  lowbatch  every setting's recall on the whole set, then for each batch size and
            target the qualifying settings probed and the fastest timed in full
            (p50/p95/p99). --k 100 is the recall@100 run. (Table lowb, the k = 100 text.)

Runs in the cuVS environment (cuvs 26.10, cupy, numpy). Recall is the tie-aware
recall@k of bench/common.py (rows: `recall`, `qps`, ...).

usage:
  python cagra.py sweep --data $DATA/<c> --graph G_cagra64.npy --fp16 --out results/cagra16_<c>_G_cagra64.json
  python cagra.py sweep --data $DATA/<c> --graph G_gpipnn_1.2_r4.npy --fp16 --out results/cagra16_<c>_G_gpipnn_1.2_r4.json
  python cagra.py batch --data $DATA/<c> --pin results/pins_cagra_<c>.json --out results/bat_cagra_<c>.json
  python cagra.py lowbatch --data $DATA/<c> --fp16 --batches 1 10 --targets 0.95 0.99 0.995 --lat-nq 2000 \\
      --out results/lowb_cagra16_<c>.json
  python cagra.py lowbatch --data $DATA/<c> --fp16 --k 100 --itopk 128 160 192 256 320 384 512 --width 1 2 4 8 16 32 \\
      --team 0 --batches 1 --lat-nq 1000 --out results/k100_cagra16_<c>.json

pin file (batch): {name: {"graph": "G_cagra64.npy", "algo": ..., "itopk": ..., "width": ...,
                          "fp16": true, "target": 0.95, "recall": ...}}
"""
import argparse
import itertools
import json
import sys
import time
from pathlib import Path

import numpy as np
import cupy as cp
from cuvs.neighbors import cagra
from pylibraft.common import device_ndarray

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _util import Data, draws_for, full_rows, make_batch, recall, tune, write_json   # noqa: E402


def sync():
    cp.cuda.runtime.deviceSynchronize()


def device_corpus(ds, fp16):
    """The corpus on the GPU; a large fp16 corpus is filled in slices without a host copy."""
    if fp16 and ds.Xc.nbytes > 40e9:
        Xd = cp.empty(ds.Xc.shape, dtype=cp.float16)
        for s in range(0, ds.n, 250_000):
            Xd[s:s + 250_000] = cp.asarray(np.asarray(ds.Xc[s:s + 250_000], dtype=np.float16))
        return Xd
    return device_ndarray(ds.X(np.float16 if fp16 else np.float32))


def sweep(a, ds):
    kth = ds.kth(a.k)
    Q = ds.Qc.astype(np.float16) if a.fp16 else ds.Qc
    Xd = device_corpus(ds, a.fp16); Qd = device_ndarray(Q)
    Gd = device_ndarray(full_rows(np.load(a.data / a.graph)))    # from_graph does not copy: keep it alive
    idx = cagra.from_graph(Gd, Xd, metric=ds.cuvs_metric)
    rows = []
    for algo in a.algo:
        for it in a.itopk:
            for w in a.width:
                try:
                    sp = cagra.SearchParams(itopk_size=it, search_width=w, algo=algo)
                    best = None
                    for r in range(a.repeats + 1):
                        sync(); t0 = time.perf_counter()
                        _, nb = cagra.search(sp, idx, Qd, a.k)
                        sync(); dt = time.perf_counter() - t0
                        if r:
                            best = dt if best is None else min(best, dt)
                except Exception as e:                       # settings cuVS refuses
                    print("refused", algo, it, w, type(e).__name__, str(e)[:80], flush=True)
                    continue
                ids = cp.asarray(nb).get().astype(np.int64)
                rows.append(dict(algo=algo, itopk=it, width=w, recall=recall(ds, ids, kth, a.k),
                                 qps=ds.nq / best, ms=best * 1e3))
                print(f"{algo:10s} itopk={it:4d} w={w} rec={rows[-1]['recall']:.4f} qps={rows[-1]['qps']:10.0f}",
                      flush=True)
    write_json(a.out, corpus=ds.name, method="cagra", graph=a.graph, metric=ds.cuvs_metric, fp16=a.fp16,
               k=a.k, nq=ds.nq, rows=rows)


def batch(a, ds):
    rows = []
    for name, s in json.loads(a.pin.read_text()).items():
        X = ds.X(np.float16 if s["fp16"] else np.float32)
        Q = ds.Qc.astype(np.float16) if s["fp16"] else ds.Qc
        Xd = device_ndarray(X); Gd = device_ndarray(full_rows(np.load(a.data / s["graph"])))
        idx = cagra.from_graph(Gd, Xd, metric=ds.cuvs_metric)
        sp = cagra.SearchParams(itopk_size=s["itopk"], search_width=s["width"], algo=s["algo"])
        for nb in a.batches:
            rng = np.random.default_rng(1); lat = []
            for _ in range(draws_for(nb)):
                Qd = device_ndarray(np.ascontiguousarray(Q[make_batch(ds.nq, nb, rng)]))
                best = None
                for r in range(a.repeats + 1):
                    sync(); t0 = time.perf_counter()
                    cagra.search(sp, idx, Qd, 10); sync()
                    dt = time.perf_counter() - t0
                    if r:
                        best = dt if best is None else min(best, dt)
                lat.append(best)
            bt = sorted(lat)[len(lat) // 2]
            rows.append(dict(system=name, target=s["target"], batch=nb, recall=s.get("recall", s.get("recall_tie")),
                             algo=s["algo"], itopk=s["itopk"], width=s["width"], graph=s["graph"], fp16=s["fp16"],
                             latency_ms=bt * 1e3, qps=nb / bt))
            print(f"{name:16s} t={s['target']} b={nb:6d} qps={nb / bt:10.0f}", flush=True)
        del idx, Gd, Xd
    write_json(a.out, corpus=ds.name, method="cagra-batch", rows=rows)


def lowbatch(a, ds):
    kth = ds.kth(a.k)
    Q = ds.Qc.astype(np.float16) if a.fp16 else ds.Qc
    Xd = device_ndarray(ds.X(np.float16 if a.fp16 else np.float32))
    Gd = device_ndarray(full_rows(np.load(a.data / a.graph)))
    idx = cagra.from_graph(Gd, Xd, metric=ds.cuvs_metric)
    Qd_all = device_ndarray(np.ascontiguousarray(Q))

    def params(s):
        return cagra.SearchParams(itopk_size=s["itopk"], search_width=s["width"], algo=s["algo"],
                                  team_size=s["team"], max_iterations=s["maxit"])

    table = []
    for algo, it, w, tm, mi in itertools.product(a.algo, a.itopk, a.width, a.team, a.maxit):
        if (algo == "single_cta" and tm != 0) or it < a.k:
            continue
        s = dict(algo=algo, itopk=it, width=w, team=tm, maxit=mi)
        try:
            sp = params(s)
            _, nb = cagra.search(sp, idx, Qd_all, a.k)
            ids = cp.asarray(nb).get().astype(np.int64)
            best = None
            for _ in range(3):
                sync(); t0 = time.perf_counter()
                cagra.search(sp, idx, Qd_all, a.k); sync()
                dt = time.perf_counter() - t0; best = dt if best is None else min(best, dt)
        except Exception as e:
            print("refused", s, type(e).__name__, str(e)[:60], flush=True)
            continue
        table.append(dict(s, recall=recall(ds, ids, kth, a.k), qps=ds.nq / best))
    print("table", len(table), flush=True)
    rows = tune(table, lambda s: (lambda Qd, sp=params(s): cagra.search(sp, idx, Qd, a.k)),
                lambda qi: device_ndarray(np.ascontiguousarray(Q[qi])), sync, ds.nq, a.batches, a.targets,
                finalists=a.finalists, repeats=a.repeats, lat_nq=a.lat_nq, group=lambda s: s["algo"],
                log=lambda m: print(m, flush=True))
    write_json(a.out, corpus=ds.name, method="cagra-lowbatch", graph=a.graph, fp16=a.fp16, k=a.k, nq=ds.nq,
               table=table, rows=rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="mode", required=True)
    for m in ("sweep", "batch", "lowbatch"):
        p = sub.add_parser(m)
        p.add_argument("--data", type=Path, required=True)
        p.add_argument("--out", type=Path, required=True)
        if m != "batch":
            p.add_argument("--graph", default="G_cagra64.npy")
            p.add_argument("--fp16", action="store_true", help="fp16 vectors and queries")
            p.add_argument("--k", type=int, default=10)
            p.add_argument("--algo", nargs="+", default=["single_cta", "multi_cta"])
    s = sub.choices["sweep"]
    s.add_argument("--itopk", type=int, nargs="+", default=[16, 32, 64, 96, 128, 192, 256, 384, 512, 768, 1024])
    s.add_argument("--width", type=int, nargs="+", default=[1, 2, 4, 8])
    s.add_argument("--repeats", type=int, default=3)
    b = sub.choices["batch"]
    b.add_argument("--pin", type=Path, required=True)
    b.add_argument("--batches", type=int, nargs="+", default=[1, 10, 100, 1000, 10000])
    b.add_argument("--repeats", type=int, default=5)
    lb = sub.choices["lowbatch"]
    lb.add_argument("--itopk", type=int, nargs="+", default=[16, 32, 64, 128, 256, 512])
    lb.add_argument("--width", type=int, nargs="+", default=[1, 2, 4, 8, 16, 32, 64])
    lb.add_argument("--team", type=int, nargs="+", default=[0, 8, 16, 32], help="team_size (0 = auto)")
    lb.add_argument("--maxit", type=int, nargs="+", default=[0], help="max_iterations (0 = auto)")
    lb.add_argument("--batches", type=int, nargs="+", default=[1, 10, 100, 1000, 10000])
    lb.add_argument("--targets", type=float, nargs="+", default=[0.95, 0.99])
    lb.add_argument("--lat-nq", type=int, default=1000)
    lb.add_argument("--finalists", type=int, default=3)
    lb.add_argument("--repeats", type=int, default=5)
    a = ap.parse_args()
    ds = Data(a.data)
    {"sweep": sweep, "batch": batch, "lowbatch": lowbatch}[a.mode](a, ds)


if __name__ == "__main__":
    main()
