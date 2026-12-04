"""cuVS IVF-FLAT and IVF-PQ (without and with refinement), 4096 lists.

  sweep   --probes x refinement factor, the whole query set as one batch, best of
          --repeats after a warm-up. Also records modelled bytes and FLOP per query
          (cuVS has no counters): a probed list is scanned whole (fp32 vectors for
          FLAT, one byte per PQ subspace for PQ), every query scans the centroids,
          and refinement re-reads k * mult fp32 vectors.
  batch   settings pinned per recall target (--pin {key: row of the sweep, plus
          "target"}), batch sizes 1..10^4.

IVF-FLAT and IVF-PQ are measured on every corpus but never the fastest other
method, so the paper does not plot them (Section "Baselines"). IVF-RaBitQ is
rabitq.py. Runs in the cuVS environment (cuvs 26.10, cupy, numpy).

usage: python ivf.py sweep --data $DATA/<c> --out results/ivf_<c>.json
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import cupy as cp
from pylibraft.common import device_ndarray
from cuvs.neighbors import ivf_flat, ivf_pq, refine as cuvs_refine

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _util import Data, draws_for, make_batch, recall, write_json     # noqa: E402

K = 10


def sync():
    cp.cuda.runtime.deviceSynchronize()


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("mode", choices=["sweep", "batch"])
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--lists", type=int, default=4096)
    ap.add_argument("--probes", type=int, nargs="+",
                    default=[1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096])
    ap.add_argument("--refine", type=float, nargs="+", default=[2.0, 4.0, 8.0])
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--pin", type=Path, default=None, help="batch mode: {key: setting}")
    ap.add_argument("--batches", type=int, nargs="+", default=[1, 10, 100, 1000, 10000])
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    ds = Data(a.data)
    metric = ds.cuvs_metric
    n, d, nq = ds.n, ds.d, ds.nq
    Xd = device_ndarray(ds.X())
    pq_dim = d // 4
    per_list = n / a.lists
    kth = ds.kth(K) if a.mode == "sweep" else None

    def model(arm, pr, mult):
        scanned = pr * per_list
        b = a.lists * d * 4 + scanned * (d * 4 if arm == "ivf_flat" else pq_dim)
        f = 2.0 * a.lists * d + scanned * (2.0 * d if arm == "ivf_flat" else pq_dim)
        if arm == "ivf_pq":
            f += 2.0 * d * 256                       # per-query LUT: 256 codes x d
        if mult:
            b += K * mult * d * 4; f += 2.0 * K * mult * d
        return b, f

    def run(arm, idx, pr, mult, Qd):
        kk = K if mult == 0 else int(K * mult)
        if arm == "ivf_flat":
            _, i = ivf_flat.search(ivf_flat.SearchParams(n_probes=pr), idx, Qd, kk)
        else:
            _, i = ivf_pq.search(ivf_pq.SearchParams(n_probes=pr), idx, Qd, kk)
        if mult:
            _, i = cuvs_refine(Xd, Qd, i, K, metric=metric)
        return i

    pins = json.loads(a.pin.read_text()) if a.pin else None
    if a.mode == "batch" and pins is None:
        ap.error("batch needs --pin")
    rows = []
    for arm in ("ivf_flat", "ivf_pq"):
        mine = None
        if pins is not None:
            mine = {key: s for key, s in pins.items() if s["arm"] == arm}
            if not mine:
                continue
        t = time.perf_counter()
        if arm == "ivf_flat":
            idx = ivf_flat.build(ivf_flat.IndexParams(n_lists=a.lists, metric=metric), Xd)
        else:
            idx = ivf_pq.build(ivf_pq.IndexParams(n_lists=a.lists, metric=metric, pq_bits=8, pq_dim=pq_dim), Xd)
        sync(); build_s = time.perf_counter() - t
        print(arm, "built", round(build_s, 1), "s", flush=True)
        if pins is None:
            Qd = device_ndarray(ds.Qc)
            for pr in [p for p in a.probes if p <= a.lists]:
                for mult in ([0.0] if arm == "ivf_flat" else [0.0] + a.refine):
                    label = "IVF-FLAT" if arm == "ivf_flat" else \
                            ("IVF-PQ (wo/ref)" if mult == 0 else "IVF-PQ (w/ref)")
                    best = None
                    for r in range(a.repeats + 1):
                        sync(); t0 = time.perf_counter()
                        i = run(arm, idx, pr, mult, Qd); sync()
                        dt = time.perf_counter() - t0
                        if r:
                            best = dt if best is None else min(best, dt)
                    ids = cp.asarray(i).get()[:, :K].astype(np.int64)
                    b, f = model(arm, pr, mult)
                    rows.append(dict(key=f"{arm}_{pr}_{mult:g}", arm=arm, algo=label, probes=pr, refine=mult,
                                     recall=recall(ds, ids, kth, K), qps=nq / best, ms=best * 1e3,
                                     bytes_q=b, flop_q=f, build_s=build_s))
                    print(f"{label:16s} probes={pr:5d} x{mult:g} rec={rows[-1]['recall']:.4f} "
                          f"qps={nq / best:10.0f}", flush=True)
        else:
            for key, s in mine.items():
                for nb in a.batches:
                    rng = np.random.default_rng(1); lat = []
                    for _ in range(draws_for(nb)):
                        Qd = device_ndarray(np.ascontiguousarray(ds.Qc[make_batch(nq, nb, rng)]))
                        best = None
                        for r in range(a.repeats + 1):
                            sync(); t0 = time.perf_counter()
                            run(arm, idx, s["probes"], s["refine"], Qd); sync()
                            dt = time.perf_counter() - t0
                            if r:
                                best = dt if best is None else min(best, dt)
                        lat.append(best)
                    bt = sorted(lat)[len(lat) // 2]
                    b, f = model(arm, s["probes"], s["refine"])
                    rows.append(dict(system=s["algo"], target=s["target"], batch=nb, probes=s["probes"],
                                     refine=s["refine"], recall=s["recall"], latency_ms=bt * 1e3, qps=nb / bt,
                                     bytes_q=b, flop_q=f))
                    print(f"{s['algo']:16s} t={s['target']} b={nb:6d} qps={nb / bt:10.0f}", flush=True)
        del idx
    write_json(a.out, corpus=ds.name, method="ivf", nq=nq, lists=a.lists, rows=rows)


if __name__ == "__main__":
    main()
