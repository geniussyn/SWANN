"""cuVS IVF-RaBitQ (the library's C++ index, csrc/cuvs_rabitq.cu): 4096 lists, 3/5/7 bits
per dimension, LUT and Bitwise search modes.

  sweep     bits x mode x n_probes, the whole query set as one batch, best of
            --repeats after a warm-up; also modelled bytes and FLOP per query
            (centroid scan + probed lists at bits/8 bytes a dimension plus 8 bytes
            of factors a vector + the query rotation; a scanned code counts 2d FLOP).
            (Figure frontier, Figure scale, Figure mrl, Figure traffic, Table build.)
  batch     settings pinned per recall target (--pin), batch sizes 1..10^4. (Figure batch.)
  lowbatch  per-batch-size tuning with p50/p95/p99 (Table lowb); --k 100 for the
            recall@100 text.

Runs in the main environment (torch); the extension is compiled against the cuVS
wheels found under CUVS_HOME (see _cuvs_rabitq.py).

usage:
  CUVS_HOME=<site-packages> python rabitq.py sweep --data $DATA/<c> --out results/rabitq_<c>.json
  CUVS_HOME=... python rabitq.py batch --data $DATA/<c> --pin results/pins_rabitq_<c>.json --out results/bat_rabitq_<c>.json
  CUVS_HOME=... python rabitq.py lowbatch --data $DATA/<c> --targets 0.95 0.99 0.995 --batches 1 10 \\
      --lat-nq 2000 --out results/lowb_rabitq_<c>.json
  CUVS_HOME=... python rabitq.py lowbatch --data $DATA/<c> --k 100 --batches 1 --targets 0.95 0.99 \\
      --lat-nq 1000 --out results/k100_rabitq_<c>.json

pin file (batch): {name: {"bits": 7, "mode": 0, "probes": 64, "algo": "IVF-RaBitQ (LUT)",
                          "target": 0.95, "recall": ...}}
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _cuvs_rabitq import ext                                                 # noqa: E402
from _util import Data, draws_for, make_batch, recall, tune, write_json     # noqa: E402

MODE = {0: "LUT", 1: "Bitwise"}


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("mode", choices=["sweep", "batch", "lowbatch"])
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--lists", type=int, default=4096)
    ap.add_argument("--bits", type=int, nargs="+", default=[3, 5, 7])
    ap.add_argument("--probes", type=int, nargs="+", default=None,
                    help="default 1..4096 (sweep), 8..4096 (lowbatch)")
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--repeats", type=int, default=None, help="default 3 (sweep, batch), 5 (lowbatch)")
    ap.add_argument("--pin", type=Path, default=None)
    ap.add_argument("--batches", type=int, nargs="+", default=None, help="default 1..10^4 (batch), 1 10 (lowbatch)")
    ap.add_argument("--targets", type=float, nargs="+", default=[0.95, 0.99, 0.995])
    ap.add_argument("--lat-nq", type=int, default=2000)
    ap.add_argument("--finalists", type=int, default=3)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    probes = a.probes or ([1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096] if a.mode == "sweep"
                          else [8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096])
    probes = [p for p in probes if p <= a.lists]
    repeats = a.repeats or (5 if a.mode == "lowbatch" else 3)
    batches = a.batches or ([1, 10] if a.mode == "lowbatch" else [1, 10, 100, 1000, 10000])
    k = a.k
    ds = Data(a.data)
    n, d, nq = ds.n, ds.d, ds.nq
    X = torch.from_numpy(ds.X()).cuda().contiguous(); Q = torch.from_numpy(ds.Qc).cuda().contiguous()
    m = ext()
    kth = None if a.mode == "batch" else ds.kth(k)
    torch.cuda.empty_cache()
    pins = json.loads(a.pin.read_text()) if a.pin else None
    if a.mode == "batch" and pins is None:
        ap.error("batch needs --pin")

    def model(bits, pr):
        scanned = pr * n / a.lists
        return (a.lists * d * 4 + scanned * (d * bits / 8 + 8) + d * d * 4,
                2.0 * a.lists * d + scanned * 2.0 * d + 2.0 * d * d)

    def timed(idx, Qs, pr, md, reps):
        best = None
        for r in range(reps + 1):
            torch.cuda.synchronize(); t0 = time.perf_counter()
            nb, _ = m.search(idx, Qs, k, pr, md)
            torch.cuda.synchronize(); dt = time.perf_counter() - t0
            if r:
                best = dt if best is None else min(best, dt)
        return best, nb

    rows, table_all, builds = [], [], {}
    for bits in a.bits:
        mine = None if pins is None else {kk: s for kk, s in pins.items() if s["bits"] == bits}
        if pins is not None and not mine:
            continue
        t = time.perf_counter(); idx = m.build(X, a.lists, bits, 20, ds.ip); torch.cuda.synchronize()
        builds[bits] = build_s = time.perf_counter() - t
        print("bits", bits, "built", round(build_s, 1), "s", flush=True)
        if a.mode in ("sweep", "lowbatch"):
            table = []
            for md in (0, 1):
                for pr in probes:
                    best, nb = timed(idx, Q, pr, md, 3 if a.mode == "lowbatch" else repeats)
                    rec = recall(ds, nb.cpu().numpy(), kth, k)
                    b, f = model(bits, pr)
                    table.append(dict(algo=f"IVF-RaBitQ ({MODE[md]})", bits=bits, mode=md, probes=pr, recall=rec,
                                      qps=nq / best, ms=best * 1e3, bytes_q=b, flop_q=f, build_s=build_s))
                    print(f"bits={bits} {MODE[md]:7s} probes={pr:5d} rec={rec:.4f} qps={nq / best:10.0f}", flush=True)
            if a.mode == "sweep":
                rows += table
            else:
                table_all += table
                rows += tune(table, lambda s, idx=idx: (lambda Qs: m.search(idx, Qs, k, s["probes"], s["mode"])),
                             lambda qi: Q[torch.from_numpy(np.asarray(qi)).cuda()].contiguous(),
                             torch.cuda.synchronize, nq, batches, a.targets, finalists=a.finalists,
                             repeats=repeats, lat_nq=a.lat_nq, log=lambda s_: print(f"bits={bits}", s_, flush=True))
        else:
            for kk, s in mine.items():
                for nbt in batches:
                    rng = np.random.default_rng(1); lat = []
                    for _ in range(draws_for(nbt)):
                        Qs = Q[torch.from_numpy(make_batch(nq, nbt, rng)).cuda()].contiguous()
                        lat.append(timed(idx, Qs, s["probes"], s["mode"], repeats)[0])
                    bt = sorted(lat)[len(lat) // 2]
                    b, f = model(bits, s["probes"])
                    rows.append(dict(system=s["algo"], target=s["target"], batch=nbt, bits=bits, probes=s["probes"],
                                     mode=s["mode"], recall=s["recall"], latency_ms=bt * 1e3, qps=nbt / bt,
                                     bytes_q=b, flop_q=f))
                    print(f"{s['algo']} t={s['target']} b={nbt:6d} qps={nbt / bt:10.0f}", flush=True)
        del idx; torch.cuda.empty_cache()
    out = dict(corpus=ds.name, method=f"ivf-rabitq-{a.mode}", k=k, nq=nq, lists=a.lists, build_s=builds, rows=rows)
    if a.mode == "lowbatch":
        out["table"] = table_all          # rows of every bits value; the reader takes the fastest per (batch, target)
    write_json(a.out, **out)


if __name__ == "__main__":
    main()
