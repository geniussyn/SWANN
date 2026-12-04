"""SWANN throughput and latency versus batch size, each setting pinned (Figure "batch",
SWANN curves; the FLOP per query of Figure "traffic").

Each pin (pick_settings.py: the fastest whole-set setting for a recall target) is run at batch
sizes 1 ... 10^4. A batch of b queries is drawn from the query set (with replacement past its
size); 16 / 8 / 4 / 2 / 1 batches are drawn for b = 1 / 10 / 100 / 1000 / larger, each timed as
the best of --repeats after a warm-up, and the median over batches is reported. The timer holds
seed selection, the query rotation, the search and the fp16 rerank, as in swann_sweep.py. Bytes
and FLOP per query count distance evaluations x stored bytes a vector (4-bit: d/2 + 4) plus the
rerank (depth x 2d bytes, 2d FLOP each) and the pool scan (P x d x 4 bytes, 2Pd FLOP).

usage: python bench/swann_batch.py --data $DATA/msmarco-oai3072 --graph G_swann.npy \
           --pin results/pins_swann_msmarco-oai3072.json --out results/batch_swann_msmarco-oai3072.json
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from common import Dataset, write_json
from swann_sweep import Searcher


def draws_for(nb):
    return 16 if nb <= 1 else 8 if nb <= 10 else 4 if nb <= 100 else 2 if nb <= 1000 else 1


def make_batch(n, nb, rng):
    idx = rng.choice(n, size=min(nb, n), replace=False)
    if nb > n:
        idx = np.concatenate([idx, rng.choice(n, size=nb - n, replace=True)])
    return idx


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--graph", default="G_swann.npy")
    ap.add_argument("--pin", type=Path, required=True, help="pins JSON from pick_settings.py")
    ap.add_argument("--P", type=int, default=4096)
    ap.add_argument("--batches", type=int, nargs="+", default=[1, 10, 100, 1000, 10000])
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    k = 10
    ds = Dataset(a.data)
    pins = json.loads(a.pin.read_text())
    searchers = {}
    rows = []
    for name, s in pins.items():
        fmt = s.get("prec", "4bit")
        scoring = s.get("scoring", "mma") if fmt == "4bit" else "float"
        key = (fmt, scoring)
        if key not in searchers:
            searchers.clear(); torch.cuda.empty_cache()
            searchers[key] = Searcher(ds, a.graph, fmt, scoring, a.P, k)
        sr = searchers[key]
        d, nq = sr.d, sr.nq
        depth = s.get("depth", 0)

        def call(Qs):
            return sr.run(Qs, s["V"], s["L"], s["eps"], s["B"], depth)

        vb = {"fp32": 4 * d, "fp16": 2 * d, "4bit": d / 2 + 4}[fmt]
        for nb in a.batches:
            rng = np.random.default_rng(1)
            lat = []
            de = 0.0
            cnt = 0
            try:
                for _ in range(draws_for(nb)):
                    Qs = sr.Q[torch.from_numpy(make_batch(nq, nb, rng)).cuda()].contiguous()
                    best = None
                    for r in range(a.repeats + 1):
                        torch.cuda.synchronize(); t0 = time.perf_counter()
                        ids, st = call(Qs)
                        torch.cuda.synchronize()
                        dt = time.perf_counter() - t0
                        if r:
                            best = dt if best is None else min(best, dt)
                        if r == a.repeats:
                            de += float(st.dist_evals.sum().item())
                            cnt += nb
                        del ids, st
                    lat.append(best)
            except torch.OutOfMemoryError:
                torch.cuda.empty_cache()
                print(name, nb, "OOM")
                continue
            bt = sorted(lat)[len(lat) // 2]
            dq = de / cnt
            bq = dq * vb + a.P * d * 4 + (depth * 2 * d if fmt == "4bit" else 0)
            fq = 2.0 * d * dq + 2.0 * a.P * d + (2.0 * d * depth if fmt == "4bit" else 0)
            rows.append(dict(system=name.split("|")[0], prec=fmt, scoring=scoring, target=s["target"],
                             batch=nb, V=s["V"], L=s["L"], eps=s["eps"], depth=depth,
                             recall_tie=s["recall_tie"], latency_ms=bt * 1e3, qps=nb / bt,
                             dist_per_q=dq, bytes_q=bq, flop_q=fq))
            print(f"{name:22s} t={s['target']} b={nb:6d} qps={nb / bt:10.0f} lat={bt * 1e3:8.3f} ms", flush=True)
            torch.cuda.empty_cache()
    write_json(a.out, corpus=ds.name, graph=a.graph, rows=rows)


if __name__ == "__main__":
    main()
