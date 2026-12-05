"""cuVS IVF-RaBitQ with the fp32 corpus kept in host memory, for the size study.

Paper: Figure "scale" (IVF-RaBitQ line, MS MARCO-Qwen 1M..8.84M). Same index,
parameters, sweep, timing, tie-aware recall and output rows as `rabitq.py sweep`
/ `rabitq.py batch`; the only difference is the build input. The corpus stays
in (optionally page-locked) host memory and cuVS's host_matrix_view build
streams it to the device in batches of whole clusters, so the fp32 corpus never
has to be resident on the GPU. The ground truth (fp64 k-th score) is computed
over device-sized slices of the corpus. At 5M and above the search kernel may
need more shared memory than the GPU provides; such a failure is the paper's
"reaches only 2M" result.

Needs CUVS_HOME as rabitq.py (the site-packages directory of a cuVS 26.10
install); compiles csrc/cuvs_rabitq.cu (whose build() also accepts a host tensor).

usage:
  CUVS_HOME=<site-packages> python bench/baselines/rabitq_host.py --data $DATA/msmarco-qwen4096-2M \
      --out results/scale_rabitq_host_2M.json
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _util import Data, draws_for, make_batch, recall, write_json     # noqa: E402
from _cuvs_cpp import rabitq_ext as ext                                     # noqa: E402

MODE = {0: "LUT", 1: "Bitwise"}


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--lists", type=int, default=4096)
    ap.add_argument("--bits", type=int, nargs="+", default=[3, 5, 7])
    ap.add_argument("--probes", type=int, nargs="+",
                    default=[1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096])
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--pin", type=Path, default=None, help="settings JSON (rabitq.py batch format): batch mode")
    ap.add_argument("--batches", type=int, nargs="+", default=[1, 10, 100, 1000, 10000])
    ap.add_argument("--pin-host", action="store_true", help="page-lock the host corpus (faster streaming)")
    ap.add_argument("--subset", type=int, default=0, help="smoke test: first N rows and 200 queries")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    k = a.k
    ds = Data(a.data, nq=200 if a.subset else 0, subset=a.subset)
    Xc = np.ascontiguousarray(ds.Xc, dtype=np.float32)
    X = torch.from_numpy(Xc).pin_memory() if a.pin_host else torch.from_numpy(Xc)
    Q = torch.from_numpy(ds.Qc).cuda().contiguous()
    n, d, nq = ds.n, ds.d, ds.nq
    m = ext()
    kth = ds.kth(k) if a.pin is None else None
    pins = json.loads(a.pin.read_text()) if a.pin else None

    def model(bits, pr):
        scanned = pr * n / a.lists
        return (a.lists * d * 4 + scanned * (d * bits / 8 + 8) + d * d * 4,
                2.0 * a.lists * d + scanned * 2.0 * d + 2.0 * d * d)

    def timed(idx, Qs, pr, md):
        best = None
        for r in range(a.repeats + 1):
            torch.cuda.synchronize(); t0 = time.perf_counter()
            nb, _ = m.search(idx, Qs, k, pr, md)
            torch.cuda.synchronize(); dt = time.perf_counter() - t0
            if r:
                best = dt if best is None else min(best, dt)
        return best, nb

    rows = []
    for bits in a.bits:
        mine = None if pins is None else {kk: s for kk, s in pins.items() if s["bits"] == bits}
        if pins is not None and not mine:
            continue
        t = time.perf_counter(); idx = m.build(X, a.lists, bits, 20, ds.ip); torch.cuda.synchronize()
        build_s = time.perf_counter() - t
        print("bits", bits, "built", round(build_s, 1), "s", flush=True)
        if pins is None:
            for md in (0, 1):
                for pr in [p for p in a.probes if p <= a.lists]:
                    best, nb = timed(idx, Q, pr, md)
                    rec = recall(ds, nb.cpu().numpy(), kth, k)
                    b, f = model(bits, pr)
                    rows.append(dict(algo=f"IVF-RaBitQ ({MODE[md]})", bits=bits, mode=md, probes=pr,
                                     recall=rec, qps=nq / best, ms=best * 1e3,
                                     bytes_q=b, flop_q=f, build_s=build_s))
                    print(f"bits={bits} {MODE[md]:7s} probes={pr:5d} rec={rec:.4f} qps={nq / best:10.0f}", flush=True)
        else:
            for _, s in mine.items():
                for nbt in a.batches:
                    rng = np.random.default_rng(1); lat = []
                    for _ in range(draws_for(nbt)):
                        Qs = Q[torch.from_numpy(make_batch(nq, nbt, rng)).cuda()].contiguous()
                        lat.append(timed(idx, Qs, s["probes"], s["mode"])[0])
                    bt = sorted(lat)[len(lat) // 2]
                    b, f = model(bits, s["probes"])
                    rows.append(dict(system=s["algo"], target=s["target"], batch=nbt, bits=bits,
                                     probes=s["probes"], recall=s.get("recall", s.get("recall_tie")),
                                     latency_ms=bt * 1e3, qps=nbt / bt, bytes_q=b, flop_q=f))
                    print(f"{s['algo']} t={s['target']} b={nbt:6d} qps={nbt / bt:10.0f}", flush=True)
        del idx; torch.cuda.empty_cache()
    write_json(a.out, corpus=ds.name, method="IVF-RaBitQ (host build)", nq=nq, lists=a.lists, rows=rows)


if __name__ == "__main__":
    main()
