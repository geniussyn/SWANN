"""SWANN latency with V, L and eps tuned separately for each batch size (Table "lowb", SWANN rows;
the batch-1/10 comparison of SynQ, dp4a and the 4-bit CUDA-core variant via --scoring; the
per-batch-size tuning of Section "Latency and Batch Size" against one block per query; batch-1
latency at k = 100 via --k).

For a batch size Q the V range is built around the fill point V_fill = ceil(C / Q), where C is
the number of thread blocks the GPU holds at once for this kernel configuration (queried from
the CUDA runtime, or --C): V in {1, V_fill/4, V_fill/2, V_fill, 2 V_fill} plus the whole-set grid
--Vgrid. First every setting's recall is measured once on the whole query set (recall does not
depend on batching: all sharing is per query). V = 1 is the one-block-per-query baseline (queue
widths --single-L, budget 4096, no early stop). Then, per batch size and target, the qualifying
settings are probed on a few batches and the --finalists fastest are timed in full:
  Q = 1        every query alone, --lat-nq queries (the set cycled if smaller); p50 / p95 / p99
  Q = 10, 100  the query set in consecutive batches; per-batch latency
  Q >= 1000    batches drawn at random (with replacement past the set size)
Each batch is the best of --repeats after a warm-up. The timer holds seed selection, rotation,
search and rerank. Rows record the setting, the fill V * Q / C, and the best V = 1 setting.
--claim selects the claim mode of the branches; run once per mode, the `table` of each run is
the candidate grid of bench/table4/swann_tune.py (Table 3). --claim share / none and --no-bound
give the coordination variants of Table "coord" (bench/coordination.py tunes them).

usage: python bench/swann_lowbatch.py --data $DATA/msmarco-oai3072 --graph G_swann.npy \
           --L 10 12 16 32 64 --targets 0.95 0.99 --batches 1 10 --lat-nq 2000 --out results/lowb.json
"""
import argparse
import ctypes
import math
import re
import subprocess
import time
from pathlib import Path

import numpy as np
import torch

from common import Dataset, write_json
from swann import engine as E
from swann_sweep import Searcher


# ----------------------------------------------------------------- resident blocks
def _cudart():
    for line in open("/proc/self/maps"):
        if "libcudart" in line:
            return ctypes.CDLL(line.split()[-1])
    raise RuntimeError("libcudart not loaded")


def _stubs(so):
    """Host stubs of the extension's kernels, by demangled name: {(kernel, team, type): address}."""
    txt = subprocess.run(["nm", "-D", "--defined-only", so], capture_output=True, text=True).stdout
    mang = [ln.split()[-1] for ln in txt.splitlines() if ln.split() and "kernel" in ln.split()[-1]]
    dem = subprocess.run(["c++filt"], input="\n".join(mang), capture_output=True, text=True).stdout.splitlines()
    lib = ctypes.CDLL(so)
    out = {}
    for m, d in zip(mang, dem):
        mm = re.match(r"void (\w+)<(\d+), ([\w_]+)>", d)
        if mm:
            out[(mm.group(1), int(mm.group(2)), mm.group(3))] = ctypes.cast(getattr(lib, m), ctypes.c_void_p).value
    return out


def resident_blocks(sr, L):
    """SMs x blocks/SM of the traversal kernel this searcher launches, from
    cudaOccupancyMaxActiveBlocksPerMultiprocessor with the launch's dynamic shared memory."""
    def nsort(x, maxd=128):
        n = 2
        while n < x and n < maxd:
            n <<= 1
        return n
    D = sr.G.shape[1]
    d = sr.dl if sr.fmt == "4bit" else sr.d
    if sr.fmt == "4bit":
        team = E.auto_team(d, torch.uint8)
        shm = d * 2 + L * 20 + nsort(D) * 9 * 2
        if sr.scoring != "float":
            u4 = 4 * ((d >> 3) + 16) * 4
            u8 = 3 * ((d >> 2) + 8) * 4
            key, shm = ("advance_tc_kernel", team, "nib4"), shm + 16 + nsort(D) * 16 + max(u4, u8)
        else:
            key = ("advance_kernel", team, "nib4")
    else:
        dt = torch.float16 if sr.fmt == "fp16" else torch.float32
        key = ("advance_kernel", E.auto_team(d, dt), "__half" if sr.fmt == "fp16" else "float")
        shm = d * 4 + L * 20 + nsort(D) * 18
    stubs = _stubs(E.ext().__file__)
    n = ctypes.c_int(0)
    err = _cudart().cudaOccupancyMaxActiveBlocksPerMultiprocessor(
        ctypes.byref(n), ctypes.c_void_p(stubs[key]), ctypes.c_int(128), ctypes.c_size_t(shm))
    if err:
        raise RuntimeError(f"cudaOccupancyMaxActiveBlocksPerMultiprocessor: error {err}")
    return n.value * torch.cuda.get_device_properties(0).multi_processor_count


# ----------------------------------------------------------------- timing
def whole(sr, V, L, eps, B, depth, repeats=1):
    """Whole query set, best of `repeats` after a warm-up; halves the chunk on OOM."""
    cq = sr.chunk(V, B, wide=True)
    while True:
        try:
            best = None
            for rep in range(repeats + 1):
                outs, de, t = [], 0.0, 0.0
                for s in range(0, sr.nq, cq):
                    Qs = sr.Q[s:s + cq]
                    torch.cuda.synchronize(); t0 = time.perf_counter()
                    ids, st = sr.run(Qs, V, L, eps, B, depth)
                    torch.cuda.synchronize(); t += time.perf_counter() - t0
                    if rep == repeats:
                        outs.append(ids.cpu().numpy())
                        de += float(st.dist_evals.sum().item())
                    del st, ids
                if rep and (best is None or t < best):
                    best = t
            E.reset_cache_workspace(); torch.cuda.empty_cache()
            got = np.concatenate(outs)
            return dict(recall_tie=float(sr.per_query_recall(got).mean()), qps_total=sr.nq / best,
                        dist_per_q=de / sr.nq)
        except torch.OutOfMemoryError:
            if cq == 1:
                raise
        E.reset_cache_workspace()
        import gc
        gc.collect(); torch.cuda.empty_cache()
        cq = max(1, cq // 2)


def latency(sr, qidx, V, L, eps, B, depth, batch=1, repeats=3):
    """Per-batch latency (ms) over consecutive batches of the given query indices, best of
    `repeats` per batch after a warm-up on the first batch."""
    out = []
    b0 = torch.from_numpy(np.asarray(qidx[:batch])).cuda()
    for _ in range(2):
        ids, st = sr.run(sr.Q[b0], V, L, eps, B, depth)
        del ids, st
    for s in range(0, len(qidx) - batch + 1, batch):
        Qs = sr.Q[torch.from_numpy(np.asarray(qidx[s:s + batch])).cuda()].contiguous()
        best = None
        for _ in range(repeats):
            torch.cuda.synchronize(); t0 = time.perf_counter()
            ids, st = sr.run(Qs, V, L, eps, B, depth)
            torch.cuda.synchronize(); t = time.perf_counter() - t0
            del ids, st
            best = t if best is None or t < best else best
        out.append(best * 1e3)
    E.reset_cache_workspace(); torch.cuda.empty_cache()
    return np.array(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--graph", default="G_swann.npy")
    ap.add_argument("--format", default="4bit", choices=["4bit", "fp16", "fp32"])
    ap.add_argument("--scoring", default="mma", choices=["mma", "dp4a", "float"])
    ap.add_argument("--claim", default="evaluation", choices=list(E.COORDINATION))
    ap.add_argument("--no-bound", action="store_true", help="shared bound tau off (ablation)")
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--batches", type=int, nargs="+", default=[1, 10, 100, 1000, 10000])
    ap.add_argument("--L", type=int, nargs="+", default=[10, 12, 16, 32, 64])
    ap.add_argument("--single-L", type=int, nargs="+", default=[16, 32, 64, 128, 256, 512],
                    help="queue widths of the V = 1 baseline (budget 4096, no early stop)")
    ap.add_argument("--B", type=int, nargs="+", default=[64], help="expansion budgets for V > 1")
    ap.add_argument("--eps", type=float, nargs="+", default=[0, 0.01, 0.02, 0.05, 0.1, 0.2, -1])
    ap.add_argument("--Vgrid", type=int, nargs="+", default=[2, 4, 8, 16, 32, 64, 128])
    ap.add_argument("--depth", type=int, nargs="+", default=[32], help="4-bit rerank depths")
    ap.add_argument("--targets", type=float, nargs="+", default=[0.95, 0.99])
    ap.add_argument("--P", type=int, default=4096)
    ap.add_argument("--C", type=int, default=0, help="resident thread blocks (0: ask the CUDA runtime)")
    ap.add_argument("--lat-nq", type=int, default=1000)
    ap.add_argument("--finalists", type=int, default=3)
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    if min(a.L) < a.k:
        raise SystemExit("every L must be >= k")
    ds = Dataset(a.data)
    sr = Searcher(ds, a.graph, a.format, a.scoring, a.P, a.k, claim=a.claim, bound=not a.no_bound)
    depths = a.depth if a.format == "4bit" else [0]
    Ls = sorted(set(a.L) | set(a.single_L))
    C = {}
    for L in Ls:
        try:
            C[L] = a.C or resident_blocks(sr, L)
        except (RuntimeError, KeyError, OSError) as e:
            raise SystemExit(f"could not query the occupancy ({e}); pass --C") from None

    def vset(Q, L):
        vf = math.ceil(C[L] / Q)
        vs = {1} | {max(1, min(a.P, v)) for v in (vf // 4, vf // 2, vf, 2 * vf)} | set(a.Vgrid)
        return sorted(v for v in vs if v <= a.P)

    # 1. recall (and whole-set throughput) of every setting any batch size will consider
    allv = sorted(set().union(*[vset(Q, L) for Q in a.batches for L in a.L]))
    table = []
    for dp in depths:
        for L in Ls:
            for V in allv:
                if V > 1 and L not in a.L:
                    continue
                for B in (a.B if V > 1 else [4096]):
                    for eps in (a.eps if V > 1 else [-1.0]):
                        try:
                            w = whole(sr, V, L, eps, B, dp)
                        except RuntimeError as e:          # shared memory / state size refusals
                            print("skip", V, L, eps, str(e)[:80])
                            torch.cuda.empty_cache()
                            continue
                        table.append(dict(V=V, L=L, eps=eps, B=B, depth=dp, recall_tie=w["recall_tie"],
                                          dist_per_q=w["dist_per_q"], qps_whole=w["qps_total"]))
    print("recall table", len(table), flush=True)

    rng = np.random.default_rng(1)

    def qidx_for(Q, full):
        if Q == 1:
            return np.resize(np.arange(sr.nq), max(a.lat_nq, 1) if full else 64)
        if Q <= 100:
            nb = sr.nq // Q if full else max(1, min(8, sr.nq // Q))
            return np.resize(np.arange(sr.nq), nb * Q)
        nb = (8 if Q <= 1000 else 3) if full else 1
        return np.concatenate([rng.choice(sr.nq, Q, replace=Q > sr.nq) for _ in range(nb)])

    def lat(Q, s, full):
        return latency(sr, qidx_for(Q, full), s["V"], s["L"], s["eps"], s["B"], s["depth"],
                       batch=Q, repeats=a.repeats if full else 2)

    rows = []
    for Q in a.batches:
        for T in a.targets:
            cands = [s for s in table if s["recall_tie"] >= T and (s["V"] == 1 or s["V"] in vset(Q, s["L"]))]
            if not cands:
                continue
            probe = []
            for s in cands:
                try:
                    probe.append((float(np.median(lat(Q, s, False))), s))
                except RuntimeError as e:
                    print("refused", Q, s, str(e)[:60])
                    torch.cuda.empty_cache()
            probe.sort(key=lambda x: x[0])
            fin = [s for _, s in probe[:a.finalists]]
            v1 = [s for _, s in probe if s["V"] == 1][:1]
            for role, ss in (("best", fin), ("V1", v1)):
                for s in ss:
                    ms = lat(Q, s, True)
                    r = dict(batch=Q, target=T, role=role, **s, C=C[s["L"]], fill=s["V"] * Q / C[s["L"]],
                             lat_mean_ms=float(ms.mean()), lat_p50_ms=float(np.median(ms)),
                             lat_p95_ms=float(np.percentile(ms, 95)), lat_p99_ms=float(np.percentile(ms, 99)),
                             n_batches=len(ms), per_query_ms_mean=float((ms / Q).mean()),
                             qps=float(Q / (np.median(ms) / 1e3)))
                    rows.append(r)
                    print(f"Q={Q:5d} T={T} {role:4s} V={s['V']:4d} L={s['L']:3d} eps={s['eps']:5.2f} "
                          f"fill={r['fill']:.2f} p50={r['lat_p50_ms']:.3f} p95={r['lat_p95_ms']:.3f} "
                          f"rec={s['recall_tie']:.4f}", flush=True)
    write_json(a.out, corpus=ds.name, graph=a.graph, format=a.format, scoring=a.scoring, claim=a.claim,
               bound=not a.no_bound,
               k=a.k, P=a.P, nq=sr.nq, C=C, table=table, rows=rows)


if __name__ == "__main__":
    main()
