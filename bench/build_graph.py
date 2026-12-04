"""Build SWANN's graph (swann.build.build_graph, degree 64) for one dataset.

Paper: Table "Build time" (SWANN graph row: end-to-end build time and peak GPU memory),
Fig. "build" (per-stage times: candidates, prune, reverse, hub), and the build times of the
size study (Section 6.7: 1M--6M vectors of MS MARCO-Qwen; above about 40 GB of fp32 the
corpus is held in fp16, and at 5M--6M the row-chunked filter is used: --force-fp16 --no-sym).

Writes <data>/G_swann.npy (never overwrites an existing file; atomic rename) and a JSON with
per-stage build times, the candidate-stage statistics (re-filtered rows, exact fallbacks),
peak GPU memory (torch allocator: allocated and reserved, total and excluding the resident
corpus), the input dtype, and graph sanity statistics.

Timing excludes the host->device copy (reported separately as load_s). A warm-up build on a
small slice compiles the extension and initialises cuBLAS first, so stage times are steady.
An out-of-memory error is recorded in the JSON ("status": "oom"); an fp32 build that runs out
of memory is retried with the corpus in fp16, then with the row-chunked filter.

usage: python bench/build_graph.py --data $DATA/msmarco-oai3072 --out results/build_msmarco-oai3072.json
"""
import argparse, json, os, sys, time, traceback
from pathlib import Path
import numpy as np
import torch

from swann import build as B
from common import write_json


def to_gpu(path, dtype, n, chunk=262144):
    X = np.load(path, mmap_mode="r")[:n]
    n, d = X.shape
    out = torch.empty((n, d), dtype=dtype, device="cuda")
    for s in range(0, n, chunk):
        out[s:s + chunk] = torch.from_numpy(np.ascontiguousarray(X[s:s + chunk])).cuda().to(dtype)
    return out


def is_oom(e):
    return isinstance(e, torch.cuda.OutOfMemoryError) or "out of memory" in str(e).lower()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--graph", default="G_swann.npy")
    ap.add_argument("--degree", type=int, default=64)
    ap.add_argument("--fp32-max-gb", type=float, default=40.0)
    ap.add_argument("--force-fp16", action="store_true")
    ap.add_argument("--no-sym", action="store_true", help="row-chunked candidate filter (less memory)")
    a = ap.parse_args()
    gpath = a.data / a.graph
    if gpath.exists():
        print(f"{gpath} exists; not overwriting"); return
    man = json.loads((a.data / "manifest.json").read_text())
    metric = "ip" if man["metric"].startswith("ip") else "l2"
    Xm = np.load(a.data / "X.npy", mmap_mode="r")[:man["n"]]   # nested scale sets link a larger X
    n, d = Xm.shape
    dtype = torch.float16 if (a.force_fp16 or n * d * 4 / 1e9 > a.fp32_max_gb) else torch.float32
    rec = dict(corpus=man.get("corpus", a.data.name), n=n, d=d, metric=metric, degree=a.degree,
               input_dtype=str(dtype).replace("torch.", ""), gpu=torch.cuda.get_device_name(),
               sym=not a.no_sym)
    try:
        # warm-up: compile/load the build extension and init cuBLAS on a small slice
        W = torch.from_numpy(np.ascontiguousarray(Xm[:20000])).cuda().to(dtype)
        B.build_graph(W, metric=metric, degree=a.degree)
        del W; torch.cuda.synchronize(); torch.cuda.empty_cache()
        t = time.perf_counter()
        X = to_gpu(a.data / "X.npy", dtype, n)
        torch.cuda.synchronize(); rec["load_s"] = time.perf_counter() - t
        data_b = X.numel() * X.element_size()
        torch.cuda.reset_peak_memory_stats()
        base_alloc = torch.cuda.memory_allocated()
        T = {}
        t0 = time.perf_counter()
        G = B.build_graph(X, metric=metric, degree=a.degree, timings=T, sym=not a.no_sym)
        torch.cuda.synchronize(); wall = time.perf_counter() - t0
        rec.update(status="ok", build_wall_s=wall, timings=T,
                   peak_alloc_gib=torch.cuda.max_memory_allocated() / 2**30,
                   peak_reserved_gib=torch.cuda.max_memory_reserved() / 2**30,
                   data_gib=data_b / 2**30,
                   peak_alloc_excl_data_gib=(torch.cuda.max_memory_allocated() - data_b) / 2**30,
                   resident_before_gib=base_alloc / 2**30)
        del X; torch.cuda.empty_cache()
        Gc = G.cpu().numpy(); del G
        # sanity: ids in range, no self loops, -1 only trailing, in-degree
        valid = Gc >= 0
        assert Gc.max() < n and Gc.min() >= -1
        selfl = int((Gc == np.arange(n)[:, None]).sum())
        trailing = bool((np.diff(valid.astype(np.int8), axis=1) <= 0).all())
        indeg = np.bincount(Gc[valid].ravel(), minlength=n)
        rec["graph"] = dict(mean_outdeg=float(valid.sum(1).mean()), min_outdeg=int(valid.sum(1).min()),
                            self_loops=selfl, pad_trailing=trailing, max_indeg=int(indeg.max()),
                            zero_indeg=int((indeg == 0).sum()))
        tmp = gpath.with_name(gpath.stem + ".tmp.npy")
        np.save(tmp, Gc); os.replace(tmp, gpath)
        rec["graph_file"] = str(gpath)
    except torch.cuda.OutOfMemoryError as e:
        rec.update(status="oom", error=str(e).splitlines()[0],
                   peak_alloc_gib=torch.cuda.max_memory_allocated() / 2**30)
    except RuntimeError as e:
        if "out of memory" in str(e).lower():
            rec.update(status="oom", error=str(e).splitlines()[0],
                       peak_alloc_gib=torch.cuda.max_memory_allocated() / 2**30)
        else:
            rec.update(status="error", error=traceback.format_exc()[-2000:])
    if rec["status"] == "oom" and dtype == torch.float32 and not a.force_fp16:
        print("fp32 build OOM; retrying with the corpus in fp16", flush=True)
        torch.cuda.empty_cache()
        os.execv(sys.executable, [sys.executable] + sys.argv + ["--force-fp16"])
    if rec["status"] == "oom" and not a.no_sym:
        print("sym build OOM; retrying with the row-chunked filter", flush=True)
        torch.cuda.empty_cache()
        os.execv(sys.executable, [sys.executable] + sys.argv + ["--no-sym"])
    print(json.dumps(rec, indent=1))
    write_json(a.out, **rec)


if __name__ == "__main__":
    main()
