"""cuVS NN-descent 128-NN candidate lists, input of build_candidates_ablation.py.

Paper: Section 6.3, "Candidates versus pruning" (NN-descent candidates through the same
stages 2--4). Runs in the cuVS environment (cuVS + CuPy, no torch needed):
nn_descent.build(IndexParams(metric, graph_degree=128, intermediate_graph_degree=192,
max_iterations=20)) on the fp32 corpus on the device. Writes the graph as int32 to --out
plus a JSON next to it with the build time (synchronised, excluding the host->device copy).
Rows are not sorted here: build_candidates_ablation.py recomputes exact distances and sorts.

usage: python bench/build_candidates_nnd.py --data $DATA/msmarco-oai3072 --out results/nnd128_msmarco-oai3072.npy
"""
import argparse, json, time
from pathlib import Path
import numpy as np
import cupy as cp
from cuvs.neighbors import nn_descent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--degree", type=int, default=128)
    ap.add_argument("--inter", type=int, default=192)
    ap.add_argument("--iters", type=int, default=20)
    ap.add_argument("--subset", type=int, default=0)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    man = json.loads((a.data / "manifest.json").read_text())
    ip = man["metric"].startswith("ip")
    n = a.subset or man["n"]
    Xc = np.ascontiguousarray(np.load(a.data / "X.npy", mmap_mode="r")[:n], dtype=np.float32)
    Xd = cp.asarray(Xc); cp.cuda.runtime.deviceSynchronize()
    p = nn_descent.IndexParams(metric="inner_product" if ip else "sqeuclidean", graph_degree=a.degree,
                               intermediate_graph_degree=a.inter, max_iterations=a.iters)
    # warm-up on a small slice (library init, kernel load)
    nn_descent.build(p, Xd[:20000]); cp.cuda.runtime.deviceSynchronize()
    t = time.perf_counter()
    idx = nn_descent.build(p, Xd)
    cp.cuda.runtime.deviceSynchronize(); bt = time.perf_counter() - t
    G = np.asarray(idx.graph)
    G = G.astype(np.int64)
    G[(G < 0) | (G >= n)] = -1
    a.out.parent.mkdir(parents=True, exist_ok=True)
    tmp = a.out.with_name(a.out.stem + ".tmp.npy")
    np.save(tmp, G.astype(np.int32)); tmp.rename(a.out)
    info = dict(corpus=man["corpus"], n=n, metric="inner_product" if ip else "sqeuclidean", graph_degree=a.degree,
                intermediate_graph_degree=a.inter, max_iterations=a.iters, build_s=bt,
                self_in_list=float((G == np.arange(n)[:, None]).any(1).mean()), file=str(a.out))
    a.out.with_suffix(".json").write_text(json.dumps(info, indent=1))
    print(json.dumps(info))


if __name__ == "__main__":
    main()
