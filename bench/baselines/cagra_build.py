"""Build cuVS CAGRA's own graph (degree 64, intermediate degree 128, fp32 corpus on the GPU).

Writes <data>/G_cagra64.npy (the graph every CAGRA / CAGRA-VPQ / "SWANN on CAGRA's
graph" run searches) and <out> with the build times: --runs builds, the first one
cold (it includes cuVS's one-time initialisation), the paper reporting the median
of the warm ones (Table build, "CAGRA graph").

Runs in the cuVS environment (cuvs, pylibraft, numpy; no torch needed).

usage: python cagra_build.py --data $DATA/msmarco-oai3072 --runs 4 --out results/cagra_build_msmarco-oai3072.json
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
from cuvs.neighbors import cagra
from pylibraft.common import device_ndarray

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _util import Data, write_json                    # noqa: E402

try:
    from cuvs.common import Resources
except ImportError:
    from pylibraft.common import DeviceResources as Resources


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--degree", type=int, default=64)
    ap.add_argument("--intermediate", type=int, default=128)
    ap.add_argument("--runs", type=int, default=1, help="timed builds; the graph of the first is saved")
    ap.add_argument("--graph-name", default="G_cagra64.npy")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    ds = Data(a.data)
    res = Resources()
    Xd = device_ndarray(ds.X())
    times = []
    for r in range(a.runs):
        t = time.perf_counter()
        idx = cagra.build(cagra.IndexParams(metric=ds.cuvs_metric, graph_degree=a.degree,
                                            intermediate_graph_degree=a.intermediate), Xd, resources=res)
        res.sync(); times.append(time.perf_counter() - t)
        if r == 0:
            G = np.ascontiguousarray(idx.graph.copy_to_host().astype(np.int32))
            np.save(a.data / a.graph_name, G)
            print("saved", a.data / a.graph_name, G.shape, f"{times[0]:.1f} s", flush=True)
        del idx
    warm = times[1:] or times
    write_json(a.out, corpus=ds.name, method="cagra-build", metric=ds.cuvs_metric, degree=a.degree,
               intermediate=a.intermediate, graph=a.graph_name, runs_s=times, first_s=times[0],
               best_s=min(warm), median_s=float(np.median(warm)))


if __name__ == "__main__":
    main()
