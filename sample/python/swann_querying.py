"""Load a saved SWANN index and search it with queries from a .npy file.

    python sample/python/swann_querying.py X.npy my_index Q.npy --k 10 --out ids.npy
"""
import argparse

import numpy as np

import swann

ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
ap.add_argument("vectors", help="the .npy file the index was built from")
ap.add_argument("index", help="directory written by swann_indexing.py")
ap.add_argument("queries", help="(nq, d) float32 .npy file")
ap.add_argument("--k", type=int, default=10)
ap.add_argument("--branches", type=int, default=8)
ap.add_argument("--queue", type=int, default=16)
ap.add_argument("--stop-eps", type=float, default=0.05)
ap.add_argument("--rerank", type=int, default=32)
ap.add_argument("--out", help="write the ids to this .npy file")
a = ap.parse_args()

index = swann.Index.load(a.index, np.load(a.vectors))
ids, dist = index.search(np.load(a.queries), k=a.k, branches=a.branches, queue=max(a.queue, a.k),
                         stop_eps=a.stop_eps, rerank=a.rerank)
print("ids of the first query:      ", ids[0])
print("distances of the first query:", dist[0])
if a.out:
    np.save(a.out, ids)
