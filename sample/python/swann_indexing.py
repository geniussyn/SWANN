"""Build a SWANN index over vectors in a .npy file and save it.

    python sample/python/swann_indexing.py X.npy my_index --metric ip
"""
import argparse
import time

import numpy as np

import swann

ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
ap.add_argument("vectors", help="(n, d) float32 .npy file")
ap.add_argument("index", help="directory to write")
ap.add_argument("--metric", choices=["ip", "l2"], default="ip")
a = ap.parse_args()

X = np.load(a.vectors)
t = time.perf_counter()
index = swann.Index.build(X, metric=a.metric)
print(f"{index} built in {time.perf_counter() - t:.1f} s (the first run also compiles the CUDA sources)")
index.save(a.index)
