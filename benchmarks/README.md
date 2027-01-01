# Benchmarks

`ann_benchmarks.py` turns a public dataset into a directory with `X.npy`, `Q_test.npy`, exact ground
truth (`gt_test_ids.npy`, computed in fp64) and `manifest.json`. `run.py` builds the index once and
writes recall and throughput for a grid of search settings.

```bash
pip install -e ".[benchmarks]"

# HDF5 files: ann-benchmarks.com; GIST fvecs: corpus-texmex.irisa.fr
python benchmarks/ann_benchmarks.py --h5 sift-128-euclidean.hdf5 --out data/sift-128
python benchmarks/ann_benchmarks.py --base gist_base.fvecs --query gist_query.fvecs --out data/gist-960
python benchmarks/ann_benchmarks.py --h5 nytimes-256-angular.hdf5 --out data/nytimes-256

python benchmarks/run.py --data data/gist-960 --out gist.csv
```

For your own embeddings, write `X.npy` and `Q_test.npy` (float32, L2-normalised for inner product) and a
`manifest.json` with `{"n": ..., "d": ..., "metric": "ip_on_l2_normalised"}` (or `"sqeuclidean"`), then run
`python benchmarks/groundtruth.py DIR`.

Pick settings from the points on the upper envelope of recall against throughput. Throughput depends on
the number of queries in a call: with few queries the GPU is not full, so compare methods at equal batch size.
