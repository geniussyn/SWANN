<div align="center">

# SWANN

<p>
  <img alt="Python 3.10+" src="https://img.shields.io/badge/python-3.10%2B-3776AB.svg?logo=python&amp;logoColor=white">
  <img alt="PyTorch 2.4+" src="https://img.shields.io/badge/pytorch-2.4%2B-EE4C2C.svg?logo=pytorch&amp;logoColor=white">
  <img alt="CUDA 12.x" src="https://img.shields.io/badge/cuda-12.x-76B900.svg?logo=nvidia&amp;logoColor=white">
</p>

</div>

**Fragmentation-aware graph vector search on GPUs. Official implementation for Python and CUDA.**

SWANN builds a graph index on the GPU and searches it at high recall. The true neighbors of a query can lie in
several separate regions of the graph. SWANN reduces this fragmentation when it builds the graph and explores
the remaining regions in parallel.

## Why SWANN

- **High recall on fragmented queries.** Each query is searched from several entry points at once, and the
  branches share their progress.
- **Tensor cores throughout.** Graph construction and search both compute distances with integer matrix
  multiplication.
- **Ready to use.** Build, search, save and load from Python, with inner product and L2.

## Components

| Component | What it does | Source |
| --- | --- | --- |
| **Filtered GEMM** | Finds nearly exact neighbor candidates: a tensor-core filter with per-node thresholds, then exact rescoring. | [`filtered_gemm.py`](python_bindings/filtered_gemm.py), [`filtered_gemm.cu`](src/build/filtered_gemm.cu) |
| **Graph construction** | Prunes for diverse edges, adds reverse edges and caps the in-degree. | [`build.py`](python_bindings/build.py), [`build_prune.cu`](src/build/build_prune.cu) |
| **Seed selection** | Picks one entry point per branch from a fixed random pool. | [`seed_selection.py`](python_bindings/seed_selection.py) |
| **Multi-entry search** | Runs the branches of a query in parallel. They claim nodes atomically and share a stopping bound. | [`multi_entry_search.cuh`](include/swann/search/multi_entry_search.cuh), [`node_claims.cuh`](include/swann/search/node_claims.cuh) |
| **SynQ** | Scores the 4-bit codes of a node's neighbors as a matrix product on INT8 tensor cores. | [`synq.cuh`](include/swann/search/synq.cuh) |

See the [architecture](docs/architecture.md) for how they fit together.

## Quick start

### Install

SWANN needs an NVIDIA GPU with compute capability 8.0 or newer (A100, H100, RTX 30 series and later), the CUDA
12.x toolkit with `nvcc`, Python 3.10+ and PyTorch 2.4+.

```bash
git clone https://github.com/geniussyn/SWANN.git
cd SWANN
pip install -e .
python -m swann.compile    # optional: compile the CUDA sources now instead of on first use
```

### Build and search

This example uses synthetic data, so no download is needed. It shows the API, not performance.

```python
import numpy as np
import swann

rng = np.random.default_rng(42)
data = rng.standard_normal((100_000, 256)).astype(np.float32)
queries = rng.standard_normal((1_000, 256)).astype(np.float32)

index = swann.Index.build(data, metric="ip")    # "ip" or "l2"
ids, distances = index.search(queries, k=10, branches=8, queue=16)
print(ids.shape, distances.shape)               # (1000, 10) (1000, 10)

index.save("my_index")                          # the vectors are not saved
index = swann.Index.load("my_index", data)
```

With `"ip"`, vectors are L2-normalized and the distance is `1 - <q, x>`. With `"l2"`, it is the squared L2
distance. Smaller is closer in both cases.

### Tune recall and throughput

| Setting | Default | Effect of a larger value |
| --- | --- | --- |
| `branches` | 8 | More entry points per query. |
| `queue` | 16 | More candidates kept by each branch; at least `k`. |
| `rerank` | 32 | More candidates rescored with FP16 vectors. |
| `stop_eps` | 0.05 | Branches stop later. |

Larger values raise recall and cost throughput. The best number of branches depends on the batch size and the
data, so measure it on your own queries. The [API reference](docs/api.md) lists every setting.

### Examples

- [`quickstart.py`](sample/python/quickstart.py): build, search and measure recall on synthetic data.
- [`swann_indexing.py`](sample/python/swann_indexing.py): build an index from a `.npy` file and save it.
- [`swann_querying.py`](sample/python/swann_querying.py): load a saved index and search it.

## Benchmarks

The [benchmark scripts](benchmarks/README.md) prepare public datasets or your own embeddings, compute exact
ground truth, and measure recall and throughput over a grid of settings.

## Documentation

- [Python API](docs/api.md): calls, search settings and limits.
- [Architecture](docs/architecture.md): source layout, graph construction and search.
- [Benchmarks](benchmarks/README.md): datasets and measurements.

## Contributing

Read the [contribution guide](.github/CONTRIBUTING.md) for setup and tests. Report bugs and request features
through [GitHub Issues](https://github.com/geniussyn/SWANN/issues/new/choose).

## Authors

SWANN is developed at Seoul National University by [Sieun Kim](https://github.com/geniussyn), [Jihyo Jang](https://github.com/jihyo-j),
Jaehwi Min and Sang-Won Lee.

## Citation

```bibtex
@misc{swann,
  title        = {{SWANN}: Fragmentation-Aware {GPU} Graph {ANNS} for High Recall},
  author       = {Kim, Sieun and Jang, Jihyo and Min, Jaehwi and Lee, Sang-Won},
  howpublished = {\url{https://github.com/geniussyn/SWANN}}
}
```
