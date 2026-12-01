# SWANN

Intra-query parallelism for graph-based approximate nearest neighbour search on
GPUs, with distances on the Tensor Cores.

A graph search is a chain: what to expand next is known only once the current
candidates have been scored. The usual GPU mapping, one thread block per query,
inherits that chain and leaves most of the device idle at small batches. SWANN
splits one query into `V` branches that start from seeds near the query and
advance at the same time, one block each. They share a distance table, so a node
is scored once per query. They claim nodes, so no two branches walk the same
ground. They share a bound on the k-th distance, so they stop together.

An expansion is a GEMV (one query against a gathered set of neighbours), so it
has no M dimension for a matrix instruction. SWANN takes the M dimension from
the query itself: it quantises the query and splits it into bit-planes or
nibble rows. A single query, in a single branch, then issues real MMAs. No
batching across queries is needed. See "Tensor Cores" below.

## Install

Needs a CUDA GPU (sm_70 or newer), PyTorch with CUDA, and a compiler. The
extension is built on first use for the GPU that is present. The build takes a
minute or two and is cached afterwards. `TORCH_CUDA_ARCH_LIST` overrides the
target.

```bash
pip install -e .
python examples/quickstart.py
```

## Use

```python
import swann

index = swann.Index.build(X, metric="ip", storage="fp16")   # X: (n, d) float32
ids, dist = index.search(Q, k=10)                            # (nq, k) numpy arrays
ids, dist = index.search(Q, k=10, branches=16, stop_eps=0.1) # more recall

index.save("my_index")                          # graph + catalogue; the vectors are yours
index = swann.Index.load("my_index", X)
```

The graph can also be built once and shared between formats:
`G = swann.build_graph(X)`, then `swann.Index(X, G, storage=...)`.

### Storage formats

| `storage` | what the traversal reads | Tensor Cores |
|---|---|---|
| `"fp16"` (default) | half-precision vectors (2d bytes) | sign-code filter on binary MMA, so fewer vectors are read |
| `"fp32"` | full-precision vectors | same filter |
| `"4bit"` | rotated 4-bit codes (d/2 bytes), then the best `rescore` re-ranked against an fp16 copy | the distance itself, on int4 or int8 MMA |

For `"ip"`, vectors are normalised on the way in. `"l2"` works with fp32/fp16,
without the filter.

### Knobs (`SearchConfig`, or keyword arguments to `search`)

| argument | default | what it does |
|---|---|---|
| `branches` | 8 | V: trajectories per query, one block each. More reach more of a fragmented answer. |
| `stop_eps` | 0.05 | stop a branch once its frontier is this fraction worse than the query's k-th answer. The main accuracy/throughput dial. |
| `queue` | 12 | L: each branch's candidate queue. |
| `budget` | 64 | cap on expansions per branch. |
| `rescore` | 32 | 4-bit: entries re-ranked in fp16. |
| `margin`, `cinit` | 0.02, 0.0 | fp16/fp32 filter: slack of the code estimate, and of the provisional radius in a branch's first expansion. |

## Tensor Cores

- **4-bit traversal.** The CUDA-core path decodes every coordinate and does an
  FMA, so it is bound by per-candidate work rather than by bytes. The MMA path
  takes the packed codes as they are stored:
  - B is the candidates' codes.
  - A is the query, quantised to 12 bits and split into rows, plus a row of ones.
  - `mma.m16n8k64.u4` reads the nibbles directly. `mma.m16n8k32.u8` takes them
    after a three-operation widening in registers.
  - The fp16 rescore is a single kernel.
- **fp16/fp32 traversal.** The exact distance is bound by bandwidth, so the
  Tensor Cores do not speed it up. Instead they make a filter cheap:
  - Each vector has a 1-bit sign code (d/8 bytes).
  - Its estimate against the query's 8 bit-planes is one
    `mma.m8n8k128.b1.and.popc` per 8 candidates per 128 dimensions.
  - A neighbour whose estimate lies past the frontier limit is never read.
  - Before a branch has a radius, the estimates set a provisional one (`cinit`).
  - Exact distances are computed only for the survivors, packed densely onto
    the teams.

The engine is chosen per GPU from what its instruction set runs natively (from
SASS, nvcc 12.8):

| GPU (arch) | 4-bit path, `auto` | fp16/fp32 filter, `auto` |
|---|---|---|
| V100, T4 (sm_70/75) | CUDA cores | CUDA-core popc |
| A100, A10, RTX 30x0/40x0, L4/L40 (sm_80/86/89) | int4 MMA | binary MMA |
| H100 (sm_90) | int8 MMA (int4 is emulated) | binary MMA |
| B200, RTX 50x0, RTX PRO 6000 (sm_100/120) | int8 MMA | binary MMA (emulated); compare with `popc` |

- **Overrides.** `swann.tensor_cores("auto"|"int4"|"int8"|"off")` or
  `SWANN_TC4`; `swann.code_engine("auto"|"mma"|"popc")` or `SWANN_CODE_ENGINE`.
- **Results do not change.** Every engine computes the same integers, so the
  choice changes speed and never the results.
- **Fallback.** In `auto`, a corpus that does not fit the Tensor Core path
  (d % 128 for 4-bit, an L2 metric) falls back to the CUDA-core path.

### When it is faster, and why

The cost of scoring a candidate is the bytes it reads plus the work done on
them. The Tensor Cores remove work, not bytes.

- **4-bit:**
  - The gain grows with dimension, because the removed decode grows with d:
    about 1.2–1.4× at d = 256, 1.7–1.8× at 1024 and 1.8–3.2× at 4096 over the
    CUDA-core 4-bit path.
  - It also grows with the recall target, because more of the time goes to
    distances.
- **fp16:** the filter removes most exact evaluations, 4–5× fewer on MS MARCO.
  The gain is largest at high d, high recall and large batches.
- **Small batches** are bound by latency. Seed selection, setup and kernel
  launches dilute the gain to about 1.2–1.3×.
- **No help:** the fp16 exact distance and the rescore, which are memory-bound,
  and very low d.

## Measured (A100-SXM4-80GB, provisional)

All times include every stage (seed selection, search, merge, rescore).

Ratios are taken at equal recall@10 against **tuned** cuVS CAGRA:
- fp16 dataset, on its own graph built with `nn_descent` (better than the
  default `ivf_pq` on all three corpora we tried);
- swept over itopk up to 2048 with `multi_cta`. `single_cta` refuses
  itopk > 512.

Details, protocols and caveats are in [docs/tc-mma.md](docs/tc-mma.md).

| corpus | batch | SWANN fp16 + TC, 0.95 / 0.99 | SWANN 4-bit + TC, 0.95 / 0.99 |
|---|---|---:|---:|
| MS MARCO 1M, Cohere v3 (d=1024), 10k doc queries | 10,000 | 2.3× / 2.0× | 2.2× / 2.4× |
| MS MARCO 1M, Qwen3-Embedding-8B (d=4096), 6,980 real dev queries | 6,980 | 2.5× / 3.3× | 2.6× / 4.7×\* |

\* The 4-bit d=4096 row was measured in a separate run (`bench/tc4_bench.py`)
from the tuned CAGRA. A same-run re-measurement is pending.

- **The speedup comes mostly from the search, not the graph.** On the same
  graph (CAGRA's own or SWANN's), SWANN's search is 1.3–3× faster than
  CAGRA's. SWANN's exact-candidate graph adds speed only at high recall: 1.2×
  at 0.99 and 1.5× at 0.995 on the d=4096 corpus. That graph costs 3–6× the
  build time of CAGRA's `nn_descent` graph.
- **These numbers are from one A100.** The paper's device is an RTX PRO 6000,
  where the engine choice differs (see the table above).
- **Correction.** An earlier version of this section quoted 22× at recall 0.99.
  That figure was measured against CAGRA with its default `ivf_pq` graph and
  itopk ≤ 512. Tuned CAGRA is 4.7× faster at that point.

## Layout

```
swann/index.py          Index, SearchConfig: the public interface
swann/engine.py         search state, kernel launches, rescore, engine selection
swann/build.py          graph construction (exact candidates, Vamana prune, reverse edges, in-degree floor)
swann/select_a.py       seed selection from the catalogue (TF32 matmul, sliced top-V)
swann/csrc/             CUDA: local_search.cu (traversal, Tensor Core paths, fused rescore), graph_build.cu, IVF-RaBitQ
offline/                corpus preparation and the graph-build CLI
bench/                  one harness per experiment and system (paper measurements, tc4_bench.py, cagra_native.py)
tests/                  engine semantics against a CPU reference; the Index API and engine agreement
docs/tc-mma.md          the Tensor Core design, verification and measurements
ARCHITECTURE.md         design notes and the measurements behind each decision
```

## Reproducing measurements

```bash
# prepare a corpus (X.npy, Q_test.npy, gt_test_ids.npy, manifest.json)
python3 offline/prep_annbench.py --h5 nytimes-256-angular.hdf5 --name nytimes-256 --out /dev/shm/swann/nytimes-256
python3 offline/prep_parquet.py --repo Cohere/msmarco-v2-embed-english-v3 --column emb=1024=/dev/shm/swann/msmarco-1m --n 1010000 --nq 10000
# the graph (draft section 3.8)
python3 offline/build_graph.py --data /dev/shm/swann/msmarco-1m --D 64 --cand 128 --min-in 8 --out G_d64.npy
# 4-bit traversal: CUDA cores vs int4 / int8 Tensor Cores
python3 bench/tc4_bench.py --data /dev/shm/swann/msmarco-1m --mode bench --batch 10000 --modes 0 1 2
# CAGRA (cuVS in its own environment)
PYTHONPATH=/opt/cuvsenv python3 bench/cagra_native.py --data /dev/shm/swann/msmarco-1m --split test --graph G_d64.npy --arms built --half
```

Time on an otherwise idle GPU. A concurrent job inflates every number, and the
inflation cannot be seen afterwards.

## Citation

```bibtex
@article{swann,
  title  = {Intra-Query Parallelism for Graph-Based {ANN} Search on {GPUs}},
  author = {Kim, Sieun and Jang, Jihyo and Kim, Kyungmin and
            Park, Junhwi and Min, Jaehwi and Lee, Sang-Won},
  year   = {2026}
}
```
