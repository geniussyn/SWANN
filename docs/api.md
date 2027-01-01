# Python API

## `swann.Index`

| Call | Purpose |
|---|---|
| `Index.build(X, metric="ip", degree=64)` | build the graph, the 4-bit codes and the seed pool |
| `index.search(Q, k=10, **settings)` | ids and distances, each `(nq, k)` |
| `index.save(path)` / `Index.load(path, X)` | the graph, the seed pool and the settings; the vectors are not saved |
| `Index(X, graph, metric=...)` | search any `(n, degree)` int32 neighbour table, `-1` padded |

`metric` is `"ip"` (rows are L2-normalised; distance `1 - <q, x>`) or `"l2"` (squared L2).
`swann.build_graph(X, metric, degree)` returns only the graph.

**Candidate filter.** `build_graph(..., mode=...)`, or `Index.build(..., build_options={"mode": ...})`, sets the code
format of the filtered GEMM. `"auto"` takes int8, or int4 for 2048 dimensions and more on compute capability 8.x.
`"fp8"` (8.9 or newer) quantizes the rotated vectors to E4M3 and runs the filter on FP8 tensor cores. E4M3 keeps 4
significant bits, so the shortlist has 64 extra rows instead of 32 before the exact rescoring. The FP8 instruction is
native on 8.9 and 12.0, and the compiler emulates it with FP16 on 9.0, 10.0 and 10.3. On an RTX 5090 int8 is faster.
`python benchmarks/candidates.py X.npy --metric ip` compares the formats on your GPU.

## Search settings

| Setting | Default | Meaning |
|---|---|---|
| `branches` | 8 | branches a query is split into, one thread block each |
| `queue` | 16 | candidates each branch keeps; at least `k` |
| `stop_eps` | 0.05 | a branch stops when its best open candidate is this fraction worse than the current k-th distance; below 0: off |
| `rerank` | 32 | candidates rescored against the fp16 copy; 0 returns the 4-bit order |
| `budget` | 64 | most expansions per branch |
| `query_bits` | 8 | width of the quantized query, 8 or 16 |
| `scoring` | `"mma"` | how 4-bit codes are scored, see below |
| `claim` | `"expansion"` | how the branches of a query coordinate, see below |
| `bound` | `True` | share the k-th distance between the branches of a query |
| `format` | `"4bit"` | `"fp16"` or `"fp32"` search the stored vectors with exact distances |

More `branches`, a longer `queue` and a deeper `rerank` raise recall and cost throughput.

**Scoring.** `"mma"`, `"dp4a"` and `"fp16mma"` compute the same integer score, on int8 tensor cores, on CUDA
cores and on FP16 tensor cores (for GPUs whose int8 rate is cut). `"int4"` uses int4 tensor cores (compute
capability 8.0 to 9.0, 8-bit queries only). `"fp8mma"` computes the same score as `"mma"` on FP8 (E4M3) tensor
cores (compute capability 8.9 or newer, 8-bit queries only). It is native on 8.9 and 12.0; on 9.0, 10.0 and 10.3
the compiler emulates it with FP16, so use `"fp16mma"` there. `"float"` unpacks the codes to floats on CUDA cores.

**Claims.** A branch claims a node when it selects it for expansion, and passes over nodes another branch has
claimed, so a node is expanded at most once per query. `"share"` (shared distances, no claims) and `"none"`
(independent branches) are there for comparison.

## Streams and limits

- A search runs on the current CUDA stream. Calls on different streams may run at the same time.
- Claim tables are kept between calls; `swann.engine.reset_cache_workspace()` frees them.
- Node ids must be below 2^24 - 1 when branches share a table.
