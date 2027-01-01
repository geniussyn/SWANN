# Architecture

| Path | Contents |
|---|---|
| `include/swann/search/` | device code of the search |
| `src/search/local_search.cu` | launches, merge, rerank and the search extension's bindings |
| `src/build/` | device code of the graph builder: candidate filter, pruning |
| `python_bindings/` | the `swann` package; `build_bindings.cpp` binds the builder's kernels |

The headers in `include/swann/search/` are included in this order, each by the next:

1. `common.cuh`: limits, claim modes, ordering, visited table
2. `formats.cuh`: fp32, fp16 and packed codes
3. `node_claims.cuh`: the table the branches of a query share
4. `distance.cuh`: distances on CUDA cores
5. `sort.cuh`: sorts of the candidate buffer
6. `init_kernel.cuh`: seeding
7. `synq.cuh`: SynQ, 4-bit codes on tensor cores
8. `multi_entry_search.cuh`, `multi_entry_search_fast.cuh`: the traversal

Both extensions are compiled by PyTorch on first use for the GPU that is present and cached under
`TORCH_EXTENSIONS_DIR`. `python_bindings/_ext.py` holds the flags; `python -m swann.compile` compiles ahead of
time, and `TORCH_CUDA_ARCH_LIST` picks other targets.

## Graph construction

1. **Candidates** (`filtered_gemm.py`, `filtered_gemm.cu`): the 128 nearest candidates per node. An integer tensor-core filter
   keeps the pairs above a per-row threshold; the survivors are rescored exactly.
2. **Pruning** (`build.py`, `build_prune.cu`): RobustPrune with alpha from 1.0 to 1.2.
3. **Reverse edges** (`build.py`): merged into each neighbour list.
4. **In-degree cap** (`build.py`): 1.5 times the degree; freed slots are refilled.

## Search

1. `seed_selection.py` picks the nearest entries of a fixed random pool of 4,096 nodes, one per branch.
2. `engine.py` runs the branches, one thread block each. They share claims and the k-th distance.
3. The branch queues are merged and the best entries are rescored against the fp16 copy.
