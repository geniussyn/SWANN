# SWANN: Intra-Query Parallelism for GPU Graph ANN Search with Tensor Cores

This repository contains the code of the PVLDB paper *Intra-Query Parallelism
for GPU Graph ANN Search with Tensor Cores*.

GPU graph searches run each query as one chain of dependent expansions on one
thread block, so at small batches most of the GPU sits idle while the hardest
queries, whose answers lie in several pieces of the graph, walk long chains.
SWANN runs each query as **branches** from different seeds on the idle thread
blocks; the branches coordinate without barriers through node claims in a
shared distance table and a shared bound on the k-th distance. Inside each
branch, **SynQ** scores 4-bit codes exactly in integers on int8 tensor cores by
splitting the quantized query into byte planes. The graph comes from a
**builder** that computes nearly exact deep candidates with a fused int8
tensor-core filter and prunes them with an alpha ladder, reverse-edge merge and
in-degree cap.

## Organization

- `swann/` — the library
  - `build.py`, `knn.py`, `csrc/build_*.cu` — the graph builder (Section 3)
  - `engine.py`, `csrc/local_search.cu` — the search kernel: branches, claims,
    shared bound, 4-bit codes with SynQ, fused rerank (Sections 4 and 5)
  - `seeds.py` — seed selection from the random seed pool
  - `index.py` — `swann.Index`: build, search, save, load
- `prepare/` — scripts that build the datasets of the paper
- `bench/` — scripts that reproduce the paper's figures and tables
  (`bench/baselines/` for CAGRA, GPiPNN, Jasper, IVF and HNSW; `bench/table4/`
  for the small-batch latency study of Table 4)
- `results/` — the raw measurements behind the paper's representative results
  and the selected parameters (see [Raw measurements](#raw-measurements))
- `tests/` — correctness tests (CPU reference, brute force, builder contract)

## Prerequisites

- An NVIDIA GPU with compute capability 8.0 or newer (A100, H100, RTX 30/40,
  Blackwell). The paper uses an RTX PRO 6000 Blackwell Server Edition and an A100.
- CUDA toolkit 12.x (`nvcc`), Python >= 3.10, PyTorch >= 2.4 (the paper uses
  CUDA 12.8 and PyTorch 2.8), numpy.

```bash
git clone https://github.com/geniussyn/SWANN && cd SWANN
pip install -e .
python -m swann.compile        # optional: compile the CUDA extensions now
```

The CUDA sources are compiled on first use for the GPU that is present
(override with `TORCH_CUDA_ARCH_LIST`) and cached by PyTorch.

For the baselines (only needed to reproduce the comparisons): cuVS 26.10
(`cuvs-cu12`, `pylibraft-cu12`, `cupy-cuda12x`, best in a separate virtual
environment), `hnswlib`, and Jasper built from
[github.com/zikunw/jasper](https://github.com/zikunw/jasper)
(`bench/baselines/build_jasper.sh`). Dataset preparation needs `h5py`,
`datasets`, and for the embedding corpora `vllm` (Qwen3) or an OpenAI API key.

## Quick start

```python
import swann

index = swann.Index.build(X, metric="ip")           # X: (n, d) float32; "ip" or "l2"
ids, dist = index.search(Q, k=10, branches=8, queue=16, stop_eps=0.05)

index.save("my_index")                              # graph + seed pool
index = swann.Index.load("my_index", X)
```

`examples/quickstart.py` runs this on synthetic data and prints recall and
throughput.

**Build.** `swann.build_graph(X, metric, degree=64)` returns the graph as an
`(n, 64)` int32 table. It runs the paper's four stages: int8-MMA candidate
filter with a per-row threshold (16,384 sampled nodes, 1,024-entry survivor
buffers, re-filter with a corrected threshold, exact-multiply fallback) and
exact rescoring of the top 128; alpha-ladder RobustPrune; reverse-edge merge;
in-degree cap with refill. `dp4a=True` runs the stage-1 filter on CUDA cores
(the build ablation). `Index.build` adds the 4-bit codes, the fp16 rerank copy
and the seed pool (P = 4,096 random nodes).

**Search.** The knobs are the ones the paper sweeps: `branches` (V), `queue`
(L >= k), `stop_eps` (epsilon), `budget` (B, 64), and `rerank` (reranking depth
r: 32, 64 or 128). `scoring` selects how 4-bit codes are scored:

| `scoring` | kernel | paper name |
|---|---|---|
| `"mma"` (default) | SynQ on int8 tensor-core MMAs | SWANN |
| `"dp4a"` | the same integer score with `__dp4a` on CUDA cores | `dp4a` |
| `"float"` | codes unpacked to floats on CUDA cores | 4-bit CUDA-core variant |
| `"fp16mma"` | the same integer score on FP16 tensor-core MMAs (fp32 accumulation, exact) | for GPUs whose int8 tensor-core rate is cut |

`claim` selects when a branch claims a node in the query's shared table
(Section 4):

| `claim` | a branch claims a node | used in the paper for |
|---|---|---|
| `"evaluation"` | when it starts to evaluate it: each node is evaluated at most once per query; one table probe per neighbour | whole-set throughput (Fig. 5, Table 2, Figs. 6–11) |
| `"expansion"` | when it selects it for expansion, skipping nodes another branch claimed; evaluations are not shared; one table probe per expansion | batches of 1 and 10 (Table 4) |
| `"auto"` (default) | `"expansion"` for a search call of at most 10 queries (`swann.index.AUTO_EXPANSION_MAX_BATCH`), else `"evaluation"` | |

`format="fp16"` / `"fp32"` (with `formats=("4bit", "fp16", "fp32")` at index
construction) searches the stored vectors with exact distances: the fp16 and
fp32 variants of the ablations.

**Tests.** `pytest tests/` (needs a GPU). `SWANN_TEST_L2=<X.npy>` and
`SWANN_TEST_IP=<X.npy>` add the builder's exactness test on slices of real
corpora.

## Datasets

Each dataset is a directory with `X.npy` (fp32 corpus; L2-normalised for
inner-product corpora), `Q_test.npy` (queries), `gt_test_ids.npy` (exact fp64
neighbours) and `manifest.json`. Graphs are stored next to them
(`G_swann.npy`, `G_cagra64.npy`, ...).

| Dataset | Encoder (d) | #Vectors | #Queries | Script |
|---|---|---|---|---|
| SIFT | – (128) | 1,000,000 | 5,000 | `prepare/ann_benchmarks.py` |
| GIST | – (960) | 1,000,000 | 1,000 | `prepare/ann_benchmarks.py` |
| GloVe | – (100, zero-padded to 128) | 1,183,514 | 5,000 | `prepare/ann_benchmarks.py` |
| NYTimes | – (256) | 289,761 | 4,996 | `prepare/ann_benchmarks.py` |
| MS MARCO, NQ, DBPedia | OpenAI text-embedding-3-large (3072), Qwen3-Embedding-8B (4096) | 998,000 | 6,980 / 3,452 / 400 | `prepare/beir_*.py`, `prepare/embed_*.py` |
| MS MARCO | Qwen3-8B truncated (256–2048) | 998,000 | 6,980 | `prepare/beir_corpus.py --dim` |
| MS MARCO | Qwen3-8B (4096) | 2M, 5M, 6M, 8.84M | 6,980 | `prepare/beir_corpus.py --rows` |

```bash
# ANN benchmarks (HDF5 from ann-benchmarks.com; GIST fvecs from corpus-texmex.irisa.fr)
python prepare/ann_benchmarks.py --h5 sift-128-euclidean.hdf5  --out $DATA/sift-128
python prepare/ann_benchmarks.py --base gist_base.fvecs --query gist_query.fvecs --out $DATA/gist-960
python prepare/ann_benchmarks.py --h5 glove-100-angular.hdf5   --pad 128 --out $DATA/glove-100
python prepare/ann_benchmarks.py --h5 nytimes-256-angular.hdf5 --out $DATA/nytimes-256

# BEIR texts, embeddings, corpora (c = msmarco | nq | dbpedia-entity)
python prepare/beir_texts.py  --name $c --out texts/$c            # msmarco: add --full for the size study
python prepare/embed_qwen.py  --texts texts/$c/corpus.jsonl  --out emb/${c}_qwen_corpus.npy
python prepare/embed_qwen.py  --texts texts/$c/queries.jsonl --out emb/${c}_qwen_queries.npy --instruct "<task>"
python prepare/embed_openai.py --texts texts/$c/corpus.jsonl  --out emb/${c}_oai_corpus.npy    # OPENAI_API_KEY
python prepare/embed_openai.py --texts texts/$c/queries.jsonl --out emb/${c}_oai_queries.npy
python prepare/beir_corpus.py --corpus emb/msmarco_qwen_corpus.npy --queries emb/msmarco_qwen_queries.npy --out $DATA/msmarco-qwen4096
python prepare/beir_corpus.py --corpus emb/msmarco_oai_corpus.npy  --queries emb/msmarco_oai_queries.npy  --out $DATA/msmarco-oai3072
#   likewise nq-*, dbpedia-*; MRL: --dim 256|512|1024|2048; size study: --corpus emb/msmarco_qwen_full.npy --rows 2000000 ...
```

The Qwen3 instruction per collection is listed in `prepare/embed_qwen.py`.
Re-encoding is not bit-reproducible, so rebuilt embedding corpora differ
slightly from the paper's.

## Reproducing the paper

Run everything on an otherwise idle GPU; a concurrent job inflates every
timing. All scripts write JSON to the path given by `--out`, with rows that
carry `recall` / `recall_tie` (tie-aware recall@k) and `qps`; every script
documents its full arguments and the paper's values in its docstring
(`python bench/<script>.py --help`). `bench/summarize.py` prints Pareto
frontiers, throughput at recall targets and speedups:

```bash
python bench/summarize.py --merge results/sweep_msmarco-oai3072_L*.json \
    --vs results/cuvs16_msmarco-oai3072_G_cagra64_cpp.json --targets 0.95 0.99 0.995
```

**Timing harnesses.** SWANN is timed from Python around one call of
`swann.engine.search` (seed selection, query rotation, search and rerank inside
the timer). Each baseline is timed through the interface its project provides,
the way its own benchmarks call it:

| Method | Interface | Harness |
|---|---|---|
| cuVS CAGRA (and GPiPNN's graph searched by CAGRA) | C++ API, `cuvs::neighbors::cagra::search()` called directly, as in cuVS Bench | `bench/baselines/csrc/cagra_lat.cu` (reused handle on a dedicated stream, pooled workspace, preallocated outputs, no sync inside the call), driven by `bench/baselines/cagra_cpp.py` and `bench/table4/cagra_tune.py` |
| cuVS IVF-RaBitQ | C++ API (cuVS has no Python binding for it) | `bench/baselines/csrc/cuvs_rabitq.cu` |
| Jasper | its Python API | `bench/baselines/jasper.py`, `bench/table4/fixed.py` |

`$CUVS_HOME` is the site-packages directory of an environment with
`cuvs-cu12==26.10.*`; the C++ harnesses are compiled against it on first use
(`bench/baselines/_cuvs_cpp.py`). `bench/baselines/cagra.py` (cuVS's Python
binding) remains for the batch-size sweep of Fig. 7, the corpus-size study and
k = 100, which were timed through the binding.

**Claim modes.** Whole-set results (Fig. 5, Table 2, Figs. 6–11) use claims at
evaluation (`--claim evaluation`, the default of `swann_sweep.py`); Table 4 and
its DBPedia twin use claims at expansion, the faster mode at batches of 1 and 10,
chosen by tuning both (`bench/table4/swann_tune.py`).

### 1. Build the graphs

```bash
python bench/build_graph.py --data $DATA/$c --out results/build_$c.json          # -> $DATA/$c/G_swann.npy
CUVS_PY=<python of the cuVS env>
$CUVS_PY bench/baselines/cagra_build.py --data $DATA/$c --runs 4 --out results/cagra_build_$c.json   # G_cagra64.npy
python bench/baselines/gpipnn_build.py --data $DATA/$c --C 512 --alpha 1.2 --R 64 --rounds 4 \
    --out $DATA/$c/G_gpipnn_1.2_r4                                                # GPiPNN, tuned
```

`build_graph.py` uses fp32 input when the corpus fits and fp16 otherwise; the
size study's 5M and 6M graphs use `--force-fp16 --no-sym`. In the raw result
files our graph is called `G_phi.npy`; it is the graph `build_graph.py` writes
as `G_swann.npy`.

### 2. Reproducing Table 4 / Figure 5

**Table 4** (MS MARCO-OpenAI) and its DBPedia-OpenAI twin in the appendix: p50
latency at batches of 1 and 10, every method tuned per batch size and recall
target in one harness (`bench/table4/`): candidate settings whose whole-set
recall meets the target are probed on 64 queries, the 6 fastest are timed on the
500 timed queries (host time, best of 5 per batch), the fastest whose recall over
the timed queries meets the target is measured again with every timing pass
(host, CUDA events, pre-queued device time, L2-flushed, profiler) and reported
(`bench/table4/tuning.py`, `bench/table4/latlib.py`). SWANN: claims at
expansion (both modes are tuned; expansion wins at every cell). CAGRA: C++ API.
Jasper: Python API. IVF-RaBitQ: C++ API.

```bash
c=msmarco-oai3072            # and dbpedia-oai3072
D=results/table4/$c
# 1. whole-set recall grids
for m in evaluation expansion; do
  python bench/swann_lowbatch.py --data $DATA/$c --graph G_swann.npy --claim $m --batches 1 10 \
      --L 10 12 16 32 64 --single-L 10 16 32 64 128 256 512 --targets 0.95 0.99 --lat-nq 2000 \
      --out $D/swann_grid_$m.json
done
CUVS_HOME=... python bench/baselines/cagra_cpp.py grid --data $DATA/$c --graph G_cagra64.npy --out $D/cagra_grid.json
python bench/baselines/jasper.py lowbatch --data $DATA/$c --source jasper --out $D/jasper_grid.json
CUVS_HOME=... python bench/baselines/rabitq.py lowbatch --data $DATA/$c --targets 0.95 0.99 0.995 \
    --batches 1 10 --lat-nq 2000 --out $D/rabitq_grid.json
# 2. tuning and timing in the Table 4 harness (500 timed queries, best of 5)
python bench/table4/swann_tune.py --data $DATA/$c --grid $D/swann_grid_evaluation.json $D/swann_grid_expansion.json \
    --out $D/swann.json
CUVS_HOME=... python bench/table4/cagra_tune.py --data $DATA/$c --grid $D/cagra_grid.json --out $D/cagra.json
python bench/table4/fixed.py jasper --data $DATA/$c --settings $D/jasper_grid.json --out $D/jasper.json
CUVS_HOME=... python bench/table4/fixed.py rabitq --data $DATA/$c --settings $D/rabitq_grid.json --out $D/rabitq.json
# 3. the table and the selected parameters (no GPU)
python bench/table4/summary.py results/table4/msmarco-oai3072 results/table4/dbpedia-oai3072
python bench/table4/params.py results/table4/table4_*.json > results/table4/PARAMS.md
```

`summary.py` reads every `swann*.json`, `cagra*.json`, `jasper*.json` and
`rabitq*.json` of the directory (not `*_grid*`), takes for each method and
cell the fastest row whose recall over the timed queries meets the target
(SWANN: the faster claim mode), writes `results/table4/table4_<c>.json` and
prints the table, rounded against SWANN (SWANN's p50 up, the baselines' down).
Only the files under `results/table4/` change when a method is re-measured:
the IVF-RaBitQ and Jasper rows are being re-measured, and their new files will
replace `rabitq*.json` / `jasper*.json` there.

**Figure 5** (throughput vs recall@10, whole query set as one batch, best of
three (SWANN) / five (CAGRA) after a warm-up; claims at evaluation):

```bash
for L in 10 12 16 24 32 48 64 96 128; do
  python bench/swann_sweep.py --data $DATA/$c --graph G_swann.npy --L $L --out results/frontier/frontD_${c}_L$L.json
done
for g in G_cagra64 G_gpipnn_1.2_r4 G_swann; do       # CAGRA on its own, GPiPNN's and our graph
  CUVS_HOME=... python bench/baselines/cagra_cpp.py sweep --data $DATA/$c --graph $g.npy --save-ids \
      --out results/frontier/cuvs16_${c}_${g}_cpp.json
done
```

The other curves of Fig. 5: GPiPNN (paper setting) `bench/baselines/gpipnn_build.py ... --rounds 1 --out
$DATA/$c/G_gpipnn_paper` then `bench/baselines/jasper.py gpipnn --data $DATA/$c --graph G_gpipnn_paper.npy`;
IVF-RaBitQ `bench/baselines/rabitq.py sweep --data $DATA/$c`; IVF-FLAT/PQ `$CUVS_PY bench/baselines/ivf.py
sweep --data $DATA/$c`; exhaustive `bench/exhaustive.py --data $DATA/$c --prec fp32 fp16`. The A100 row
uses the same commands on an A100.

### 3. Other figures and tables

`$c` is a corpus directory name; the corpora each experiment uses are those
named in the paper. `L` runs over 10 12 16 24 32 48 64 96 128.

| Paper | What | Commands |
|---|---|---|
| Table 1 | datasets | `prepare/` (above) |
| Fig. 1 | answers reached by one HNSW search | `bench/reach.py hnsw --data $DATA/$c`; `bench/reach.py trace --data $DATA/$c --search hnsw --out results/reach`; `bench/reach.py curve --runs results/reach/*_hnsw_r99.npz --out results/reach/curve.json` |
| Fig. 2, Table 3 (SWANN rows) | build pipeline and stage times | `bench/build_graph.py` (step 1); "+ 4-bit codes": `bench/pack_time.py --data $DATA/$c --out results/pack_time_$c.json` |
| §3 (stage 1 on tensor cores vs `dp4a` vs cuBLAS) | candidate-stage ablation | `bench/build_ablation.py --data $DATA/$c --out results/build_ablation_$c.json` |
| Table 2 | components added to CAGRA one at a time (whole set, claims at evaluation, CAGRA through the C++ API) | runs: the `swann_sweep.py` commands in `bench/attribution.py`'s docstring (rows 2–7), Fig. 5's sweeps (row 8, and CAGRA rows 1 and 9); table: `bench/attribution.py` (exact command for the released measurements under [Raw measurements](#raw-measurements)) |
| §6.2, appendix "Claim modes" | claims at evaluation vs at expansion | `bench/swann_sweep.py --claim evaluation` / `--claim expansion` (L 10..64, depth 32 64 128) and `bench/swann_lowbatch.py --claim ... --batches 1 10`; `bench/claim_modes.py --front ... --lowb ... --out results/claim_modes_$c.json` (ratios use V > 1 per mode) |
| Fig. 6 | coordination ablation (fp16 variant) | `bench/ablate.py --data $DATA/$c --graph G_swann.npy --out results/ablate_$c.json` |
| §6.3 (graph and seeds) | our kernel on CAGRA's graph; random seeds | `bench/swann_sweep.py --graph G_cagra64.npy ...`; `bench/swann_sweep.py --seeds random ...` |
| §6.3 (candidates vs pruning) | NN-descent candidates through stages 2–4 | `$CUVS_PY bench/build_candidates_nnd.py --data $DATA/$c --out results/nnd128_$c.npy`; `bench/build_candidates_ablation.py --data $DATA/$c --nnd results/nnd128_$c.npy --out results/build_candidates_$c.json`; then `bench/swann_sweep.py --graph G_swann_nnd.npy` |
| §6.3 (compressed baselines) | CAGRA-VPQ, VPQ + rerank, Jasper | `$CUVS_PY bench/baselines/cagra_vpq.py --data $DATA/$c --out ...`; `$CUVS_PY bench/baselines/cagra_vpq_rerank.py --data $DATA/$c --out ...`; `bench/baselines/jasper.py own --data $DATA/$c --out ...` |
| §6.3 (hnswlib) | hnswlib on 32 threads | `bench/baselines/hnsw.py --data $DATA/$c --threads 32 --out results/hnsw32_$c.json` |
| Table 3 | build time and memory | times: step 1, `cagra_vpq.py`, `jasper.py own`, `rabitq.py sweep` (`build_s`); memory: `bench/memory.py run --data $DATA/msmarco-oai3072 --cuvs-python $CUVS_PY --jasper-pythonpath ... --cagra-pins ... --vpq-json ... --jasper-json ... --out results/memory.json` |
| Fig. 7 | throughput and latency vs batch size (claims at evaluation; CAGRA through the Python binding) | pins: `bench/pick_settings.py --sweep "results/sweep_${c}_L*.json" --targets 0.95 0.99 --out results/pins_swann_$c.json` (and `--name "CAGRA fp16" --set graph=G_cagra64.npy fp16=true` on the CAGRA sweep, etc.); then `bench/swann_batch.py --data $DATA/$c --graph G_swann.npy --pin results/pins_swann_$c.json --out results/batch_swann_$c.json`, `$CUVS_PY bench/baselines/cagra.py batch --pin ...`, `bench/baselines/rabitq.py batch --pin ...`, `bench/exhaustive.py` |
| §6.5 (SynQ vs `dp4a` vs float at batch 1, 10) | each scorer tuned separately | `bench/swann_lowbatch.py --batches 1 10 --L 10 12 16 32 64 --scoring {mma,dp4a,float} ...` |
| §6.5 (k = 100) | recall@100 | `bench/swann_sweep.py --k 100 ...`, `bench/swann_lowbatch.py --k 100 ...`, `bench/baselines/cagra.py lowbatch --k 100 ...` (arguments in each script's docstring) |
| §6.6 | storage formats (fp32, fp16, 4-bit CUDA cores, SynQ) | `bench/swann_sweep.py --format fp32 fp16 --L 10 16 32 ...`; `--format 4bit --scoring float` |
| §6.6 (microbenchmark) | scoring only: SynQ vs `dp4a` vs float | `bench/synq_micro.py --data $DATA/msmarco-qwen1024 $DATA/msmarco-oai3072 $DATA/msmarco-qwen4096 --out results/synq_micro.json` |
| Fig. 8 | throughput vs corpus size | `bench/swann_sweep.py --data $DATA/msmarco-qwen4096-{2M,5M,6M} --host ...`; `cagra.py sweep --fp16`; `bench/exhaustive.py --prec fp16`; `bench/baselines/rabitq_host.py --data ... --out ...`; build times: `bench/build_graph.py --force-fp16 --no-sym`; search memory: `bench/memory.py child swann_resident --data ... --graph G_swann.npy --out ...` |
| Fig. 9 | throughput vs dimension | Fig. 5's commands on `$DATA/msmarco-qwen{256,512,1024,2048}` |
| Fig. 10 | FLOPs per query and achieved rate | `flop_q` and `qps` in the batch JSONs of Fig. 7 (`swann_batch.py`, `rabitq.py batch`, `exhaustive.py`) |
| Fig. 11, §6.8 | stage times vs seed-pool size, cost-model fit; exhaustive search | `bench/costmodel.py bandwidth --out results/bw.json`; `bench/costmodel.py measure --data $DATA/$c --graph G_swann.npy --out results/costmodel_$c.json`; `bench/costmodel.py fit results/costmodel_*.json`; right panel: `bench/exhaustive.py` at batch 10^4 against the sweeps |

### Raw measurements

`results/` holds the measurements behind the representative results, as the
measuring scripts wrote them (absolute paths inside them are those of the
measurement machine), and the tables derived from them by the commands below
(no GPU needed):

| Paper | Raw measurements | Derived (command) |
|---|---|---|
| Table 4, appendix Table "lowb DBPedia" | `results/table4/<c>/swann.json` (SWANN, both claim modes), `cagra.json` (CAGRA re-tuned over the whole grid, C++), `cagra_fixed.json`, `cagra_fixed995.json` (CAGRA, C++, at the setting tuned in an earlier pass: targets 0.95/0.99 and 0.995), `jasper.json`, `rabitq.json`, `rabitq_fixed995.json`; grids: `cagra_grid.json` (whole-set recall per setting), `jasper_grid.json`, `rabitq_grid.json`; SWANN's grid: `results/claim_modes/<c>_lowb.json` (`tables`) | `results/table4/table4_<c>.json`, `results/table4/PARAMS.md` (selected parameters per corpus, batch, target): `python bench/table4/summary.py results/table4/msmarco-oai3072 results/table4/dbpedia-oai3072; python bench/table4/params.py results/table4/table4_*.json > results/table4/PARAMS.md` |
| Fig. 5 (and Figs. 9, MRL) | SWANN: `results/frontier/frontD_<c>_L<L>.json`; CAGRA (C++): `results/frontier/cuvs16_<c>_<graph>_cpp.json` (`G_cagra64` own graph, `G_gpipnn_1.2_r4` GPiPNN tuned, `G_phi` ours), returned ids `*_cpp_ids.npz` where under 1 MB | `bench/summarize.py --merge "results/frontier/frontD_<c>_L*.json" --vs results/frontier/cuvs16_<c>_G_cagra64_cpp.json` |
| Table 2 | rows 2–3: `results/table2/attrib7u/<c>_r{2,3}_*_tc_L*B4096.json` and `results/table2/attrib7/<c>_r{2_rand,34}_cagraG_fp16_L*B4096.json`; row 4: `attrib7/<c>_r34_cagraG_fp16_L*.json`; row 5: `attrib7/<c>_r5_*`; rows 6, 7: `attrib7/<c>_r6_*`, `attrib7/<c>_r7_*`; row 8: Fig. 5's `frontD_<c>_*`; rows 1, 9: `cuvs16_<c>_G_cagra64_cpp.json`, `cuvs16_<c>_G_phi_cpp.json` | `results/table2/table2_<c>.json`: see the command below |
| appendix "Claim modes" | `results/claim_modes/<c>_front.json` (whole set), `<c>_lowb.json` (batch 1, 10) | `python bench/claim_modes.py --front results/claim_modes/<c>_front.json --lowb results/claim_modes/<c>_lowb.json --out results/claim_modes/claim_modes_<c>.json` |

Table 2 from the released files:

```bash
A=results/table2
python bench/attribution.py --results results --corpus $c \
    --cagra results/frontier/cuvs16_${c}_G_cagra64_cpp.json --cagra-ours results/frontier/cuvs16_${c}_G_phi_cpp.json \
    --r2 "$A/attrib7u/${c}_r2_rand_cagraG_fp16_tc_L*.json" "$A/attrib7/${c}_r2_rand_cagraG_fp16_L*B4096.json" \
    --r3 "$A/attrib7u/${c}_r3_near_cagraG_fp16_tc_L*.json" "$A/attrib7/${c}_r34_cagraG_fp16_L*B4096.json" \
    --r34 "$A/attrib7/${c}_r34_cagraG_fp16_L*.json" --r5 "$A/attrib7/${c}_r5_*.json" \
    --r6 "$A/attrib7/${c}_r6_*.json" --r7 "$A/attrib7/${c}_r7_*.json" \
    --r8 "results/frontier/frontD_${c}_L*.json" --out $A/table2_$c.json
```

The paper rounds throughput against SWANN as well (SWANN down, CAGRA up, to
three significant figures). Rows 2–7 of Table 2 (marked † in the paper) were
measured with the kernel before its duplicate-safe lists (the seed claims and
the list check of `local_search.cu`); every other SWANN number above was
measured with this kernel. Returned-id files larger than 1 MB are not in the
repository; `results/excluded_files.tsv` lists them with their SHA-256.

**Kernel version.** `swann/csrc/local_search.cu` is the kernel that measured
Table 4, its DBPedia twin and the claim-mode comparison (claims at evaluation
and at expansion, duplicate-safe lists, SynQ on int8 MMAs), with two more
scorers selected at run time, `dp4a` (`scoring="dp4a"`, from the kernel of the
SynQ ablations) and FP16 MMAs (`scoring="fp16mma"`); the `"mma"` path does not
execute either. The whole-set SWANN results (Fig. 5, Table 2 row 8) were
measured with the same kernel before claims at expansion were added; its claims
at evaluation are that path unchanged (checked on fixed settings: identical
results at V = 1, recall within run-to-run variation at V > 1).

### Verify

CPU only (no GPU job): compile the extension and import the package.

```bash
TORCH_CUDA_ARCH_LIST=12.0 python -c "from swann._ext import search_ext; search_ext()"   # or 8.0, 9.0
python -m py_compile $(git ls-files '*.py')
python bench/table4/summary.py results/table4/msmarco-oai3072 results/table4/dbpedia-oai3072   # Table 4 from the raw files
```

On a GPU (correctness, then a short timing smoke test):

```bash
pytest tests/                                     # includes: claim modes, duplicate-free lists,
                                                  # SynQ int8 MMA == dp4a == FP16 MMA bitwise
python bench/table4/swann_tune.py --data $DATA/msmarco-oai3072 \
    --grid results/claim_modes/msmarco-oai3072_lowb.json --batches 1 --targets 0.99 --lat-nq 100 \
    --out /tmp/swann_smoke.json                   # expect p50 near 0.28 ms on an RTX PRO 6000
```

## Citation

If you use this code, please cite our paper:

```bibtex
@article{swann,
  title   = {Intra-Query Parallelism for {GPU} Graph {ANN} Search with Tensor Cores},
  author  = {Anonymous},
  journal = {Proceedings of the VLDB Endowment},
  year    = {2026}
}
```
