# Handoff: Tensor Core (MMA) distance kernels for SWANN — for the manuscript

Audience: the agent writing the SWANN paper (rev3 draft). This note gives you what was built, the algebra, how it was verified, the measured numbers **with their conditions**, and what must not be claimed yet. All measurements are on **one A100-SXM4-80GB** (not the paper's RTX PRO 6000), so treat every number as provisional until it is re-measured on the paper's device.

## 1. The problem the paper can now address

Graph expansion is a GEMV, not a GEMM: one query against a gathered set of neighbours. There is no M dimension for an MMA, so every GPU graph search we surveyed (CAGRA, GGNN, SONG, GANNS, BANG, PilotANN, Jasper, CAGRA multi_cta) uses Tensor Cores only in construction, batched brute force, LUT builds or rotations, never inside neighbour expansion. The draft itself (Table 7, §5.8) observes that the 4-bit traversal runs at 544 GB/s, "limited by per-candidate work rather than bytes". That is exactly the regime where Tensor Cores can help.

Key idea: **the M dimension comes from the query, not from a batch of queries.** The query is quantised and split into bit-planes or nibble rows, and those rows fill the MMA's M side. A single query, and a single branch, therefore issues real MMAs. No batching across queries is needed and no data low-rank assumption is made.

Two variants were built.

## 2. Variant A: 4-bit traversal on int4 MMA (the one to put in the paper)

Code: `swann/csrc/local_search.cu`: `mma_u4`/`tc4_tile` (int4 form), `mma_u8`/`tc8_tile` (int8 form), the `if (TC || TP2)` block in `advance_body`. Python: `swann.tensor_cores("auto"|"int4"|"int8"|"off")` (auto: int4 on sm_80-89, int8 from sm_90). Benchmark: `bench/tc4_bench.py`.

**Algebra.** Stored codes are the paper's nib4 format: rotated vector, 16 levels, offset-binary n ∈ {0..15} representing n − 8, per-vector scale sc. The query (rotated, fp32) is quantised once per launch to 12 bits:

- q_i ≈ lo + δ·qq_i, with qq_i ∈ [0, 4095] and qq_i = 256·r0_i + 16·r1_i + r2_i (three 4-bit rows).

Then

- Σ_i q_i (n_i − 8) = lo·(Σn − 8d) + δ·(S − 8·Σqq), where S = 256·C0 + 16·C1 + C2 and Σn = C3.

C0..C3 are the four row results of one `mma.sync.m16n8k64.row.col.s32.u4.u4.s32` chain:
- A rows 0–2 are the query nibble rows; row 3 is all ones and yields Σn.
- B is the candidates' packed codes **straight from memory, with no unpacking**.

The integer combination is done in int64 to avoid cancellation. Distance = 1 − sc·(that sum). Twelve query bits cost the same number of MMAs as four, because the tile has 16 rows and only 4 are used.

**Kernel structure (one expansion):**
1. One thread per neighbour does the visited/claim/cache decisions; this logic is unchanged.
2. The fresh candidates are compacted into a list.
3. Each warp scores 8 candidates per tile (d/64 MMAs per tile).
4. Lanes 0–3 finish the distances and publish to the shared table exactly as before.

The rescore against fp16 (depth 32) is unchanged.

**Fragment layout (verified).**
- Lane (g = lane/4, t = lane%4) holds:
  - A row g: columns 8t..8t+7 in a0 and 32+8t.. in a2;
  - B column g: the same k ranges in b0/b1;
  - C row g: columns 2t, 2t+1.
- Each lane loads one uint4 (code words 16k+4t … +3) and feeds two MMAs; A uses the same k-permutation.
- Requires d % 128 == 0.

**Verification.**
- **Distances:** on 48,000 queue entries from real searches, the kernel's distance equals the integer 12-bit-query formula (max abs error 5e-5, which is float rounding). It differs from the original fp16-query nib4 distance by RMS 1.6e-5, against a distance spread of 0.077.
- **Recall:** recall@10 after the fp16 rescore is unchanged (0.9887 vs 0.9887, 2000 queries, V=8, ε=0.1).

**Measured** (MS MARCO 1M, Cohere embed-english-v3, d=1024, 10k queries, batch 10,000, graph G_d64, L=12, B=64, elide_visited, A100):

| stage | 4-bit (CUDA cores) | 4-bit + Tensor Cores |
|---|---:|---:|
| search kernel | 75.3 ms | **45.9 ms (1.64×)** |
| end-to-end QPS ratio at recall 0.95 / 0.99 / 0.995 | 1 | 1.24 / 1.35 / 1.42 |

- The end-to-end ratio is lower than the kernel ratio only because of about 47 ms of fixed stages in our harness: seed selection, rotation and rescore, in un-tuned fp32. Re-measurement with the paper's TF32 selection and folded rotation is pending.
- The number of distance evaluations is unchanged, so the gain is per-candidate compute.

**What the paper can say once re-measured on its device:**
- "The 4-bit traversal is bound by per-candidate decode work (Table 7)."
- "SWANN feeds the packed codes directly to int4 Tensor Core MMAs with the query split into nibble rows, removing the decode."
- "The search stage is X× faster at equal evaluations and equal recall."

**Blackwell (sm_120) — verified from SASS (nvcc 12.8), and the resulting int8 mode.**

| PTX | sm_80 (A100) | sm_90 (H100) | sm_120 (RTX PRO 6000) |
|---|---|---|---|
| `mma.m16n8k64.u4` | native `IMMA.16864.U4` | 2x `IMMA.16832.U8` + 26 int ops | 2x `IMMA.16832.U8` + 18 `LOP3`/`SHF` (**emulated**) |
| `mma.m8n8k128.b1.and.popc` | native `BMMA` | native `BMMA` | 4x `IMMA.U8` + 15 int ops (**emulated**) |
| `mma.m16n8k32.u8` | native | native | native |

So on the paper's device the int4 form is emulated, and `set_tc4(2)` selects an **int8 MMA** form, native on all three. This should be the default on Blackwell.
- **Codes:** widened in registers, three ALU ops per 8 values: `w & 0x0F0F0F0F` gives the even coordinates and `(w >> 4) & 0x0F0F0F0F` the odd ones. This is much cheaper than the exponent-trick decode, which is one op per value plus an FMA.
- **Candidates on M:** sixteen per MMA (`g` and `g+8`).
- **Query on N:** byte planes holding the high 4 bits of the 12-bit query, a ones column (giving the sum of n), and the low 8 bits.
- **Score:** the same formula as the int4 form, accumulated in int32 without overflow at d = 4096.
- **Verified:** it matches the integer formula on 48k entries (max err 5e-5), and recall after the rescore is unchanged.

**A100 end-to-end** (MS MARCO 1M, batch 10,000, elide_visited, equal recall, includes selection + rotation + rescore):

| | int4 mode (`set_tc4(1)`) | int8 mode (`set_tc4(2)`) |
|---|---:|---:|
| QPS vs CUDA-core nib4 | 1.27–1.45x | 1.20–1.33x |

On A100, int4 is slightly faster because it is native there. On RTX PRO 6000 only the int8 mode should be measured and reported.

Microbench (estimator only, A100): the u4 and i8 forms both reach about 1.78 TB/s (HBM) at d = 1024, against 0.9–1.0 TB/s for the CUDA-core nib4 loop. That is 2–4.5x from HBM and 4–9x from L2.

8-bit vs 12-bit query: no measurable difference after the fp16 rescore. Top-10 overlap with the fp16-query reference is 0.997–0.999 at 8 bits and 1.0 at 12 bits; recall@10 after rescoring is identical. 12 bits costs nothing extra, so it is the default.


**Update — occupancy split and fused rescore (A100, MS MARCO 1M, Cohere d=1024).**

Two changes:
- **Separate instantiation for the Tensor Core path** (`advance_tc_kernel`, `__launch_bounds__(128, 8)`, 64 registers). At the narrow arm's 12 blocks (40 registers) its tile state spilled to the stack. The CUDA-core nib4 kernel keeps 12 blocks and has the TC code compiled out.
- **The rescore as one kernel** (`rerank_fused`, one block per query): dedup by id, then the top `depth` by the 4-bit score, then the fp16 rescore, then top-k. It took 20.1 ms at a batch of 10,000 as torch launches and now takes 0.9–1.3 ms. The top-10 set is identical for 99.8% of queries (the difference is which copy of a node held by several branches is kept), and recall is unchanged.

The same fused rescore is used for both 4-bit arms below. Batch 10,000; interpolated Pareto QPS; times include seed selection, rotation, search and rescore:

| recall@10 | CAGRA fp16 | SWANN fp16 (orig) | SWANN 4-bit (CUDA cores) | **SWANN 4-bit + int8 TC** | vs CAGRA | vs 4-bit |
|---|---:|---:|---:|---:|---:|---:|
| 0.95 | 284k | 348k | 528k | **905k** | 3.19x | 1.71x |
| 0.99 | 86k | 133k | 213k | **358k** | 4.16x | 1.68x |
| 0.995 | 49k | 96k | 150k | **269k** | 5.47x | 1.80x |

Caveats:
- **Batch 100 is not reported.** Another process ran on the GPU outside our measurement lock (logged), and batch-100 timings moved by 2.4x with it. In isolation the 4-bit int8-TC pipeline runs about 1.25 ms per batch of 100 at V=8, ε=0.1 (about 80k QPS).
- **The CAGRA numbers came from an earlier, quiet run.** Interference during the SWANN runs could only lower the SWANN-to-CAGRA ratios, not raise them.


**At d = 4096 the gain is larger** (Qwen3-Embedding-8B, DBpedia 200k docs, 400 queries, batch 400, graph degree 96, A100; the modes were interleaved in one process, so the ratios hold even though another GPU process was running):

| recall@10 | 4-bit (CUDA cores) | 4-bit + int4 TC | 4-bit + int8 TC | int8 TC vs CUDA cores |
|---|---:|---:|---:|---:|
| 0.95 | 65k | 224k | 209k | 3.20x |
| 0.99 | 65k | 193k | 179k | 2.75x |
| 0.995 | 55k | 171k | 140k | 2.52x |
| 0.998 | 37k | 108k | 101k | 2.73x |

The decode work per candidate grows with d, so removing it pays more at the paper's 3072/4096-d corpora than at 1024. Correctness at d = 4096 was checked the same way as at d = 1024: the integer formula matches on 38k entries (max err 2.9e-5), and recall after the rescore is 0.9983 in all three modes.



**MS MARCO with Qwen3-Embedding-8B (d = 4096), real queries** (A100):
- **Corpus:** BEIR MS MARCO passages, 1M documents (all 7,433 dev-relevant passages plus a uniform sample).
- **Queries:** the 6,980 real dev queries, encoded with the retrieval instruction and submitted as one batch.
- **Graph:** G_d64.
- **Times** include every stage.

| recall@10 | CAGRA, tuned | CAGRA, untuned | SWANN fp16 (orig) | SWANN fp16 + TC | SWANN 4-bit (CUDA cores) | SWANN 4-bit + int8 TC |
|---|---:|---:|---:|---:|---:|---:|
| 0.95 | 188k | 113k | 144k | 465k (2.5x) | 268k | 481k (2.6x)* |
| 0.99 | 55k | 11.7k | 84k | 180k (3.3x) | 140k | 259k (4.7x)* |
| 0.995 | 24k | not reached | – | 77k (3.2x) | 69k | 157k (6.5x)* |

Ratios in parentheses are against **tuned** CAGRA.
- **Tuned CAGRA:** cuVS fp16 on its own graph built with `nn_descent`, swept over itopk up to 2048 with `multi_cta`. `single_cta` refuses itopk > 512; that limit, not a crash, was why the first sweep stopped there.
- **SWANN fp16 + TC** comes from the same run as tuned CAGRA. \* The 4-bit columns come from a separate run (`bench/tc4_bench.py`); a same-run re-measurement is pending.
- **Correction.** An earlier version of this section compared against untuned CAGRA: default `ivf_pq` graph, itopk ≤ 512. It quoted 22x at recall 0.99. Against tuned CAGRA the ratio is 3.3–4.7x.
- **Real queries are harder for every graph search.** They are short questions with an instruction prefix, out of distribution for a passage graph. Even tuned CAGRA falls to 55k QPS at recall 0.99.

**Same-graph comparison** (fp16, same run; the speedup comes mostly from the search):

| | MS MARCO d=4096 | MS MARCO d=1024 | NYTimes |
|---|---:|---:|---:|
| SWANN search / CAGRA search, both on CAGRA's `nn_descent` graph | 2.5–2.95x | 1.9–2.3x | 1.4–2.2x |
| SWANN search / CAGRA search, both on SWANN's graph | 1.8–2.5x | 1.6–1.9x | 1.3–2.5x |

With the search fixed, swapping CAGRA's graph for SWANN's:
- **SWANN search:** ~1.0x up to recall 0.97; 1.2x at 0.99 and 1.5x at 0.995 (d=4096).
- **CAGRA search:** 1.1–1.8x.

SWANN's exact-candidate graph builds in 3–6x the time of CAGRA's `nn_descent` graph (d=4096: 137 s vs 44 s; provisional). Pruning CAGRA's candidates with SWANN's rule does not reproduce its quality: at recall 0.99 on d=4096, 33k QPS vs 180k with exact candidates. The graph's advantage comes from the exact candidates.

Within SWANN, the Tensor Cores give:
- 1.8–2.3x on the 4-bit path;
- 3x on the fp16 path, where most of the gain is `cinit` cutting exact evaluations at d = 4096.

## Running on other GPUs

Both Tensor Core paths build and run from sm_70 up. The extension is compiled
for the GPU that is present (`TORCH_CUDA_ARCH_LIST` overrides), and the engine
is chosen from what that GPU runs natively. The table below comes from SASS
(nvcc 12.8); "emul." means ptxas rewrites the instruction into int8 MMAs plus
ALU operations.

| GPU (arch) | int4 MMA `m16n8k64.u4` | int8 MMA `m16n8k32.u8` | binary MMA `m8n8k128.b1` | 4-bit path, `auto` | fp16 filter, `auto` |
|---|---|---|---|---|---|
| V100, T4 (sm_70/75) | – | – | – | CUDA cores | CUDA-core popc |
| A100, A10/30x0, L4/L40/40x0 (sm_80/86/89) | native | native | native | int4 | binary MMA |
| H100 (sm_90) | emul. | native | native | int8 | binary MMA |
| B200, RTX 50x0 / PRO 6000 (sm_100/120) | emul. | native | emul. | int8 | binary MMA (emul.); `SWANN_CODE_ENGINE=popc` to compare |

Controls:
- 4-bit path: `swann.engine.tensor_cores("auto"|"int4"|"int8"|"off")` or `SWANN_TC4`. In `auto` mode the path falls back to CUDA cores without an error when the corpus does not fit (d % 128 != 0, L2 metric, or a sign-code filter); an explicitly requested mode raises an error instead.
- fp16 filter: `swann._engine.code_engine("auto"|"mma"|"popc")` or `SWANN_CODE_ENGINE`.

Every engine computes the same integers, so changing the engine changes speed only, never results. Checked on an A100:
- int4 vs int8 against the integer formula;
- popc vs binary MMA: ids, distances and counters bit-identical.

The CUDA-core popc filter runs at 0.84x the MMA filter's QPS there.

Builds for sm_70/75/80/86/89/90/100/120 succeed in one pass for both packages. Run-time behaviour has been measured only on the A100.

The fused rescore also has an fp16 MMA form (`rerank(..., mma=True)`: A rows hold fp16(q) and fp16(q − fp16(q)); B is the candidates' fp16 rows). It agrees with the CUDA-core form on 99.99% of top-10 sets but is not faster: 0.96 vs 0.87 ms at a batch of 10^4, and 0.091 vs 0.087 ms at 100. It is off by default, because the rescore is memory-bound.

## When the Tensor Cores make it faster, and why

The cost of scoring one candidate during an expansion is the bytes read plus the work done per candidate. Tensor Cores change only the second term.

- **4-bit traversal: the per-candidate work dominates.**
  - The code is d/2 bytes, but the CUDA-core decode costs about one operation per coordinate plus an FMA. The draft's Table 7 shows the consequence: 544 GB/s.
  - The int4/int8 MMA reads the packed code as it is stored and removes the decode.
  - The gain grows with d, because decode work scales with d: 1.2–1.4x at d=256 (NYTimes), 1.7–1.8x at d=1024 (MS MARCO Cohere), 1.8–3.2x at d=4096.
  - The gain grows with the recall target, because more evaluations per query means a larger share of time in distance work.
- **fp16 traversal: the bytes dominate.**
  - The exact distance reads 2d bytes per candidate and is bandwidth-bound. A padded fp16 MMA ties with CUDA cores, so the Tensor Cores cannot speed the exact distance itself.
  - Instead they make a filter affordable. The 1-bit code is d/8 bytes, and the shipped scalar estimate of it was instruction-bound and made search slower.
  - On the binary MMA, the estimate removes about half of the exact evaluations, and `cinit` removes 35–80% more at the first expansion of each branch.
  - The gain is largest when exact evaluations dominate the time: high d, high recall, large batches.
- **Small batches.** A query's blocks are latency-bound. The Tensor Core paths still help (1.2–1.3x at a batch of 100), but fixed costs such as seed selection, state setup and launches dilute the gain. CUDA graphs reduce those fixed costs further.
- **Where they do not help.**
  - The fp16 exact distance and the rescore, which are both memory-bound.
  - Very small d, where there is little per-candidate work to remove.

## 3. Variant B: fp16 traversal with a Tensor Core prefilter (supporting result)

Code: `swann/csrc/local_search.cu`: `code_tile_mma` / `code_tile_popc` and the `TP2` branch of the expansion; on by default for fp32/fp16 corpora with sign codes (`swann.Index(storage="fp16")` builds them). The measurements in this section were taken on the earlier kernel (branch `tc-two-phase`), which also had the PIPE load-ahead and 16-wide tiles; the port keeps the two-phase structure, the binary-MMA and popc engines, `cinit`, and the 64-register Tensor Core instantiation, which carried most of the gain.

**How it works:**
- **Codes:** a 1-bit sign code of (x − μ) is kept beside the fp16 corpus.
- **Estimate:** the query is quantised to 8 bits and split into 8 bit-planes. Then ⟨q, b⟩ = Σ_j 2^j·popc(plane_j & b), which is one `mma.m8n8k128.b1.and.popc` per 8 candidates per 128 dimensions (rows = query planes, columns = candidates).
- **Filter:** candidates whose estimate exceeds the frontier limit plus a margin are never read in full.
- **Two-phase expansion:**
  1. probe all neighbours in parallel;
  2. estimate on Tensor Cores;
  3. compute exact distances only for survivors, packed densely onto the teams.

**Findings:**
- The shipped sign-code filter, a scalar bit loop, made search **slower**: −37 to −41% QPS while halving evaluations, because the loop is instruction-bound.
- The b1 MMA engine is 40–100× faster than that loop and 1.4–2.6× faster than a CUDA-core popcount version; it is verified bit-exact against popc.
- Exact evaluations per query drop by about 2× (e.g. 4570 → 2132).

**MS MARCO (d=1024, fp16, A100), interpolated Pareto ratios:**

| batch 10,000 | recall 0.95 | recall 0.99 | recall 0.995 |
|---|---:|---:|---:|
| SWANN + TC vs original SWANN | 1.83× | 1.74× | 1.85× |
| SWANN + TC vs CAGRA (fp16) | 2.24× | 2.68× | 3.62× |

- Of the gain over the original SWANN, about 1.4–1.5× is the two-phase restructuring plus load-ahead distances (no Tensor Cores) and about 1.2–1.3× is the Tensor Core filter.

## 4. What not to claim (yet)

- No number above comes from the paper's GPU, its corpora (MS MARCO-O/-Q at 3072/4096-d) or its protocol (full L/V/ε sweep, 2000 queries, tie-aware recall, best-of-3). Our MS MARCO is Cohere 1024-d.
- The end-to-end 4-bit numbers will change after the harness is aligned with the paper's TF32 selection and folded rotation.
- Small-batch (100) numbers were measured under CPU contention and are not usable.
- The b1 sign-code filter of Variant B is emulated on sm_120 (table above); on Blackwell it would need the same int8 rewrite before it can be claimed there.
- On A100, ordinary fp16 exact distances read from HBM do not benefit from Tensor Cores (padded-M fp16 MMA ties with CUDA cores). Tensor Cores help only where per-candidate work, not bytes, is the bottleneck: the 4-bit decode and the 1-bit estimate. This is consistent with the draft's cost model and should be stated that way.

## 5. Related-work positioning

- Bit-plane AND+popcount scoring is known: RaBitQ, GPU IVF-RaBitQ (PVLDB 19), CPU only or on CUDA cores.
- Byte-plane int8 MMA on CPU AMX: KatoANN.
- Padded-M Tensor Core decode kernels: LLM inference (Marlin, BitDecoding).

Not found in any surveyed work:
- Tensor Cores inside graph neighbour expansion;
- query bit-planes or nibble rows as the MMA's M dimension for ANN distance;
- packed 4-bit ANN codes fed directly as int4 MMA operands.

Full survey with links: `docs/tc-mma-survey.md` on this branch.
