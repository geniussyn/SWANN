# Handoff: Tensor Core (MMA) distance kernels for SWANN — for the manuscript

Audience: the agent writing the SWANN paper (rev3 draft). This note gives you what was built, the algebra, how it was verified, the measured numbers **with their conditions**, and what must not be claimed yet. All measurements are on **one A100-SXM4-80GB** (not the paper's RTX PRO 6000), so treat every number as provisional until it is re-measured on the paper's device.

## 1. The problem the paper can now address

Graph expansion is a GEMV, not a GEMM: one query against a gathered set of neighbours. There is no M dimension for an MMA, so every GPU graph search we surveyed (CAGRA, GGNN, SONG, GANNS, BANG, PilotANN, Jasper, CAGRA multi_cta) uses Tensor Cores only in construction, batched brute force, LUT builds or rotations, never inside neighbour expansion. The draft itself (Table 7, §5.8) observes that the 4-bit traversal runs at 544 GB/s, "limited by per-candidate work rather than bytes". That is exactly the regime where Tensor Cores can help.

Key idea: **the M dimension comes from the query, not from a batch of queries.** The query is quantised and split into bit-planes or nibble rows, and those rows fill the MMA's M side. A single query, and a single branch, therefore issues real MMAs. No batching across queries is needed and no data low-rank assumption is made.

Two variants were built.

## 2. Variant A: 4-bit traversal on int4 MMA (the one to put in the paper)

Code: branch `tc-mma` (on top of `dev-gpuann`), file `gpuann/csrc/local_search.cu`: `mma_u4`, `tc4_tile`, the `if (TC)` block in `advance_kernel`. Python toggle: `engine.ext().set_tc4(1)`. Benchmark: `bench/tc4_bench.py`.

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

**Risk:** whether sm_120 (RTX PRO 6000 Blackwell) runs `mma.sync` .u4/.s4 at full rate is **unverified**; Hopper-class parts de-emphasised int4. If it is slow there, the fallback on Blackwell is the FP4/e2m1 `.kind::f8f6f4` MMA path, which has not been tried.

## 3. Variant B: fp16 traversal with a Tensor Core prefilter (supporting result)

Code: `swann` main-line kernel, branch `tc-two-phase` (on top of `main`): `warp_code_tile`, `advance2_kernel`, `team_dist_ahead`. Not yet ported to `gpuann`.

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
