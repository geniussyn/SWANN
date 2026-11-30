# Survey A: Tensor Cores (and friends) for single-query graph expansion in SWANN

Scope: every route found to put MMA hardware (or MMA-like tricks) into the per-expansion
scoring of SWANN (one query, V=32 branches, D=64 neighbours of a degree-96 graph per expansion,
d = 1024..4096, fp16/fp32 vectors, optional 1-bit sign-code prefilter computed with a scalar bit loop).
Target: A100 (sm_80). No GPU was used for this survey.

Legend: **[V]** verified from the source text during this survey; **[P]** verified only from search
snippets / secondary summaries; **[U]** from prior knowledge, not re-verified here.

---

## 0. The arithmetic that frames everything (A100, dense peak numbers [U, A100 whitepaper])

| path | peak | per-op data | notes |
|---|---|---|---|
| FP32 FFMA (CUDA cores) | 19.5 TFLOP/s | – | SWANN's current fp16→fp32 dot product |
| FP16 HMMA m16n8k16 | 312 TFLOP/s | – | with M padded 1→16: 19.5 TFLOP/s effective = break-even with FFMA |
| INT8 IMMA m16n8k32 / m8n8k16 | 624 TOPS | – | M=1 padded to 8: 78 TOPS (4x FFMA) |
| INT4 IMMA m8n8k32 | 1248 TOPS | – | M=1 padded to 8: 156 TOPS |
| **B1 BMMA m8n8k128 / m16n8k128 / m16n8k256 (.and.popc)** | **4992 TOPS** | – | **with M = 8 query bit-planes: fully used** |
| HBM2e | ~1.6–2.0 TB/s | | SWANN measured 1.76 TB/s on the fp16 path |

Consequences:
1. A full-precision fp16 GEMV from HBM has ~1 FLOP/byte; the FFMA:bandwidth balance point of the A100 is ~10 FLOP/byte.
   SWANN's own comment says the fp16 path hits 1.76 TB/s. **Tensor Cores cannot speed up a
   bandwidth-bound GEMV over HBM.** They help only where (a) data is already on-chip (smem / L2 hits /
   the cross-branch cache), (b) decode/convert ALU work dominates (sub-byte codes), or (c) latency of
   the per-expansion critical path matters (fewer instructions per expansion).
2. The 1-bit prefilter reads 1/32 of the bytes but SWANN's scalar bit loop does ~1 FADD + 1 test per
   *bit*: 1024 conditional FADDs per candidate at d=1024. That makes it **ALU-bound**, which is exactly
   where a different arithmetic form pays (bit-plane popcount, then b1 MMA).
3. Back-of-envelope per expansion (64 candidates, d=1024, 8-bit query):
   - scalar bit loop: 64 x 1024 = 65,536 predicated FADDs.
   - bit-plane AND+POPC on CUDA cores: 64 cand x 32 words x 8 planes = 16,384 (AND, POPC) pairs
     (4 planes → 8,192). A100 POPC is ~16/clk/SM [U] → ~512–1024 clk/SM.
   - b1 MMA m16n8k256: 64x1024x8 bit-MACs / (16x8x256) = 16 MMAs (m8n8k128: 64 MMAs) → tens of clocks.
   So bit-plane popcount already removes ~90% of the arithmetic; BMMA removes most of the rest. Whether
   that shows up end-to-end depends on whether the expansion is ALU-bound at all (the kernel comment says
   per-expansion *fixed* cost — bitonic sort barriers — dominates in wide fan-out). **Profile the prefilter
   phase's issue-slot share before investing.**

---

## 1. GPU ANN systems and where (if anywhere) they use Tensor Cores

| system | venue | where MMA is | search-time expansion on TC? |
|---|---|---|---|
| **CAGRA** (Ootomo et al., arXiv 2308.15136, ICDE'24) | | No TC in search; team ("warp splitting", 8-thread teams) dot product, forgettable hash; build uses IVF-PQ or NN-Descent kNN graph [P] | No |
| **cuVS IVF-Flat** | | Coarse quantizer = GEMM (queries x centroids) [U]; list scan on CUDA cores over an **interleaved layout: groups of 32 vectors (kIndexGroupSize=32) interleaved in veclen=16/sizeof(T) chunks**, one thread per vector [V docs] | No — but this is a GPU PDX-like layout (see §2) |
| **cuVS IVF-PQ / FAISS GPU IVF-PQ** | | coarse search & (FAISS) precomputed term tables via GEMM; residual LUT per (query, probe) built in smem; FAISS `interleavedLayout` "GEMM-backed computation of PQ code distances", MM code distance auto-enabled for non-specialised dims/subquantizer [V FAISS docs]. Whether those GEMMs hit TC depends on cuBLAS precision [U] | No (LUT built by GEMM only when batched) |
| **FAISS GPU brute force** | | cuBLAS GEMM of query batch x database, then k-select [U] | batch only |
| **GGNN** (Groh et al., arXiv 1912.01059, TBD'22) | | none; one block per query, exact distances [P] | No |
| **SONG** (ICDE'20), **GANNS**, **CUHNSW** | | none [P via Jiang & Chen study] | No |
| **BANG** (billion-scale, PQ on GPU, graph on CPU) | | PQ LUT in smem; distance share drops to 30–40% [P via 2602.16719] | No |
| **PilotANN** (arXiv 2503.21206, KDD'26?) | | GPU traverses subgraph on **SVD-reduced vectors**; entry selection "using techniques similar to GEMM" [P] | No explicit TC |
| **Jasper** (McCoy, Wang, Pandey, arXiv 2601.07048) | | First GPU RaBitQ in a Vamana graph; "requires only sequential memory access, simple arithmetic, and requires no lookup tables"; one block (best 32 threads) per query; up to 1.93x CAGRA, roofline 5.0–6.2 FLOP/byte, ≤1.83 TFLOP/s [V] | **No TC** (no mention) [V] |
| **GPU IVF-RaBitQ** (Shi et al., arXiv 2602.23999, PVLDB 19) | | GEMM only for rotation and query–centroid distances. List scan: query quantised to B_q bits, **inner product split into B_q bit-plane binary dot products via AND+POPC (MSB weight −2^(B_q−1))**, or a LUT mode (U=4-dim groups, 16-entry fp16 tables in smem); 1-bit codes stored *dimension-group-major within a cluster* (per 32-dim group all vectors' words contiguous → 128-B transactions); ex-codes (8 bit) only for 1-bit survivors; 3.0–3.3x CAGRA QPS at R≈0.95 [V] | **No TC** [V] |
| **Tagore / GNN-Descent** (arXiv 2508.08744, SIGMOD'26) | | **Local join of NN-Descent as MMA on TCs**, partial distance matrices in warp registers; phase-2 "vector-matrix multiplication is executed via CUDA Cores" [V] | construction only |
| **CMANNS** (NJU, SIGMOD'26, cs.nju.edu.cn/tianchen/lunwen/2026/sigmod26-CMANNS.pdf) | | "mixed-precision Tensor Core kernels with FP32 accumulation" for graph construction [P] | construction only |
| **JUNO** (ASPLOS'24, arXiv 2312.01712) | | RT cores for PQ-subspace thresholding + TC pipelined (cuBLAS) [P] | IVF-PQ, batch |
| **FaSTED** (Curless & Gowanlock, arXiv 2508.21230) / **TED-Join** (Gallet & Gowanlock, arXiv 2209.11287) | | Euclidean distance self-join on TC (FP16-32 / FP64); ‖a‖²+‖b‖²−2ab trick; FaSTED up to ~150 TFLOP/s claimed [P] | batch join only |
| **Ahle & Silvestri, "Similarity Search with Tensor Core Units"** (SISAP'20, arXiv 2006.12608) | | theoretical TCU model: JL projection and similarity join as dense √m x √m MMAs, Ω(√m) speedup [P] | theory, batch |
| **KatoANN** (Cho & Kim, arXiv 2610.27508, CPU AMX) | | batches queries (M = queries) against SQ16 codes **split into high-/low-byte INT8 planes**; rank by high byte only, refine survivors with low byte [V abstract] | CPU, M from query batch |
| **SymphonyQG** (Gou, Gao, Xu, Long, arXiv 2411.12229, SIGMOD'25) | | CPU; **each vertex stores its R neighbours' RaBitQ codes (replicated, re-centred on the vertex) packed in FastScan batches of 32, degree forced to a multiple of 32**; one expansion = one FastScan batch, no re-rank; 1.5–4.5x best baselines, 3.5–17x HNSWlib [V] | CPU SIMD (PSHUFB LUT) |
| NGT-QG (Yahoo Japan) | | predecessor of SymphonyQG: per-node neighbour PQ codes for 4-bit FastScan, needs re-rank [P] | CPU |

Studies: Jiang & Chen "An Experimental Study of GPU-Based Graph ANN Search Algorithms" (HardBD&Active'25) only remarks that
batched query-vs-set distances "can be formulated as matrix multiplication ... leverage the GPU's tensor cores" [V];
the 2026 taxonomy (arXiv 2602.16719) mentions TCs only as hardware; says distance calculations dominate [V].

**Bottom line for §1:** across every GPU graph ANN system found, Tensor Cores appear only in
(i) graph construction (Tagore, CMANNS, possibly cuVS NN-Descent [U]), (ii) coarse/brute-force/LUT-build
GEMMs that need a query *batch*, (iii) rotations. **No published GPU graph search uses MMA in neighbour
expansion.** Nobody frames it as "TCs idle in graph ANN" explicitly; the closest framing is BitDecoding
(LLM KV cache, arXiv 2503.18773): "existing systems use only CUDA cores for low-bit KV-cache decoding and
leave Tensor Cores idle" — an M=1 decode-attention problem structurally identical to graph expansion.

---

## 2. PDX and dimension-major / vertical layouts

**PDX** (Kuffo, Krippner, Boncz, SIGMOD'25, arXiv 2503.04422) [V]:
- Blocks of vectors stored **dimension-major inside a block** ("stores together the values of each
  dimension within a block", PAX-like). Kernel: outer loop over dims, inner over vectors, one accumulator
  per vector → no horizontal reductions, auto-vectorises. Best block = **64 vectors** on NEON/AVX2/AVX512.
- Distance kernels ~2x faster than SIMD horizontal (abstract says avg 40%; the body gives larger per-d numbers).
- PDXearch: dimension-at-a-time pruning; WARMUP phase fetches dims in growing increments (2,4,8,...),
  PRUNE phase when <20% survive (tracks survivor positions). Speeds ADSampling 5.3x, BSA 3.4x without recall loss.
- **PDX-BOND**: exact, no transform; orders dims by distance to collection mean ("dimension zones").
- Graphs: "its effectiveness is yet to be tested on graph indexes like HNSW. Here, a block could represent
  neighborhoods of the graph." No GPU / TC work.

Related pruning lines: ADSampling (Gao & Long, SIGMOD'23, arXiv 2303.09855 [U]) — random rotation + sequential
hypothesis test every Δd=32 dims; BSA (PCA + error quantiles); DADE (data-aware distance estimation, VLDB'24 [U]);
**Panorama** (arXiv 2510.00566, 2025) [P] — learned orthogonal (Cayley, PCA-warm-started) transform compacting
>90% energy into the first half of dims, progressive Cauchy–Schwarz lower/upper bounds, 2–30x with no recall
loss, integrated into HNSW. Nobody has done these on GPU graph search (no GPU hit found).

GPU analogues already existing: cuVS IVF-Flat interleaved groups of 32 (above); GPU IVF-RaBitQ's per-32-dim-group
contiguous code words (above).

**Implication for SWANN (neighbour-block layout):** store, per node p, the compressed codes of its D=64 neighbours
contiguously (SymphonyQG style; replicated, ~D x code bytes per node: at 1 bit/dim, d=1024 → 64 x 128 B = 8 KiB/node,
i.e. 4x the fp16 vector at d=1024; at d=4096, 32 KiB/node). This
(a) turns 64 random 128-B gathers into one 8-KiB sequential read (TMA/cp.async-friendly, single DRAM page burst),
(b) gives exactly the **B-operand tile** of a b1 MMA (k=128..256 bits x n=8 candidates) — col-major B means
each candidate's 128-bit chunk is 4 consecutive words, so either vector-major or PDX-style "word-group-major
within the block" works; choose the one that makes one warp load = one 128-B line,
(c) enables re-centring the code on p (SymphonyQG) — a *local* residual code that is more accurate than the
corpus-mean sign code at the same bits, and
(d) allows PDX-style progressive prefix evaluation: store the block bit-plane- or dimension-group-major so
the first k dims (after a PCA/energy-compacting rotation à la Panorama) of all 64 neighbours come first; prune
after k dims, only survivors read further.
Cost: memory blow-up ~D/(code fraction); at 1 bit/dim it is acceptable only for d≥2048 or with fewer replicated
neighbours (e.g. first 32 of 64).

---

## 3. Bit-plane / bit-serial arithmetic and binary MMA

- **RaBitQ** (Gao & Long, SIGMOD'24, arXiv 2405.12497) [P/U]: single-vector estimation quantises the rotated
  query to B_q-bit unsigned ints (B_q=4 suffices in the paper [U]) and computes <x_b, q_u> = Σ_j 2^j popc(x_b & q_u^(j));
  batch mode = FastScan (4-dim groups, 16-entry LUT, PSHUFB). **The user's "promising" bit-plane decomposition is
  thus published for CPU (RaBitQ 2024) and for GPU CUDA cores (GPU IVF-RaBitQ 2026, AND+POPC, signed MSB plane).**
  Extended RaBitQ (Gao et al., SIGMOD'25, arXiv 2409.09913) — multi-bit codes, first bit = 1-bit code [U].
- **RaBitQCache** (arXiv 2606.31519) [P]: GPU INT4-query x binary-key product for KV cache with packed 32-bit words
  and bitwise ops — CUDA cores, not TC.
- **Bit tensor cores**: Li & Su, "Accelerating Binarized Neural Networks via Bit-Tensor-Cores in Turing GPUs"
  (TPDS'21, arXiv 2006.16578) — BMMA up to 4.4x over CUTLASS [P]; BSTC (SC'19, soft bit tensor core on CUDA cores) [P];
  **APNN-TC** (Feng et al., SC'21, arXiv 2106.12169) — arbitrary-precision (w1a2, …) GEMM emulated from **int1
  MMAs with AND/XOR + bit-plane combination on Ampere** [P]; **QGTC** (PPoPP'22, arXiv 2111.09547) — any-bit GNN
  aggregation via 1-bit TC bit decomposition [P]; BLEST (arXiv 2512.21967) — BFS via b1 MMA m16n8k256 [P];
  masked binary U-Net on TC (arXiv 2601.11660): BMMA "not exposed by mainstream libraries ... require custom kernels" [P].
- **PTX shapes (sm_80)** [U, check PTX ISA]: `mma.sync.aligned.m8n8k128.row.col.s32.b1.b1.s32.and.popc`,
  `m16n8k128`, `m16n8k256` (.and.popc; .xor.popc deprecated on sm_80+). **Hopper/Blackwell**: sub-byte
  (s4/b1) mma.sync still compiles for sm_90 per a reverse-engineered ptxas table [P], but H100 marketing specs
  list no INT4/binary throughput [U] — **treat b1/int4 TC throughput on H100 and on the RTX PRO 6000 (sm_120) as
  unverified; it may be emulated/slow.** On A100 it is native at 4992 TOPS.
- **No ANN paper found that uses BMMA/IMMA for distance estimation** (several searches; IVF-RaBitQ GPU, Jasper,
  RaBitQCache all use CUDA-core popcount/LUT). ANN-on-BMMA appears unpublished.

### Concrete mapping for SWANN (m8n8k128 .and.popc)
- A (8 x 128, row-major): row j = bit-plane j of the (rotated, offset-to-unsigned) query for dims [k, k+128).
  Built once per query in smem; each lane holds 32 bits.
- B (128 x 8, col-major): column n = candidate n's code bits for dims [k, k+128) = 4 words; lane t holds word
  (t%4) of candidate (t/4) → one coalesced 128-B load per warp if the 8 candidates' codes are contiguous
  (neighbour-block layout) or 8 x 16-B gathers otherwise.
- C (8 x 8 s32): lane t holds C[t/4][2(t%4)], C[t/4][2(t%4)+1] → final <q,b> for candidate n = Σ_j w_j C[j][n],
  w_j = 2^j (MSB −2^(B−1) if signed): 3 shuffle-xor steps across lane groups, or keep per-lane partials.
- d=1024: 8 k-steps per 8 candidates; 64 candidates → 64 MMAs per expansion (16 with m16n8k256, rows 8..15
  can carry a 2nd vector: e.g. planes of q·R for a second rotation, or a second query of the batch).
- Multi-bit codes (ex-RaBitQ, 2–4 bits): put code planes in **N** (columns = (candidate, code-plane)) and query
  planes in **M**; weight 2^(i+j) in the epilogue (APNN-TC scheme). 4-bit code x 4-bit query = 16 bit-products
  per element, still 312 effective "int4-TOPS".
- Alternative: IMMA s4 m8n8k32 with M=1 padded (A = 4-bit query row): 1/8 utilisation = 156 TOPS, no plane
  combine; needs codes stored as 4-bit ints.

---

## 4. Linear-algebra tricks that create an M dimension or cut cost

**4a. Padded-M (accept wasted rows).** LLM batch-1 decode does exactly this: Marlin (Frantar et al., PPoPP'25,
arXiv 2408.11743) uses m16n8k16 with FP32 accum, near-ideal 3.87x over fp16 at batch 1 and up to 16–32 [V snippet];
rule of thumb "<25–50 tensor-core MACs per 4-bit weight keeps it memory-bound" [P]. FlashDecoding++ (arXiv 2311.01282,
MLSys'24) — "flat GEMM", heuristic choice between TC and CUDA cores by shape; padding to 64 wastes >50% [P].
BitDecoding (arXiv 2503.18773): TCs do the MMAs, CUDA cores dequantise; 3x single-batch decode latency [P].
FLUTE (arXiv 2407.10960): LUT-quantised weights, dequant via duplicated smem LUT then TC MMA; 2–4x at batch<32 [P].
LUT-GEMM (Park et al., ICLR'24, arXiv 2206.09557 [U]) and T-MAC (EuroSys'25, arXiv 2407.00088): bit-serial
*table lookup* GEMV — precompute, per group of g query elements, all 2^g partial sums, then each weight bit-plane
indexes the table (CUDA cores / CPU). LUT Tensor Core (MSR, ISCA'25 [U]) — hardware proposal.
**Lesson:** TC at M=1 wins only when the CUDA-core side is busy with decode/convert; for SWANN's fp16 path
(memory-bound, conversion is cheap) padded-M HMMA is break-even on FLOPs (312/16 = 19.5 TFLOP/s) and would only
save the half→float converts and register pressure. For **sub-byte codes it wins** (decode is the cost).
T-MAC/LUT-GEMM's table trick = RaBitQ FastScan = IVF-RaBitQ "LUT mode": the 1-bit prefilter could use a
4-dim/16-entry smem LUT (U=4) instead of the bit loop on CUDA cores as a non-TC fallback.

**4b. Real M sources (ranked by plausibility for SWANN):**
1. *Query bit-planes* (§3) — M = B_q ∈ {4, 8}. Fully fills m8n8k128. Unpublished for ANN.
2. *Code planes / byte planes on the data side* (KatoANN high/low byte; extended RaBitQ planes) — these go in N,
   not M, but they enable **progressive precision**: score all 64 neighbours on plane 0 (MSB/sign), keep survivors,
   then add plane 1, …; the same layout serves prefilter and rerank (no separate fp16 copy for high-recall points,
   as KatoANN argues).
3. *Multi-vector queries* (ColBERT-style late interaction: 32+ token vectors per query) — real M = tokens. Not
   SWANN's workload but a genuine "graph expansion as GEMM" case [U, no GPU graph+MMA paper found].
4. *Cross-query batching on shared nodes* — KatoANN/IVF do it because lists are shared; in a graph, distinct queries
   rarely expand the same node at the same time; SWANN's branches are one query (M=1). Only the seed GEMM
   and hub nodes (high in-degree) see sharing. Low value.
5. *Multiple query transforms*: rows = q under 2 rotations / 2 independent sign codes (multi-sketch estimators reduce
   variance of the 1-bit estimate) → uses the otherwise-idle rows of m16n8k256 for free. Speculative.
6. *Lookahead / multi-parent expansion* (CAGRA's search_width: expand several frontier nodes per iteration) —
   increases N (more candidates per MMA batch), not M; helps amortise per-expansion fixed cost (sort, barriers),
   which SWANN's comments say dominate.

**4c. Structured transforms.** FJLT / SRHT (Ailon & Chazelle, STOC'06 [U]) and Fast Hadamard on TC
(HadaCore, Meta/PyTorch 2024 [U]; Dao's fast-hadamard-transform) make the RaBitQ/ADSampling random rotation of
the query cheap — once per query, so negligible for SWANN either way; GPU IVF-RaBitQ uses GEMM or FHT+Kac walk [V].
A rotation is what makes sign codes unbiased and makes prefix-of-dimensions pruning (Panorama/ADSampling) work.
Kronecker-structured rotations (R = R1 ⊗ R2, 32x32 ⊗ 32x32 for d=1024) apply as two small batched GEMMs — the
only place "reshape into a matrix" is genuinely useful (for the *transform*, not the inner product).

**4d. Tensor-train / CP / reshaping.** TT point-cloud compression + ANN (arXiv 2410.04462) [P] stores the
*whole dataset* in TT format; Oseledets TT (SISC'11). Per-vector reshape/low-rank was already rejected by the user
(flat MP spectrum) — TT of a single 1024-vector reshaped 4x4x4x4x4 has the same problem (no structure in
embedding coordinates), so not recommended. Toeplitz/circulant embedding of a GEMV: <q,x_i> for 64 candidates
cannot be made a dense product without either (i) diagonal-only use of Q_r X_r^T (1/16 utilisation, = padded-M)
or (ii) candidates being shifts of each other (they are not). No free lunch found.

**4e. Global PCA / SVD-reduced traversal**: PilotANN traverses on SVD-reduced vectors on GPU and refines on full
vectors [P] — published version of the "global PCA beats per-vector SVD" finding; with PCA the per-expansion
work is still a GEMV over r dims, i.e. same TC problem in a smaller d.

---

## 5. "Tensor Cores idle" framing

- No graph-ANN paper found that names TC idleness in expansion as the problem. Closest:
  - Jiang & Chen study (2025): batched distance → GEMM/TC, implicitly contrasting with per-query graph search [V].
  - "Graph-based ANN: A revisit" (arXiv 2204.00824): GPU graph search designed for large batches, poor at small batches [P].
  - BitDecoding (LLM): "existing systems ... leave Tensor Cores idle" for M=1 low-bit decode [P] → solution:
    TC for MMA + CUDA cores for dequant, cooperative.
  - Masked binary U-Net (arXiv 2601.11660): BMMA is unexposed by libraries and under-used [P].
- So the "TC in single-query graph expansion" niche appears **open**; the defensible contribution is
  bit-plane-query x neighbour-block sign/ex-codes on BMMA, with the honest caveat that the win is bounded by how
  ALU-bound the prefilter phase is and that BMMA throughput is unverified beyond Ampere/Ada.

---

## 6. Ranked recommendations for SWANN on A100

1. Replace the scalar bit loop with bit-plane AND+POPC (published: RaBitQ, GPU IVF-RaBitQ). Cheap, ~8–16x fewer ALU ops.
2. Then move it to `mma.m8n8k128/m16n8k256.b1.and.popc` with A = query planes (novel for ANN; APNN-TC is the template).
3. Neighbour-block code layout (SymphonyQG/NGT-QG on CPU; PDX's suggested-but-untested graph blocks): one
   contiguous 8-KiB read per expansion = the BMMA B tiles; optionally re-centre codes on the parent node.
4. Progressive planes: sign plane → 2nd/3rd ex-RaBitQ planes or KatoANN-style byte planes for survivors only,
   all as extra N columns of the same MMA; reduces fp16 rerank reads (the real bandwidth cost).
5. Energy-compacting rotation + prefix-dimension pruning (Panorama / ADSampling / PDX-BOND) for the fp16 rerank:
   the only lever on the bandwidth-bound part; no GPU implementation exists.
6. Padded-M HMMA for the fp16 rerank only if profiling shows convert/FFMA issue-bound (unlikely at 1.76 TB/s).
7. Multi-parent expansion (CAGRA search_width) to amortise sort/barrier fixed cost and give MMAs larger N.
8. Use idle MMA rows (m16) for a second independent sign sketch to tighten the 1-bit estimate (speculative).

## Sources (main)
- Jasper: https://arxiv.org/abs/2601.07048 (code github.com/zikunw/jasper)
- GPU IVF-RaBitQ: https://arxiv.org/abs/2602.23999 (PVLDB 19, vldb.org/pvldb/vol19/p3454-shi.pdf)
- Tagore: https://arxiv.org/abs/2508.08744 ; CMANNS: https://cs.nju.edu.cn/tianchen/lunwen/2026/sigmod26-CMANNS.pdf
- CAGRA: https://arxiv.org/abs/2308.15136 ; GGNN: https://arxiv.org/abs/1912.01059 ; PilotANN: https://arxiv.org/abs/2503.21206
- GPU graph ANN study: https://www.shimin-chen.com/papers/gpu-graph-anns-hardbdactive25.pdf ; taxonomy: https://arxiv.org/abs/2602.16719
- PDX: https://arxiv.org/abs/2503.04422 ; Panorama: https://arxiv.org/abs/2510.00566 ; ADSampling: https://arxiv.org/abs/2303.09855 [id U]
- SymphonyQG: https://arxiv.org/abs/2411.12229 ; RaBitQ: https://arxiv.org/abs/2405.12497 ; Extended RaBitQ: https://arxiv.org/abs/2409.09913
- KatoANN: https://arxiv.org/abs/2610.27508 ; JUNO: https://arxiv.org/abs/2312.01712
- Ahle & Silvestri: https://arxiv.org/abs/2006.12608 ; TED-Join: https://arxiv.org/abs/2209.11287 ; FaSTED: https://arxiv.org/abs/2508.21230
- BTC: https://arxiv.org/abs/2006.16578 ; APNN-TC: https://arxiv.org/abs/2106.12169 ; QGTC: https://arxiv.org/abs/2111.09547 ; BLEST: https://arxiv.org/abs/2512.21967
- Marlin: https://arxiv.org/abs/2408.11743 ; FlashDecoding++: https://arxiv.org/abs/2311.01282 ; BitDecoding: https://arxiv.org/abs/2503.18773
- FLUTE: https://arxiv.org/abs/2407.10960 ; T-MAC: https://arxiv.org/abs/2407.00088 ; LUT-GEMM: https://arxiv.org/abs/2206.09557 [id U]
- RaBitQCache: https://arxiv.org/abs/2606.31519 ; TT ANN: https://arxiv.org/abs/2410.04462
- FAISS GPU IVFPQ config: https://faiss.ai/cpp_api/struct/structfaiss_1_1gpu_1_1GpuIndexIVFPQConfig.html ; cuVS IVF-Flat: https://docs.nvidia.com/cuvs/api-reference/cpp-api-neighbors-ivf-flat
