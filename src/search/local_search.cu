// Common local-search engine for multi-entry graph ANN (stage 1 of the design).
//
// One CTA per (query, branch). Each branch owns an independent best-L queue, an
// independent open-addressing visited table, and its own counters. The queue is
// kept sorted ascending by the total order (distance, id), and the `expanded`
// flag travels with its entry through every merge. A branch stops when its
// expansion budget is spent or when no retained candidate is left unexpanded --
// never merely because a round failed to change the queue.
//
// All state lives in caller-owned tensors, so `advance` is resumable: running
// delta=a then delta=b must equal running delta=a+b from the same init. That
// equality is what stage 2's probe/resume depends on, and it is a test here.
//
// A branch may be seeded with V entries rather than one. They share the queue,
// the visited table and the budget -- which is the point: independent branches
// re-evaluate each other's nodes and each gets a budget too small to go deep,
// and measurement says that costs more than the extra entries are worth. Each
// queue entry carries the lineage of the seed it descends from, so expansion
// can be taken in turn across lineages (POLICY_ROUND_ROBIN) instead of always
// going to the globally nearest candidate (POLICY_BEST). Taking turns is what
// stops the nearest seed's basin from starving the others, which is the whole
// reason for having several.

#include "swann/search/multi_entry_search_fast.cuh"

// Shared memory a block needs: the query vector, plus the queue and candidate
// buffers at their actual widths. Must match the carve-up in the kernels.
// The shared query copy is fp16 for the packed formats and fp32 otherwise;
// `QShared` in the kernel and this have to agree or the carve-up overruns.
static inline size_t qbytes(const torch::Tensor& X) {
    return X.scalar_type() == torch::kByte ? sizeof(short) : sizeof(float);
}

static inline size_t shmem_init(int dim, int V, size_t qb) {
    int nsort = 2; while (nsort < V && nsort < MAXD) nsort <<= 1;
    return (size_t)dim * qb + (size_t)nsort * (4 + 4 + 1);
}
static int g_tc4 = 0;                  // Tensor Core 4-bit expansion, set from Python
static int g_qbits = 8;                // query width W of the integer paths
static int64_t query_bits() { return g_qbits; }
static void set_query_bits(int64_t w) {
    TORCH_CHECK(w == 8 || w == 16, "set_query_bits: 8 or 16");
    // The width is a module constant read by every block: drain launches made at the old one.
    int ndev = 0, cur = 0;
    const int m = (1 << (int)w) - 1;
    C10_CUDA_CHECK(cudaGetDevice(&cur)); C10_CUDA_CHECK(cudaGetDeviceCount(&ndev));
    if (g_qbits != (int)w) {
        for (int d = 0; d < ndev; ++d) {
            C10_CUDA_CHECK(cudaSetDevice(d)); C10_CUDA_CHECK(cudaDeviceSynchronize());
            C10_CUDA_CHECK(cudaMemcpyToSymbol(c_qmax, &m, sizeof(int)));
        }
        C10_CUDA_CHECK(cudaSetDevice(cur));
    }
    g_qbits = (int)w;
}
static void set_tc4(int64_t on) {
    TORCH_CHECK(on >= 0 && on <= 6 && on != 4, "set_tc4: 0 CUDA cores (float unpack), 1 int4 MMA, 2 int8 MMA (SynQ), "
                "3 SynQ on CUDA cores (__dp4a), 5 SynQ on FP16 MMAs, 6 SynQ on FP8 (E4M3) MMAs");
    g_tc4 = (int)on;
}
// Tensor Core tile configuration of the int8-MMA 4-bit path: -1 auto (by grid size
// and d, in `advance`), else force one of TcCfg 0..3.
// L2 prefetch gate (see c_pfc_mask): mask = TcCfg instances that prefetch (bit c = cfg c);
// mb > 0 caps the footprint at mb MB, mb <= 0 at -mb x the device's L2 size (mb = 0: 1 x L2).
// set_pfc(1, 32) is the default. Returns the cap in bytes.
static int64_t set_pfc(int64_t mask, double mb) {
    TORCH_CHECK(mask >= 0 && mask < (1 << TC_NCFG), "set_pfc: mask 0..127 (bit c = TcCfg c)");
    long long cap;
    if (mb > 0) cap = (long long)(mb * 1024.0 * 1024.0);
    else {
        int dev = 0, l2 = 0; C10_CUDA_CHECK(cudaGetDevice(&dev));
        C10_CUDA_CHECK(cudaDeviceGetAttribute(&l2, cudaDevAttrL2CacheSize, dev));
        cap = (long long)((mb < 0 ? -mb : 1.0) * (double)l2);
    }
    const int m = (int)mask;
    C10_CUDA_CHECK(cudaMemcpyToSymbol(c_pfc_mask, &m, sizeof(int)));
    C10_CUDA_CHECK(cudaMemcpyToSymbol(c_pfc_bytes, &cap, sizeof(long long)));
    return (int64_t)cap;
}
static int g_tccfg = -1;
static int g_last_tccfg = -1;   // the TcCfg of the last 4-bit int8-MMA advance launch (last_tccfg)
static int64_t last_tccfg() { return g_last_tccfg; }
static void set_tccfg(int64_t c) { TORCH_CHECK(c >= -1 && c < TC_NCFG, "set_tccfg: -1 (auto) or 0..6"); g_tccfg = (int)c; }
static int device_sms() {
    static int cache[64] = {0};
    int dev = 0, n = 0;
    C10_CUDA_CHECK(cudaGetDevice(&dev));
    if (dev < 64 && cache[dev]) return cache[dev];
    C10_CUDA_CHECK(cudaDeviceGetAttribute(&n, cudaDevAttrMultiProcessorCount, dev));
    if (dev < 64) cache[dev] = n;
    return n;
}
// The prefetch gate's residency estimate needs the SM count in the kernel (c_pfc_nsm).
static void set_pfc_nsm() {
    static int done[64] = {0};
    int dev = 0; C10_CUDA_CHECK(cudaGetDevice(&dev));
    if (dev < 64 && done[dev]) return;
    const int n = device_sms();
    C10_CUDA_CHECK(cudaMemcpyToSymbol(c_pfc_nsm, &n, sizeof(int)));
    if (dev < 64) done[dev] = 1;
}
static inline size_t shmem_tc4(int dim, int Dmax) {
    int nsort = 2; while (nsort < Dmax && nsort < MAXD) nsort <<= 1;
    const size_t u4 = g_tc4 == 1 ? (size_t)TC4_ROWS * ((dim >> 3) + 16) * 4 : 0;
    const size_t u8 = (size_t)(TC8_COLS - (g_qbits == 8 && g_tc4 != 5 && g_tc4 != 6 ? 1 : 0)) * ((dim >> 2) + 8) * 4;
    const size_t f16 = g_tc4 == 5 ? (size_t)(2 * (dim >> 3) + 16) * 16 : 0;   // fp16 hi + lo planes + ones block
    const size_t m = u4 > u8 ? u4 : u8;
    return 16 + (size_t)nsort * 4 * 4 + (m > f16 ? m : f16);
}
static inline size_t shmem_advance(int dim, int Dmax, int L, size_t qb) {
    int nsort = 2; while (nsort < Dmax && nsort < MAXD) nsort <<= 1;
    return (size_t)dim * qb
         + (size_t)L * (4 + 4 + 1 + 1 + 4 + 4 + 1 + 1)   // s_* and n_*
         + (size_t)nsort * (4 + 4 + 1)                   // c_*
         + (size_t)nsort * (4 + 4 + 1);                  // the probe results
}

// Compute capability major of the current device, cached per device (the cfg rule).
static int device_cc_major() {
    static int cache[64] = {0};
    int dev = 0, n = 0;
    C10_CUDA_CHECK(cudaGetDevice(&dev));
    if (dev < 64 && cache[dev]) return cache[dev];
    C10_CUDA_CHECK(cudaDeviceGetAttribute(&n, cudaDevAttrComputeCapabilityMajor, dev));
    if (dev < 64) cache[dev] = n;
    return n;
}
// Compute capability of the current device as major * 10 + minor.
static int device_cc() {
    int dev = 0, minor = 0;
    C10_CUDA_CHECK(cudaGetDevice(&dev));
    C10_CUDA_CHECK(cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev));
    return device_cc_major() * 10 + minor;
}

#define DISPATCH_T(T, TEAMVAR, KERNEL, GRID, SHMEM, STREAM, XPTR, ...)                 \
    do {                                                                               \
        switch (TEAMVAR) {                                                             \
            case 4:  KERNEL<4,  T><<<GRID, BLOCK, SHMEM, STREAM>>>(XPTR, __VA_ARGS__); break; \
            case 8:  KERNEL<8,  T><<<GRID, BLOCK, SHMEM, STREAM>>>(XPTR, __VA_ARGS__); break; \
            case 16: KERNEL<16, T><<<GRID, BLOCK, SHMEM, STREAM>>>(XPTR, __VA_ARGS__); break; \
            case 32: KERNEL<32, T><<<GRID, BLOCK, SHMEM, STREAM>>>(XPTR, __VA_ARGS__); break; \
            default: TORCH_CHECK(false, "team_size must be 4, 8, 16 or 32");           \
        }                                                                              \
    } while (0)

// X may be fp32 or fp16; everything else is identical and the result differs
// only by the rounding of the stored vectors.
#define DISPATCH_TEAM(TEAMVAR, KERNEL, GRID, SHMEM, STREAM, X, XBITS, ...)                    \
    do {                                                                               \
        if ((X).scalar_type() == torch::kFloat32)                                      \
            DISPATCH_T(float, TEAMVAR, KERNEL, GRID, SHMEM, STREAM,                    \
                       (X).data_ptr<float>(), __VA_ARGS__);                            \
        else if ((X).scalar_type() == torch::kHalf)                                    \
            DISPATCH_T(__half, TEAMVAR, KERNEL, GRID, SHMEM, STREAM,                   \
                       (__half*)(X).data_ptr<at::Half>(), __VA_ARGS__);                \
        else if ((XBITS) == 4)                                                         \
            DISPATCH_T(nib4, TEAMVAR, KERNEL, GRID, SHMEM, STREAM,                     \
                       (nib4*)(X).data_ptr<uint8_t>(), __VA_ARGS__);                   \
        else if ((XBITS) == 8)                                                         \
            DISPATCH_T(nib8, TEAMVAR, KERNEL, GRID, SHMEM, STREAM,                     \
                       (nib8*)(X).data_ptr<uint8_t>(), __VA_ARGS__);                   \
        else if ((XBITS) == 1)                                                         \
            DISPATCH_T(nib1, TEAMVAR, KERNEL, GRID, SHMEM, STREAM,                     \
                       (nib1*)(X).data_ptr<uint8_t>(), __VA_ARGS__);                   \
        else                                                                           \
            DISPATCH_T(nib2, TEAMVAR, KERNEL, GRID, SHMEM, STREAM,                     \
                       (nib2*)(X).data_ptr<uint8_t>(), __VA_ARGS__);                   \
    } while (0)

// The narrow path needs its dequantisation scales, and it is inner product
// only: for L2 the scale does not factor out of the sum and the stored norm
// would have to be carried too.
// A packed row holds 8 / bits values a byte, so the dimension is not the row.
static int narrow_dim(const torch::Tensor& X, int64_t xbits) {
    if (X.scalar_type() != torch::kByte) return (int)X.size(1);
    TORCH_CHECK(xbits == 1 || xbits == 2 || xbits == 4 || xbits == 8,
                "a uint8 corpus needs xbits of 1, 2, 4 or 8; got ", xbits);
    return (int)X.size(1) * (int)(8 / xbits);
}

static void check_scale(const torch::Tensor& X, const torch::Tensor& xscale,
                        int dim, int64_t metric, int64_t xbits) {
    if (X.scalar_type() != torch::kByte) {
        TORCH_CHECK(xscale.numel() == 0,
                    "xscale is only for the packed 4-bit corpus");
        return;
    }
    TORCH_CHECK(metric == METRIC_IP,
                "the packed narrow corpus is inner-product only");
    TORCH_CHECK(dim % 32 == 0,
                "a packed corpus needs the dimension a multiple of 32; got ", dim);
    TORCH_CHECK(xscale.is_cuda() && xscale.scalar_type() == torch::kFloat32 &&
                xscale.is_contiguous() && xscale.numel() == X.size(0),
                "xscale: contiguous cuda float32, one per corpus vector");
}

static void check_common(const torch::Tensor& X, const torch::Tensor& Qv,
                         const torch::Tensor& ids, const torch::Tensor& dist,
                         const torch::Tensor& expd, const torch::Tensor& visited,
                         const torch::Tensor& counters) {
    TORCH_CHECK(X.is_cuda() && X.is_contiguous() &&
                (X.scalar_type() == torch::kFloat32 || X.scalar_type() == torch::kHalf ||
                 X.scalar_type() == torch::kByte),
                "X: contiguous cuda float32, float16, or uint8 (packed 4-bit)");
    TORCH_CHECK(Qv.is_cuda() && Qv.scalar_type() == torch::kFloat32 && Qv.is_contiguous(), "Q: contiguous cuda float32");
    TORCH_CHECK(ids.scalar_type() == torch::kInt32 && ids.is_contiguous(), "ids: contiguous int32");
    TORCH_CHECK(dist.scalar_type() == torch::kFloat32 && dist.is_contiguous(), "dist: contiguous float32");
    TORCH_CHECK(expd.scalar_type() == torch::kUInt8 && expd.is_contiguous(), "expanded: contiguous uint8");
    TORCH_CHECK(visited.scalar_type() == torch::kInt32 && visited.is_contiguous(), "visited: contiguous int32");
    TORCH_CHECK(counters.scalar_type() == torch::kInt32 && counters.is_contiguous(), "counters: contiguous int32");
}

void init_states(torch::Tensor X, torch::Tensor Qv, torch::Tensor seeds,
                 torch::Tensor ids, torch::Tensor dist, torch::Tensor expd,
                 torch::Tensor lin, torch::Tensor visited, torch::Tensor counters,
                 int64_t metric, int64_t team_size,
                 torch::Tensor cache_id, torch::Tensor cache_d, torch::Tensor bound,
                 int64_t cache_clear, torch::Tensor xscale, int64_t xbits) {
    check_common(X, Qv, ids, dist, expd, visited, counters);
    TORCH_CHECK(lin.scalar_type() == torch::kUInt8 && lin.is_contiguous(), "lineage: contiguous uint8");
    // uint8 X is two 4-bit values per byte, so its row is half the dimension.
    const int dim = narrow_dim(X, xbits);
    const int J = ids.size(1), L = ids.size(2), H = visited.size(2);
    const int V = seeds.dim() == 3 ? (int)seeds.size(2) : 1;
    check_scale(X, xscale, dim, metric, xbits);
    TORCH_CHECK(V <= MAXD, "seeds per branch exceed MAXD (the init sort buffer)");
    TORCH_CHECK(V <= 256, "seeds per branch exceed 256 (lineage is a uint8)");
    TORCH_CHECK(L <= MAXL, "L exceeds MAXL");
    TORCH_CHECK((H & (H - 1)) == 0, "visited table size must be a power of two");
    TORCH_CHECK(counters.size(2) == NCTR, "counters last dim must be NCTR");
    const int Hc = (cache_id.numel() > 0) ? (int)cache_id.size(1) : 0;
    const size_t shm = shmem_init(dim, V, qbytes(X));
    TORCH_CHECK(shm <= 48u * 1024u, "init needs ", shm, " B of shared memory; the "
                "per-block default is 48 KB. Lower L or the dimension.");
    // The query index is grid.y, and CUDA caps y at 65535. Without this the
    // launch fails with "invalid configuration argument", which says nothing
    // about which limit was hit.
    TORCH_CHECK(ids.size(0) <= 65535,
                "batch of ", ids.size(0), " queries exceeds the 65535 the grid's "
                "y dimension allows; split the batch");
    dim3 grid(J, ids.size(0));
    auto stream = at::cuda::getCurrentCUDAStream();
    DISPATCH_TEAM(team_size, init_kernel, grid, shm, stream,
                  X, xbits, Qv.data_ptr<float>(), seeds.data_ptr<int>(),
                  ids.data_ptr<int>(), dist.data_ptr<float>(), expd.data_ptr<unsigned char>(),
                  lin.data_ptr<unsigned char>(), visited.data_ptr<int>(), counters.data_ptr<int>(),
                  dim, J, V, L, H, (int)metric,
                  Hc ? cache_id.data_ptr<int>() : nullptr,
                  Hc ? cache_d.data_ptr<float>() : nullptr, Hc,
                  bound.numel() ? bound.data_ptr<float>() : nullptr,
                  (int)cache_clear,
                  xscale.numel() ? xscale.data_ptr<float>() : nullptr);
    C10_CUDA_CHECK(cudaGetLastError());
}

void advance(torch::Tensor X, torch::Tensor G, torch::Tensor Qv,
             torch::Tensor ids, torch::Tensor dist, torch::Tensor expd,
             torch::Tensor lin, torch::Tensor visited, torch::Tensor counters,
             int64_t metric, int64_t team_size, int64_t delta, int64_t max_expansions,
             int64_t policy, int64_t V_in, double stop_eps, int64_t kstop,
             torch::Tensor cache_id, torch::Tensor cache_d, torch::Tensor bound,
             int64_t cache_epoch,
             int64_t exclusive, int64_t stall_patience, double crowd_frac,
             torch::Tensor active, torch::Tensor codes, torch::Tensor alpha,
             torch::Tensor cmu, double code_margin,
             torch::Tensor deg, int64_t Dmax_in, torch::Tensor xscale,
             int64_t xbits) {
    check_common(X, Qv, ids, dist, expd, visited, counters);
    TORCH_CHECK(lin.scalar_type() == torch::kUInt8 && lin.is_contiguous(), "lineage: contiguous uint8");
    TORCH_CHECK(G.is_cuda() && G.scalar_type() == torch::kInt32 && G.is_contiguous(), "G: contiguous cuda int32");
    const int dim = narrow_dim(X, xbits);
    const int D = G.size(1);
    const int J = ids.size(1), L = ids.size(2), H = visited.size(2);
    check_scale(X, xscale, dim, metric, xbits);
    TORCH_CHECK(D <= MAXD, "graph degree exceeds MAXD");
    // A per-node degree turns the row width into an upper bound and `Dmax` into
    // the real one. Everything the kernel sizes -- shared memory, the candidate
    // sort -- follows Dmax, so a wrong one is a buffer overrun and is refused
    // here rather than discovered as a wrong answer.
    int Dmax = D;
    if (deg.numel()) {
        TORCH_CHECK(deg.is_cuda() && deg.scalar_type() == torch::kInt32 &&
                    deg.is_contiguous(), "deg: contiguous cuda int32");
        TORCH_CHECK(deg.numel() == G.size(0),
                    "deg has ", deg.numel(), " entries for a graph of ", G.size(0),
                    " nodes");
        Dmax = (int)Dmax_in;
        TORCH_CHECK(Dmax > 0 && Dmax <= D,
                    "Dmax must be max(deg) and at most the row width ", D,
                    "; got ", Dmax);
    }
    TORCH_CHECK(V_in <= 256, "lineage count exceeds 256 (lineage is a uint8)");
    TORCH_CHECK(L <= MAXL, "L exceeds MAXL");
    TORCH_CHECK((H & (H - 1)) == 0, "visited table size must be a power of two");
    const int Hc = (cache_id.numel() > 0) ? (int)cache_id.size(1) : 0;
    if (Hc) {
        TORCH_CHECK(cache_id.scalar_type() == torch::kInt32 && cache_id.is_contiguous() &&
                    cache_d.scalar_type() == torch::kFloat32 && cache_d.is_contiguous(),
                    "cache: contiguous int32 / float32");
        TORCH_CHECK((Hc & (Hc - 1)) == 0, "cache size must be a power of two");
    }
    int tc4 = ((xbits == 4 || xbits == 8) && X.scalar_type() == torch::kUInt8) ? g_tc4 : 0;
    if (xbits == 8 && tc4) tc4 = 2;          // 8-bit codes have only the int8 MMA form
    // SynQ on FP8 MMAs is the int8 path with another MMA and another split of the query: from here on it is
    // tc4 == 2, and the kernel instance (TcCfg TC_NCFG + cfg) carries the difference.
    const bool fp8 = tc4 == 6;
    if (fp8) {
        TORCH_CHECK(g_qbits == 8, "FP8 MMAs hold two query nibbles: query_bits = 8 only");
        TORCH_CHECK(device_cc() >= 89, "FP8 MMAs need compute capability 8.9 or newer");
        tc4 = 2;
    }
    TORCH_CHECK(tc4 != 1 || g_qbits == 8, "int4 MMAs hold three query nibbles: query_bits = 8 only");
    if (tc4) {
        TORCH_CHECK(dim % (xbits == 8 ? 64 : 128) == 0,
                    "the Tensor Core narrow path needs d % 128 == 0 (4-bit) or d % 64 == 0 (8-bit)");
        TORCH_CHECK(metric == METRIC_IP, "the Tensor Core 4-bit path is inner product only");
        TORCH_CHECK(codes.numel() == 0, "the Tensor Core 4-bit path does not take a sign-code filter");
        // the __dp4a scorer packs sn into 16 bits for its reduction
        TORCH_CHECK(tc4 != 3 || dim <= 4096, "set_tc4(3) (integer SynQ) supports d <= 4096");
        // FP16 MMAs: counts stay integers below 2^24 (exact in fp32): 255 * 15 * d < 2^24 <=> d <= 4096
        TORCH_CHECK(tc4 != 5 || dim <= 4096, "set_tc4(5) (SynQ on FP16 MMAs) supports d <= 4096");
    }
    const size_t shm = shmem_advance(dim, Dmax, L, qbytes(X)) + (tc4 ? shmem_tc4(dim, Dmax) : 0);
    TORCH_CHECK(shm <= 48u * 1024u, "advance needs ", shm, " B of shared memory; the "
                "per-block default is 48 KB. Lower L or the dimension.");
    const int nact = (int)active.numel();
    if (nact) {
        TORCH_CHECK(active.scalar_type() == torch::kInt32 && active.is_contiguous(),
                    "active: contiguous int32");
    }
    int ncode = 0;
    if (codes.numel()) {
        TORCH_CHECK(metric == METRIC_IP, "the sign-code filter is written for the "
                    "normalised inner-product corpora; an unnormalised L2 corpus "
                    "needs int8 codes and a stored squared norm");
        TORCH_CHECK(codes.is_cuda() && codes.scalar_type() == torch::kInt32 &&
                    codes.is_contiguous(), "codes: contiguous cuda int32");
        TORCH_CHECK(alpha.numel() == codes.size(0) && cmu.numel() == dim,
                    "codes, alpha and mu must agree with the corpus");
        ncode = (int)codes.size(1);
        TORCH_CHECK(ncode * 32 >= dim, "code words do not cover the dimension");
    }
    dim3 grid = nact ? dim3(nact, 1) : dim3(J, ids.size(0));
    auto stream = at::cuda::getCurrentCUDAStream();
    if (tc4) {
        // Tile configuration (see TcCfg), SynQ on int8 MMAs over 4-bit codes only;
        // every other Tensor Core form runs cfg 0. A grid of at most one block an
        // SM at d >= 2048 takes the wide block; a grid that fits in three blocks an
        // SM loses nothing to the deep 3-block kernel; past that, wide rows take the
        // 4-block one -- on Hopper (sm_90) the 6-block cfg 4 instead, whose extra
        // resident blocks overlap one block's control phases with the others' gathers
        // (measured at d = 3072/4096: 4-11% faster on H100; on A100 2-3% slower, on
        // B200 mixed, on RTX PRO 6000 a tie, so those keep cfg 1) -- and narrow rows
        // keep 8 blocks. Every cfg computes the same values.
        int cfg = 0;
        if (tc4 == 2 && xbits == 4) {
            cfg = g_tccfg;
            if (cfg < 0) {
                const long long blocks = (long long)grid.x * grid.y;
                cfg = (blocks <= (long long)device_sms() && blocks >= TC3_MINB && dim >= TC3_MIND
                       && shm + sizeof(int) * 3 * MAXD + 1024 <= 48u * 1024u) ? 3
                    : blocks <= 3ll * device_sms() ? 2 : (dim >= 2048 ? 1 : 0);
                if (cfg == 1 && blocks > 4ll * device_sms() && device_cc_major() == 9) cfg = 4;
            }
            g_last_tccfg = cfg;
        }
        TORCH_CHECK(team_size == 4 || team_size == 8 || team_size == 16 || team_size == 32,
                    "team_size must be 4, 8, 16 or 32");
        typedef decltype(&advance_tc_kernel<16, nib4, 0>) KernNib4;
        typedef decltype(&advance_tc_kernel<16, nib8, 0>) KernNib8;
#define TC_PICK(T, C) (team_size == 4 ? &advance_tc_kernel<4, T, C> : team_size == 8 ? &advance_tc_kernel<8, T, C> \
                       : team_size == 16 ? &advance_tc_kernel<16, T, C> : &advance_tc_kernel<32, T, C>)
        KernNib4 k4 = nullptr; KernNib8 k8 = nullptr;
        if (xbits == 8) k8 = TC_PICK(nib8, 0);
        else switch (fp8 ? TC_NCFG + cfg : cfg) {
#define TC_CASE(C) case C: k4 = TC_PICK(nib4, C); break; case TC_NCFG + C: k4 = TC_PICK(nib4, TC_NCFG + C); break;
            TC_CASE(0) TC_CASE(1) TC_CASE(2) TC_CASE(3) TC_CASE(4) TC_CASE(5) TC_CASE(6)
#undef TC_CASE
        }
#undef TC_PICK
        const int nthr = cfg == 3 ? TcCfg<3>::NW * 32 : BLOCK;
        set_pfc_nsm();
#define TC_ARGS G.data_ptr<int>(), Qv.data_ptr<float>(), \
            ids.data_ptr<int>(), dist.data_ptr<float>(), expd.data_ptr<unsigned char>(), \
            lin.data_ptr<unsigned char>(), visited.data_ptr<int>(), counters.data_ptr<int>(), \
            dim, D, J, L, H, (int)metric, (int)delta, (int)max_expansions, \
            (int)policy, (int)V_in, (float)stop_eps, (int)kstop, \
            Hc ? cache_id.data_ptr<int>() : nullptr, \
            Hc ? cache_d.data_ptr<float>() : nullptr, Hc, \
            bound.numel() ? bound.data_ptr<float>() : nullptr, \
            (int)cache_epoch, (int)exclusive, \
            (int)stall_patience, (float)crowd_frac, \
            nact ? active.data_ptr<int>() : nullptr, \
            ncode ? codes.data_ptr<int>() : nullptr, \
            ncode ? alpha.data_ptr<float>() : nullptr, \
            ncode ? cmu.data_ptr<float>() : nullptr, \
            ncode, (float)code_margin, \
            deg.numel() ? deg.data_ptr<int>() : nullptr, Dmax, \
            xscale.numel() ? xscale.data_ptr<float>() : nullptr, tc4
        if (k8) k8<<<grid, nthr, shm, stream>>>((const nib8*)X.data_ptr<uint8_t>(), TC_ARGS);
        else    k4<<<grid, nthr, shm, stream>>>((const nib4*)X.data_ptr<uint8_t>(), TC_ARGS);
#undef TC_ARGS
    } else {
        DISPATCH_TEAM(team_size, advance_kernel, grid, shm, stream,
                      X, xbits, G.data_ptr<int>(), Qv.data_ptr<float>(),
                      ids.data_ptr<int>(), dist.data_ptr<float>(), expd.data_ptr<unsigned char>(),
                      lin.data_ptr<unsigned char>(), visited.data_ptr<int>(), counters.data_ptr<int>(),
                      dim, D, J, L, H, (int)metric, (int)delta, (int)max_expansions,
                      (int)policy, (int)V_in, (float)stop_eps, (int)kstop,
                      Hc ? cache_id.data_ptr<int>() : nullptr,
                      Hc ? cache_d.data_ptr<float>() : nullptr, Hc,
                      bound.numel() ? bound.data_ptr<float>() : nullptr,
                      (int)cache_epoch, (int)exclusive,
                      (int)stall_patience, (float)crowd_frac,
                      nact ? active.data_ptr<int>() : nullptr,
                      ncode ? codes.data_ptr<int>() : nullptr,
                      ncode ? alpha.data_ptr<float>() : nullptr,
                      ncode ? cmu.data_ptr<float>() : nullptr,
                      ncode, (float)code_margin,
                      deg.numel() ? deg.data_ptr<int>() : nullptr, Dmax,
                      xscale.numel() ? xscale.data_ptr<float>() : nullptr, tc4);
    }
    C10_CUDA_CHECK(cudaGetLastError());
}


// ---------------------------------------------------------------------------
// Merging the branches of one query into its answer.
//
// The Python path did this in six tensor operations -- argsort by id, gather,
// a shifted comparison for duplicates, masked_fill, topk, gather -- which at
// batch one cost a fifth of the whole search, because each is a launch over a
// few hundred elements. One block per query does it in one.
//
// Duplicates arise because several branches can hold one node: a claim stops a
// second expansion, not a second evaluation. Its copies carry the same
// distance except in the 4-bit Tensor Core path, where a seed holds its seed score
// (float unpack, fp16 query copy) in the branch it seeded and the SynQ score
// elsewhere; the merge keeps the smallest.


// ---------------------------------------------------------------------------
// The rescore in one launch, one block per query.
//
// engine.rerank does it in torch, 256 queries a chunk: a sort for the dedup, a
// scatter, a top-k by the narrow score, a gather of the fp16 rows, a product,
// a second top-k -- ten-odd launches a chunk, forty chunks at a batch of 10^4.
// Measured on MS MARCO 1M at V = 8: 20 ms against the int8 search's own 20.
// The work itself is 32 fp16 rows a query. Same definition as engine.rerank: a
// node held by several branches counts once, the `depth` best by the narrow
// score are rescored against Xf, the k best of those are returned.
#define RR_BLOCK 128
#define RR_MAXN  2048
__device__ __forceinline__ void rr_sort(unsigned long long* key, int n, int tid) {
    for (int k = 2; k <= n; k <<= 1)
        for (int j = k >> 1; j > 0; j >>= 1) {
            for (int i = tid; i < n; i += RR_BLOCK) {
                const int ixj = i ^ j;
                if (ixj > i) {
                    const bool asc = (i & k) == 0;
                    const unsigned long long a = key[i], b = key[ixj];
                    if ((a > b) == asc) { key[i] = b; key[ixj] = a; }
                }
            }
            __syncthreads();
        }
}
// distances are >= 0 for IP on normalised data only up to rounding, so order the
// float bits monotonically before packing them over the id
__device__ __forceinline__ unsigned fkey(float f) {
    const unsigned u = __float_as_uint(f);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}
__global__ void __launch_bounds__(RR_BLOCK)
rerank_kernel(const int* __restrict__ ids, const float* __restrict__ dist, int n,
              const __half* __restrict__ Xf, const float* __restrict__ Qv, int dim,
              int depth, int k, int* __restrict__ out_ids, float* __restrict__ out_d) {
    __shared__ unsigned long long key[RR_MAXN];
    __shared__ float rd[64];
    __shared__ int   ri[64];
    const int q = blockIdx.x, tid = threadIdx.x;
    int np = 1; while (np < n) np <<= 1;
    // 1) by id, so copies of a node are adjacent; key = id | narrow-dist bits
    for (int i = tid; i < np; i += RR_BLOCK) {
        unsigned long long kk = ~0ull;
        if (i < n) {
            const int id = ids[(size_t)q * n + i];
            if (id >= 0) kk = ((unsigned long long)(unsigned)id << 32) | fkey(dist[(size_t)q * n + i]);
        }
        key[i] = kk;
    }
    __syncthreads();
    rr_sort(key, np, tid);
    // 2) keep the first copy of each id (its smallest narrow distance), re-key by
    //    (distance, id) and sort again: the head is the `depth` best distinct nodes
    unsigned long long nk[RR_MAXN / RR_BLOCK];
    #pragma unroll
    for (int r = 0; r < RR_MAXN / RR_BLOCK; ++r) {
        const int i = tid + r * RR_BLOCK;
        nk[r] = ~0ull;
        if (i < np) {
            const unsigned long long a = key[i];
            const bool live = (a != ~0ull) && (i == 0 || (key[i - 1] >> 32) != (a >> 32));
            if (live) nk[r] = ((a & 0xffffffffull) << 32) | (a >> 32);
        }
    }
    __syncthreads();
    #pragma unroll
    for (int r = 0; r < RR_MAXN / RR_BLOCK; ++r) {
        const int i = tid + r * RR_BLOCK;
        if (i < np) key[i] = nk[r];
    }
    __syncthreads();
    rr_sort(key, np, tid);
    const int nd = min(depth, min(np, 64));
    // 3) exact distance of the head, one warp a candidate, 16-byte loads
    const int wid = tid >> 5, lane = tid & 31;
    for (int c = wid; c < nd; c += RR_BLOCK / 32) {
        const unsigned long long a = key[c];
        float acc = 0.f;
        int id = -1;
        if (a != ~0ull) {
            id = (int)(a & 0xffffffffull);
            const __half* x = Xf + (size_t)id * dim;
            for (int b = lane * 8; b < dim; b += 256) {
                const uint4 raw = __ldg(reinterpret_cast<const uint4*>(x + b));
                const __half2* h = reinterpret_cast<const __half2*>(&raw);
                const float4 q0 = __ldg(reinterpret_cast<const float4*>(Qv + (size_t)q * dim + b));
                const float4 q1 = __ldg(reinterpret_cast<const float4*>(Qv + (size_t)q * dim + b + 4));
                float2 f;
                f = __half22float2(h[0]); acc += q0.x * f.x + q0.y * f.y;
                f = __half22float2(h[1]); acc += q0.z * f.x + q0.w * f.y;
                f = __half22float2(h[2]); acc += q1.x * f.x + q1.y * f.y;
                f = __half22float2(h[3]); acc += q1.z * f.x + q1.w * f.y;
            }
            for (int o = 16; o > 0; o >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, o);
        }
        if (lane == 0) { rd[c] = (id >= 0) ? 1.f - acc : FLT_MAX; ri[c] = id; }
    }
    __syncthreads();
    // 4) k best of the head by exact distance (ties by id). Thread 0 used to select them
    //    one at a time (k scans of the head: half of a batch-1 rerank); here thread c ranks
    //    candidate c among the valid ones in the same order -- (distance, id), ids distinct
    //    after the dedup -- which is the scan's output for every finite distance.
    if (tid < nd) {
        const float dc = rd[tid]; const int ic = ri[tid];
        const bool valid = ic >= 0 && dc != FLT_MAX;
        int r = 0, nv = 0;
        for (int c = 0; c < nd; ++c) {
            const float dj = rd[c]; const int ij = ri[c];
            if (ij < 0 || dj == FLT_MAX) continue;
            nv += 1;
            r += (dj < dc) || (dj == dc && ij < ic);
        }
        if (valid && r < k) { out_ids[(size_t)q * k + r] = ic; out_d[(size_t)q * k + r] = dc; }
        if (tid == 0)
            for (int o = nv; o < k; ++o) { out_ids[(size_t)q * k + o] = -1; out_d[(size_t)q * k + o] = FLT_MAX; }
    } else if (nd == 0 && tid == 0) {
        for (int o = 0; o < k; ++o) { out_ids[(size_t)q * k + o] = -1; out_d[(size_t)q * k + o] = FLT_MAX; }
    }
}

std::vector<at::Tensor> rerank_fused(at::Tensor ids, at::Tensor dist, at::Tensor Xf,
                                     at::Tensor Qv, int64_t depth, int64_t k) {
    TORCH_CHECK(ids.is_cuda() && ids.scalar_type() == at::kInt && ids.dim() == 2, "ids: cuda int32 [Q, n]");
    TORCH_CHECK(dist.scalar_type() == at::kFloat && dist.sizes() == ids.sizes(), "dist: float [Q, n]");
    TORCH_CHECK(Xf.scalar_type() == at::kHalf && Xf.is_contiguous(), "Xf: contiguous fp16");
    TORCH_CHECK(Qv.scalar_type() == at::kFloat && Qv.is_contiguous(), "Qv: contiguous fp32");
    const int Q = ids.size(0), n = ids.size(1), dim = Xf.size(1);
    TORCH_CHECK(n <= RR_MAXN, "rerank_fused: at most ", RR_MAXN, " queue entries a query");
    TORCH_CHECK(depth <= 64 && k <= depth, "rerank_fused: k <= depth <= 64");
    TORCH_CHECK(dim % 256 == 0, "rerank_fused: d % 256 == 0");
    ids = ids.contiguous(); dist = dist.contiguous();
    auto oi = at::empty({Q, k}, ids.options());
    auto od = at::empty({Q, k}, dist.options());
    rerank_kernel<<<Q, RR_BLOCK, 0, at::cuda::getCurrentCUDAStream()>>>(
        ids.data_ptr<int>(), dist.data_ptr<float>(), n,
        (const __half*)Xf.data_ptr<at::Half>(), Qv.data_ptr<float>(), dim,
        (int)depth, (int)k, oi.data_ptr<int>(), od.data_ptr<float>());
    C10_CUDA_CHECK(cudaGetLastError());
    return {oi, od};
}

#define MERGE_BLOCK 256

__device__ __forceinline__ bool merge_less(float da, int ia, float db, int ib) {
    // (distance, id) order, so copies of one id land adjacent
    return (da < db) || (da == db && ia < ib);
}

__global__ void merge_branches_kernel(
        const int* __restrict__ bids,     // (Q, V, kk)
        const float* __restrict__ bdist,
        int* __restrict__ out_ids,        // (Q, k)
        float* __restrict__ out_dist,
        int V, int kk, int k, int padded) {
    extern __shared__ char smem_merge[];
    float* sd = reinterpret_cast<float*>(smem_merge);
    int*   si = reinterpret_cast<int*>(sd + padded);

    const int q = blockIdx.x;
    const int n = V * kk;
    const int base = q * n;

    for (int i = threadIdx.x; i < padded; i += MERGE_BLOCK) {
        bool real = i < n;
        int id = real ? bids[base + i] : -1;
        float d = (real && id >= 0) ? bdist[base + i] : INFINITY;
        si[i] = (id >= 0) ? id : INT_MAX;   // INT_MAX so invalids sort last
        sd[i] = d;
    }
    __syncthreads();

    // bitonic sort over the padded power of two
    for (int size = 2; size <= padded; size <<= 1) {
        for (int stride = size >> 1; stride > 0; stride >>= 1) {
            for (int i = threadIdx.x; i < padded; i += MERGE_BLOCK) {
                int j = i ^ stride;
                if (j > i) {
                    bool up = ((i & size) == 0);
                    bool lt = merge_less(sd[i], si[i], sd[j], si[j]);
                    if (up != lt) {
                        float td = sd[i]; sd[i] = sd[j]; sd[j] = td;
                        int   ti = si[i]; si[i] = si[j]; si[j] = ti;
                    }
                }
            }
            __syncthreads();
        }
    }

    // Keep the first copy of each id in (distance, id) order, i.e. its smallest
    // distance. Copies of an id are adjacent only when they carry the same
    // distance; in the 4-bit Tensor Core path a seed node can carry its seed score
    // in one branch and its SynQ score in another, so an id is checked against
    // everything already emitted (at most k entries), not just its predecessor.
    if (threadIdx.x == 0) {
        int w = 0;
        for (int i = 0; i < n && w < k; ++i) {
            if (si[i] == INT_MAX) break;               // nothing valid left
            bool seen = false;
            for (int o = 0; o < w; ++o) if (out_ids[q * k + o] == si[i]) { seen = true; break; }
            if (seen) continue;                        // a copy of an emitted id
            out_ids[q * k + w] = si[i];
            out_dist[q * k + w] = sd[i];
            ++w;
        }
        for (; w < k; ++w) {
            out_ids[q * k + w] = -1;
            out_dist[q * k + w] = INFINITY;
        }
    }
}

static inline int next_pow2_int(int x) {
    int p = 1; while (p < x) p <<= 1; return p;
}

std::vector<at::Tensor> merge_branches(at::Tensor bids, at::Tensor bdist, int64_t k) {
    TORCH_CHECK(bids.is_cuda() && bdist.is_cuda(), "merge inputs must be on the GPU");
    TORCH_CHECK(bids.dim() == 3 && bdist.sizes() == bids.sizes(),
                "expected (Q, V, kk) for both ids and distances");
    TORCH_CHECK(bids.scalar_type() == at::kInt, "ids must be int32");
    TORCH_CHECK(bdist.scalar_type() == at::kFloat, "distances must be float32");
    bids = bids.contiguous(); bdist = bdist.contiguous();
    const int Q = (int)bids.size(0), V = (int)bids.size(1), kk = (int)bids.size(2);
    const int n = V * kk, padded = next_pow2_int(n);
    TORCH_CHECK(k > 0 && k <= n, "k must be in 1..V*kk");
    const size_t shm = (size_t)padded * (sizeof(float) + sizeof(int));
    TORCH_CHECK(shm <= 48u * 1024u, "merge needs ", shm, " B of shared memory for ",
                n, " candidates; lower V or the per-branch k");

    auto oi = at::empty({Q, (int64_t)k}, bids.options());
    auto od = at::empty({Q, (int64_t)k}, bdist.options());
    auto stream = at::cuda::getCurrentCUDAStream();
    merge_branches_kernel<<<Q, MERGE_BLOCK, shm, stream>>>(
        bids.data_ptr<int>(), bdist.data_ptr<float>(),
        oi.data_ptr<int>(), od.data_ptr<float>(), V, kk, (int)k, padded);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {oi, od};
}



// Install (or remove, with empty tensors) the trace buffer of a SWANN_TRACE build.
// A normal build refuses a non-empty buffer, so a test cannot silently log nothing.
static void set_trace(torch::Tensor buf, torch::Tensor counter) {
#ifdef SWANN_TRACE
    int* p = nullptr; unsigned* n = nullptr; int cap = 0;
    if (buf.numel()) {
        TORCH_CHECK(buf.is_cuda() && buf.scalar_type() == torch::kInt32 && buf.is_contiguous() &&
                    buf.dim() == 2 && buf.size(1) == 8, "trace buffer: contiguous cuda int32 [cap, 8]");
        TORCH_CHECK(counter.is_cuda() && counter.scalar_type() == torch::kInt32 && counter.numel() == 1,
                    "trace counter: cuda int32 [1]");
        p = buf.data_ptr<int>(); n = reinterpret_cast<unsigned*>(counter.data_ptr<int>());
        cap = (int)buf.size(0);
    }
    C10_CUDA_CHECK(cudaMemcpyToSymbol(g_trace, &p, sizeof(p)));
    C10_CUDA_CHECK(cudaMemcpyToSymbol(g_trace_n, &n, sizeof(n)));
    C10_CUDA_CHECK(cudaMemcpyToSymbol(g_trace_cap, &cap, sizeof(int)));
#else
    TORCH_CHECK(buf.numel() == 0, "set_trace: this build has no event log (load it with SWANN_TRACE=1)");
    (void)counter;
#endif
}

// Which limit actually caps the kernel's residency, reported by the driver
// rather than inferred. The background section's claim that the fp32 query
// vector is the occupancy budget is a claim about *which* of three limits binds
// -- threads (1536 / BLOCK), shared memory (the SM's carveout / shmem_advance)
// or registers (regs_per_SM / (numRegs * BLOCK)) -- and only
// cudaOccupancyMaxActiveBlocksPerMultiprocessor settles it.
// Resident blocks per SM of the 4-bit Tensor Core search kernel (team 32) for one TcCfg at
// (dim, Dmax, L), for the MMA of the current set_tc4 (FP8 or int8): [blocks/SM, registers/thread, local (spill) bytes/thread, static smem, dynamic smem].
static std::vector<int64_t> tc_occupancy(int64_t cfg, int64_t dim, int64_t Dmax, int64_t L) {
    TORCH_CHECK(cfg >= 0 && cfg < TC_NCFG, "tc_occupancy: cfg 0..6");
    const void* fn = nullptr;
    switch (g_tc4 == 6 ? TC_NCFG + cfg : cfg) {
#define TC_CASE(C) case C: fn = (const void*)advance_tc_kernel<32, nib4, C>; break; \
                   case TC_NCFG + C: fn = (const void*)advance_tc_kernel<32, nib4, TC_NCFG + C>; break;
        TC_CASE(0) TC_CASE(1) TC_CASE(2) TC_CASE(3) TC_CASE(4) TC_CASE(5) TC_CASE(6)
#undef TC_CASE
    }
    const size_t shm = shmem_advance((int)dim, (int)Dmax, (int)L, sizeof(short)) + shmem_tc4((int)dim, (int)Dmax);
    const int nthr = cfg == 3 ? TcCfg<3>::NW * 32 : BLOCK;
    // only raise the opt-in limit (never lower it below what a later launch with a longer L needs)
    if (shm > 48u * 1024u) C10_CUDA_CHECK(cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)shm));
    cudaFuncAttributes at{};
    C10_CUDA_CHECK(cudaFuncGetAttributes(&at, fn));
    int blocks = 0;
    C10_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, fn, nthr, shm));
    return {blocks, at.numRegs, (int64_t)at.localSizeBytes, (int64_t)at.sharedSizeBytes, (int64_t)shm};
}
static std::vector<int64_t> occupancy(int64_t dim, int64_t Dmax, int64_t L,
                                      int64_t team_size, int64_t xbits,
                                      const std::string& dtype) {
    const size_t shm = shmem_advance((int)dim, (int)Dmax, (int)L,
        (dtype == "float" || dtype == "half") ? sizeof(float) : sizeof(short));
    const void* fn = nullptr;
#define PICK(T)                                                                \
    switch (team_size) {                                                       \
        case 4:  fn = (const void*)advance_kernel<4,  T>; break;               \
        case 8:  fn = (const void*)advance_kernel<8,  T>; break;               \
        case 16: fn = (const void*)advance_kernel<16, T>; break;               \
        case 32: fn = (const void*)advance_kernel<32, T>; break;               \
        default: TORCH_CHECK(false, "team_size must be 4, 8, 16 or 32");       \
    }
    if (dtype == "float")       { PICK(float) }
    else if (dtype == "half")   { PICK(__half) }
    else if (xbits == 4)        { PICK(nib4) }
    else if (xbits == 8)        { PICK(nib8) }
    else if (xbits == 1)        { PICK(nib1) }
    else                        { PICK(nib2) }
#undef PICK
    cudaFuncAttributes at{};
    C10_CUDA_CHECK(cudaFuncGetAttributes(&at, fn));
    int blocks = 0;
    C10_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
        &blocks, fn, BLOCK, shm));
    int dev = 0; C10_CUDA_CHECK(cudaGetDevice(&dev));
    int smem_per_sm = 0, thr_per_sm = 0, regs_per_sm = 0, nsm = 0;
    C10_CUDA_CHECK(cudaDeviceGetAttribute(&smem_per_sm,
        cudaDevAttrMaxSharedMemoryPerMultiprocessor, dev));
    C10_CUDA_CHECK(cudaDeviceGetAttribute(&thr_per_sm,
        cudaDevAttrMaxThreadsPerMultiProcessor, dev));
    C10_CUDA_CHECK(cudaDeviceGetAttribute(&regs_per_sm,
        cudaDevAttrMaxRegistersPerMultiprocessor, dev));
    C10_CUDA_CHECK(cudaDeviceGetAttribute(&nsm,
        cudaDevAttrMultiProcessorCount, dev));
    const int64_t by_threads = thr_per_sm / BLOCK;
    const int64_t by_regs = at.numRegs > 0
        ? regs_per_sm / ((int64_t)at.numRegs * BLOCK) : 0;
    const int64_t by_shm = (shm + at.sharedSizeBytes) > 0
        ? (int64_t)(smem_per_sm / (shm + at.sharedSizeBytes)) : 0;
    return {blocks, by_threads, by_shm, by_regs, (int64_t)at.numRegs,
            (int64_t)at.sharedSizeBytes, (int64_t)shm, (int64_t)at.localSizeBytes,
            (int64_t)smem_per_sm, (int64_t)nsm, BLOCK};
}

// ---------------------------------------------------------------------------
// r6: the distances of engine.rerank's tensor path (L2 corpora, depth > 64), in
// the exact arithmetic torch uses for
//     L2: ((Xf[Ik].float() - q) ** 2).sum(-1)      IP: 1 - (Xf[Ik].float() * q).sum(-1)
// then where(alive, dd, inf) -- without materialising the [n, nd, d] gather.
// torch's inner-dim sum (ATen Reduce.cuh, fp32, d > 128, d % 4 == 0, d < 8192,
// >= 16 outputs): 32 lanes an output, input vectorised by 4, lane l folds vectors
// l, l+32, ... into four partials, partials combined 0+1+2+3, then a shfl_down
// tree with offsets 1, 2, 4, 8, 16. At d = 128 torch does not vectorise the input
// (it does so only past 128): lane l holds elements l, l+32, l+64, l+96 in its
// four partials (vt0 = 4), the same combine and the same tree (rr_dd128_kernel).
// The host side only takes these paths for shapes where that config is the one
// torch picks; the engine checks the first use of each shape bit for bit, and so
// does the test.
__device__ __forceinline__ float rr_term(float x, float q, int metric) {
    if (metric == 1) { const float t = __fsub_rn(x, q); return __fmul_rn(t, t); }
    return __fmul_rn(x, q);
}
__global__ void rr_dd128_kernel(const long long* __restrict__ Ik, const bool* __restrict__ alive,
                                const __half* __restrict__ Xf, const float* __restrict__ Qv,
                                int nrow, int nd, int metric, float* __restrict__ out) {
    const int lane = threadIdx.x & 31;
    const long long w = (long long)blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (w >= (long long)nrow * nd) return;
    if (!alive[w]) { if (lane == 0) out[w] = __int_as_float(0x7f800000); return; }
    const int r = (int)(w / nd);
    const __half* x = Xf + (size_t)Ik[w] * 128;
    const float* q = Qv + (size_t)r * 128;
    float a0 = rr_term(__half2float(x[lane]),      __ldg(q + lane),      metric);
    float a1 = rr_term(__half2float(x[lane + 32]), __ldg(q + lane + 32), metric);
    float a2 = rr_term(__half2float(x[lane + 64]), __ldg(q + lane + 64), metric);
    float a3 = rr_term(__half2float(x[lane + 96]), __ldg(q + lane + 96), metric);
    a0 = __fadd_rn(__fadd_rn(__fadd_rn(a0, a1), a2), a3);
    #pragma unroll
    for (int o = 1; o < 32; o <<= 1) a0 = __fadd_rn(a0, __shfl_down_sync(0xffffffffu, a0, o));
    if (lane == 0) out[w] = metric == 1 ? a0 : __fsub_rn(1.f, a0);
}
__global__ void rr_dd_kernel(const long long* __restrict__ Ik, const bool* __restrict__ alive,
                             const __half* __restrict__ Xf, const float* __restrict__ Qv,
                             int nrow, int nd, int dim, int metric, float* __restrict__ out) {
    const int lane = threadIdx.x & 31;
    const long long w = (long long)blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (w >= (long long)nrow * nd) return;
    if (!alive[w]) { if (lane == 0) out[w] = __int_as_float(0x7f800000); return; }
    const int r = (int)(w / nd);
    const __half* x = Xf + (size_t)Ik[w] * dim;
    const float* q = Qv + (size_t)r * dim;
    float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
    const int nv = dim >> 2;
    #pragma unroll 4
    for (int v = lane; v < nv; v += 32) {
        const uint2 raw = __ldg(reinterpret_cast<const uint2*>(x) + v);
        const float2 f01 = __half22float2(*reinterpret_cast<const __half2*>(&raw.x));
        const float2 f23 = __half22float2(*reinterpret_cast<const __half2*>(&raw.y));
        const float4 qq = __ldg(reinterpret_cast<const float4*>(q) + v);
        float s0, s1, s2, s3;
        if (metric == 1) {
            const float d0 = __fsub_rn(f01.x, qq.x), d1 = __fsub_rn(f01.y, qq.y);
            const float d2 = __fsub_rn(f23.x, qq.z), d3 = __fsub_rn(f23.y, qq.w);
            s0 = __fmul_rn(d0, d0); s1 = __fmul_rn(d1, d1); s2 = __fmul_rn(d2, d2); s3 = __fmul_rn(d3, d3);
        } else {
            s0 = __fmul_rn(f01.x, qq.x); s1 = __fmul_rn(f01.y, qq.y);
            s2 = __fmul_rn(f23.x, qq.z); s3 = __fmul_rn(f23.y, qq.w);
        }
        a0 = __fadd_rn(a0, s0); a1 = __fadd_rn(a1, s1); a2 = __fadd_rn(a2, s2); a3 = __fadd_rn(a3, s3);
    }
    a0 = __fadd_rn(__fadd_rn(__fadd_rn(a0, a1), a2), a3);
    #pragma unroll
    for (int o = 1; o < 32; o <<= 1) a0 = __fadd_rn(a0, __shfl_down_sync(0xffffffffu, a0, o));
    if (lane == 0) out[w] = metric == 1 ? a0 : __fsub_rn(1.f, a0);
}

at::Tensor rerank_dd(at::Tensor Ik, at::Tensor alive, at::Tensor Xf, at::Tensor Qv, int64_t metric) {
    TORCH_CHECK(Ik.is_cuda() && Ik.scalar_type() == at::kLong && Ik.dim() == 2 && Ik.is_contiguous(), "Ik: contiguous int64 [n, nd]");
    TORCH_CHECK(alive.scalar_type() == at::kBool && alive.sizes() == Ik.sizes() && alive.is_contiguous(), "alive: contiguous bool [n, nd]");
    TORCH_CHECK(Xf.scalar_type() == at::kHalf && Xf.is_contiguous(), "Xf: contiguous fp16");
    TORCH_CHECK(Qv.scalar_type() == at::kFloat && Qv.is_contiguous() && Qv.size(0) == Ik.size(0) && Qv.size(1) == Xf.size(1), "Qv: contiguous fp32 [n, d]");
    const int n = Ik.size(0), nd = Ik.size(1), dim = Xf.size(1);
    TORCH_CHECK(dim % 4 == 0 && dim >= 128 && dim <= 8160, "rerank_dd: d = 128 or 128 < d <= 8160, d % 4 == 0");
    auto out = at::empty({n, nd}, Qv.options());
    const long long nw = (long long)n * nd;
    if (nw && dim == 128) {
        rr_dd128_kernel<<<(unsigned)((nw + 7) / 8), 256, 0, at::cuda::getCurrentCUDAStream()>>>(
            (const long long*)Ik.data_ptr<int64_t>(), alive.data_ptr<bool>(), (const __half*)Xf.data_ptr<at::Half>(),
            Qv.data_ptr<float>(), n, nd, (int)metric, out.data_ptr<float>());
        C10_CUDA_CHECK(cudaGetLastError());
        return out;
    }
    if (nw) rr_dd_kernel<<<(unsigned)((nw + 7) / 8), 256, 0, at::cuda::getCurrentCUDAStream()>>>(
        (const long long*)Ik.data_ptr<int64_t>(), alive.data_ptr<bool>(), (const __half*)Xf.data_ptr<at::Half>(),
        Qv.data_ptr<float>(), n, nd, dim, (int)metric, out.data_ptr<float>());
    C10_CUDA_CHECK(cudaGetLastError());
    return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, mod) {
    mod.def("rerank_dd", &rerank_dd, "r6: tensor-path rescore distances in torch's exact arithmetic");
    mod.def("init_states", &init_states, "initialise per-branch search states");
    mod.def("advance",     &advance,     "advance each branch by delta expansions");
    mod.def("rerank_fused", &rerank_fused, "dedup + narrow top-depth + fp16 rescore + top-k, one block per query");
    mod.def("set_pfc",     &set_pfc,     "L2 prefetch gate: set_pfc(mask, mb); mask bit c = TcCfg c prefetches, mb > 0 cap in MB, <= 0 a multiple of the L2 size; default (1, 32)");
    mod.def("set_tccfg",   &set_tccfg,   "Tensor Core tile configuration of the 4-bit int8-MMA path: -1 auto (by grid and d), 0..6 force one (TcCfg)");
    mod.def("last_tccfg",  &last_tccfg,  "TcCfg of the last 4-bit int8-MMA advance launch (-1: none yet)");
    mod.def("tc_occupancy", &tc_occupancy, "[blocks/SM, regs, spill bytes, static smem, dynamic smem] of the 4-bit TC search kernel (team 32) for one TcCfg");
    mod.def("set_tc4",     &set_tc4,     "4-bit expansion on Tensor Cores: 0 off, 1 int4 MMA (native on sm_80), 2 int8 MMA (native on sm_80/90/120), 3 SynQ with __dp4a, 5 SynQ on FP16 MMAs, 6 SynQ on FP8 MMAs (sm_89 and up)");
    mod.def("set_query_bits", &set_query_bits, "query width W of the integer scoring paths: 8 (default) or 16");
    mod.def("query_bits", &query_bits, "the current query width W");
    mod.def("merge_branches", &merge_branches,
            "dedup by id and take the k nearest, one block per query");
    mod.def("set_trace", &set_trace,
            "test-only event log (SWANN_TRACE=1 build): int32 [cap, 8] buffer + int32 [1] counter, or empty tensors (off)");
    mod.def("occupancy", &occupancy,
            "blocks/SM and which of threads, shared memory or registers caps it");
}
