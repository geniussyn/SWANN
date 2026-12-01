// Distances by gather, and the alpha-ladder RobustPrune of the "phi" builder.
//
// gather_dist(X, rows, ids, ip): out[b, k] = dist(X[rows[b]], X[ids[b, k]]) in fp32, read
//   straight from X (fp16 or fp32 storage) without materialising the gathered block. A
//   block per row, the row's vector in shared memory, a warp per candidate. l2: the sum of
//   squared differences of the stored values; ip: 1 - <u, v>. ids < 0 give +inf.
//
// ladder_prune(Xh, cand, du, deg, alphas, ip, row0, keep_order): RobustPrune for one node
//   per block over its 128 nearest candidates (sorted nearest first, -1 padded). The Gram
//   matrix of the candidate offsets (v - u) is computed on Tensor Cores (fp16 in, fp32
//   accumulate), so pair distances are |di|^2 + |dj|^2 - 2 di.dj (halved for ip, where
//   the corpus is normalised and 1 - <a,b> = |a-b|^2 / 2). Then the ladder: stage s
//   rescans the candidates nearest first, skipping kept ones, and keeps i iff there is
//   room and no kept j has alphas[s] * pair(j, i) <= du[i]. A small alpha keeps only
//   edges no neighbour can stand in for; later, looser stages fill the remaining degree.
//   Output: kept ids in admission order (stage, then distance) when keep_order, else in
//   distance order; -1 padded.
//
// Xh rows must be 16-byte aligned (d % 8 == 0); the host pads the fp16 copy when not.
// WMMA fp16 needs sm_70, and the 82 KB of dynamic shared memory needs sm_80 or sm_70's
// opt-in carve-out.

#include <torch/extension.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <mma.h>
#include <vector>

namespace {

template <typename T> __device__ __forceinline__ void load8(const T* p, float* f);
template <> __device__ __forceinline__ void load8<__half>(const __half* p, float* f) {
    uint4 v = *reinterpret_cast<const uint4*>(p);
    const __half2* h = reinterpret_cast<const __half2*>(&v);
    #pragma unroll
    for (int i = 0; i < 4; ++i) { float2 t = __half22float2(h[i]); f[2 * i] = t.x; f[2 * i + 1] = t.y; }
}
template <> __device__ __forceinline__ void load8<float>(const float* p, float* f) {
    float4 a = *reinterpret_cast<const float4*>(p);
    float4 b = *reinterpret_cast<const float4*>(p + 4);
    f[0] = a.x; f[1] = a.y; f[2] = a.z; f[3] = a.w; f[4] = b.x; f[5] = b.y; f[6] = b.z; f[7] = b.w;
}
__device__ __forceinline__ float tof(float x) { return x; }
__device__ __forceinline__ float tof(__half x) { return __half2float(x); }

// VEC: rows are 8-element aligned (d % 8 == 0) and read 16 or 32 bytes at a time;
// otherwise element by element, which is slower and exactly as correct.
template <typename T, bool VEC>
__global__ void gather_dist_kernel(const T* __restrict__ X, const long* __restrict__ rows,
                                   const int* __restrict__ ids, float* __restrict__ out,
                                   int K, int D, int ip) {
    extern __shared__ float u[];
    const int b = blockIdx.x;
    const long r = rows[b];
    if (VEC) {
        for (int i = threadIdx.x * 8; i < D; i += blockDim.x * 8) {
            float f[8]; load8<T>(X + r * D + i, f);
            #pragma unroll
            for (int j = 0; j < 8; ++j) u[i + j] = f[j];
        }
    } else {
        for (int i = threadIdx.x; i < D; i += blockDim.x) u[i] = tof(X[r * D + i]);
    }
    __syncthreads();
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, nw = blockDim.x >> 5;
    for (int k = warp; k < K; k += nw) {
        const int id = ids[(long)b * K + k];
        if (id < 0) { if (lane == 0) out[(long)b * K + k] = INFINITY; continue; }
        const T* v = X + (long)id * D;
        float acc = 0.f;
        if (VEC) {
            for (int i = lane * 8; i < D; i += 256) {
                float f[8]; load8<T>(v + i, f);
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    if (ip) acc += u[i + j] * f[j];
                    else { float t = u[i + j] - f[j]; acc += t * t; }
                }
            }
        } else {
            for (int i = lane; i < D; i += 32) {
                const float f = tof(v[i]);
                if (ip) acc += u[i] * f;
                else { float t = u[i] - f; acc += t * t; }
            }
        }
        #pragma unroll
        for (int o = 16; o; o >>= 1) acc += __shfl_xor_sync(0xffffffff, acc, o);
        if (lane == 0) out[(long)b * K + k] = ip ? 1.f - acc : acc;
    }
}

using namespace nvcuda;
constexpr int PC = 128;     // candidates per node
constexpr int LDT = 72;     // padded row stride of the 64-wide offset tile, in halves
constexpr int MAXS = 8;     // ladder stages
struct Alphas { float a[MAXS]; };

__global__ void __launch_bounds__(256) ladder_prune_kernel(const __half* __restrict__ X, const int* __restrict__ cand,
        const float* __restrict__ du, int* __restrict__ out, int D, int deg, Alphas al, int S, int ip, long row0,
        int keep_order) {
    extern __shared__ __align__(16) char sm[];
    float* P = reinterpret_cast<float*>(sm);
    __half* T = reinterpret_cast<__half*>(sm + PC * PC * sizeof(float));
    unsigned char* flag = reinterpret_cast<unsigned char*>(sm + PC * PC * sizeof(float) + PC * LDT * sizeof(__half));
    __shared__ short klist[PC];
    const int b = blockIdx.x; const long u = row0 + b;
    const int* K = cand + (long)b * PC;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if (threadIdx.x < PC) flag[threadIdx.x] = 0;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[8];
    #pragma unroll
    for (int f = 0; f < 8; ++f) wmma::fill_fragment(acc[f], 0.f);
    uint4 rx[4], ry[4];
    // columns past D read as zero: they add nothing to an offset or a dot product
    auto issue = [&](int k0) {
        #pragma unroll
        for (int q4 = 0; q4 < 4; ++q4) {
            const int t = threadIdx.x + q4 * 256;
            const int r = t >> 3, q = t & 7;
            const int id = K[r];
            const bool in = id >= 0 && k0 + q * 8 < D;
            rx[q4] = in ? *reinterpret_cast<const uint4*>(X + (long)id * D + k0 + q * 8) : make_uint4(0, 0, 0, 0);
            ry[q4] = in ? *reinterpret_cast<const uint4*>(X + u * D + k0 + q * 8) : make_uint4(0, 0, 0, 0);
        }
    };
    issue(0);
    for (int k0 = 0; k0 < D; k0 += 64) {
        #pragma unroll
        for (int q4 = 0; q4 < 4; ++q4) {
            const int t = threadIdx.x + q4 * 256;
            const int r = t >> 3, q = t & 7;
            const __half2* xh = reinterpret_cast<const __half2*>(&rx[q4]);
            const __half2* yh = reinterpret_cast<const __half2*>(&ry[q4]);
            __half2 o[4];
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                float2 a = __half22float2(xh[i]), c = __half22float2(yh[i]);
                o[i] = __floats2half2_rn(a.x - c.x, a.y - c.y);
            }
            *reinterpret_cast<uint4*>(T + r * LDT + q * 8) = *reinterpret_cast<uint4*>(o);
        }
        __syncthreads();
        if (k0 + 64 < D) issue(k0 + 64);
        #pragma unroll
        for (int kk = 0; kk < 64; kk += 16) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> a;
            wmma::load_matrix_sync(a, T + (warp * 16) * LDT + kk, LDT);
            #pragma unroll
            for (int f = 0; f < 8; ++f) {
                wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> bf;
                wmma::load_matrix_sync(bf, T + (f * 16) * LDT + kk, LDT);
                wmma::mma_sync(acc[f], a, bf, acc[f]);
            }
        }
        __syncthreads();
    }
    #pragma unroll
    for (int f = 0; f < 8; ++f) wmma::store_matrix_sync(P + (warp * 16) * PC + f * 16, acc[f], PC, wmma::mem_row_major);
    __syncthreads();
    if (warp != 0) return;
    const float* Du = du + (long)b * PC;
    int* O = out + (long)b * deg;
    const float scale = ip ? 0.5f : 1.f;
    // Lane holds candidates c*32+lane. a[c] = max over kept j of du[i]/pair(j,i): i is
    // admissible at stage alpha iff alpha > a[c] (<=> no kept j with alpha*pair <= du).
    // Within a stage the nearest admissible candidate after the cursor is kept, then a[]
    // is updated in parallel -- the sequential rule in O(kept) warp steps, not O(C*kept).
    float a[PC / 32], dl[PC / 32], pd[PC / 32];
    bool live[PC / 32];
    #pragma unroll
    for (int c = 0; c < PC / 32; ++c) {
        const int i = c * 32 + lane;
        live[c] = K[i] >= 0; a[c] = 0.f; dl[c] = Du[i]; pd[c] = P[i * PC + i];
    }
    int nkept = 0;
    for (int s = 0; s < S && nkept < deg; ++s) {
        const float alpha = al.a[s];
        int start = 0;
        while (nkept < deg) {
            int pick = -1;
            #pragma unroll
            for (int c = 0; c < PC / 32; ++c) {
                const bool ok = live[c] && (c * 32 + lane) >= start && alpha > a[c];
                const unsigned bal = __ballot_sync(0xffffffff, ok);
                if (pick < 0 && bal) pick = c * 32 + __ffs(bal) - 1;
            }
            if (pick < 0) break;
            if ((pick & 31) == lane) { live[pick >> 5] = false; flag[pick] = 1; }
            if (lane == 0) klist[nkept] = (short)pick;
            ++nkept;
            const float pjj = P[pick * PC + pick];
            #pragma unroll
            for (int c = 0; c < PC / 32; ++c) {
                const int i = c * 32 + lane;
                const float pr = fmaxf(pd[c] + pjj - 2.f * P[pick * PC + i], 0.f) * scale;
                const float v = pr > 0.f ? dl[c] / pr : INFINITY;
                a[c] = fmaxf(a[c], v);
            }
            start = pick + 1;
        }
    }
    __syncwarp();
    if (keep_order) {
        for (int s2 = lane; s2 < deg; s2 += 32) O[s2] = s2 < nkept ? K[klist[s2]] : -1;
        return;
    }
    int base = 0;
    #pragma unroll
    for (int c = 0; c < PC / 32; ++c) {
        const int i = c * 32 + lane;
        const bool f = flag[i];
        const unsigned bal = __ballot_sync(0xffffffff, f);
        const int pos = base + __popc(bal & ((1u << lane) - 1));
        if (f && pos < deg) O[pos] = K[i];
        base += __popc(bal);
    }
    for (int s = base + lane; s < deg; s += 32) O[s] = -1;
}

}  // namespace

torch::Tensor gather_dist(torch::Tensor X, torch::Tensor rows, torch::Tensor ids, int64_t ip) {
    TORCH_CHECK(X.is_cuda() && X.is_contiguous() && rows.is_contiguous() && ids.is_contiguous());
    TORCH_CHECK(ids.scalar_type() == torch::kInt32 && rows.scalar_type() == torch::kInt64);
    TORCH_CHECK(X.scalar_type() == torch::kHalf || X.scalar_type() == torch::kFloat32, "X must be fp16 or fp32");
    const int B = ids.size(0), K = ids.size(1), D = X.size(1);
    auto out = torch::empty({B, K}, ids.options().dtype(torch::kFloat32));
    if (B == 0 || K == 0) return out;
    const int threads = 256;
    const size_t smem = (size_t)D * sizeof(float);
    if (smem > 48 * 1024) {
        if (X.scalar_type() == torch::kHalf) {
            C10_CUDA_CHECK(cudaFuncSetAttribute(gather_dist_kernel<__half, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem));
            C10_CUDA_CHECK(cudaFuncSetAttribute(gather_dist_kernel<__half, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem));
        } else {
            C10_CUDA_CHECK(cudaFuncSetAttribute(gather_dist_kernel<float, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem));
            C10_CUDA_CHECK(cudaFuncSetAttribute(gather_dist_kernel<float, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem));
        }
    }
    cudaStream_t st = at::cuda::getCurrentCUDAStream();
    const bool vec = D % 8 == 0;
    if (X.scalar_type() == torch::kHalf) {
        const __half* xp = reinterpret_cast<const __half*>(X.data_ptr<at::Half>());
        if (vec) gather_dist_kernel<__half, true><<<B, threads, smem, st>>>(xp, rows.data_ptr<long>(), ids.data_ptr<int>(), out.data_ptr<float>(), K, D, (int)ip);
        else     gather_dist_kernel<__half, false><<<B, threads, smem, st>>>(xp, rows.data_ptr<long>(), ids.data_ptr<int>(), out.data_ptr<float>(), K, D, (int)ip);
    } else {
        const float* xp = X.data_ptr<float>();
        if (vec) gather_dist_kernel<float, true><<<B, threads, smem, st>>>(xp, rows.data_ptr<long>(), ids.data_ptr<int>(), out.data_ptr<float>(), K, D, (int)ip);
        else     gather_dist_kernel<float, false><<<B, threads, smem, st>>>(xp, rows.data_ptr<long>(), ids.data_ptr<int>(), out.data_ptr<float>(), K, D, (int)ip);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

torch::Tensor ladder_prune(torch::Tensor Xh, torch::Tensor cand, torch::Tensor du, int64_t deg, std::vector<double> alphas,
                           int64_t ip, int64_t row0, int64_t keep_order) {
    TORCH_CHECK(Xh.scalar_type() == torch::kHalf && Xh.is_contiguous());
    TORCH_CHECK(cand.scalar_type() == torch::kInt32 && cand.is_contiguous() && cand.size(1) == PC);
    TORCH_CHECK(du.scalar_type() == torch::kFloat32 && du.is_contiguous() && du.size(1) == PC);
    TORCH_CHECK(Xh.size(1) % 8 == 0, "fp16 rows must be padded to 8 elements");
    TORCH_CHECK(deg >= 1 && deg <= PC, "degree must be in 1..128");
    TORCH_CHECK(alphas.size() >= 1 && alphas.size() <= MAXS, "the ladder takes 1..8 stages");
    const int B = cand.size(0), D = Xh.size(1);
    auto out = torch::empty({B, deg}, cand.options());
    if (B == 0) return out;
    Alphas al; for (int i = 0; i < MAXS; ++i) al.a[i] = i < (int)alphas.size() ? (float)alphas[i] : 0.f;
    const int smem = PC * PC * sizeof(float) + PC * LDT * sizeof(__half) + PC;
    C10_CUDA_CHECK(cudaFuncSetAttribute(ladder_prune_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
    ladder_prune_kernel<<<B, 256, smem, at::cuda::getCurrentCUDAStream()>>>(
        reinterpret_cast<const __half*>(Xh.data_ptr<at::Half>()), cand.data_ptr<int>(), du.data_ptr<float>(),
        out.data_ptr<int>(), D, (int)deg, al, (int)alphas.size(), (int)ip, (long)row0, (int)keep_order);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}
