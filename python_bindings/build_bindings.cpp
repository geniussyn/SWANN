// Python bindings for the graph-build kernels (filtered_gemm.cu, build_prune.cu). A separate
// extension from the search engine: it is only compiled when a build asks for it, and
// only on GPUs that have the integer Tensor Core instructions it needs (sm_80 and up).
#include <torch/extension.h>
#include <vector>

void knn_filter(torch::Tensor Q, torch::Tensor X, torch::Tensor bias, torch::Tensor g, torch::Tensor thr,
                int64_t nq, int64_t n, int64_t q0, int64_t tstart, int64_t tps, int64_t nsplit,
                torch::Tensor bufv, torch::Tensor bufi, torch::Tensor cnt, int64_t flags, torch::Tensor qmap);
torch::Tensor gather_dist(torch::Tensor X, torch::Tensor rows, torch::Tensor ids, int64_t ip);
torch::Tensor ladder_prune(torch::Tensor Xh, torch::Tensor cand, torch::Tensor du, int64_t deg,
                           std::vector<double> alphas, int64_t ip, int64_t row0, int64_t keep_order);

PYBIND11_MODULE(TORCH_EXTENSION_NAME, mod) {
    mod.def("knn_filter", &knn_filter, "quantised Tensor Core GEMM with a per-row threshold-append epilogue");
    mod.def("gather_dist", &gather_dist, "exact fp32 distances from each row to a list of ids");
    mod.def("ladder_prune", &ladder_prune, "alpha-ladder RobustPrune over 128 candidates, one node per block");
}
