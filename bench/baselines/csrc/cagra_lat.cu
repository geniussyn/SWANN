// cuVS CAGRA (C++ API, libcuvs 26.10) search harness: cuvs::neighbors::cagra::search() called directly, as
// in cuVS Bench. One raft::device_resources bound to a caller-given stream, a pooled workspace (grown by the
// warm-up search), caller-preallocated outputs, no synchronisation inside search(); optional CUDA-graph
// capture of one search call (fixed query/output buffers) and replay. Index = device_padded_index<half> over
// the caller's fp16 corpus and graph (both device tensors, kept alive by the caller), as cagra.from_graph.
// Used by bench/baselines/cagra_cpp.py (whole-set curves and the Table 4 grid) and bench/table4/cagra_tune.py.
#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cuvs/neighbors/cagra.hpp>
#include <cuvs/neighbors/common.hpp>
#include <raft/core/device_resources.hpp>
#include <raft/core/device_mdspan.hpp>
#include <raft/core/resource/device_memory_resource.hpp>

#include <memory>
#include <string>

namespace {
using Idx = cuvs::neighbors::cagra::device_padded_index<half, uint32_t>;
struct Ctx {
  cudaStream_t stream;
  std::unique_ptr<raft::device_resources> res;
  std::unique_ptr<Idx> idx;
  cudaGraph_t graph = nullptr;
  cudaGraphExec_t exec = nullptr;
};
std::vector<std::shared_ptr<Ctx>> g_ctx;

cuvs::neighbors::cagra::search_params make_sp(int64_t itopk, int64_t width, int64_t algo, int64_t team,
                                              int64_t maxit, bool persistent) {
  cuvs::neighbors::cagra::search_params sp;
  sp.itopk_size = itopk;
  sp.search_width = width;
  sp.team_size = team;
  sp.max_iterations = maxit;
  sp.algo = algo == 0 ? cuvs::neighbors::cagra::search_algo::SINGLE_CTA
                      : (algo == 1 ? cuvs::neighbors::cagra::search_algo::MULTI_CTA
                                   : cuvs::neighbors::cagra::search_algo::AUTO);
  sp.persistent = persistent;
  return sp;
}

void do_search(Ctx& c, const cuvs::neighbors::cagra::search_params& sp, torch::Tensor Q, torch::Tensor nb,
               torch::Tensor ds) {
  auto qv = raft::make_device_matrix_view<const half, int64_t>(
      reinterpret_cast<const half*>(Q.data_ptr<at::Half>()), Q.size(0), Q.size(1));
  auto nv = raft::make_device_matrix_view<uint32_t, int64_t>(reinterpret_cast<uint32_t*>(nb.data_ptr<int32_t>()),
                                                            nb.size(0), nb.size(1));
  auto dv = raft::make_device_matrix_view<float, int64_t>(ds.data_ptr<float>(), ds.size(0), ds.size(1));
  cuvs::neighbors::cagra::search(*c.res, sp, *c.idx, qv, nv, dv);
}
}  // namespace

int64_t create(torch::Tensor X, torch::Tensor G, bool inner_product, int64_t stream_ptr, int64_t pool_bytes) {
  TORCH_CHECK(X.is_cuda() && X.scalar_type() == torch::kHalf && X.is_contiguous(), "X: contiguous cuda fp16");
  TORCH_CHECK(G.is_cuda() && G.scalar_type() == torch::kInt32 && G.is_contiguous(), "G: contiguous cuda int32");
  auto c = std::make_shared<Ctx>();
  c->stream = reinterpret_cast<cudaStream_t>(stream_ptr);
  c->res = std::make_unique<raft::device_resources>(cuda::stream_ref{c->stream});
  if (pool_bytes > 0) raft::resource::set_workspace_to_pool_resource(*c->res, (size_t)pool_bytes);
  auto xv = raft::make_device_matrix_view<const half, int64_t>(reinterpret_cast<const half*>(X.data_ptr<at::Half>()),
                                                               X.size(0), X.size(1));
  auto view = cuvs::neighbors::make_device_padded_dataset_view(*c->res, xv);
  auto gv = raft::make_device_matrix_view<const uint32_t, int64_t>(reinterpret_cast<const uint32_t*>(G.data_ptr<int32_t>()),
                                                                   G.size(0), G.size(1));
  auto metric = inner_product ? cuvs::distance::DistanceType::InnerProduct : cuvs::distance::DistanceType::L2Expanded;
  c->idx = std::make_unique<Idx>(*c->res, metric, view, gv);
  c->res->sync_stream();
  g_ctx.push_back(c);
  return (int64_t)g_ctx.size() - 1;
}

// No synchronisation: the caller synchronises the stream.
void search(int64_t id, torch::Tensor Q, torch::Tensor nb, torch::Tensor ds, int64_t itopk, int64_t width,
            int64_t algo, int64_t team, int64_t maxit, bool persistent) {
  auto& c = *g_ctx.at(id);
  do_search(c, make_sp(itopk, width, algo, team, maxit, persistent), Q, nb, ds);
}

// Capture one search call into a CUDA graph (fixed buffers). Returns "" on success, else the error text.
std::string capture(int64_t id, torch::Tensor Q, torch::Tensor nb, torch::Tensor ds, int64_t itopk, int64_t width,
                    int64_t algo, int64_t team, int64_t maxit) {
  auto& c = *g_ctx.at(id);
  if (c.exec) { cudaGraphExecDestroy(c.exec); c.exec = nullptr; }
  if (c.graph) { cudaGraphDestroy(c.graph); c.graph = nullptr; }
  auto sp = make_sp(itopk, width, algo, team, maxit, false);
  do_search(c, sp, Q, nb, ds);  // warm-up: grows the workspace pool, loads kernels
  cudaStreamSynchronize(c.stream);
  cudaGetLastError();
  cudaError_t e = cudaStreamBeginCapture(c.stream, cudaStreamCaptureModeRelaxed);
  if (e != cudaSuccess) return std::string("BeginCapture: ") + cudaGetErrorString(e);
  std::string err;
  try {
    do_search(c, sp, Q, nb, ds);
  } catch (std::exception& ex) {
    err = std::string("search during capture threw: ") + ex.what();
  }
  cudaGraph_t g = nullptr;
  e = cudaStreamEndCapture(c.stream, &g);
  if (err.empty() && e != cudaSuccess) err = std::string("EndCapture: ") + cudaGetErrorString(e);
  if (!err.empty()) {
    if (g) cudaGraphDestroy(g);
    cudaGetLastError();
    return err.substr(0, 400);
  }
  e = cudaGraphInstantiate(&c.exec, g, 0);
  if (e != cudaSuccess) { cudaGraphDestroy(g); cudaGetLastError(); return std::string("Instantiate: ") + cudaGetErrorString(e); }
  c.graph = g;
  size_t nn = 0; cudaGraphGetNodes(g, nullptr, &nn);
  return std::string("");
}

int64_t graph_nodes(int64_t id) {
  auto& c = *g_ctx.at(id);
  if (!c.graph) return -1;
  size_t nn = 0; cudaGraphGetNodes(c.graph, nullptr, &nn);
  return (int64_t)nn;
}

void replay(int64_t id) {
  auto& c = *g_ctx.at(id);
  TORCH_CHECK(c.exec, "no captured graph");
  C10_CUDA_CHECK(cudaGraphLaunch(c.exec, c.stream));
}

void release(int64_t id) {
  auto& c = *g_ctx.at(id);
  if (c.exec) { cudaGraphExecDestroy(c.exec); c.exec = nullptr; }
  if (c.graph) { cudaGraphDestroy(c.graph); c.graph = nullptr; }
  c.idx.reset(); c.res.reset();
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("create", &create);
  m.def("search", &search);
  m.def("capture", &capture);
  m.def("graph_nodes", &graph_nodes);
  m.def("replay", &replay);
  m.def("release", &release);
}
