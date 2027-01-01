"""Loaders for the two CUDA extensions, compiled on first use.

    search  src/search/local_search.cu, include/swann/search/    the traversal kernel (swann.engine)
    build   src/build/, python_bindings/build_bindings.cpp       the graph builder's kernels (swann.build)

Both are compiled by torch.utils.cpp_extension against the installed torch and
CUDA toolkit and cached under TORCH_EXTENSIONS_DIR. The target architecture is
the GPU that is here unless TORCH_CUDA_ARCH_LIST says otherwise; it is part of
the module name, so builds for different GPUs never collide in the cache.
`python -m swann.compile` compiles both ahead of time.

`search_ext(trace=True)` (or SWANN_TRACE=1 through `swann.engine.use_trace_build`) builds a
separate, test-only module with -DSWANN_TRACE: the same kernels plus an event log of every
evaluation, refusal and expansion (`swann.engine.Trace`). It is never used for timing; without
the flag the trace hooks compile to nothing.
"""
from __future__ import annotations

import os
from pathlib import Path

import torch

_HERE = Path(__file__).resolve().parent
# include/ and src/ sit next to python_bindings/ in the repository and inside the package in a wheel
ROOT = _HERE if (_HERE / "src").is_dir() else _HERE.parent
_SEARCH = None
_SEARCH_TRACE = None
_BUILD = None


def arch_list() -> str:
    """TORCH_CUDA_ARCH_LIST, set from the current GPU when it is not set."""
    if not os.environ.get("TORCH_CUDA_ARCH_LIST"):
        if not torch.cuda.is_available():
            raise RuntimeError("no CUDA device: set TORCH_CUDA_ARCH_LIST (e.g. '8.0;9.0;12.0') "
                               "to compile without one")
        major, minor = torch.cuda.get_device_capability()
        os.environ["TORCH_CUDA_ARCH_LIST"] = f"{major}.{minor}"
    return os.environ["TORCH_CUDA_ARCH_LIST"]


def _tag() -> str:
    return "_sm" + "".join(c for c in arch_list() if c.isalnum())


def search_ext(trace: bool = False):
    """Build (once, cached) and return the search extension; `trace=True` returns the
    test-only build with the event log (-DSWANN_TRACE), a separate module."""
    global _SEARCH, _SEARCH_TRACE
    if trace:
        if _SEARCH_TRACE is None:
            _SEARCH_TRACE = _load_search(trace=True)
        return _SEARCH_TRACE
    if _SEARCH is None:
        _SEARCH = _load_search(trace=False)
    return _SEARCH


def _load_search(trace: bool):
    from torch.utils.cpp_extension import load
    flags = ["-O3", "-lineinfo", "-fmad=false", "--expt-relaxed-constexpr"]
    # -fmad=false: without it nvcc contracts q*x+acc into an FMA, whose unrounded
    # product the CPU reference (swann.refcpu) cannot reproduce. The distance loop
    # is bound by memory, not by the multiply-add, so this costs nothing.
    if os.environ.get("SWANN_NIB4_RESIDENT"):
        # resident CTAs per SM targeted by the 4-bit traversal (default 8)
        flags.append(f"-DNIB4_RESIDENT={int(os.environ['SWANN_NIB4_RESIDENT'])}")
    if trace:
        flags.append("-DSWANN_TRACE")
    return load(name=("swann_search_trace" if trace else "swann_search") + _tag(),
                sources=[str(ROOT / "src/search/local_search.cu")],
                extra_include_paths=[str(ROOT / "include")],
                extra_cuda_cflags=flags, extra_cflags=["-O3"], verbose=False)


def has_build_ext() -> bool:
    """True when the GPU has what the graph builder's kernels need: the int8/int4
    MMA, ldmatrix and cp.async instructions of sm_80 and up."""
    return torch.cuda.is_available() and torch.cuda.get_device_capability() >= (8, 0)


def build_ext():
    """Build (once, cached) and return the graph-build extension."""
    global _BUILD
    if _BUILD is None:
        if torch.cuda.is_available() and not has_build_ext():
            raise RuntimeError("the graph builder's kernels need an sm_80 or newer GPU")
        from torch.utils.cpp_extension import load
        _BUILD = load(name="swann_build" + _tag(),
                      sources=[str(_HERE / "build_bindings.cpp"), str(ROOT / "src/build/filtered_gemm.cu"),
                               str(ROOT / "src/build/build_prune.cu")],
                      extra_cuda_cflags=["-O3", "-lineinfo", "-std=c++17"], extra_cflags=["-O3"],
                      verbose=False)
    return _BUILD
