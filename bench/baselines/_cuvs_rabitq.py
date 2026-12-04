"""Load cuVS's own GPU IVF-RaBitQ (csrc/cuvs_rabitq.cu) as a torch extension.

cuVS 26.10 ships the extended multi-bit IVF-RaBitQ only in C++ (not in its C API
or Python package), so this links the library directly: the baseline is the
library's code, not a reimplementation. Headers and shared libraries come from the
cuVS wheels; set CUVS_HOME to the site-packages directory of the environment that
has `pip install cuvs-cu12==26.10.*` (the one that holds libcuvs/, libraft/, ...).
"""
import ctypes
import os
from pathlib import Path

from torch.utils.cpp_extension import load

_EXT = None


def ext():
    global _EXT
    if _EXT is not None:
        return _EXT
    home = os.environ.get("CUVS_HOME")
    if not home:
        raise SystemExit("set CUVS_HOME to the site-packages directory of a cuVS 26.10 install")
    cuvs = Path(home)
    # each wheel keeps its headers under its own directory; raft and rmm also bundle
    # the CCCL headers they were built against (include/rapids), which must be used
    inc = [str(cuvs / d / "include") for d in ("libcuvs", "libraft", "librmm", "libkvikio", "rapids_logger")]
    inc += [str(cuvs / d / "include" / "rapids") for d in ("libraft", "librmm")]
    missing = [p for p in inc if not Path(p).exists()]
    if missing:
        raise SystemExit(f"cuVS headers not found under CUVS_HOME: {missing}")
    libs = [cuvs / d / "lib64" for d in ("libcuvs", "libraft", "libkvikio", "rapids_logger", "librmm")]
    libs += [cuvs / d for d in ("libcuvs_cu12.libs", "libraft_cu12.libs", "libkvikio_cu12.libs")]
    libs = [d for d in libs if d.exists()]
    # libcuvs's dependencies are not on any runtime path (DT_RUNPATH is not inherited
    # by transitive loads), so open them globally first, leaves first. The CUDA math
    # libraries come from the wheel tree, whose cuBLAS also serves torch's calls.
    for dep in ("nvidia/nvjitlink/lib/libnvJitLink.so.12", "nvidia/cublas/lib/libcublasLt.so.12",
                "nvidia/cublas/lib/libcublas.so.12", "nvidia/cusparse/lib/libcusparse.so.12",
                "nvidia/curand/lib/libcurand.so.10", "nvidia/cusolver/lib/libcusolver.so.11",
                "rapids_logger/lib64/librapids_logger.so", "librmm/lib64/librmm.so",
                "libkvikio/lib64/libkvikio.so", "libraft/lib64/libraft.so"):
        f = cuvs / dep
        if f.exists():
            ctypes.CDLL(str(f), mode=ctypes.RTLD_GLOBAL)
    src = Path(__file__).resolve().parent / "csrc" / "cuvs_rabitq.cu"
    _EXT = load(name="swann_bench_cuvs_rabitq", sources=[str(src)], extra_include_paths=inc,
                extra_cflags=["-O3", "-std=c++20"],
                extra_cuda_cflags=["-O3", "-std=c++20", "--expt-relaxed-constexpr", "--expt-extended-lambda"],
                extra_ldflags=[f"-L{libs[0]}", "-lcuvs"] + [f"-Wl,-rpath,{d}" for d in libs],
                verbose=False)
    return _EXT
