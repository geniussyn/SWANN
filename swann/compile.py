"""Compile the CUDA extensions ahead of time (no GPU needed with an arch list).

    python -m swann.compile                         # for the GPU that is here
    TORCH_CUDA_ARCH_LIST="8.0;9.0;12.0" python -m swann.compile

Otherwise they are compiled on first use. Both are cached by torch under
TORCH_EXTENSIONS_DIR, named by the arch list.
"""
import argparse
import time

from . import _ext


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--only", choices=["search", "build"], help="compile one extension")
    a = ap.parse_args()
    print(f"TORCH_CUDA_ARCH_LIST={_ext.arch_list()}")
    for name, fn in (("search", _ext.search_ext), ("build", _ext.build_ext)):
        if a.only in (None, name):
            t = time.perf_counter()
            fn()
            print(f"{name} extension: ok ({time.perf_counter() - t:.0f} s)")


if __name__ == "__main__":
    main()
