#!/bin/bash
# Build Jasper's Python extension (TVM-FFI) from source, for jasper.py.
#
#   git clone https://github.com/zikunw/jasper "$JASPER_ROOT"
#   JASPER_ROOT=... CUDA_ARCH=120 bash build_jasper.sh      # 80 (A100), 90 (H100), 120 (RTX PRO 6000), ...
#
# Then run jasper.py with PYTHONPATH="$JASPER_ROOT/python:$JASPER_ROOT/.tvm_ffi_site".
set -e
: "${JASPER_ROOT:?set JASPER_ROOT to a clone of github.com/zikunw/jasper}"
CUDA_ARCH=${CUDA_ARCH:-$(python3 -c "import torch;m,n=torch.cuda.get_device_capability();print(f'{m}{n}')")}
SITE="$JASPER_ROOT/.tvm_ffi_site"
cd "$JASPER_ROOT"
python3 -m pip install -q --target "$SITE" apache-tvm-ffi
export PYTHONPATH="$SITE"
# build only the Python extension, for this GPU's architecture
sed -i "s/CUDA_ARCHITECTURES \"80;89;90;120\"/CUDA_ARCHITECTURES \"$CUDA_ARCH\"/" CMakeLists.txt || true
cmake -B build -DJASPER_BUILD_FFI=ON -DJASPER_BUILD_CMD=OFF -DCMAKE_CUDA_ARCHITECTURES="$CUDA_ARCH" \
      -DCMAKE_BUILD_TYPE=Release -DPython_EXECUTABLE="$(command -v python3)"
cmake --build build -j "$(nproc)"
cmake --install build
ls -la python/jasper/lib
