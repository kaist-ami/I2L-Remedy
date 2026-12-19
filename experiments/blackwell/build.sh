#!/usr/bin/env bash
# Build in a fresh directory. Do not install the extension into site-packages.
set -euo pipefail
cd "$(dirname "$0")/../.."
recipe="$PWD/experiments/blackwell"
out="$PWD/runs/blackwell"
test "${CONDA_DEFAULT_ENV:-}" = i2l-cu128 || { echo "Activate i2l-cu128 first." >&2; exit 1; }
export CUDA_HOME="${CUDA_HOME:?Set CUDA_HOME to the complete CUDA 12.8 toolkit}"
export PATH="$CUDA_HOME/bin:$PATH"
export CUDA_VISIBLE_DEVICES="" PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export TORCH_CUDA_ARCH_LIST=12.0 MAX_JOBS="${MAX_JOBS:-4}"
export CFLAGS="-O2 -g0" CXXFLAGS="-O2 -g0"
unset PYTHONPATH

"$CUDA_HOME/bin/nvcc" --version | grep -F 'release 12.8,'
python -c 'import sys, torch, torchvision
assert sys.version_info[:2] == (3, 11)
assert torch.__version__ == "2.8.0+cu128" and torchvision.__version__ == "0.23.0+cu128"'
python -m pip check
mkdir -p runs
mkdir "$out"

# A minimal NVCC install can use the CUDA headers shipped with PyTorch.
nvidia="$CONDA_PREFIX/lib/python3.11/site-packages/nvidia"
for component in curand cusparse cublas cusolver; do
    export CPATH="$nvidia/$component/include${CPATH:+:$CPATH}"
done
if [[ ! -f "$CUDA_HOME/lib64/libcusparse.so" && ! -f "$CUDA_HOME/lib/libcusparse.so" ]]; then
    ln -s "$nvidia/cusparse/lib/libcusparse.so.12" "$out/libcusparse.so"
    export LIBRARY_PATH="$out${LIBRARY_PATH:+:$LIBRARY_PATH}"
fi

git clone --depth 1 --branch v0.5.4 https://github.com/NVIDIA/MinkowskiEngine.git "$out/engine"
test "$(git -C "$out/engine" rev-parse HEAD)" = 9f81ae66b33b883cd08ee4f64d08cf633608b118
git -C "$out/engine" apply --unidiff-zero "$recipe/cuda.patch"

python -m pip download --only-binary=:all: --no-deps -d "$out" pytorch-lightning==1.5.0
(
    cd "$out"
    wheel=pytorch_lightning-1.5.0-py3-none-any.whl
    printf '%s  %s\n' e6bc07908b0ca82d69424fb52e8b14189d6ed2fd13a9ffd9adf68d11830b302a "$wheel" | sha256sum -c -
    python -m pip install --no-deps --no-compile --target ./lightning "$wheel"
    patch -d lightning -p1 --batch --forward -F 0 -i "$recipe/lightning.patch"
    cd engine
    python setup.py build --force_cuda --blas=openblas
)
bash "$recipe/python.sh" -c 'import torch, MinkowskiEngine as me, pytorch_lightning as pl
assert me.is_cuda_available() and pl.__version__ == "1.5.0"
print("CUDA extension and Lightning imported. No GPU execution yet.")'
