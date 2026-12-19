#!/usr/bin/env bash
# Run once per environment from a clean checkout.
set -euo pipefail
cd "$(dirname "$0")"

case "${1:-}" in
    prepare)   env=i2l-prepare; recipe=preprocessing ;;
    blackwell) env=i2l-cu128;   recipe=experiments/blackwell
        : "${CUDA_HOME:?Set CUDA_HOME to your CUDA 12.8 toolkit}" ;;
    cuda111)   env=i2l-train;   recipe=experiments ;;
    *) echo "Usage: bash setup.sh {prepare|blackwell|cuda111}" >&2; exit 2 ;;
esac

checkout() {
    local path="third_party/$1" revision="$2"
    if [[ ! -e "$path" ]]; then
        git clone "https://github.com/$3.git" "$path"
        git -C "$path" switch --detach "$revision"
    fi
    if [[ "$(git -C "$path" rev-parse HEAD)" != "$revision" ]]; then
        echo "Expected $path at $revision" >&2
        exit 1
    fi
    git -C "$path" diff --exit-code HEAD
}

conda env create -f "$recipe/environment.yml"
run=(conda run --no-capture-output -n "$env")
if [[ "$1" == prepare ]]; then
    "${run[@]}" python -m pip install --no-cache-dir --no-build-isolation --no-deps --no-binary=hdbscan hdbscan==0.8.29
    checkout patchwork-plusplus 12c08f7d37bf828fb451a735879cb22e3e9f112d url-kaist/patchwork-plusplus
    git clone --depth 1 --branch 3.3.4 https://github.com/eigenteam/eigen-git-mirror.git third_party/eigen
    "${run[@]}" python preprocessing/build_patchwork.py third_party/patchwork-plusplus third_party/eigen
    "${run[@]}" python preprocessing/check.py
    "${run[@]}" python preprocessing/check_cache.py
else
    checkout SLidR 7e47b91fd52f5b473650baeff7725b87a6f4f2c1 valeoai/SLidR
    if [[ "$1" == blackwell ]]; then
        "${run[@]}" bash experiments/blackwell/build.sh
    else
        "${run[@]}" bash -ec '
            python -c "import torch; assert torch.version.cuda == \"11.1\""
            python -m pip install --no-build-isolation --no-cache-dir --no-deps \
                --global-option=--blas=openblas --global-option="--blas_include_dirs=$CONDA_PREFIX/include" \
                MinkowskiEngine==0.5.4
            python -c "import MinkowskiEngine as me; assert me.is_cuda_available()"
        '
    fi
fi
"${run[@]}" python -m pip check
echo "Ready: conda activate $env"
