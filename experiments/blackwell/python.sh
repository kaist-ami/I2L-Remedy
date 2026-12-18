#!/usr/bin/env bash
# Restrict legacy API compatibility to this command and its DDP subprocesses.
set -euo pipefail
test "${CONDA_DEFAULT_ENV:-}" = i2l-cu128 || { echo "Activate i2l-cu128 first." >&2; exit 1; }
recipe="$(cd "$(dirname "$0")" && pwd)"
out="$recipe/../../runs/blackwell"
engine="$out/engine/build/lib.linux-x86_64-cpython-311"
if [[ ! -d "$engine/MinkowskiEngineBackend" || ! -d "$out/lightning/pytorch_lightning" ]]; then
    echo "Run experiments/blackwell/build.sh first." >&2
    exit 1
fi
export PYTHONNOUSERSITE=1
export PYTHONPATH="$recipe/hooks:$engine:$out/lightning"
exec python "$@"
