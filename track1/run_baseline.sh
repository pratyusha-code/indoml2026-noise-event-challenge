#!/usr/bin/env bash
set -euo pipefail
BASE=/path/to/work_dir
export PYTHONPATH="$BASE/src:$BASE/vendor"
export TORCH_HOME="$BASE/cache/torch" MPLCONFIGDIR="$BASE/cache/matplotlib" TMPDIR="$BASE/tmp" PYTHONUNBUFFERED=1
mkdir -p "$BASE/vendor" "$BASE/runs/precompute" "$BASE/runs/sanity" "$BASE/runs/overfit10" "$BASE/runs/crnn_v1"
if ! PYTHONPATH="$BASE/vendor" conda run -n indoml python -c 'import sed_eval' 2>/dev/null; then conda run -n indoml python -m pip install --target "$BASE/vendor" sed_eval; fi
conda run --no-capture-output -n indoml python "$BASE/src/precompute.py" --base "$BASE" > "$BASE/runs/precompute/run.log" 2>&1
conda run --no-capture-output -n indoml python "$BASE/src/sanity.py" --base "$BASE" > "$BASE/runs/sanity/metrics.json" 2>&1
CUDA_VISIBLE_DEVICES=0 conda run --no-capture-output -n indoml python "$BASE/src/train.py" --base "$BASE" --run overfit10 --overfit --epochs 50 --batch-size 10 > "$BASE/runs/overfit10/train.log" 2>&1
CUDA_VISIBLE_DEVICES=0 conda run --no-capture-output -n indoml python "$BASE/src/train.py" --base "$BASE" --run crnn_v1 --epochs 50 --batch-size 16 > "$BASE/runs/crnn_v1/train.log" 2>&1
