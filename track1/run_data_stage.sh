#!/usr/bin/env bash
set -euo pipefail
readonly BASE=/path/to/work_dir
export HF_HOME=$BASE/hf_cache
export TORCH_HOME=$BASE/cache/torch
export MPLCONFIGDIR=$BASE/cache/matplotlib
export TMPDIR=$BASE/tmp
export PYTHONUNBUFFERED=1
mkdir -p "$TORCH_HOME" "$MPLCONFIGDIR" "$TMPDIR" "$BASE/runs/data_stage"
echo "host=$(hostname)" > "$BASE/runs/data_stage/run_info.txt"
echo "start=$(date --iso-8601=seconds)" >> "$BASE/runs/data_stage/run_info.txt"
conda run --no-capture-output -n indoml python "$BASE/src/prepare_data.py" \
  --dataset "$BASE/dataset" --base "$BASE" --seed 42 \
  > "$BASE/runs/data_stage/prepare.log" 2>&1
echo "end=$(date --iso-8601=seconds)" >> "$BASE/runs/data_stage/run_info.txt"
