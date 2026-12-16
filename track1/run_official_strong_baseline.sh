#!/usr/bin/env bash
set -euo pipefail

PROJECT=/path/to/work_dir
BASE="$PROJECT/experiments/official_strong_crnn_v1"
SOURCE="$PROJECT/strong_labels"
OFFICIAL_RECORDS="$PROJECT/datasets/strong_labels_local_20260915/official_records.tsv"
PY=python

export PYTHONPATH="$PROJECT/src:$PROJECT/vendor"
export TORCH_HOME="$PROJECT/cache/torch"
export MPLCONFIGDIR="$PROJECT/cache/matplotlib"
export TMPDIR="$PROJECT/tmp"
export PYTHONUNBUFFERED=1
mkdir -p "$BASE"/{logs,runs,reports,features,splits,strong_labels} "$PROJECT/tmp"

$PY "$PROJECT/src/prepare_official_strong.py" \
  --source "$SOURCE" --official-records "$OFFICIAL_RECORDS" \
  --base "$BASE" --seed 43 \
  > "$BASE/logs/01_prepare.log" 2>&1

$PY "$PROJECT/src/precompute.py" --base "$BASE" \
  > "$BASE/logs/02_precompute.log" 2>&1

$PY "$PROJECT/src/sanity.py" --base "$BASE" \
  > "$BASE/logs/03_sanity.json" 2>&1

CUDA_VISIBLE_DEVICES=0 $PY "$PROJECT/src/train.py" \
  --base "$BASE" --run overfit10 --overfit --epochs 50 --batch-size 10 \
  > "$BASE/logs/04_overfit10.log" 2>&1

CUDA_VISIBLE_DEVICES=0 $PY "$PROJECT/src/train.py" \
  --base "$BASE" --run crnn_v1 --epochs 50 --batch-size 16 \
  > "$BASE/logs/05_train.log" 2>&1

CUDA_VISIBLE_DEVICES=0 $PY "$PROJECT/src/evaluate_checkpoint.py" \
  --base "$BASE" --run crnn_v1 \
  > "$BASE/logs/06_evaluate.log" 2>&1

echo "COMPLETE: $BASE"
