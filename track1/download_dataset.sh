#!/usr/bin/env bash
set -euo pipefail

readonly BASE="/path/to/work_dir"
readonly REPO="ARTPARK-IISc/Vaani-Noise-Event-Dataset"
export HF_HOME="$BASE/hf_cache"
export HF_HUB_CACHE="$BASE/hf_cache/hub"
export TMPDIR="$BASE/tmp"
mkdir -p "$BASE/dataset" "$HF_HUB_CACHE" "$TMPDIR" "$BASE/runs/download"

if ! conda run -n indoml hf auth whoami >/dev/null 2>&1; then
  echo "Not authenticated. Run:" >&2
  echo "HF_HOME=$HF_HOME conda run -n indoml hf auth login" >&2
  exit 2
fi

echo "node=$(hostname)"
echo "start=$(date --iso-8601=seconds)"
echo "repo=$REPO"
echo "destination=$BASE/dataset"
conda run -n indoml hf download "$REPO" \
  --repo-type dataset \
  --local-dir "$BASE/dataset"
echo "end=$(date --iso-8601=seconds)"
du -sh "$BASE/dataset"
