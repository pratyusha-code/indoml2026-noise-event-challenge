#!/usr/bin/env bash
set -euo pipefail

readonly REPO_ID="ARTPARK-IISc/Vaani-Noise-Event-Dataset"
readonly BASE_DIR="/path/to/work_dir"
readonly DATA_DIR="${BASE_DIR}/dataset"
readonly CACHE_DIR="${BASE_DIR}/hf_cache"
readonly VENV_DIR="${BASE_DIR}/hf_env"

umask 077
mkdir -p "$DATA_DIR" "$CACHE_DIR"

if [[ ! -x "${VENV_DIR}/bin/hf" ]]; then
    python3 -m venv "$VENV_DIR"
    "${VENV_DIR}/bin/pip" install --quiet --upgrade huggingface_hub
fi

export HF_HOME="$CACHE_DIR"
export HF_HUB_CACHE="${CACHE_DIR}/hub"

if ! "${VENV_DIR}/bin/hf" auth whoami >/dev/null 2>&1; then
    echo "Hugging Face is not authenticated on $(hostname)." >&2
    echo "Run: HF_HOME=${CACHE_DIR} ${VENV_DIR}/bin/hf auth login" >&2
    exit 2
fi

echo "Node: $(hostname)"
echo "Repository: $REPO_ID"
echo "Destination: $DATA_DIR"
echo "Started: $(date --iso-8601=seconds)"

"${VENV_DIR}/bin/hf" download \
    "$REPO_ID" \
    --repo-type dataset \
    --local-dir "$DATA_DIR"

echo "Completed: $(date --iso-8601=seconds)"
du -sh "$DATA_DIR"
