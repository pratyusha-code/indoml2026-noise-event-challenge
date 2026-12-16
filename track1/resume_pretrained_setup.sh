#!/usr/bin/env bash
set -euo pipefail

ROOT=/path/to/work_dir
PRETRAINED_ROOT="$ROOT/pretrained"
PY="$PRETRAINED_ROOT/env/bin/python"
PIP="$PRETRAINED_ROOT/env/bin/pip"
export PIP_CACHE_DIR="$PRETRAINED_ROOT/pip_cache"

if [[ "$(hostname)" != track1 ]]; then
  echo "Refusing to run outside track1" >&2
  exit 2
fi

mkdir -p "$PRETRAINED_ROOT"/{checkpoints,logs,pip_cache}

resume_asset() {
  local name=$1
  local url=$2
  if pgrep -f "curl.*${name}" >/dev/null; then
    echo "$name download already active"
  else
    nohup curl -L --retry 20 --retry-delay 5 -C - \
      -o "$PRETRAINED_ROOT/checkpoints/$name" "$url" \
      > "$PRETRAINED_ROOT/logs/download_${name%.pt}.log" 2>&1 < /dev/null &
    echo "resumed $name pid=$!"
  fi
}

resume_asset ATST-F_strong_1.pt \
  https://github.com/fschmid56/PretrainedSED/releases/download/v0.0.1/ATST-F_strong_1.pt
resume_asset BEATs_strong_1.pt \
  https://github.com/fschmid56/PretrainedSED/releases/download/v0.0.1/BEATs_strong_1.pt

if [[ ! -x "$PY" ]]; then
  echo "Pretrained environment is absent; create it first." >&2
  exit 3
fi

if "$PY" -c 'import torch; assert tuple(map(int, torch.__version__.split("+")[0].split(".")[:2])) >= (2,2)' 2>/dev/null; then
  echo "PyTorch already installed: $($PY -c 'import torch; print(torch.__version__)')"
  if ! "$PY" -c 'import pytorch_lightning, transformers, timm, sed_scores_eval' 2>/dev/null \
      && ! pgrep -f 'pip.*PretrainedSED/requirements.txt' >/dev/null; then
    nohup "$PIP" install -r "$PRETRAINED_ROOT/repos/PretrainedSED/requirements.txt" \
      > "$PRETRAINED_ROOT/logs/pip_requirements.log" 2>&1 < /dev/null &
    echo "started pretrained requirements installation pid=$!"
  fi
elif ! pgrep -f 'pip.*torch==2.2.2' >/dev/null; then
  nohup "$PIP" install torch==2.2.2 torchvision==0.17.2 torchaudio==2.2.2 \
    --index-url https://download.pytorch.org/whl/cu118 \
    > "$PRETRAINED_ROOT/logs/pip_torch.log" 2>&1 < /dev/null &
  echo "resumed PyTorch installation pid=$!"
else
  echo "PyTorch installation already active"
fi

wav_count=$(find "$PRETRAINED_ROOT/wavs" -maxdepth 1 -name '*.wav' 2>/dev/null | wc -l)
if (( wav_count < 11101 )) && ! pgrep -f 'extract_strong_wavs.py' >/dev/null; then
  PYTHONPATH="$ROOT/vendor" nohup \
    python \
    "$PRETRAINED_ROOT/extract_strong_wavs.py" --parquet-dir "$ROOT/strong_labels" \
    --output-dir "$PRETRAINED_ROOT/wavs" --workers 18 \
    > "$PRETRAINED_ROOT/logs/extract_wavs.log" 2>&1 < /dev/null &
  echo "resumed WAV extraction pid=$!"
else
  echo "WAV cache count: $wav_count"
fi

echo "Setup jobs launched only on $(hostname)."
