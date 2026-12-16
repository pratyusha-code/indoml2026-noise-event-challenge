#!/usr/bin/env bash
set -euo pipefail
ROOT=/path/to/work_dir/track2_results
OUT="$ROOT/submissions/phase2_r2_gtcrn"
PID_FILE="$OUT/transcribe.pid"
while kill -0 "$(cat "$PID_FILE")" 2>/dev/null; do
  sleep 20
done
rows=$(wc -l < "$OUT/transcripts.jsonl")
if [ "$rows" -ne 3178 ]; then
  echo "ERROR: expected 3178 transcript rows, got $rows"
  exit 2
fi
env PYTHONPATH="$ROOT/torch24:$ROOT/vendor" \
  python -u \
  "$ROOT/scripts/create_track2_submission.py" \
  --baseline-dir "$ROOT/repos/official_baseline/track2_removal/versions/v-1_indoml2026_track2/modular" \
  --checkpoint "$ROOT/experiments/r1_official_stft_mask_cpu_tiny/t2_model.pt" \
  --input-dir "$ROOT/data/test_phase2/audio" \
  --output-dir "$OUT" --mode audit
mv "$ROOT/submissions/submission_track2_results.zip" \
   "$ROOT/submissions/submission_track2_results_gtcrn.zip"
sha256sum "$ROOT/submissions/submission_track2_results_gtcrn.zip" \
  > "$ROOT/submissions/submission_track2_results_gtcrn.zip.sha256"
echo "FINALIZATION_COMPLETE"
