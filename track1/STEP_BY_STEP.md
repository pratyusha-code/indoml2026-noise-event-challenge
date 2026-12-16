# Track 1 execution checklist

## Paths (set `/path/to/work_dir` to your own working directory)

- Scratch project: `/path/to/work_dir`
- Dataset: `/path/to/work_dir/dataset`
- Runtime outputs only: `/path/to/work_dir/{runs,checkpoints,reports,submissions,cache,tmp}`

## Steps

1. Authenticate Hugging Face on `track1` using the scratch-local cache.
2. Download and verify all 182 Parquet shards.
3. Extract a metadata manifest without duplicating audio.
4. Select `annotationQuality == verified_timestamps` (expected: 11,111 clips).
5. Audit native sample rates, channels, timestamps, categories, and duplicates.
6. Create and save a fixed 80/10/10 split with seed 42, checking every category in validation/test.
7. Implement 16 kHz mono loading, 10-second windows, 64-bin log-mels at 50 fps, frame labels, and padding masks.
8. Plot several spectrogram/label overlays and run alignment unit tests.
9. Implement all-zero and always-on scoring baselines.
10. Implement the CRNN from `BASELINE_PLAN.pdf`.
11. Overfit 10 clips; do not start full training until this passes.
12. Train the Gold-only CRNN with early stopping and scratch-only checkpoints/logs.
13. Decode probabilities using thresholds, median smoothing, short-gap merging, and interval extraction.
14. Score overall/per-class F1 and Dice with the official scorer when obtained; keep `sed_eval` explicitly labelled as a proxy until then.
15. Produce a first Codabench submission and save its exact config/checkpoint/hash.

Important correction: the downloaded dataset has 11,111 verified clips. The baseline PDF's 11,101 count is obsolete for this setup.
