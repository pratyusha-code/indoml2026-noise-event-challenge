# Experiment scripts

Run on a GPU-free node with enough scratch space:

```bash
bash /path/to/work_dir/scripts/run_eda.sh
```

All generated results, logs, caches, temporary files, and checkpoints are written beneath `/path/to/work_dir`.

`eda.py` scans metadata from all Parquet shards without loading the audio column. `energy_baseline.py` evaluates a deliberately simple, class-agnostic robust-energy event detector on a deterministic validation subset of verified-timestamp clips. Its event F1 is explicitly a local proxy until the official scorer is available.
