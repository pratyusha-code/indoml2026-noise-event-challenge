#!/usr/bin/env python3
"""Extract embedded parquet audio to a verified 16 kHz mono WAV cache."""

import argparse
import concurrent.futures
import io
import json
import os
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import soundfile as sf
from scipy.signal import resample_poly


def extract_shard(task):
    shard, output_dir = task
    os.environ["OMP_NUM_THREADS"] = "1"
    table = pq.read_table(shard, columns=["audio"])
    written = skipped = samples = 0
    for item in table.column("audio").to_pylist():
        name = Path(item["path"]).stem + ".wav"
        destination = Path(output_dir) / name
        if destination.exists() and destination.stat().st_size > 44:
            skipped += 1
            continue
        audio, sample_rate = sf.read(io.BytesIO(item["bytes"]), dtype="float32", always_2d=True)
        audio = audio.mean(axis=1)
        if sample_rate != 16000:
            divisor = np.gcd(sample_rate, 16000)
            audio = resample_poly(audio, 16000 // divisor, sample_rate // divisor).astype(np.float32)
        sf.write(destination, audio, 16000, subtype="PCM_16")
        written += 1
        samples += len(audio)
    return {"shard": Path(shard).name, "written": written,
            "skipped": skipped, "samples": samples}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--parquet-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=18)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    shards = sorted(args.parquet_dir.glob("train-*.parquet"))
    tasks = [(str(path), str(args.output_dir)) for path in shards]
    results = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as executor:
        for result in executor.map(extract_shard, tasks):
            results.append(result)
            print(json.dumps(result), flush=True)
    wavs = list(args.output_dir.glob("*.wav"))
    summary = {"shards": len(shards), "wav_files": len(wavs),
               "written": sum(x["written"] for x in results),
               "skipped": sum(x["skipped"] for x in results),
               "decoded_hours": sum(x["samples"] for x in results) / 16000 / 3600}
    (args.output_dir / "extraction_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
