#!/usr/bin/env python3
"""Prepare the downloaded official strong_labels package for the CRNN pipeline."""

import argparse
import io
import json
import os
import random
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch
import torchaudio
from sklearn.model_selection import train_test_split

from constants import CLASSES, SAMPLE_RATE, CLIP_SECONDS, N_MELS, N_FFT, HOP_LENGTH, FPS, N_FRAMES


def event_counts(frame):
    counts = Counter()
    for events in frame["NoiseSubCategoryTimeStamp"]:
        for event in events:
            counts[event["category"]] += 1
    return {name: int(counts[name]) for name in CLASSES}


def frame_labels(events):
    labels = torch.zeros(N_FRAMES, len(CLASSES))
    for event in events:
        if event["category"] not in CLASSES:
            continue
        start = max(0, min(N_FRAMES, round(float(event["start"]) * FPS)))
        end = max(0, min(N_FRAMES, round(float(event["end"]) * FPS)))
        if end > start:
            labels[start:end, CLASSES.index(event["category"])] = 1
    return labels


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument(
        "--official-records", type=Path, required=True,
        help="TSV of audio path and semantic digest from the local 11,101-row package",
    )
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    strong = args.base / "strong_labels"
    splits = args.base / "splits"
    report = args.base / "reports" / "data_stage"
    for path in (strong, splits, report / "spectrograms"):
        path.mkdir(parents=True, exist_ok=True)

    allowed_paths = {
        line.rsplit("\t", 1)[0]
        for line in args.official_records.read_text().splitlines() if line.strip()
    }
    if len(allowed_paths) != 11101:
        raise ValueError(f"expected 11,101 allowed audio paths; got {len(allowed_paths)}")
    parts = []
    source_rows = 0
    found_paths = set()
    for source_path in sorted(args.source.glob("train-*.parquet")):
        shard_name = source_path.name
        table = pq.read_table(source_path)
        audio = table["audio"].to_pylist()
        selected = [i for i, item in enumerate(audio) if item["path"] in allowed_paths]
        if not selected:
            continue
        destination = strong / shard_name
        if destination.exists() or destination.is_symlink():
            destination.unlink()
        os.symlink(source_path, destination)

        metadata = table.take(selected).drop(["audio"]).to_pandas()
        selected_audio = [audio[i] for i in selected]
        metadata.insert(0, "clip_id", [Path(item["path"]).stem for item in selected_audio])
        metadata["strong_shard"] = shard_name
        metadata["row_index"] = selected
        parts.append(metadata)
        source_rows += len(selected)
        found_paths.update(item["path"] for item in selected_audio)

    frame = pd.concat(parts, ignore_index=True)
    if source_rows != len(allowed_paths) or len(frame) != 11101 or found_paths != allowed_paths:
        raise ValueError(
            f"expected 11,101 official strong-label rows; got {len(frame)} "
            f"(found paths {len(found_paths)})"
        )
    if frame["clip_id"].duplicated().any():
        raise ValueError("duplicate clip IDs in official strong-label package")
    frame.to_parquet(strong / "_manifest.parquet", index=False)

    indices = np.arange(len(frame))
    train, remainder = train_test_split(
        indices, test_size=0.2, random_state=args.seed, shuffle=True
    )
    validation, test = train_test_split(
        remainder, test_size=0.5, random_state=args.seed, shuffle=True
    )
    split_map = {"train": train, "val": validation, "test": test}
    coverage = {}
    for name, selected in split_map.items():
        part = frame.iloc[selected]
        part[["clip_id", "strong_shard", "row_index"]].to_csv(
            splits / f"{name}.csv", index=False
        )
        coverage[name] = {"clips": len(part), "events": event_counts(part)}
    if any(
        count < 10
        for name in ("val", "test")
        for count in coverage[name]["events"].values()
    ):
        raise RuntimeError(f"sparse validation/test category after seed {args.seed}: {coverage}")

    rng = random.Random(args.seed)
    audit_rows = []
    examples = []
    shard_cache = {}
    for index in rng.sample(list(indices), min(100, len(indices))):
        row = frame.iloc[index]
        if row.strong_shard not in shard_cache:
            shard_cache[row.strong_shard] = pq.read_table(
                strong / row.strong_shard
            ).to_pylist()
        raw = shard_cache[row.strong_shard][int(row.row_index)]
        waveform, native_rate = torchaudio.load(io.BytesIO(raw["audio"]["bytes"]))
        channels = waveform.shape[0]
        waveform = waveform.mean(0)
        if native_rate != SAMPLE_RATE:
            waveform = torchaudio.functional.resample(waveform, native_rate, SAMPLE_RATE)
        audit_rows.append({
            "clip_id": row.clip_id,
            "native_sr": native_rate,
            "channels": channels,
            "samples_16k": len(waveform),
            "peak": float(waveform.abs().max()),
        })
        if len(examples) < 4:
            examples.append((row.clip_id, waveform, raw["NoiseSubCategoryTimeStamp"]))
    pd.DataFrame(audit_rows).to_csv(report / "audio_audit_100.csv", index=False)

    mel = torchaudio.transforms.MelSpectrogram(
        sample_rate=SAMPLE_RATE, n_fft=N_FFT, hop_length=HOP_LENGTH, n_mels=N_MELS
    )
    for clip_id, waveform, events in examples:
        waveform = waveform[:SAMPLE_RATE * CLIP_SECONDS]
        waveform = torch.nn.functional.pad(
            waveform, (0, max(0, SAMPLE_RATE * CLIP_SECONDS - len(waveform)))
        )
        spectrogram = torch.log(mel(waveform) + 1e-6)[:, :N_FRAMES].numpy()
        labels = frame_labels(events).numpy()
        figure, (top, bottom) = plt.subplots(
            2, 1, figsize=(12, 6), sharex=True, gridspec_kw={"height_ratios": [3, 1]}
        )
        top.imshow(
            spectrogram, origin="lower", aspect="auto",
            extent=[0, CLIP_SECONDS, 0, N_MELS], cmap="magma"
        )
        top.set_ylabel("Mel bin")
        top.set_title(f"{clip_id}: 64-bin log-mel")
        bottom.imshow(
            labels.T, origin="lower", aspect="auto",
            extent=[0, CLIP_SECONDS, 0, len(CLASSES)], cmap="Greens", vmin=0, vmax=1
        )
        bottom.set_yticks(np.arange(len(CLASSES)) + 0.5)
        bottom.set_yticklabels(CLASSES, fontsize=7)
        bottom.set_xlabel("Time (s)")
        figure.tight_layout()
        figure.savefig(report / "spectrograms" / f"{clip_id}.png", dpi=170)
        plt.close(figure)

    summary = {
        "dataset": "local official strong_labels package",
        "source_shards": len(parts),
        "verified_clips": len(frame),
        "hours": float(frame.duration.sum() / 3600),
        "seed": args.seed,
        "split_coverage": coverage,
        "classes": CLASSES,
        "preprocessing": {
            "sample_rate": SAMPLE_RATE,
            "seconds": CLIP_SECONDS,
            "n_mels": N_MELS,
            "n_fft": N_FFT,
            "hop_length": HOP_LENGTH,
            "fps": FPS,
            "frames": N_FRAMES,
        },
    }
    (report / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
