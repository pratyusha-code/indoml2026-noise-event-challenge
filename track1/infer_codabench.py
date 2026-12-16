#!/usr/bin/env python3
"""Run the trained CRNN on Track-1 evaluation WAVs and write Codabench JSONL."""

import argparse
import concurrent.futures
import json
import math
import multiprocessing as mp
import sys
import zipfile
from pathlib import Path

import numpy as np


SR = 16000
WINDOW_SAMPLES = 160000
FPS = 50
FRAMES = 500


def merge_events(events, gap=0.1):
    merged = []
    for event in sorted(events, key=lambda x: (x["onset"], x["offset"])):
        onset, offset = float(event["onset"]), float(event["offset"])
        if merged and onset - merged[-1][1] <= gap + 1e-9:
            merged[-1][1] = max(merged[-1][1], offset)
        else:
            merged.append([onset, offset])
    return [
        {"onset": round(onset, 3), "offset": round(offset, 3)}
        for onset, offset in merged if offset > onset
    ]


def decode_any_noise(probabilities, valid_frames, start_seconds, threshold, median, merge_gap):
    # The official task is class-agnostic: a frame is noisy if any class is active.
    p_any = probabilities[:valid_frames].max(axis=1)
    binary = (p_any >= threshold).astype(np.int8)
    if median > 1:
        votes = np.convolve(binary, np.ones(median, dtype=np.int16), mode="same")
        binary = (votes >= (median // 2 + 1)).astype(np.int8)
    changes = np.diff(np.pad(binary, (1, 1)))
    spans = list(zip(np.where(changes == 1)[0], np.where(changes == -1)[0]))
    events = [
        {"onset": start_seconds + a / FPS, "offset": start_seconds + b / FPS}
        for a, b in spans
    ]
    return merge_events(events, merge_gap)


def worker(gpu, files, checkpoint, source_dir, threshold, median, merge_gap):
    import torch
    import torchaudio

    sys.path.insert(0, str(Path(checkpoint).parents[3] / "src"))
    from model import CRNN

    torch.cuda.set_device(gpu)
    device = torch.device(f"cuda:{gpu}")
    state = torch.load(checkpoint, map_location=device)
    model = CRNN().to(device)
    model.load_state_dict(state["model"])
    model.eval()
    mel = torchaudio.transforms.MelSpectrogram(
        SR, n_fft=1024, hop_length=320, n_mels=64
    )

    records = []
    with torch.inference_mode():
        for index, name in enumerate(files, 1):
            path = Path(source_dir) / name
            waveform, sample_rate = torchaudio.load(path)
            if sample_rate != SR:
                waveform = torchaudio.functional.resample(waveform, sample_rate, SR)
            waveform = waveform.mean(0)
            duration = waveform.numel() / SR
            events = []
            windows = max(1, math.ceil(waveform.numel() / WINDOW_SAMPLES))
            for window_index in range(windows):
                start = window_index * WINDOW_SAMPLES
                chunk = waveform[start:start + WINDOW_SAMPLES]
                chunk_duration = chunk.numel() / SR
                valid_frames = min(FRAMES, max(1, round(chunk_duration * FPS)))
                chunk = torch.nn.functional.pad(
                    chunk, (0, max(0, WINDOW_SAMPLES - chunk.numel()))
                )
                features = torch.log(mel(chunk) + 1e-6)[:, :FRAMES]
                if features.shape[1] < FRAMES:
                    features = torch.nn.functional.pad(
                        features, (0, FRAMES - features.shape[1])
                    )
                features = (features - features.mean()) / (features.std() + 1e-6)
                logits = model(features[None, None].to(device))
                probabilities = torch.sigmoid(logits[0]).float().cpu().numpy()
                events.extend(decode_any_noise(
                    probabilities, valid_frames, start / SR,
                    threshold, median, merge_gap,
                ))
            events = merge_events(events, merge_gap)
            for event in events:
                event["offset"] = round(min(duration, event["offset"]), 3)
            records.append({"clip_id": path.stem, "events": events})
            if index % 200 == 0:
                print(f"gpu{gpu}: {index}/{len(files)}", flush=True)
    return records


def validate(records, source_files):
    expected = {Path(name).stem for name in source_files}
    actual = [record["clip_id"] for record in records]
    if len(actual) != len(set(actual)):
        raise ValueError("duplicate clip_id in predictions")
    if set(actual) != expected:
        raise ValueError(
            f"clip coverage mismatch: missing={len(expected-set(actual))}, "
            f"extra={len(set(actual)-expected)}"
        )
    for record in records:
        if set(record) != {"clip_id", "events"}:
            raise ValueError(f"invalid record keys: {record.keys()}")
        previous_offset = -1.0
        for event in record["events"]:
            if set(event) != {"onset", "offset"}:
                raise ValueError(f"invalid event keys: {event.keys()}")
            onset, offset = event["onset"], event["offset"]
            if not (math.isfinite(onset) and math.isfinite(offset) and 0 <= onset < offset):
                raise ValueError(f"invalid event: {event}")
            if onset <= previous_offset:
                raise ValueError(f"overlapping/unsorted events for {record['clip_id']}")
            previous_offset = offset


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--audio-dir", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--threshold", type=float, default=0.30)
    parser.add_argument("--median", type=int, default=9)
    parser.add_argument("--merge-gap", type=float, default=0.10)
    parser.add_argument("--gpus", type=int, default=4)
    args = parser.parse_args()

    source_files = sorted(path.name for path in args.audio_dir.glob("*.wav"))
    if not source_files:
        raise ValueError(f"no WAV files found under {args.audio_dir}")
    shards = [source_files[index::args.gpus] for index in range(args.gpus)]
    context = mp.get_context("spawn")
    with concurrent.futures.ProcessPoolExecutor(
        max_workers=args.gpus, mp_context=context
    ) as executor:
        futures = [
            executor.submit(
                worker, gpu, shard, str(args.checkpoint), str(args.audio_dir),
                args.threshold, args.median, args.merge_gap,
            )
            for gpu, shard in enumerate(shards)
        ]
        records = []
        for future in futures:
            records.extend(future.result())

    records.sort(key=lambda record: record["clip_id"])
    validate(records, source_files)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = args.output_dir / "predictions.jsonl"
    with jsonl_path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, separators=(",", ":")) + "\n")
    zip_path = args.output_dir / "submission_track1.zip"
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.write(jsonl_path, "predictions.jsonl")

    summary = {
        "checkpoint": str(args.checkpoint),
        "threshold": args.threshold,
        "median": args.median,
        "merge_gap": args.merge_gap,
        "clips": len(records),
        "empty_clips": sum(not record["events"] for record in records),
        "events": sum(len(record["events"]) for record in records),
        "predictions_jsonl": str(jsonl_path),
        "submission_zip": str(zip_path),
    }
    (args.output_dir / "submission_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
