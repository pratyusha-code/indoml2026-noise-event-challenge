#!/usr/bin/env python3
"""CPU inference for a two-checkpoint CRNN ensemble; writes Codabench JSONL."""

import argparse
import concurrent.futures
import json
import math
import multiprocessing as mp
import os
import sys
import zipfile
from pathlib import Path

import numpy as np
from scipy.ndimage import median_filter

SR, WINDOW_SAMPLES, FPS, FRAMES = 16000, 160000, 50, 500


def decode(probability, duration, threshold, median, minimum_duration, merge_gap):
    binary = (probability >= threshold).astype(np.int8)
    if median > 1:
        binary = median_filter(binary, size=median, mode="nearest")
    changes = np.diff(np.pad(binary, (1, 1)))
    raw = [[a / FPS, b / FPS] for a, b in zip(
        np.where(changes == 1)[0], np.where(changes == -1)[0]
    )]
    merged = []
    for start, end in raw:
        if merged and start - merged[-1][1] <= merge_gap:
            merged[-1][1] = end
        else:
            merged.append([start, end])
    return [{"onset": round(start, 3), "offset": round(min(duration, end), 3)}
            for start, end in merged if end - start >= minimum_duration and end > start]


def worker(files, audio_dir, checkpoint_a, checkpoint_b, project_root, params):
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    import torch
    import torchaudio
    torch.set_num_threads(1)
    sys.path.insert(0, str(Path(project_root) / "src"))
    from model import CRNN

    def load_model(path):
        state = torch.load(path, map_location="cpu")
        model = CRNN()
        model.load_state_dict(state["model"])
        model.eval()
        return model

    model_a, model_b = load_model(checkpoint_a), load_model(checkpoint_b)
    mel = torchaudio.transforms.MelSpectrogram(SR, n_fft=1024, hop_length=320, n_mels=64)
    output = []
    with torch.inference_mode():
        for name in files:
            path = Path(audio_dir) / name
            waveform, sample_rate = torchaudio.load(path)
            waveform = waveform.mean(0)
            if sample_rate != SR:
                waveform = torchaudio.functional.resample(waveform, sample_rate, SR)
            duration = waveform.numel() / SR
            tracks = []
            for index in range(max(1, math.ceil(waveform.numel() / WINDOW_SAMPLES))):
                chunk = waveform[index * WINDOW_SAMPLES:(index + 1) * WINDOW_SAMPLES]
                valid = min(FRAMES, max(1, round(chunk.numel() / SR * FPS)))
                chunk = torch.nn.functional.pad(chunk, (0, max(0, WINDOW_SAMPLES - chunk.numel())))
                features = torch.log(mel(chunk) + 1e-6)[:, :FRAMES]
                if features.shape[1] < FRAMES:
                    features = torch.nn.functional.pad(features, (0, FRAMES - features.shape[1]))
                features = (features - features.mean()) / (features.std() + 1e-6)
                x = features[None, None]
                pa = torch.sigmoid(model_a(x))[0].amax(dim=1)
                pb = torch.sigmoid(model_b(x))[0].amax(dim=1)
                tracks.append(((pa + pb) * 0.5)[:valid].numpy())
            probability = np.concatenate(tracks)
            events = decode(probability, duration, **params)
            output.append({"clip_id": path.stem, "events": events})
    return output


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--audio-dir", type=Path, required=True)
    parser.add_argument("--checkpoint-a", type=Path, required=True)
    parser.add_argument("--checkpoint-b", type=Path, required=True)
    parser.add_argument("--project-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=18)
    parser.add_argument("--threshold", type=float, default=0.20)
    parser.add_argument("--median", type=int, default=15)
    parser.add_argument("--minimum-duration", type=float, default=0.05)
    parser.add_argument("--merge-gap", type=float, default=0.10)
    args = parser.parse_args()
    files = sorted(path.name for path in args.audio_dir.glob("*.wav"))
    if not files:
        raise ValueError("No WAV files found")
    shards = [files[i::args.workers] for i in range(args.workers)]
    params = dict(threshold=args.threshold, median=args.median,
                  minimum_duration=args.minimum_duration, merge_gap=args.merge_gap)
    records = []
    with concurrent.futures.ProcessPoolExecutor(
        max_workers=args.workers, mp_context=mp.get_context("spawn")
    ) as executor:
        futures = [executor.submit(worker, shard, str(args.audio_dir),
                    str(args.checkpoint_a), str(args.checkpoint_b),
                    str(args.project_root), params) for shard in shards if shard]
        for index, future in enumerate(futures, 1):
            part = future.result()
            records.extend(part)
            print(f"worker {index}/{len(futures)}: {len(part)} clips", flush=True)
    records.sort(key=lambda row: row["clip_id"])
    expected = {Path(name).stem for name in files}
    actual = [row["clip_id"] for row in records]
    if len(actual) != len(set(actual)) or set(actual) != expected:
        raise ValueError("Submission coverage or uniqueness failure")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    jsonl = args.output_dir / "predictions.jsonl"
    with jsonl.open("w") as handle:
        for row in records:
            handle.write(json.dumps(row, separators=(",", ":")) + "\n")
    archive_path = args.output_dir / "submission_track1.zip"
    with zipfile.ZipFile(archive_path, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.write(jsonl, "predictions.jsonl")
    summary = {**params, "ensemble": "50/50", "clips": len(records),
               "empty_clips": sum(not row["events"] for row in records),
               "events": sum(len(row["events"]) for row in records),
               "predictions_jsonl": str(jsonl), "submission_zip": str(archive_path)}
    (args.output_dir / "submission_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
