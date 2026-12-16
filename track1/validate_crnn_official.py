#!/usr/bin/env python3
"""Cache CRNN posteriors on official validation and tune the exact Track-1 scorer."""

import argparse
import concurrent.futures
import itertools
import json
import math
import multiprocessing as mp
import os
import pickle
import sys
from pathlib import Path

import numpy as np
from scipy.ndimage import median_filter


SR = 16000
WINDOW_SAMPLES = 160000
FPS = 50
FRAMES = 500
_CACHE = None
_REFS = None


def _model_worker(records, checkpoint, source_root, project_root):
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    import torch
    import torchaudio
    torch.set_num_threads(1)
    sys.path.insert(0, str(Path(project_root) / "src"))
    from model import CRNN

    state = torch.load(checkpoint, map_location="cpu")
    model = CRNN()
    model.load_state_dict(state["model"])
    model.eval()
    mel = torchaudio.transforms.MelSpectrogram(
        SR, n_fft=1024, hop_length=320, n_mels=64
    )
    output = []
    with torch.inference_mode():
        for record in records:
            subdir = "syntheticNoiseAudio" if record["synthetic"] else "naturalNoisyAudio"
            path = Path(source_root) / subdir / record["filename"]
            waveform, sample_rate = torchaudio.load(path)
            waveform = waveform.mean(0)
            if sample_rate != SR:
                waveform = torchaudio.functional.resample(waveform, sample_rate, SR)
            duration = waveform.numel() / SR
            tracks = []
            windows = max(1, math.ceil(waveform.numel() / WINDOW_SAMPLES))
            for window_index in range(windows):
                chunk = waveform[
                    window_index * WINDOW_SAMPLES:(window_index + 1) * WINDOW_SAMPLES
                ]
                valid = min(FRAMES, max(1, round(chunk.numel() / SR * FPS)))
                chunk = torch.nn.functional.pad(
                    chunk, (0, max(0, WINDOW_SAMPLES - chunk.numel()))
                )
                features = torch.log(mel(chunk) + 1e-6)[:, :FRAMES]
                if features.shape[1] < FRAMES:
                    features = torch.nn.functional.pad(features, (0, FRAMES-features.shape[1]))
                features = (features-features.mean())/(features.std()+1e-6)
                probability = torch.sigmoid(model(features[None, None]))[0]
                tracks.append(probability[:valid].amax(dim=1).numpy().astype(np.float16))
            output.append({
                "clip_id": Path(record["filename"]).stem,
                "duration": duration,
                "probability": np.concatenate(tracks),
                "reference": record["reference"],
            })
    return output


def cache_validation(args):
    metadata = json.loads(args.metadata.read_text())
    records = []
    missing = []
    for row in metadata:
        filename = row["segmentFileName"]
        synthetic = bool(row.get("syntheticData"))
        subdir = "syntheticNoiseAudio" if synthetic else "naturalNoisyAudio"
        path = args.validation_root / subdir / filename
        if not path.exists():
            missing.append(str(path))
        reference = sorted([
            [float(event["start"]), float(event["end"])]
            for event in row.get("NoiseSubCategoryTimeStamp", [])
            if float(event["end"]) > float(event["start"])
        ])
        records.append({"filename": filename, "synthetic": synthetic, "reference": reference})
    if missing:
        raise FileNotFoundError(f"{len(missing)} validation audio files missing; sample={missing[:3]}")
    shards = [records[index::args.workers] for index in range(args.workers)]
    context = mp.get_context("spawn")
    cache = []
    with concurrent.futures.ProcessPoolExecutor(
        max_workers=args.workers, mp_context=context
    ) as executor:
        futures = [
            executor.submit(
                _model_worker, shard, str(args.checkpoint),
                str(args.validation_root), str(args.project_root),
            )
            for shard in shards if shard
        ]
        for index, future in enumerate(futures, 1):
            part = future.result()
            cache.extend(part)
            print(f"cache worker {index}/{len(futures)}: {len(part)} clips", flush=True)
    cache.sort(key=lambda item: item["clip_id"])
    if len(cache) != len(records) or len({item["clip_id"] for item in cache}) != len(records):
        raise ValueError("validation cache coverage/uniqueness failure")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with (args.output_dir / "validation_cache.pkl").open("wb") as handle:
        pickle.dump(cache, handle, protocol=pickle.HIGHEST_PROTOCOL)
    print(json.dumps({
        "clips": len(cache),
        "synthetic": sum(row["synthetic"] for row in records),
        "natural": sum(not row["synthetic"] for row in records),
        "reference_events": sum(len(row["reference"]) for row in records),
        "cache": str(args.output_dir / "validation_cache.pkl"),
    }, indent=2))


def match_events(ref_events, pred_events, tolerance_frac=0.20):
    matched_ref, matched_pred, candidates = set(), set(), []
    for ri, (r_on, r_off) in enumerate(ref_events):
        tolerance = max(tolerance_frac * (r_off-r_on), 0.05)
        for pi, (p_on, p_off) in enumerate(pred_events):
            if abs(p_on-r_on) <= tolerance and abs(p_off-r_off) <= tolerance:
                candidates.append((abs(p_on-r_on)+abs(p_off-r_off), ri, pi))
    for _, ri, pi in sorted(candidates):
        if ri not in matched_ref and pi not in matched_pred:
            matched_ref.add(ri); matched_pred.add(pi)
    true_positive = len(matched_ref)
    return true_positive, len(pred_events)-true_positive, len(ref_events)-true_positive


def event_f1(refs, predictions):
    tp = fp = fn = 0
    for clip_id, reference in refs.items():
        values = match_events(reference, predictions.get(clip_id, []))
        tp += values[0]; fp += values[1]; fn += values[2]
    precision = tp/(tp+fp) if tp+fp else 0.0
    recall = tp/(tp+fn) if tp+fn else 0.0
    f1 = 2*precision*recall/(precision+recall) if precision+recall else 0.0
    return f1, precision, recall, tp, fp, fn


def segment_dice(refs, predictions):
    scores = []
    for clip_id, reference in refs.items():
        prediction = predictions.get(clip_id, [])
        all_events = reference + prediction
        if not all_events:
            scores.append(1.0); continue
        frames = int((max(end for _, end in all_events)+0.5)/0.01)+1
        ref_mask = np.zeros(frames, dtype=bool)
        pred_mask = np.zeros(frames, dtype=bool)
        for start, end in reference:
            ref_mask[int(start/0.01):min(int(end/0.01)+1, frames)] = True
        for start, end in prediction:
            pred_mask[int(start/0.01):min(int(end/0.01)+1, frames)] = True
        total = ref_mask.sum()+pred_mask.sum()
        scores.append(1.0 if total == 0 else 2*(ref_mask & pred_mask).sum()/total)
    return float(np.mean(scores)) if scores else 0.0


def decode(probability, duration, threshold, median, minimum_duration, merge_gap, padding):
    # Signed dtype is required: np.diff must represent falling edges as -1.
    binary = (np.asarray(probability, dtype=np.float32) >= threshold).astype(np.int8)
    if median > 1:
        binary = median_filter(binary, size=median, mode="nearest")
    changes = np.diff(np.pad(binary, (1, 1)))
    events = [[start/FPS, end/FPS] for start, end in zip(
        np.where(changes == 1)[0], np.where(changes == -1)[0]
    )]
    merged = []
    for event in events:
        if merged and event[0]-merged[-1][1] <= merge_gap:
            merged[-1][1] = event[1]
        else:
            merged.append(event)
    output = []
    for start, end in merged:
        if end-start < minimum_duration:
            continue
        start = max(0.0, start-padding)
        end = min(duration, end+padding)
        if end > start:
            output.append([round(start, 3), round(end, 3)])
    return output


def _init_sweep(cache, refs):
    global _CACHE, _REFS
    _CACHE, _REFS = cache, refs


def _score_config(config):
    threshold, median, minimum_duration, merge_gap, padding = config
    predictions = {
        item["clip_id"]: decode(
            item["probability"], item["duration"], threshold, median,
            minimum_duration, merge_gap, padding,
        )
        for item in _CACHE
    }
    f1, precision, recall, tp, fp, fn = event_f1(_REFS, predictions)
    dice = segment_dice(_REFS, predictions)
    return {
        "threshold": threshold, "median": median,
        "minimum_duration": minimum_duration, "merge_gap": merge_gap,
        "padding": padding, "event_f1": f1, "dice": dice,
        "combined": f1+dice, "precision": precision, "recall": recall,
        "tp": tp, "fp": fp, "fn": fn,
        "predicted_events": sum(len(events) for events in predictions.values()),
    }


def sweep(args):
    with (args.output_dir / "validation_cache.pkl").open("rb") as handle:
        cache = pickle.load(handle)
    refs = {item["clip_id"]: item["reference"] for item in cache}
    coarse = list(itertools.product(
        [round(value, 2) for value in np.arange(0.15, 0.76, 0.05)],
        [1, 5, 9, 15, 21],
        [0.05, 0.12, 0.25],
        [0.05, 0.10, 0.20, 0.35],
        [0.0],
    ))
    context = mp.get_context("fork")
    with context.Pool(
        args.workers, initializer=_init_sweep, initargs=(cache, refs)
    ) as pool:
        results = list(pool.imap_unordered(_score_config, coarse, chunksize=2))
    results.sort(key=lambda row: row["combined"], reverse=True)
    best = results[0]
    fine_configs = [
        (best["threshold"], best["median"], best["minimum_duration"],
         best["merge_gap"], padding)
        for padding in [-0.15, -0.10, -0.05, 0.0, 0.05, 0.10, 0.15]
    ]
    _init_sweep(cache, refs)
    fine = [_score_config(config) for config in fine_configs]
    results.extend(fine)
    results.sort(key=lambda row: row["combined"], reverse=True)
    default = _score_config((0.30, 9, 0.05, 0.10, 0.0))
    report = {
        "scorer": "official organizer v3 definitions",
        "checkpoint": str(args.checkpoint),
        "clips": len(cache),
        "reference_events": sum(len(events) for events in refs.values()),
        "default_submission_decoder": default,
        "best": results[0],
        "top20": results[:20],
        "grid_size": len(coarse)+len(fine),
    }
    (args.output_dir / "sweep_results.json").write_text(json.dumps(report, indent=2))
    with (args.output_dir / "all_sweep_results.jsonl").open("w") as handle:
        for result in results:
            handle.write(json.dumps(result)+"\n")
    print(json.dumps(report, indent=2))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["cache", "sweep", "all"])
    parser.add_argument("--validation-root", type=Path, required=True)
    parser.add_argument("--metadata", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--project-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=18)
    args = parser.parse_args()
    if args.command in ("cache", "all"):
        cache_validation(args)
    if args.command in ("sweep", "all"):
        sweep(args)


if __name__ == "__main__":
    main()
