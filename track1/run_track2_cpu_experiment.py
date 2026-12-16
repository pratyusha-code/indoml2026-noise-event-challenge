#!/usr/bin/env python3
"""Track 2 CPU smoke experiment using the official baseline modules and local parquet shards."""
from __future__ import annotations

import argparse
import io
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import soundfile as sf
import torch


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--baseline-dir", type=Path, required=True)
    p.add_argument("--parquet-dir", type=Path, required=True)
    p.add_argument("--work", type=Path, required=True)
    p.add_argument("--max-gold", type=int, default=100)
    p.add_argument("--n-mix", type=int, default=100)
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--batch-size", type=int, default=4)
    return p.parse_args()


def decode_bytes(cell, target_sr, librosa):
    raw = cell.get("bytes") if isinstance(cell, dict) else None
    if not raw:
        raise ValueError("audio bytes missing")
    wav, sr = sf.read(io.BytesIO(raw), dtype="float32", always_2d=False)
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    if sr != target_sr:
        wav = librosa.resample(wav, orig_sr=sr, target_sr=target_sr)
    return np.ascontiguousarray(wav, dtype=np.float32)


def main():
    a = parse_args()
    a.work.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(a.baseline_dir))

    import config
    config.WORK = a.work
    config.CLEAN_DIR = a.work / "bank/clean"
    config.NOISE_DIR = a.work / "bank/noise"
    config.MIX_DIR = a.work / "t2/mix"
    config.REF_DIR = a.work / "t2/clean"
    config.MANIFEST = a.work / "t2_manifest.jsonl"
    config.CKPT = a.work / "t2_model.pt"
    config.T2_ENCODER = "none"
    config.ensure_dirs()

    import librosa
    import data
    import model as model_mod
    import train

    torch.set_num_threads(min(18, max(1, torch.get_num_threads())))
    random.seed(config.CFG["seed"])
    np.random.seed(config.CFG["seed"])
    torch.manual_seed(config.CFG["seed"])

    clean_idx, noise_idx, n_gold, scanned, decode_errors = [], [], 0, 0, 0
    t0 = time.time()
    shards = sorted(a.parquet_dir.glob("*.parquet"))
    if not shards:
        raise FileNotFoundError(f"no parquet shards under {a.parquet_dir}")
    for shard in shards:
        pf = pq.ParquetFile(shard)
        cols = ["audio", "annotationQuality", "NoiseSubCategoryTimeStamp"]
        for batch in pf.iter_batches(batch_size=16, columns=cols):
            for ex in batch.to_pylist():
                scanned += 1
                if ex.get("annotationQuality") != "verified_timestamps":
                    continue
                if n_gold >= a.max_gold:
                    break
                try:
                    wav = decode_bytes(ex["audio"], config.CFG["sr"], librosa)
                except Exception:
                    decode_errors += 1
                    continue
                if len(wav) < config.CFG["sr"] // 2:
                    continue
                source_i = n_gold
                n_gold += 1
                dur = len(wav) / config.CFG["sr"]
                spans = data.spans_from(ex)
                for k, (st, en) in enumerate(data.complement(spans, dur)):
                    if en - st < config.SIM["min_clean_sec"]:
                        continue
                    seg = wav[int(st * config.CFG["sr"]):int(en * config.CFG["sr"])]
                    if len(seg) and np.abs(seg).max() >= 1e-3:
                        out = config.CLEAN_DIR / f"c{source_i:07d}_{k}.wav"
                        sf.write(out, seg, config.CFG["sr"], subtype="PCM_16")
                        clean_idx.append({"path": str(out), "dur": len(seg) / config.CFG["sr"]})
                for k, (st, en) in enumerate(spans):
                    length = min(en, dur) - max(0.0, st)
                    if not (config.SIM["min_noise_sec"] <= length <= config.SIM["max_noise_sec"]):
                        continue
                    seg = wav[int(max(0, st) * config.CFG["sr"]):int(min(en, dur) * config.CFG["sr"])]
                    if not len(seg) or np.abs(seg).max() < 1e-3:
                        continue
                    if data.speech_ratio(seg) > config.MAX_SPEECH_RATIO:
                        continue
                    out = config.NOISE_DIR / f"n{source_i:07d}_{k}.wav"
                    sf.write(out, seg, config.CFG["sr"], subtype="PCM_16")
                    noise_idx.append({"path": str(out), "dur": len(seg) / config.CFG["sr"]})
            if n_gold >= a.max_gold:
                break
        if n_gold >= a.max_gold:
            break

    (a.work / "clean_index.json").write_text(json.dumps(clean_idx, indent=2))
    (a.work / "noise_index.json").write_text(json.dumps(noise_idx, indent=2))
    bank = {"gold": n_gold, "rows_scanned": scanned, "decode_errors": decode_errors,
            "clean_segments": len(clean_idx), "noise_segments": len(noise_idx),
            "seconds": time.time() - t0}
    print("BANK", json.dumps(bank), flush=True)
    if not clean_idx or not noise_idx:
        raise RuntimeError(f"empty bank: {bank}")

    records = data.simulate_dataset(clean_idx, noise_idx, a.n_mix)
    train_dl, val_dl, train_recs, val_recs = data.build_dataloaders(records, a.batch_size)
    net, encoder, enc_dim = model_mod.core_model()
    n_params = sum(p.numel() for p in net.parameters())
    si0, so0 = train.eval_sisdr(net, val_dl)
    print(f"UNTRAINED SI-SDR {si0:+.3f} -> {so0:+.3f} ({so0-si0:+.3f})", flush=True)

    train_error = None
    try:
        best = train.train_on_sim(net, encoder, train_dl, val_dl, a.epochs)
    except AssertionError as exc:
        train_error = str(exc)
        ck = torch.load(config.CKPT, map_location="cpu")
        best = float(ck.get("si_sdri", float("nan")))
        print(f"QUALITY_GATE_WARNING: {exc}", flush=True)
    ck = torch.load(config.CKPT, map_location="cpu")
    net.load_state_dict(ck["model"])
    si1, so1 = train.eval_sisdr(net, val_dl)
    report = {
        "experiment": "r1_official_stft_mask_cpu_tiny",
        "device": str(data.device), "torch_threads": torch.get_num_threads(),
        "encoder": "none", "model_parameters": n_params,
        "max_gold": a.max_gold, "n_mix_requested": a.n_mix,
        "n_mix_created": len(records), "train_pairs": len(train_recs),
        "validation_pairs": len(val_recs), "epochs": a.epochs,
        "batch_size": a.batch_size, "bank": bank,
        "untrained": {"input_si_sdr_db": si0, "output_si_sdr_db": so0, "improvement_db": so0-si0},
        "trained_best": {"input_si_sdr_db": si1, "output_si_sdr_db": so1,
                         "improvement_db": so1-si1, "reported_best_db": best},
        "quality_gate_warning": train_error,
        "checkpoint": str(config.CKPT), "manifest": str(config.MANIFEST),
        "elapsed_seconds": time.time() - t0,
    }
    (a.work / "results.json").write_text(json.dumps(report, indent=2))
    print("RESULT", json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
