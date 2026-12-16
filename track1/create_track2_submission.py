#!/usr/bin/env python3
"""Resume-safe Track 2 enhancement, mandated-ASR transcription, audit and ZIP."""
from __future__ import annotations
import argparse, json, sys, time, zipfile
from pathlib import Path
import numpy as np
import soundfile as sf
import torch

p = argparse.ArgumentParser()
p.add_argument("--baseline-dir", type=Path, required=True)
p.add_argument("--checkpoint", type=Path, required=True)
p.add_argument("--input-dir", type=Path, required=True)
p.add_argument("--output-dir", type=Path, required=True)
p.add_argument("--mode", choices=["enhance", "transcribe", "audit", "all"], default="all")
p.add_argument("--asr-batch", type=int, default=4)
a = p.parse_args()
a.output_dir.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(a.baseline_dir))
import config
config.T2_ENCODER = "none"
import data
import model as model_mod
import inference

inputs = sorted(a.input_dir.glob("*.wav"))
if not inputs:
    raise RuntimeError(f"no WAV files in {a.input_dir}")

def load_net():
    net, _, _ = model_mod.core_model()
    ck = torch.load(a.checkpoint, map_location=data.device)
    net.load_state_dict(ck["model"])
    return net.eval()

def enhance_all():
    net = load_net()
    audit_path = a.output_dir / "enhancement_audit.jsonl"
    done = 0
    with audit_path.open("a", encoding="utf-8") as af:
        for i, src in enumerate(inputs, 1):
            dst = a.output_dir / src.name
            if dst.exists():
                try:
                    inf = sf.info(dst)
                    srcinf = sf.info(src)
                    if inf.frames == srcinf.frames and inf.samplerate == 16000 and inf.channels == 1:
                        done += 1
                        continue
                except Exception:
                    pass
            wav = data.read_audio(src)
            out = inference.enhance(net, wav)
            check = inference.check_output(wav, out)
            if not check["ok"]:
                raise RuntimeError(f"output audit failed for {src.name}: {check}")
            sf.write(dst, out, config.CFG["sr"], subtype=config.WAV_SUBTYPE)
            af.write(json.dumps({"clip_id": src.stem, **check}) + "\n")
            af.flush()
            done += 1
            if done % 25 == 0 or done == len(inputs):
                print(f"ENHANCE {done}/{len(inputs)}", flush=True)

def transcribe_all():
    tr = inference.Transcriber()
    transcript_path = a.output_dir / config.TRANSCRIPT_NAME
    existing = {}
    if transcript_path.exists():
        for line in transcript_path.read_text(encoding="utf-8").splitlines():
            try:
                row = json.loads(line); existing[row[config.ID_KEY]] = row[config.TEXT_KEY]
            except Exception:
                pass
    paths = [a.output_dir / q.name for q in inputs]
    with transcript_path.open("a", encoding="utf-8") as f:
        pending = [q for q in paths if q.stem not in existing]
        for start in range(0, len(pending), a.asr_batch):
            batch = pending[start:start+a.asr_batch]
            texts = tr.transcribe_paths([str(q) for q in batch])
            for q, text in zip(batch, texts):
                f.write(json.dumps({config.ID_KEY: q.stem, config.TEXT_KEY: text}, ensure_ascii=False) + "\n")
            f.flush()
            n = len(existing) + min(start + len(batch), len(pending))
            if n % 20 == 0 or n == len(paths): print(f"ASR {n}/{len(paths)}", flush=True)

def audit_and_zip():
    expected = {q.stem: q for q in inputs}
    wavs = list(a.output_dir.glob("*.wav"))
    got = {q.stem: q for q in wavs}
    bad = []
    for stem, q in got.items():
        inf = sf.info(q)
        if inf.samplerate != 16000 or inf.channels != 1 or inf.subtype != "PCM_16":
            bad.append({"file": q.name, "sr": inf.samplerate, "channels": inf.channels, "subtype": inf.subtype})
    tp = a.output_dir / config.TRANSCRIPT_NAME
    rows = [json.loads(x) for x in tp.read_text(encoding="utf-8").splitlines() if x.strip()] if tp.exists() else []
    tids = [str(x.get(config.ID_KEY, "")) for x in rows]
    report = {"expected_wavs": len(expected), "enhanced_wavs": len(got),
              "missing_wavs": sorted(set(expected)-set(got)), "extra_wavs": sorted(set(got)-set(expected)),
              "bad_audio": bad, "transcript_rows": len(rows), "unique_transcript_ids": len(set(tids)),
              "missing_transcripts": sorted(set(expected)-set(tids)),
              "duplicate_transcript_ids": len(tids)-len(set(tids))}
    report["ok"] = (len(got)==len(expected) and not report["missing_wavs"] and not report["extra_wavs"]
                    and not bad and len(rows)==len(expected) and len(set(tids))==len(expected)
                    and not report["missing_transcripts"])
    (a.output_dir / "submission_audit.json").write_text(json.dumps(report, indent=2)+"\n")
    print(json.dumps({k:v for k,v in report.items() if not isinstance(v,list) or len(v)<5}, indent=2), flush=True)
    if not report["ok"]: raise RuntimeError("submission audit failed")
    zp = a.output_dir.parent / "submission_track2_results.zip"
    with zipfile.ZipFile(zp, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        z.write(tp, tp.name)
        for q in sorted(wavs): z.write(q, q.name)
    print(f"ZIP {zp} {zp.stat().st_size} bytes", flush=True)

if a.mode in ("enhance", "all"): enhance_all()
if a.mode in ("transcribe", "all"): transcribe_all()
if a.mode in ("audit", "all"): audit_and_zip()
