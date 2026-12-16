#!/usr/bin/env python3
import argparse, json, sys
from pathlib import Path
import torch
from torch.utils.data import DataLoader

p = argparse.ArgumentParser()
p.add_argument("--baseline-dir", type=Path, required=True)
p.add_argument("--work", type=Path, required=True)
p.add_argument("--validation", type=Path, required=True)
p.add_argument("--limit", type=int, default=50)
a = p.parse_args()
sys.path.insert(0, str(a.baseline_dir))
import config
config.WORK = a.work
config.CKPT = a.work / "t2_model.pt"
config.T2_ENCODER = "none"
import data
import model as model_mod
import train

noisy = a.validation / "syntheticNoiseAudio"
clean = a.validation / "syntheticCleanRefAudio"
items = []
for q in sorted(noisy.glob("*.wav")):
    r = clean / q.name
    if r.exists():
        items.append({"id": q.stem, "path": q, "ref": r, "syn": True, "gt": None})
items = items[:a.limit]
net, encoder, _ = model_mod.core_model()
ck = torch.load(config.CKPT, map_location="cpu")
net.load_state_dict(ck["model"])
dl = DataLoader(train.RealPairs(items, train=False), batch_size=2, shuffle=False,
                num_workers=2)
si, so = train.eval_sisdr(net, dl)
out = {"pairs": len(items), "input_si_sdr_db": si, "output_si_sdr_db": so,
       "improvement_db": so-si, "checkpoint_reported_sim_si_sdri_db": ck.get("si_sdri")}
print(json.dumps(out, indent=2))
(a.work / "validation_results.json").write_text(json.dumps(out, indent=2) + "\n")
