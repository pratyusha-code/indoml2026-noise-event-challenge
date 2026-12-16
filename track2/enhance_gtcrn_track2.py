#!/usr/bin/env python3
"""Resume-safe full Track 2 inference with official DNS3-pretrained GTCRN."""
import argparse, json, sys
from pathlib import Path
import numpy as np
import soundfile as sf
import torch

p=argparse.ArgumentParser()
p.add_argument("--repo",type=Path,required=True); p.add_argument("--input",type=Path,required=True)
p.add_argument("--output",type=Path,required=True); p.add_argument("--checkpoint",default="model_trained_on_dns3.tar")
a=p.parse_args(); a.output.mkdir(parents=True,exist_ok=True); sys.path.insert(0,str(a.repo))
from gtcrn import GTCRN
device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
model=GTCRN().to(device).eval(); ck=torch.load(a.repo/"checkpoints"/a.checkpoint,map_location=device); model.load_state_dict(ck["model"])
window=torch.hann_window(512,device=device).pow(0.5); files=sorted(a.input.glob("*.wav")); audit=a.output/"enhancement_audit.jsonl"
done=0
with audit.open("a") as af, torch.no_grad():
 for src in files:
  dst=a.output/src.name
  if dst.exists():
   try:
    x,y=sf.info(src),sf.info(dst)
    if x.frames==y.frames and y.samplerate==16000 and y.channels==1 and y.subtype=="PCM_16": done+=1; continue
   except Exception: pass
  mix,sr=sf.read(src,dtype="float32"); assert sr==16000 and mix.ndim==1
  x=torch.from_numpy(mix).to(device); spec=torch.stft(x,512,256,512,window,return_complex=False)
  pred=model(spec[None])[0]; enh=torch.istft(pred,512,256,512,window,return_complex=False,length=len(mix)).cpu().numpy()
  rin=float(np.sqrt(np.mean(mix**2))); rout=float(np.sqrt(np.mean(enh**2)))
  if rin>1e-8 and rout>1e-8: enh*=rin/rout
  peak=float(np.max(np.abs(enh)))
  if peak>0.99: enh*=0.99/peak
  enh=np.nan_to_num(enh).astype(np.float32); sf.write(dst,enh,16000,subtype="PCM_16")
  row={"clip_id":src.stem,"frames":len(enh),"rms_ratio":float(np.sqrt(np.mean(enh**2))/(rin+1e-12)),"peak":float(np.max(np.abs(enh)))}
  af.write(json.dumps(row)+"\n"); af.flush(); done+=1
  if done%50==0 or done==len(files): print(f"GTCRN {done}/{len(files)}",flush=True)
