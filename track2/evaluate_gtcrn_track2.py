#!/usr/bin/env python3
"""Evaluate official pretrained GTCRN checkpoints on paired Track 2 validation audio."""
import argparse, json, sys, time
from pathlib import Path
import numpy as np
import soundfile as sf
import torch

p = argparse.ArgumentParser()
p.add_argument("--repo", type=Path, required=True)
p.add_argument("--validation", type=Path, required=True)
p.add_argument("--output", type=Path, required=True)
p.add_argument("--limit", type=int, default=0)
a = p.parse_args()
sys.path.insert(0, str(a.repo))
from gtcrn import GTCRN

def sisdr(ref, est):
    n=min(len(ref),len(est)); ref=ref[:n].astype(np.float64); est=est[:n].astype(np.float64)
    scale=np.dot(est,ref)/(np.dot(ref,ref)+1e-12); target=scale*ref; err=est-target
    return float(np.clip(10*np.log10((np.dot(target,target)+1e-12)/(np.dot(err,err)+1e-12)),-100,100))

noisy=a.validation/"syntheticNoiseAudio"; clean=a.validation/"syntheticCleanRefAudio"
pairs=[(q,clean/q.name) for q in sorted(noisy.glob("*.wav")) if (clean/q.name).exists()]
if a.limit: pairs=pairs[:a.limit]
device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
window=torch.hann_window(512,device=device).pow(0.5)
alphas=[0.0,0.25,0.5,0.75,1.0]
result={"device":str(device),"pairs":len(pairs),"checkpoints":{}}
for ckname in ["model_trained_on_dns3.tar","model_trained_on_vctk.tar"]:
    model=GTCRN().to(device).eval()
    ck=torch.load(a.repo/"checkpoints"/ckname,map_location=device)
    model.load_state_dict(ck["model"])
    vals={str(x):[] for x in alphas}; base=[]; t0=time.time()
    with torch.no_grad():
        for i,(mp,rp) in enumerate(pairs,1):
            mix,sr=sf.read(mp,dtype="float32"); ref,rsr=sf.read(rp,dtype="float32")
            assert sr==rsr==16000
            n=min(len(mix),len(ref)); mix=mix[:n]; ref=ref[:n]
            x=torch.from_numpy(mix).to(device)
            spec=torch.stft(x,512,256,512,window,return_complex=False)
            out=model(spec[None])[0]
            enh=torch.istft(out,512,256,512,window,return_complex=False,length=n).cpu().numpy()
            base.append(sisdr(ref,mix))
            for alpha in alphas:
                y=alpha*enh+(1-alpha)*mix
                vals[str(alpha)].append(sisdr(ref,y))
            if i%100==0: print(ckname,i,"/",len(pairs),flush=True)
    ib=float(np.mean(base)); scores={k:{"output_si_sdr_db":float(np.mean(v)),"improvement_db":float(np.mean(v)-ib)} for k,v in vals.items()}
    best=max(scores,key=lambda k:scores[k]["output_si_sdr_db"])
    result["checkpoints"][ckname]={"input_si_sdr_db":ib,"blend_scores":scores,"best_alpha":float(best),"best":scores[best],"seconds":time.time()-t0}
    print(ckname,json.dumps(result["checkpoints"][ckname],indent=2),flush=True)
a.output.parent.mkdir(parents=True,exist_ok=True)
a.output.write_text(json.dumps(result,indent=2)+"\n")
print("SAVED",a.output,flush=True)
