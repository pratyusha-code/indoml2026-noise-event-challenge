#!/usr/bin/env python3
"""Class-agnostic Track-1 energy baseline on verified timestamps."""
import argparse, hashlib, io, json, random
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pyarrow.parquet as pq
import torch
import torchaudio

def intervals_to_mask(events, n, hop_s):
    y=np.zeros(n,dtype=bool)
    for e in events or []:
        try: a,b=float(e["start"]),float(e["end"])
        except (ValueError,TypeError,KeyError): continue
        y[max(0,int(a/hop_s)):min(n,int(np.ceil(b/hop_s)))]=1
    return y

def dice(p,y):
    den=p.sum()+y.sum()
    return 1.0 if den==0 else float(2*(p&y).sum()/den)

def components(x):
    z=np.pad(x.astype(np.int8),(1,1)); edges=np.diff(z)
    return list(zip(np.where(edges==1)[0],np.where(edges==-1)[0]))

def event_f1(p,y):
    # Transparent local proxy: one-to-one matching when temporal IoU > 0.2.
    pp, yy=components(p),components(y); used=set(); tp=0
    for a,b in pp:
        best=(-1,0)
        for j,(c,d) in enumerate(yy):
            if j in used: continue
            inter=max(0,min(b,d)-max(a,c)); union=max(b,d)-min(a,c)
            score=inter/union if union else 0
            if score>best[1]: best=(j,score)
        if best[1]>.2: used.add(best[0]); tp+=1
    fp=len(pp)-tp; fn=len(yy)-tp
    return 2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 1.0

def smooth(mask, min_frames, gap_frames):
    x=mask.copy()
    cs=components(~x)
    for a,b in cs:
        if a>0 and b<len(x) and b-a<=gap_frames: x[a:b]=1
    for a,b in components(x):
        if b-a<min_frames: x[a:b]=0
    return x

def decode(blob):
    wav,sr=torchaudio.load(io.BytesIO(blob)); wav=wav.mean(0)
    if sr!=16000: wav=torchaudio.functional.resample(wav,sr,16000)
    return wav

def feature(wav, frame=400, hop=160):
    if len(wav)<frame: wav=torch.nn.functional.pad(wav,(0,frame-len(wav)))
    rms=wav.unfold(0,frame,hop).pow(2).mean(1).add(1e-9).sqrt().log().numpy()
    med=np.median(rms); scale=np.median(np.abs(rms-med))*1.4826+1e-6
    return (rms-med)/scale

def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--data-dir",required=True); ap.add_argument("--output-dir",required=True); ap.add_argument("--max-clips",type=int,default=1500); ap.add_argument("--seed",type=int,default=42); a=ap.parse_args()
    random.seed(a.seed); out=Path(a.output_dir); (out/"checkpoints").mkdir(parents=True,exist_ok=True); (out/"plots").mkdir(exist_ok=True)
    rows=[]
    for path in sorted(Path(a.data_dir).glob("data/*.parquet")):
        tab=pq.read_table(path,columns=["audio","duration","language","NoiseSubCategoryTimeStamp","annotationQuality"])
        for r in tab.to_pylist():
            if r["annotationQuality"]=="verified_timestamps": rows.append(r)
        if len(rows)>=a.max_clips*2: break
    random.shuffle(rows); rows=rows[:a.max_clips]
    samples=[]; failures=0
    for i,r in enumerate(rows):
        try:
            wav=decode(r["audio"]["bytes"]); z=feature(wav); y=intervals_to_mask(r["NoiseSubCategoryTimeStamp"],len(z),.01)
            key=hashlib.sha1(r["audio"]["bytes"][:4096]).hexdigest(); samples.append((key,z,y,r["language"]))
        except Exception as e: failures+=1
        if (i+1)%100==0: print(f"decoded {i+1}/{len(rows)}",flush=True)
    train=[s for s in samples if int(s[0][:8],16)%5!=0]; val=[s for s in samples if int(s[0][:8],16)%5==0]
    grid=[]
    for threshold in np.arange(-1.0,3.01,.25):
      for min_ms in (0,50,100,200):
       for gap_ms in (0,50,100,200):
        ds=[]; fs=[]
        for _,z,y,_ in train:
            p=smooth(z>threshold,min_ms//10,gap_ms//10); ds.append(dice(p,y)); fs.append(event_f1(p,y))
        grid.append({"threshold":float(threshold),"min_ms":min_ms,"gap_ms":gap_ms,"dice":float(np.mean(ds)),"event_f1_proxy":float(np.mean(fs)),"score":float((np.mean(ds)+np.mean(fs))/2)})
    best=max(grid,key=lambda x:x["score"])
    def evaluate(part):
        ds=[]; fs=[]; bylang={}
        for _,z,y,lang in part:
            p=smooth(z>best["threshold"],best["min_ms"]//10,best["gap_ms"]//10); d=dice(p,y); f=event_f1(p,y); ds.append(d);fs.append(f); bylang.setdefault(str(lang),[]).append((d,f))
        return {"clips":len(part),"dice":float(np.mean(ds)),"event_f1_proxy":float(np.mean(fs)),"mean_score":float((np.mean(ds)+np.mean(fs))/2),"by_language":{k:{"clips":len(v),"dice":float(np.mean([x[0] for x in v])),"event_f1_proxy":float(np.mean([x[1] for x in v]))} for k,v in bylang.items()}}
    result={"experiment":"class_agnostic_robust_energy_baseline","seed":a.seed,"decoded":len(samples),"decode_failures":failures,"train":evaluate(train),"validation":evaluate(val),"best_parameters":best,"metric_note":"Event F1 is a local IoU>0.2 proxy, not the official scorer."}
    (out/"checkpoints"/"energy_baseline.json").write_text(json.dumps({"threshold":best["threshold"],"min_ms":best["min_ms"],"gap_ms":best["gap_ms"],"frame_ms":25,"hop_ms":10,"seed":a.seed},indent=2))
    (out/"metrics.json").write_text(json.dumps(result,indent=2)); (out/"grid_search.json").write_text(json.dumps(grid,indent=2))
    xs=sorted(set(x["threshold"] for x in grid)); ys=[max(x["score"] for x in grid if x["threshold"]==t) for t in xs]
    plt.figure(figsize=(8,5));plt.plot(xs,ys,marker="o");plt.axvline(best["threshold"],ls="--",color="red");plt.xlabel("Robust log-RMS threshold");plt.ylabel("Train proxy score");plt.title("Energy baseline threshold search");plt.tight_layout();plt.savefig(out/"plots"/"threshold_search.png",dpi=170);plt.close()
    print(json.dumps(result,indent=2))
if __name__=="__main__": main()
