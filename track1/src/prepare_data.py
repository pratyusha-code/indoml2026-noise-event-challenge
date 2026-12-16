#!/usr/bin/env python3
"""PDF steps 2–3: extract Gold data, split it, audit audio, and plot overlays."""
import argparse, io, json, random
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import torch
import torchaudio
from sklearn.model_selection import train_test_split

CLASSES = ["animal", "vehicle_traffic", "human_non_speech", "baby_child",
           "phone_signal_alarm", "singing_music", "appliance_machine"]
SR, SECONDS, HOP, N_FFT, N_MELS, FRAMES = 16000, 10, 320, 1024, 64, 500

def event_counts(frame):
    c = Counter()
    for events in frame["NoiseSubCategoryTimeStamp"]:
        for e in events: c[e["category"]] += 1
    return {k: int(c[k]) for k in CLASSES}

def decode(blob):
    wav, sr = torchaudio.load(io.BytesIO(blob))
    channels = wav.shape[0]
    wav = wav.mean(0)
    if sr != SR: wav = torchaudio.functional.resample(wav, sr, SR)
    return wav, sr, channels

def labels(events):
    y = torch.zeros(FRAMES, len(CLASSES))
    for e in events:
        if e["category"] not in CLASSES: continue
        start, end = float(e["start"]), float(e["end"])
        a=max(0,min(FRAMES,round(start*50))); b=max(0,min(FRAMES,round(end*50)))
        if b>a: y[a:b,CLASSES.index(e["category"])]=1
    return y

def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--dataset",required=True); ap.add_argument("--base",required=True); ap.add_argument("--seed",type=int,default=42); a=ap.parse_args()
    base=Path(a.base); strong=base/"strong_labels"; splits=base/"splits"; report=base/"reports"/"data_stage"
    for p in (strong,splits,report/report.name if False else report,report/"spectrograms"): p.mkdir(parents=True,exist_ok=True)
    manifest=[]
    shards=sorted((Path(a.dataset)/"data").glob("train-*.parquet"))
    for i,src in enumerate(shards):
        tab=pq.read_table(src)
        q=np.asarray(tab["annotationQuality"].to_pylist())
        idx=np.where(q=="verified_timestamps")[0]
        if not len(idx): continue
        gold=tab.take(pa.array(idx)); dest=strong/src.name
        pq.write_table(gold,dest,compression="zstd")
        meta=gold.drop(["audio"]).to_pandas(); meta["strong_shard"]=dest.name; meta["row_index"]=np.arange(len(meta)); manifest.append(meta)
        if (i+1)%20==0: print(f"processed {i+1}/{len(shards)}",flush=True)
    df=pd.concat(manifest,ignore_index=True); df.insert(0,"clip_id",[f"gold_{i:05d}" for i in range(len(df))])
    df.to_parquet(strong/"_manifest.parquet",index=False)

    ids=np.arange(len(df)); train,temp=train_test_split(ids,test_size=.2,random_state=a.seed,shuffle=True)
    val,test=train_test_split(temp,test_size=.5,random_state=a.seed,shuffle=True)
    split_map={"train":train,"val":val,"test":test}
    coverage={}
    for name,ix in split_map.items():
        part=df.iloc[ix].copy(); part[["clip_id","strong_shard","row_index"]].to_csv(splits/f"{name}.csv",index=False)
        coverage[name]={"clips":len(part),"events":event_counts(part)}
    if any(v<10 for name in ("val","test") for v in coverage[name]["events"].values()):
        raise RuntimeError(f"Sparse validation/test category after seed {a.seed}: {coverage}")

    audit=[]; examples=[]
    rng=random.Random(a.seed)
    chosen=rng.sample(list(ids),min(100,len(ids)))
    shard_cache={}
    for ix in chosen:
        r=df.iloc[ix]; sn=r.strong_shard
        if sn not in shard_cache: shard_cache[sn]=pq.read_table(strong/sn).to_pylist()
        raw=shard_cache[sn][int(r.row_index)]; wav,native_sr,ch=decode(raw["audio"]["bytes"])
        audit.append({"clip_id":r.clip_id,"native_sr":native_sr,"channels":ch,"samples_16k":len(wav),"peak":float(wav.abs().max())})
        if len(examples)<4: examples.append((r.clip_id,wav,raw["NoiseSubCategoryTimeStamp"]))
    pd.DataFrame(audit).to_csv(report/"audio_audit_100.csv",index=False)

    mel=torchaudio.transforms.MelSpectrogram(sample_rate=SR,n_fft=N_FFT,hop_length=HOP,n_mels=N_MELS)
    for clip_id,wav,events in examples:
        wav=wav[:SR*SECONDS]; wav=torch.nn.functional.pad(wav,(0,max(0,SR*SECONDS-len(wav))))
        spec=torch.log(mel(wav)+1e-6)[:,:FRAMES].numpy(); y=labels(events).numpy()
        fig,(ax1,ax2)=plt.subplots(2,1,figsize=(12,6),sharex=True,gridspec_kw={"height_ratios":[3,1]})
        ax1.imshow(spec,origin="lower",aspect="auto",extent=[0,10,0,N_MELS],cmap="magma"); ax1.set_ylabel("Mel bin"); ax1.set_title(f"{clip_id}: 64-bin log-mel")
        ax2.imshow(y.T,origin="lower",aspect="auto",extent=[0,10,0,7],cmap="Greens",vmin=0,vmax=1); ax2.set_yticks(np.arange(7)+.5);ax2.set_yticklabels(CLASSES,fontsize=7);ax2.set_xlabel("Time (s)")
        plt.tight_layout();plt.savefig(report/"spectrograms"/f"{clip_id}.png",dpi=170);plt.close()
    summary={"source_shards":len(shards),"verified_clips":len(df),"hours":float(df.duration.sum()/3600),"seed":a.seed,"split_coverage":coverage,"classes":CLASSES,"preprocessing":{"sample_rate":SR,"seconds":SECONDS,"n_mels":N_MELS,"n_fft":N_FFT,"hop_length":HOP,"fps":50,"frames":FRAMES}}
    (report/"summary.json").write_text(json.dumps(summary,indent=2)); print(json.dumps(summary,indent=2))
if __name__=="__main__": main()
