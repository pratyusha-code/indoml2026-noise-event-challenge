#!/usr/bin/env python3
import argparse, io, json
from pathlib import Path
import pandas as pd
import pyarrow.parquet as pq
import torch, torchaudio
from constants import *

def frame_labels(events):
    y=torch.zeros(N_FRAMES,len(CLASSES),dtype=torch.uint8)
    for e in events:
        if e["category"] not in CLASS_TO_IDX: continue
        a=max(0,min(N_FRAMES,round(float(e["start"])*FPS))); b=max(0,min(N_FRAMES,round(float(e["end"])*FPS)))
        if b>a: y[a:b,CLASS_TO_IDX[e["category"]]]=1
    return y

def main():
    ap=argparse.ArgumentParser();ap.add_argument("--base",required=True);a=ap.parse_args();base=Path(a.base); out=base/"features";out.mkdir(exist_ok=True)
    man=pd.read_parquet(base/"strong_labels"/"_manifest.parquet"); mel=torchaudio.transforms.MelSpectrogram(SAMPLE_RATE,n_fft=N_FFT,hop_length=HOP_LENGTH,n_mels=N_MELS)
    index=[]; audit={"clips":0,"resampled":0,"multichannel":0,"truncated":0}
    for si,(shard,grp) in enumerate(man.groupby("strong_shard")):
        rows=pq.read_table(base/"strong_labels"/shard).to_pylist(); pack=[]
        for _,m in grp.sort_values("row_index").iterrows():
            r=rows[int(m.row_index)]; wav,sr=torchaudio.load(io.BytesIO(r["audio"]["bytes"]));
            if wav.shape[0]>1: audit["multichannel"]+=1
            wav=wav.mean(0)
            if sr!=SAMPLE_RATE: wav=torchaudio.functional.resample(wav,sr,SAMPLE_RATE);audit["resampled"]+=1
            valid=min(N_FRAMES,max(1,round(min(float(r["duration"]),CLIP_SECONDS)*FPS)))
            if len(wav)>SAMPLES:audit["truncated"]+=1
            wav=wav[:SAMPLES];wav=torch.nn.functional.pad(wav,(0,max(0,SAMPLES-len(wav))))
            x=torch.log(mel(wav)+1e-6)[:,:N_FRAMES]
            if x.shape[1]<N_FRAMES:x=torch.nn.functional.pad(x,(0,N_FRAMES-x.shape[1]))
            x=(x-x.mean())/(x.std()+1e-6)
            pack.append({"clip_id":m.clip_id,"x":x.half(),"y":frame_labels(r["NoiseSubCategoryTimeStamp"]),"valid":valid,"duration":float(r["duration"]),"events":r["NoiseSubCategoryTimeStamp"]})
            index.append({"clip_id":m.clip_id,"feature_shard":shard,"feature_row":len(pack)-1});audit["clips"]+=1
        torch.save(pack,out/(shard+".pt")); print(f"{si+1}/{man.strong_shard.nunique()} {shard} {len(pack)}",flush=True)
    pd.DataFrame(index).to_parquet(out/"_index.parquet",index=False);(out/"audit.json").write_text(json.dumps(audit,indent=2));print(audit)
if __name__=="__main__":main()
