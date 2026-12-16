#!/usr/bin/env python3
import argparse, json
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import seaborn as sns

COLUMNS = ["imageFileName", "state", "district", "duration", "language",
           "annotationQuality", "isTranscriptionAvailable", "transcript",
           "NoiseCategory", "NoiseSubCategoryTimeStamp"]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--output-dir", required=True)
    args = ap.parse_args()
    out = Path(args.output_dir); (out / "plots").mkdir(parents=True, exist_ok=True)
    files = sorted(Path(args.data_dir).glob("data/*.parquet"))
    frames = []
    for i, path in enumerate(files, 1):
        frames.append(pq.read_table(path, columns=COLUMNS).to_pandas())
        if i % 20 == 0: print(f"read {i}/{len(files)} shards", flush=True)
    df = pd.concat(frames, ignore_index=True)

    events, invalid = [], Counter()
    cat_counts = Counter(); tag_counts = Counter()
    for idx, row in df.iterrows():
        categories = [] if row.NoiseCategory is None else row.NoiseCategory
        timestamps = [] if row.NoiseSubCategoryTimeStamp is None else row.NoiseSubCategoryTimeStamp
        for cat in categories: cat_counts[str(cat)] += 1
        for ev in timestamps:
            try: start, end = float(ev.get("start")), float(ev.get("end"))
            except (TypeError, ValueError): invalid["non_numeric"] += 1; continue
            if start < 0: invalid["negative_start"] += 1
            if end <= start: invalid["non_positive_duration"] += 1
            if end > float(row.duration) + 0.05: invalid["past_clip_end"] += 1
            tag = str(ev.get("tag") or "unknown"); tag_counts[tag] += 1
            events.append({"clip_index": idx, "quality": row.annotationQuality,
                           "language": row.language, "category": ev.get("category"),
                           "tag": tag, "start": start, "end": end,
                           "event_duration": end-start, "clip_duration": row.duration})
    ev = pd.DataFrame(events)

    tier = df.groupby("annotationQuality").agg(clips=("duration","size"), hours=("duration",lambda x:x.sum()/3600)).sort_values("clips",ascending=False)
    langs = df.groupby("language").agg(clips=("duration","size"), hours=("duration",lambda x:x.sum()/3600)).sort_values("clips",ascending=False)
    states = df.groupby("state").agg(clips=("duration","size"), hours=("duration",lambda x:x.sum()/3600)).sort_values("clips",ascending=False)
    cats = pd.DataFrame(cat_counts.most_common(), columns=["category","clips"])
    tags = pd.DataFrame(tag_counts.most_common(), columns=["tag","events"])
    tier.to_csv(out/"annotation_tiers.csv"); langs.to_csv(out/"languages.csv"); states.to_csv(out/"states.csv")
    cats.to_csv(out/"categories.csv",index=False); tags.to_csv(out/"event_tags.csv",index=False)
    if len(ev): ev.to_csv(out/"events.csv",index=False)

    summary = {"parquet_shards":len(files), "clips":int(len(df)),
      "hours":float(df.duration.sum()/3600), "languages":int(df.language.nunique()),
      "states":int(df.state.nunique()), "districts":int(df.district.nunique()),
      "timestamped_events":int(len(ev)), "transcripts_available":int(df.isTranscriptionAvailable.sum()),
      "multi_category_clips":int(sum(len(x)>1 for x in df.NoiseCategory if x is not None)),
      "invalid_timestamp_counts":dict(invalid),
      "duration_seconds":{"mean":float(df.duration.mean()),"median":float(df.duration.median()),
                          "p95":float(df.duration.quantile(.95)),"max":float(df.duration.max())}}
    (out/"summary.json").write_text(json.dumps(summary,indent=2),encoding="utf-8")

    sns.set_theme(style="whitegrid")
    def barplot(data, x, y, title, name, rotate=0):
        plt.figure(figsize=(10,5)); sns.barplot(data=data,x=x,y=y,color="#287271")
        plt.title(title); plt.xticks(rotation=rotate,ha="right" if rotate else "center"); plt.tight_layout(); plt.savefig(out/"plots"/name,dpi=170); plt.close()
    t=tier.reset_index(); barplot(t,"annotationQuality","clips","Clips by annotation tier","annotation_tiers.png",20)
    barplot(langs.head(20).reset_index(),"language","clips","Top 20 languages by clips","languages_top20.png",55)
    barplot(cats,"category","clips","Noise-category frequency","categories.png",40)
    plt.figure(figsize=(9,5)); sns.histplot(df.duration.clip(upper=df.duration.quantile(.99)),bins=60,color="#D97706")
    plt.xlabel("Clip duration (seconds; clipped at p99)"); plt.title("Clip-duration distribution"); plt.tight_layout(); plt.savefig(out/"plots"/"clip_duration.png",dpi=170); plt.close()
    if len(ev):
        plt.figure(figsize=(9,5)); sns.histplot(ev.event_duration.clip(upper=ev.event_duration.quantile(.99)),bins=60,color="#6D597A")
        plt.xlabel("Event duration (seconds; clipped at p99)"); plt.title("Timestamped event-duration distribution"); plt.tight_layout(); plt.savefig(out/"plots"/"event_duration.png",dpi=170); plt.close()
        cross=pd.crosstab(ev.quality,ev.category); plt.figure(figsize=(10,4)); sns.heatmap(np.log1p(cross),annot=True,fmt=".1f",cmap="Blues")
        plt.title("log(1 + events) by tier and category"); plt.tight_layout(); plt.savefig(out/"plots"/"tier_category_heatmap.png",dpi=170); plt.close()
    print(json.dumps(summary,indent=2))

if __name__ == "__main__": main()
