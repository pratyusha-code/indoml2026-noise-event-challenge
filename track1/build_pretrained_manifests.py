#!/usr/bin/env python3
"""Create compact, deterministic Vaani manifests for pretrained SED experiments."""

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import pandas as pd


def normalize_events(raw):
    events = []
    for event in raw if raw is not None else []:
        start, end = float(event["start"]), float(event["end"])
        if 0 <= start < end:
            events.append({"onset": start, "offset": end,
                           "category": str(event.get("category", "noise"))})
    return sorted(events, key=lambda event: (event["onset"], event["offset"]))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--splits", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    source = pd.read_parquet(args.manifest).set_index("clip_id", drop=False)
    args.output.mkdir(parents=True, exist_ok=True)
    summary = {}
    seen = set()
    for split in ("train", "val", "test"):
        with (args.splits / f"{split}.csv").open() as handle:
            ids = [row["clip_id"] for row in csv.DictReader(handle)]
        if len(ids) != len(set(ids)):
            raise ValueError(f"duplicate IDs in {split}")
        if seen.intersection(ids):
            raise ValueError(f"cross-split leakage involving {split}")
        seen.update(ids)
        category_counts = Counter()
        event_count = 0
        duration = 0.0
        path = args.output / f"{split}.jsonl"
        with path.open("w") as output:
            for clip_id in ids:
                row = source.loc[clip_id]
                events = normalize_events(row["NoiseSubCategoryTimeStamp"])
                category_counts.update(event["category"] for event in events)
                event_count += len(events)
                duration += float(row["duration"])
                record = {
                    "clip_id": clip_id,
                    "parquet": str(row["strong_shard"]),
                    "row_index": int(row["row_index"]),
                    "duration": float(row["duration"]),
                    "events": events,
                }
                output.write(json.dumps(record, separators=(",", ":")) + "\n")
        summary[split] = {"clips": len(ids), "events": event_count,
                          "hours": duration / 3600,
                          "categories": dict(category_counts.most_common())}
    if len(seen) != len(source):
        raise ValueError(f"split coverage {len(seen)} != manifest {len(source)}")
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
