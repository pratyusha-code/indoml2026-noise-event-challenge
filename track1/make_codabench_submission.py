#!/usr/bin/env python3
"""Convert Track-1 predictions to the official class-agnostic Codabench JSONL."""

import argparse
import json
import math
import zipfile
from pathlib import Path


AUDIO_SUFFIXES = {".wav", ".flac", ".mp3", ".ogg"}


def event_bounds(event):
    onset = event.get("onset", event.get("event_onset"))
    offset = event.get("offset", event.get("event_offset"))
    if onset is None or offset is None:
        raise ValueError(f"event lacks onset/offset: {event}")
    onset, offset = float(onset), float(offset)
    if not (math.isfinite(onset) and math.isfinite(offset) and 0 <= onset < offset):
        raise ValueError(f"invalid event interval: {event}")
    return onset, offset


def merge_intervals(events):
    intervals = sorted(event_bounds(event) for event in events)
    merged = []
    for onset, offset in intervals:
        if merged and onset <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], offset)
        else:
            merged.append([onset, offset])
    return [
        {"onset": round(onset, 3), "offset": round(offset, 3)}
        for onset, offset in merged
    ]


def read_predictions(path):
    records = {}
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            record = json.loads(line)
            clip_id = str(record["clip_id"])
            if clip_id in records:
                raise ValueError(f"duplicate clip_id {clip_id!r} on line {line_number}")
            records[clip_id] = merge_intervals(record.get("events", []))
    return records


def expected_clip_ids(audio_dir):
    return sorted(
        path.stem for path in audio_dir.rglob("*")
        if path.is_file() and path.suffix.lower() in AUDIO_SUFFIXES
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--audio-dir", type=Path,
        help="Official input_data audio directory; enforces exact clip coverage.",
    )
    args = parser.parse_args()

    records = read_predictions(args.input)
    clip_ids = sorted(records)
    if args.audio_dir:
        expected = expected_clip_ids(args.audio_dir)
        if len(expected) != len(set(expected)):
            raise ValueError("input_data contains duplicate filename stems")
        missing = sorted(set(expected) - set(records))
        extra = sorted(set(records) - set(expected))
        if missing or extra:
            raise ValueError(
                f"clip coverage mismatch: {len(missing)} missing, {len(extra)} extra; "
                f"missing sample={missing[:5]}, extra sample={extra[:5]}"
            )
        clip_ids = expected

    args.output_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = args.output_dir / "predictions.jsonl"
    with jsonl_path.open("w", encoding="utf-8") as handle:
        for clip_id in clip_ids:
            handle.write(json.dumps(
                {"clip_id": clip_id, "events": records[clip_id]},
                ensure_ascii=False,
                separators=(",", ":"),
            ) + "\n")

    zip_path = args.output_dir / "submission_track1.zip"
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.write(jsonl_path, "predictions.jsonl")

    empty = sum(not records[clip_id] for clip_id in clip_ids)
    total_events = sum(len(records[clip_id]) for clip_id in clip_ids)
    print(json.dumps({
        "clips": len(clip_ids),
        "empty_clips": empty,
        "events": total_events,
        "jsonl": str(jsonl_path),
        "zip": str(zip_path),
    }, indent=2))


if __name__ == "__main__":
    main()
