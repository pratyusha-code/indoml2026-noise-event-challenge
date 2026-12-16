#!/usr/bin/env python3
"""Produce a canonical digest of audio bytes and strong annotations in parquet shards."""

import argparse
import hashlib
import json
from pathlib import Path

import pyarrow.parquet as pq


def update(digest, value):
    if isinstance(value, bytes):
        payload = value
    else:
        payload = json.dumps(value, sort_keys=True, ensure_ascii=False, default=str).encode()
    digest.update(len(payload).to_bytes(8, "little"))
    digest.update(payload)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    parser.add_argument("--records", type=Path, help="write path and per-record SHA256 TSV")
    args = parser.parse_args()
    digest = hashlib.sha256()
    rows = 0
    record_lines = []
    shards = sorted(args.directory.glob("train-*.parquet"))
    columns = [
        "audio", "duration", "annotationQuality", "NoiseCategory",
        "NoiseSubCategoryTimeStamp",
    ]
    for shard in shards:
        update(digest, shard.name)
        parquet = pq.ParquetFile(shard)
        for batch in parquet.iter_batches(batch_size=32, columns=columns):
            for record in batch.to_pylist():
                audio = record.pop("audio")
                record_digest = hashlib.sha256()
                update(record_digest, audio["path"])
                update(record_digest, audio["bytes"])
                update(record_digest, record)
                record_lines.append(f"{audio['path']}\t{record_digest.hexdigest()}")
                update(digest, audio["path"])
                update(digest, audio["bytes"])
                update(digest, record)
                rows += 1
    if args.records:
        args.records.write_text("\n".join(sorted(record_lines)) + "\n")
    print(json.dumps({
        "directory": str(args.directory),
        "shards": len(shards),
        "rows": rows,
        "semantic_sha256": digest.hexdigest(),
    }, indent=2))


if __name__ == "__main__":
    main()
