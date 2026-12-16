#!/usr/bin/env python3
import argparse
import json
from collections import Counter
from pathlib import Path

import torchaudio

parser = argparse.ArgumentParser()
parser.add_argument("audio_dir", type=Path)
args = parser.parse_args()
files = sorted(args.audio_dir.glob("*.wav"))
rates, channels, encodings = Counter(), Counter(), Counter()
durations, bad = [], []
for path in files:
    try:
        info = torchaudio.info(str(path))
        rates[info.sample_rate] += 1
        channels[info.num_channels] += 1
        encodings[(info.encoding, info.bits_per_sample)] += 1
        durations.append(info.num_frames / info.sample_rate)
        if info.num_frames <= 0:
            bad.append([path.name, "empty"])
    except Exception as error:
        bad.append([path.name, str(error)])
report = {
    "files": len(files),
    "sample_rates": dict(rates),
    "channels": dict(channels),
    "encodings": {str(key): value for key, value in encodings.items()},
    "duration_min": min(durations) if durations else None,
    "duration_max": max(durations) if durations else None,
    "duration_hours": sum(durations) / 3600,
    "bad": len(bad),
    "bad_sample": bad[:5],
}
print(json.dumps(report, indent=2))
