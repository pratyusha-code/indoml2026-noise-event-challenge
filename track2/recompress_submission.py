#!/usr/bin/env python3
"""Losslessly rebuild an existing submission ZIP using maximum DEFLATE compression."""
import shutil
import sys
import zipfile
from pathlib import Path

src = Path(sys.argv[1])
dst = Path(sys.argv[2])
with zipfile.ZipFile(src, "r") as zin, zipfile.ZipFile(
    dst, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9, allowZip64=True
) as zout:
    for i, info in enumerate(zin.infolist(), 1):
        clean = zipfile.ZipInfo(info.filename, date_time=info.date_time)
        clean.compress_type = zipfile.ZIP_DEFLATED
        clean.external_attr = info.external_attr
        with zin.open(info, "r") as reader, zout.open(clean, "w", force_zip64=True) as writer:
            shutil.copyfileobj(reader, writer, length=1024 * 1024)
        if i % 250 == 0 or i == len(zin.infolist()):
            print(f"{i}/{len(zin.infolist())}", flush=True)
print(dst.stat().st_size)
