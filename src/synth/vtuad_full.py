"""Untrimmed per-type VTUAD v1.3.2 archives (vtuad_wav_<type>.zip, Zenodo 23037895) -> 2 s band powers.

Low-footprint: download one archive, verify its SHA-256 against the record's SHA256SUMS.txt, read
each WAV member from the zip in memory (never extracted to disk), convert with the organisers'
reference method (vtuad_features.segment_band_power), save data/interim/vtuad_full_<type>.npz,
then delete the zip. Run: python -m src.synth.vtuad_full pilotvessel rescue sailing
"""
from __future__ import annotations

import io as _io
import os
import sys
import urllib.request
import wave
import zipfile

import numpy as np

from src import config as C
from src.synth.vtuad_features import segment_band_power, sha256

RECORD = "https://zenodo.org/records/23037895/files/"
ZIPS = C.ROOT / "data" / "external" / "vtuad_full" / "zips"


def out_path(t):
    return C.INTERIM / f"vtuad_full_{t}.npz"


def _sums():
    """MD5 per file from the Zenodo record API (the record's SHA256SUMS.txt omits these archives)."""
    import json
    r = json.loads(urllib.request.urlopen("https://zenodo.org/api/records/23037895", timeout=120).read())
    return {f["key"]: f["checksum"].split(":")[1] for f in r["files"] if f["checksum"].startswith("md5:")}


def md5(path):
    import hashlib
    h = hashlib.md5()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def convert(t, sums):
    name = f"vtuad_wav_{t}.zip"
    ZIPS.mkdir(parents=True, exist_ok=True)
    zp = ZIPS / name
    if not zp.exists():
        urllib.request.urlretrieve(RECORD + name + "?download=1", zp)
    digest = sha256(zp)
    if name in sums and sums[name] != md5(zp):
        raise ValueError(f"{name}: MD5 mismatch against the Zenodo record")
    verified = name in sums
    segs, offsets, names = [], [0], []
    with zipfile.ZipFile(zp) as z:
        for m in sorted(z.namelist()):
            if not m.lower().endswith(".wav"):
                continue
            with wave.open(_io.BytesIO(z.read(m))) as w:
                sw = w.getsampwidth()
                if w.getnchannels() != 1 or sw not in (2, 4):
                    continue
                fs = w.getframerate()
                dt, scale = ("<i2", 32768.0) if sw == 2 else ("<i4", 2147483648.0)
                x = np.frombuffer(w.readframes(w.getnframes()), dtype=dt).astype(np.float64) / scale
            p = segment_band_power(x, fs)
            if len(p) < 30 or not np.isfinite(p).all():
                continue
            segs.append(p.astype(np.float32)); offsets.append(offsets[-1] + len(p)); names.append(m)
    np.savez_compressed(out_path(t), segs=np.concatenate(segs), offsets=np.array(offsets), names=np.array(names),
                        sha256=digest, verified=verified)
    os.remove(zp)
    print(t, "clips", len(names), "segments", offsets[-1], "md5 verified" if verified else "NOT verified", flush=True)


def load(t):
    z = np.load(out_path(t))
    s, o = z["segs"].astype(float), z["offsets"]
    return [s[o[i]:o[i + 1]] for i in range(len(o) - 1)], list(z["names"])


if __name__ == "__main__":
    sums = _sums()
    for t in sys.argv[1:]:
        if not out_path(t).exists():
            convert(t, sums)
