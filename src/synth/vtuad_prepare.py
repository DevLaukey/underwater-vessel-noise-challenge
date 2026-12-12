"""Verify, reassemble and extract the VTUAD strict-interval archives, and build
the strict-clip -> registry mapping (clip_registry_strict.csv).

Prerequisite: sh data/external/vtuad/download.sh
Run: python -m src.synth.vtuad_prepare
"""
from __future__ import annotations

import re
import wave
import zipfile

import pandas as pd

from src import config as C
from src.synth.vtuad_features import WAV_ROOT, sha256

VESSEL_ZIP_SHA = "96564721a917d8b4dd161fdb90c66db917136786e6f4680028be6c6e03cf8ac6"


def _ledger():
    out = {}
    for line in (C.VTUAD_RAW / "SHA256SUMS.txt").read_text().splitlines():
        if line.strip():
            d, n = line.split()
            out[n.lstrip("*")] = d
    return out


def reassemble_and_extract():
    raw, led = C.VTUAD_RAW, _ledger()
    vz = raw / "vtuad_strict_wav_vessel.zip"
    if not WAV_ROOT.exists():
        if not vz.exists():
            parts = [raw / f"vtuad_strict_wav_vessel.zip.part0{i}" for i in (1, 2, 3)]
            for p in parts:
                assert sha256(p) == led[p.name], f"checksum mismatch {p.name}"
            with open(vz, "wb") as out:
                for p in parts:
                    out.write(p.read_bytes())
        assert sha256(vz) == VESSEL_ZIP_SHA, "reassembled vessel archive checksum mismatch"
        bz = raw / "vtuad_strict_wav_background.zip"
        assert sha256(bz) == led[bz.name]
        for z in (vz, bz):
            with zipfile.ZipFile(z) as f:
                bad = [n for n in f.namelist() if n.startswith("/") or ".." in n]
                assert not bad, bad
                f.extractall(C.VTUAD_DIR / "wav")


def build_registry():
    reg = pd.read_csv(C.VTUAD_RAW / "registry_anonymized.csv")
    st = pd.read_csv(C.VTUAD_RAW / "clip_acoustic_stats.csv")
    reg = reg.merge(st[["clip_uid", "span_sec", "wrap_around", "split"]], on="clip_uid", how="left")
    reg["kind"] = reg["path"].str.split("/").str[1]
    reg["idx"] = reg["path"].str.extract(r"(\d+)\.wav")[0].astype(int)
    rows = []
    for p in WAV_ROOT.glob("*/*.wav"):
        with wave.open(str(p)) as w:
            rows.append((p.parent.name, int(re.findall(r"(\d+)\.wav", p.name)[0]), w.getnframes() / w.getframerate()))
    s = pd.DataFrame(rows, columns=["kind", "idx", "dur"])
    m = reg.merge(s, on=["kind", "idx"], how="outer", validate="one_to_one", indicator=True)
    assert (m["_merge"] == "both").all(), "strict clips and registry rows do not correspond 1:1"
    # Strict clips are re-cuts to the AIS interval: duration must equal span_sec.
    assert ((m["dur"] - m["span_sec"]).abs() <= 2).all(), "duration/span mismatch -> mapping not verified"
    m.drop(columns="_merge").to_csv(C.VTUAD_DIR / "clip_registry_strict.csv", index=False)
    print(m.groupby("kind").size().to_dict(), "mapping verified")


if __name__ == "__main__":
    reassemble_and_extract()
    build_registry()
