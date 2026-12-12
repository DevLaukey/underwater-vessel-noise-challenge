"""Convert VTUAD strict-interval WAV clips to decidecade band mean-square values.

Follows the organisers' reference conversion in maritime_starter_notebook.ipynb:
non-overlapping 2 s segments, mean removed, one-sided Hann periodogram, PSD
integrated over each base-10 decidecade band (centre/10^0.05 .. centre*10^0.05).
We keep the 2 s segment resolution (the notebook averages 30 segments per
minute) so that passage time trajectories can be stretched/shifted before the
minute aggregation.

Units: uncalibrated digital full-scale^2 (no hydrophone calibration). Absolute
gain is therefore arbitrary, as in the organisers' adaptation ("absolute digital
gain was discarded").

Run: python -m src.synth.vtuad_features   (needs data/external/vtuad/wav)
"""
from __future__ import annotations

import hashlib
import wave

import numpy as np
import pandas as pd
from scipy.signal import periodogram

from src import config as C

WAV_ROOT = C.VTUAD_DIR / "wav" / "strict_interval_wav" / "inclusion_4000_exclusion_6000"
SEGMENTS_PATH = C.INTERIM / "vtuad_segments_2s.npz"
SEG_SECONDS = 2


def read_wav(path):
    with wave.open(str(path)) as w:
        if w.getnchannels() != 1 or w.getsampwidth() != 2:
            raise ValueError(f"{path}: expected mono 16-bit")
        fs = w.getframerate()
        x = np.frombuffer(w.readframes(w.getnframes()), dtype="<i2").astype(np.float64) / 32768.0
    return x, fs


def segment_band_power(samples, fs, seg_seconds=SEG_SECONDS):
    """(n_segments, 25) band mean-square, the notebook method before minute averaging."""
    seg = int(seg_seconds * fs)
    n = samples.size // seg
    segs = samples[: n * seg].reshape(n, seg)
    f, psd = periodogram(segs, fs=fs, window="hann", detrend="constant",
                         return_onesided=True, scaling="density", axis=1)
    df = f[1] - f[0]
    out = np.full((n, C.N_BANDS), np.nan)
    for b, centre in enumerate(C.BAND_CENTRES_HZ):
        lo, hi = centre / 10 ** 0.05, centre * 10 ** 0.05
        bins = (f >= lo) & (f < hi)
        if hi <= fs / 2 and bins.any():
            out[:, b] = psd[:, bins].sum(axis=1) * df
    return out


def minute_band_power(samples, fs):
    """Exact notebook function output: complete minutes only, shape (minutes, 25)."""
    p = segment_band_power(samples, fs)
    m = p.shape[0] // 30
    return p[: m * 30].reshape(m, 30, C.N_BANDS).mean(axis=1)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def build():
    reg = pd.read_csv(C.VTUAD_DIR / "clip_registry_strict.csv")
    ledger = {}
    for line in (C.VTUAD_RAW / "strict_interval_wav_SHA256SUMS.txt").read_text().splitlines():
        digest, rel = line.split()
        ledger[rel.split("inclusion_4000_exclusion_6000/")[1]] = digest
    powers, offsets, rows = [], [0], []
    for r in reg.sort_values(["kind", "idx"]).itertuples():
        rel = f"{r.kind}/{r.idx}.wav"
        path = WAV_ROOT / rel
        if sha256(path) != ledger[rel]:
            raise ValueError(f"Checksum mismatch for {rel}")
        x, fs = read_wav(path)
        p = segment_band_power(x, fs)
        powers.append(p.astype(np.float64))
        offsets.append(offsets[-1] + len(p))
        rows.append({"clip_uid": r.clip_uid, "kind": r.kind, "idx": r.idx, "label": r.label,
                     "hull_id": r.hull_id, "vtuad_split": r.split, "fs": fs,
                     "n_segments": len(p), "duration_s": x.size / fs, "length_m": r.length})
    meta = pd.DataFrame(rows)
    SEGMENTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(SEGMENTS_PATH, power=np.concatenate(powers), offsets=np.array(offsets))
    meta.to_csv(SEGMENTS_PATH.with_suffix(".meta.csv"), index=False)
    return meta


def load_segments():
    z = np.load(SEGMENTS_PATH)
    meta = pd.read_csv(SEGMENTS_PATH.with_suffix(".meta.csv"))
    power, off = z["power"], z["offsets"]
    clips = [power[off[i]:off[i + 1]] for i in range(len(meta))]
    return clips, meta


if __name__ == "__main__":
    meta = build()
    print(meta.groupby("kind")[["n_segments", "duration_s"]].describe().T)
