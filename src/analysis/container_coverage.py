"""Do test bursts come from VTUAD audio outside the strict-interval clips?

The per-type vtuad_wav_*.zip archives hold the archive-aligned containers of the
same 525 recordings, about 5x the audio of the strict cut our library uses. Each
burst's peak-minute excess is matched (offset + tilt) against the strict library
and against the containers. Released SA bursts are the control: a larger library
lowers residuals by chance, so only the excess over the control counts as evidence.
Label-free: test inputs are described, nothing is trained or tuned on them.

Run: python -m src.analysis.container_coverage <dir with vtuad_wav_*.zip>
"""
from __future__ import annotations

import argparse
import glob
import io as bio
import json
import os
import wave
import zipfile

import numpy as np

from src import config as C
from src.data import io, sa_windows
from src.models import round9_match as r9
from src.synth import vtuad_features as vf

MIN_CONTRAST_DB = 6.0
MIN_SNR_DB = 2.0
MIN_BANDS = 8
TAU_DB = 1.0
N_BURSTS = 1500


def container_library(folder):
    L, names = [], []
    for path in sorted(glob.glob(os.path.join(folder, "vtuad_wav_*.zip"))):
        with zipfile.ZipFile(path) as z:
            for m in z.namelist():
                if not m.lower().endswith(".wav"):
                    continue
                with wave.open(bio.BytesIO(z.read(m))) as w:
                    fs = w.getframerate()
                    x = np.frombuffer(w.readframes(w.getnframes()), dtype="<i2").astype(np.float64) / 32768.0
                s = vf.segment_band_power(x, fs)
                if len(s) < 30:
                    continue
                cs = np.cumsum(np.r_[np.zeros((1, 25)), s], 0)
                L.append(10 * np.log10((cs[30:] - cs[:-30]) / 30.0).astype(np.float32))
                names.append(m)
        print("read", os.path.basename(path), len(names), flush=True)
    return np.concatenate(L), names


def bursts(cube):
    out = []
    for W in cube:
        obs = np.isfinite(W).all(1)
        if obs.sum() < 8:
            continue
        P = 10 ** (W[obs] / 10)
        hb = P[:, r9.HB].sum(1)
        B = np.median(P, 0)
        if 10 * np.log10(hb.max() / B[r9.HB].sum()) < MIN_CONTRAST_DB:
            continue
        E = np.maximum(P[int(np.argmax(hb))] - B, 1e-30)
        e_db = 10 * np.log10(E)
        w = e_db - 10 * np.log10(B) >= MIN_SNR_DB
        if w.sum() >= MIN_BANDS:
            out.append((e_db, w))
    return out


def best_rms(L, e_db, w):
    D = e_db[w][None, :] - L[:, w]
    A = np.c_[np.ones(w.sum()), r9.X_LOG[w]]
    coef = np.linalg.lstsq(A, D.T, rcond=None)[0]
    return float(np.sqrt(((D - (A @ coef).T) ** 2).mean(1)).min())


def summarise(res):
    s, c = res[:, 0], res[:, 1]
    unmatched = s > TAU_DB
    return dict(n=len(res), unmatched_strict=round(float(unmatched.mean()), 3),
                rescued_of_unmatched=round(float((c[unmatched] <= TAU_DB).mean()), 3),
                median_strict=round(float(np.median(s)), 3), median_container=round(float(np.median(c)), 3),
                container_better_0p2=round(float((c < s - 0.2).mean()), 3))


def main(folder):
    Lc, names = container_library(folder)
    print("container entries", len(Lc), "recordings", len(names), flush=True)
    Ls = r9.Library().L
    rng = np.random.default_rng(C.SEED)
    bank = sa_windows.load_bank()[0]
    sets = {"test": bursts(io.table_to_cube(io.load_test())),
            "sa_control": bursts(bank[rng.choice(len(bank), 12000, replace=False)])}
    report = {"recordings": len(names)}
    for name, bl in sets.items():
        bl = [bl[i] for i in rng.permutation(len(bl))[:N_BURSTS]]
        res = np.array([[best_rms(Ls, e, w), best_rms(Lc, e, w)] for e, w in bl])
        np.save(C.ARTIFACTS / f"container_coverage_{name}.npy", res)
        report[name] = summarise(res)
        print(name, report[name], flush=True)
    (C.REPORTS / "tables" / "container_coverage.json").write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("folder")
    main(ap.parse_args().folder)
