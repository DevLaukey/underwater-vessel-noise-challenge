"""Fetch HearMyShip vessel records and convert their spectra to our 25 bands.

HearMyShip (https://hearmyship.fer.hr/; Shipton et al., Sci. Data 2025,
doi:10.1038/s41597-025-04584-x; raw data doi:10.57760/sciencedb.13099) is named
in the SA README as a source to obtain from its provider. Each record carries a
one-third-octave source-level spectrum (31.5 Hz - 20 kHz) at CPA for one small
vessel transit in the Sibenik channel, Croatia. The paper's transmission loss is
frequency independent, so the spectral SHAPE equals the received shape; only the
shape is used here (absolute level is discarded, as for VTUAD).

The 20 s CPA wav clips are too short to supply passage time trajectories, so we
use the spectra only, as colour templates (see simulator.recolour).

Run: python -m src.synth.hms_prepare
"""
from __future__ import annotations

import hashlib
import json
import time
import urllib.request

import numpy as np
import pandas as pd

from src import config as C

HMS_DIR = C.ROOT / "data" / "external" / "hearmyship"
API = "https://hearmyship.fer.hr/api/vessels?page={}"
SPECTRA_PATH = C.INTERIM / "hms_spectra.npz"
# HearMyShip nominal third-octave keys, aligned with C.BAND_CENTRES_HZ.
NOMINAL_KEYS = ["31.5", "40", "50", "63", "80", "100", "125", "160", "200", "250", "315", "400", "500", "630",
                "800", "1000", "1250", "1600", "2000", "2500", "3150", "4000", "5000", "6300", "8000"]
ATTRIBUTION = (
    "The data from Hear My Ship was kindly shared by the UWIN-LABUST Project, an European Union's Horizon 2020 "
    "Research and Innovation (grant #101086340). UWIN-LABUST is supported by the Underwater Acoustic and Navigation "
    "Laboratory (ANL), Hatter Dep. of Marine Technologies, University of Haifa, Israel, and by the Laboratory for "
    "Underwater Systems and Technologies (LABUST), Faculty of Electrical Engineering and Computing, University of "
    "Zagreb, Croatia."
)


def _get(url):
    req = urllib.request.Request(url, headers={"User-Agent": "vessel-noise-research/1.0"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return r.read()


def fetch(pause_s=1.0):
    raw = HMS_DIR / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    first = json.loads(_get(API.format(1)))
    n_pages = int(first["totalPages"])
    sums = []
    for p in range(1, n_pages + 1):
        path = raw / f"vessels_page{p:03d}.json"
        if not path.exists():
            path.write_bytes(_get(API.format(p)))
            time.sleep(pause_s)
        sums.append(f"{hashlib.sha256(path.read_bytes()).hexdigest()}  {path.name}")
    (raw / "SHA256SUMS.txt").write_text("\n".join(sums) + "\n")
    (HMS_DIR / "ATTRIBUTION.txt").write_text(ATTRIBUTION + "\n")
    return n_pages


def build():
    rows, spec = {}, {}
    for path in sorted((HMS_DIR / "raw").glob("vessels_page*.json")):
        for v in json.loads(path.read_text(encoding="utf8"))["vessels"]:
            rows[v["id"]] = {k: v[k] for k in ["id", "category", "subcategory", "speed", "length", "pressure", "time"]}
            spec[v["id"]] = v["thirdOctaveData"] or {}
    ids = sorted(rows)
    # Nominal third-octave labels map 1:1 onto our decidecade bands (31.5 .. 8000 Hz).
    L = np.array([[spec[i].get(k, np.nan) for k in NOMINAL_KEYS] for i in ids], dtype=float)
    ok = np.isfinite(L).all(1)
    shape_db = L[ok] - 10 * np.log10((10 ** (L[ok] / 10)).sum(1, keepdims=True))
    meta = pd.DataFrame([rows[i] for i in ids])[ok].reset_index(drop=True)
    np.savez_compressed(SPECTRA_PATH, shape_db=shape_db, ids=meta["id"].to_numpy())
    meta.to_csv(SPECTRA_PATH.with_suffix(".meta.csv"), index=False)
    return meta, int((~ok).sum())


def load_spectra():
    """(n_vessels, 25) linear band-power shapes summing to 1, and metadata."""
    z = np.load(SPECTRA_PATH)
    return 10 ** (z["shape_db"] / 10), pd.read_csv(SPECTRA_PATH.with_suffix(".meta.csv"))


if __name__ == "__main__":
    print("pages", fetch())
    meta, dropped = build()
    print(len(meta), "vessels with complete 25-band spectra;", dropped, "dropped")
    print(meta["category"].value_counts().to_dict())
