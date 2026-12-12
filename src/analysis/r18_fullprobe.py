"""Round 18 probe (label-free): do test events fit untrimmed-archive audio better than our strict library?

For each test window's strongest event (v3 detection rules: peak minute k, excess E over the
background, bands >= 2 dB above it), fit offset + tilt in dB against every one-minute library entry
(2 s steps) and record the best rms for (a) the strict library and (b) the clips from the
untrimmed archives converted by src.synth.vtuad_full. Archive clips whose strict counterpart is
already in the library add only their extra audio.
"""
import json
import sys

import numpy as np

from src import config as C
from src.data import io
from src.models import matcher_v3 as v3
from src.models import round9_match
from src.synth import vtuad_full

X_LOG = round9_match.X_LOG


def minute_entries(seg):
    cs = np.cumsum(np.r_[np.zeros((1, seg.shape[1])), seg], 0)
    return 10 * np.log10(np.maximum((cs[30:] - cs[:-30]) / 30.0, 1e-30))


def best_rms(L, e_db, w):
    D = e_db[w][None, :] - L[:, w]
    A = np.c_[np.ones(w.sum()), X_LOG[w]]
    coef, *_ = np.linalg.lstsq(A, D.T, rcond=None)
    rms = np.sqrt(((D - (A @ coef).T) ** 2).mean(1))
    j = int(np.argmin(rms))
    return float(rms[j]), j, float(coef[1, j])


def peak_event(W):
    obs = np.isfinite(W).all(1)
    R = np.where(obs[:, None], 10 ** (np.nan_to_num(W) / 10), 0.0)
    B = v3._background(R, obs, np.zeros(C.N_MINUTES, bool))
    hb = np.where(obs, R[:, v3.HB].sum(1), -1.0)
    k = int(np.argmax(hb))
    E = np.maximum(R[k] - B, 1e-30)
    w = v3._db(E) - v3._db(B) >= v3.MIN_SNR_DB
    snr = float(v3._db(E[w].sum()) - v3._db(B[w].sum())) if w.any() else -99.0
    return v3._db(E), w, snr


def main(types):
    lib = round9_match.Library()
    extra, src = [], []
    for t in types:
        segs, names = vtuad_full.load(t)
        for s, n in zip(segs, names):
            idx = int(n.split(".")[0])
            m = lib.cmeta[(lib.cmeta["kind"] == "vessel") & (lib.cmeta["idx"] == idx)]
            start = len(lib.clips[m.index[0]]) - 29 if len(m) else 0     # skip minutes already in the library
            L = minute_entries(s)[max(start, 0):]
            extra.append(L); src.append(np.full(len(L), f"{t}/{n}", dtype=object))
    Lx = np.concatenate(extra); srcx = np.concatenate(src)
    print("strict entries", len(lib.L), "new entries", len(Lx), flush=True)
    X = io.table_to_cube(io.load_test())
    rows = []
    for W in X:
        e_db, w, snr = peak_event(W)
        if w.sum() < v3.MIN_BANDS or snr < 10:
            continue
        r_s, _, _ = best_rms(lib.L, e_db, w)
        r_x, jx, tilt_x = best_rms(Lx, e_db, w)
        rows.append((snr, r_s, r_x, srcx[jx], tilt_x))
    a = np.array([r[:3] for r in rows], float)
    better = [(round(r[0], 1), round(r[1], 2), round(r[2], 2), r[3], round(r[4], 2)) for r in rows if r[2] < 0.6 * r[1]]
    rep = dict(types=types, n_events=len(rows), new_entries=int(len(Lx)),
               strict_rms_q=[round(float(x), 3) for x in np.percentile(a[:, 1], [5, 10, 25, 50])],
               combined_rms_q=[round(float(x), 3) for x in np.percentile(np.minimum(a[:, 1], a[:, 2]), [5, 10, 25, 50])],
               n_new_better_by_40pct=len(better), n_new_lt_0_2=int((a[:, 2] < 0.2).sum()),
               n_strict_lt_0_2=int((a[:, 1] < 0.2).sum()), examples=better[:25])
    print(json.dumps(rep, indent=1, default=str))
    (C.REPORTS / "tables" / "round18_fullprobe.json").write_text(json.dumps(rep, indent=1, default=str))


if __name__ == "__main__":
    main(sys.argv[1:])
