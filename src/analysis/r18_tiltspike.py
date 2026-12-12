"""Round 18 hypothesis check (label-free): is the test tilt distribution a spike at 0 (flat channel,
in-library excerpts) plus a broad part (out-of-library excerpts), or a smooth spread (real channel)?"""
import json
import os
import sys
from dataclasses import replace

import numpy as np

from src import config as C
from src.data import io
from src.synth import minute_dataset, minute_sim

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from r17_channel import run  # noqa: E402


def summ(a):
    rms, snr = a[:, 1].astype(float), a[:, 2].astype(float)
    tilt = np.where(a[:, 0] == "vessel", a[:, 3], a[:, 4]).astype(float)
    err = np.sqrt(a[:, 5].astype(float))
    out = {}
    for lab, m in [("snr>=6", snr >= 6), ("snr>=10", snr >= 10), ("snr>=15", snr >= 15)]:
        t, e, r = tilt[m], err[m], rms[m]
        out[lab] = dict(n=int(m.sum()),
                        frac_abs_tilt_lt_0_5=round(float(np.mean(np.abs(t) < 0.5)), 3),
                        frac_abs_tilt_lt_1=round(float(np.mean(np.abs(t) < 1.0)), 3),
                        frac_abs_tilt_gt_3=round(float(np.mean(np.abs(t) > 3.0)), 3),
                        peak_rms_q=[round(float(x), 2) for x in np.percentile(r, [10, 25, 50, 75])],
                        fit_err_q=[round(float(x), 2) for x in np.percentile(e, [10, 25, 50, 75])],
                        hist_tilt=np.histogram(np.clip(t, -6, 6), bins=np.arange(-6, 6.01, 0.5))[0].tolist())
    return out


def main():
    base = minute_sim.VARIANTS["m17"]
    rep = {"test": summ(run(io.table_to_cube(io.load_test())))}
    for name, cfg in [("flat", replace(base, tilt_sd_db_per_decade=0.0, ripple_db=0.0, p_lowcut=0.0)), ("m17", base)]:
        rep[name] = summ(run(minute_dataset.generate("m17", 60, seed=C.SEED + 1818, cfg=cfg)["X"].astype(float)))
    print(json.dumps({k: {s: {kk: vv for kk, vv in v.items() if kk != "hist_tilt"} for s, v in r.items()} for k, r in rep.items()}, indent=1))
    (C.REPORTS / "tables" / "round18_tiltspike.json").write_text(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
