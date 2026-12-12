"""Round 17: label-free channel check. Fitted spectral tilt of well-matched loud events, test vs sims."""
import json
from dataclasses import replace

import numpy as np
from joblib import Parallel, delayed

from src import config as C
from src.data import io
from src.models import matcher_v3
from src.synth import minute_dataset, minute_sim

_LIB = None


def chunk(X):
    global _LIB
    if _LIB is None:
        from src.models import round9_match
        _LIB = round9_match.Library()
    out = []
    for W in X:
        ev, _, _ = matcher_v3.analyse(W, _LIB, with_extra=True)
        for e in ev:
            out.append((e["kind"], e["peak_rms"], e["peak_snr_db"], e["tilt_v"], e["tilt_bg"], e["err"]))
    return out


def run(X):
    p = Parallel(n_jobs=11)(delayed(chunk)(X[i:i + 100]) for i in range(0, len(X), 100))
    return np.array([r for q in p for r in q], dtype=object)


def main():
    sets = {"test": run(io.table_to_cube(io.load_test()))}
    base = minute_sim.VARIANTS["m17"]
    for name, cfg in [("m17_channel", base),
                      ("m17_flat", replace(base, tilt_sd_db_per_decade=0.0, ripple_db=0.0, p_lowcut=0.0))]:
        sets[name] = run(minute_dataset.generate("m17", 60, seed=C.SEED + 1777, cfg=cfg)["X"].astype(float))
    rep = {}
    for name, a in sets.items():
        kind, rms, snr = a[:, 0], a[:, 1].astype(float), a[:, 2].astype(float)
        tilt = np.where(kind == "vessel", a[:, 3], a[:, 4]).astype(float)
        err = a[:, 5].astype(float)
        r = {}
        for lab, m in [("all", np.ones(len(a), bool)), ("rms<=1,snr>=6", (rms <= 1.0) & (snr >= 6)),
                       ("rms<=0.8,snr>=10", (rms <= 0.8) & (snr >= 10))]:
            t = tilt[m]
            r[lab] = dict(n=int(m.sum()), tilt_sd=round(float(np.std(t)), 2), tilt_mad=round(float(1.4826 * np.median(np.abs(t - np.median(t)))), 2),
                          tilt_med=round(float(np.median(t)), 2), q10_q90=[round(float(x), 2) for x in np.percentile(t, [10, 90])],
                          fit_err_med=round(float(np.median(np.sqrt(err[m]))), 3))
        rep[name] = r
    print(json.dumps(rep, indent=1))
    (C.REPORTS / "tables" / "round17_channel.json").write_text(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
