"""Round 17 diagnostic. Sim parts use ground truth; test parts are label-free event statistics."""
import itertools
import json

import numpy as np
from joblib import Parallel, delayed

from src import config as C
from src.data import io
from src.models import matcher_v3
from src.synth import dataset

_LIB = None


def lib():
    global _LIB
    if _LIB is None:
        from src.models import round9_match
        _LIB = round9_match.Library()
    return _LIB


def chunk(X):
    out = []
    for W in X:
        ev, M, res = matcher_v3.analyse(W, lib())
        out.append(([{k: e[k] for k in ["clip", "clip_vessel", "kind", "err", "err_vessel", "err_bg", "peak_rms", "energy",
                                        "energy_vessel", "minute", "peak_snr_db"]} for e in ev], M, res))
    return out


def run(X, n=11, size=100):
    parts = Parallel(n_jobs=n)(delayed(chunk)(X[i:i + size]) for i in range(0, len(X), size))
    return [r for p in parts for r in p]


def pair_stats(res, thr=1.2):
    """Among windows with 2+ well-fitted events of one kind: how often does the best clip repeat?"""
    out = {}
    for kind in ["vessel", "background"]:
        n = same = 0
        for ev, _, _ in res:
            g = [e for e in ev if e["kind"] == kind and e["peak_rms"] <= thr]
            if len(g) >= 2:
                n += 1
                same += any(a["clip"] == b["clip"] for a, b in itertools.combinations(g, 2))
        out[kind] = dict(windows=n, same_clip=round(same / max(n, 1), 3))
    mixed = sum(any(e["kind"] == "vessel" and e["peak_rms"] <= thr for e in ev) and
                any(e["kind"] == "background" and e["peak_rms"] <= thr for e in ev) for ev, _, _ in res)
    out["windows_with_both_kinds"] = int(mixed)
    out["n_windows"] = len(res)
    out["events_per_window"] = round(float(np.mean([len(r[0]) for r in res])), 3)
    return out


def main():
    rep = {}
    rep["test_pairs"] = pair_stats(run(io.table_to_cube(io.load_test())))
    for v in ["m11", "m13"]:
        d = dataset.load(v, 2000)
        oof = np.load(C.ARTIFACTS / "round12" / f"oof_round16_ab_r11pv3pev_{v}.npy")
        y = d["y"]
        ok = np.flatnonzero(np.isfinite(oof))

        # D1: where the squared error sits, by whether v3 found any event (cached).
        e = np.load(C.INTERIM / f"evt_{v}_2000.npz")
        nev = np.bincount(e["win"], minlength=len(y))
        se = (oof - y) ** 2
        tab = {}
        for name, mask in [("no_v3_event", nev == 0), ("1_event", nev == 1), ("2+_events", nev >= 2)]:
            m = mask & np.isfinite(oof)
            tab[name] = dict(n=int(m.sum()), sse_share=round(float(se[m].sum() / se[ok].sum()), 3),
                             rmse=round(float(np.sqrt(se[m].mean())), 4), mean_y=round(float(y[m].mean()), 3),
                             frac_y_pos=round(float((y[m] > 0).mean()), 3))
        rep[f"{v}_by_events"] = tab
        edges = [(0, 1e-9), (1e-9, .1), (.1, .3), (.3, .6), (.6, 1.01)]
        rep[f"{v}_sse_by_y"] = {f"{a:g}-{b:g}": round(float(se[(y >= a) & (y < b) & np.isfinite(oof)].sum() / se[ok].sum()), 3)
                                for a, b in edges}

        # D2: oracle identity on a sample: sum fitted energy of events whose vessel fit is the true clip.
        rng = np.random.default_rng(17)
        s = rng.choice(ok, 3000, replace=False)
        res = run(d["X"][s].astype(float))
        rep[f"{v}_pairs"] = pair_stats(res)
        ys, cl, pres = y[s], d["clip"][s], d["present"][s]
        est = np.zeros(len(s)); hit = np.zeros(len(s), bool)
        for i, (ev, M, _) in enumerate(res):
            for x in ev:
                if pres[i] and x["clip_vessel"] == cl[i]:
                    est[i] += x["energy_vessel"] / M; hit[i] = True
        o = oof[s]
        rows = {}
        for a, b in edges:
            m = (ys >= a) & (ys < b)
            rows[f"{a:g}-{b:g}"] = dict(n=int(m.sum()), recall_true_clip=round(float(hit[m].mean()), 3),
                                        oof_rmse=round(float(np.sqrt(np.mean((o[m] - ys[m]) ** 2))), 4),
                                        oracle_rmse=round(float(np.sqrt(np.mean((est[m] - ys[m]) ** 2))), 4),
                                        oracle_rmse_if_hit=round(float(np.sqrt(np.mean((est[m & hit] - ys[m & hit]) ** 2))), 4) if (m & hit).any() else None)
        rep[f"{v}_oracle"] = dict(oof_rmse=round(float(np.sqrt(np.mean((o - ys) ** 2))), 4),
                                  oracle_rmse=round(float(np.sqrt(np.mean((est - ys) ** 2))), 4), by_y=rows)
    print(json.dumps(rep, indent=1))
    (C.REPORTS / "tables" / "round17_diag.json").write_text(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
