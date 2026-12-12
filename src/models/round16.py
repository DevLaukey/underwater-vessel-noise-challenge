"""Round 16: per-event source attribution (vessel vs uncounted) from matcher v3 evidence.

Diagnosis (reports/progress_status.md, round 16): matcher v3 measures event
energy well; the error is in deciding which events are vessel passages. With
ground-truth attribution of the v3 events, a plain energy sum scores RMSE 0.055
on m11, against 0.09 for the round-14 model.

So each v3 event gets richer evidence (fit to each of the 16 VTUAD
background-class recordings, best vessel-clip fits, excess spectral shape,
neighbour-minute profile; matcher_v3._extra) and a LightGBM predicts the vessel
fraction of its excess energy. The event model is trained on separately
generated windows (new seed, ground-truth parts from minute_sim). For a window
in block (a, b) the event model excludes SA site fold a and VTUAD hull fold b,
so validation windows never see their own fold. Window features aggregate
p x energy over events and are added to the round-14 features.

Run: python -m src.models.round16 events evcv ab
     python -m src.models.round16 events_all final
"""
from __future__ import annotations

import argparse
import json

import lightgbm as lgb
import numpy as np
from joblib import Parallel, delayed

from src import config as C
from src.data import io
from src.evaluation import splits
from src.models import matcher_v3, round12, round14, zoo
from src.synth import dataset, minute_dataset

ETRAIN = {"m11": 400, "m11_alt": 400, "m13": 400, "m13_alt": 400}
ETRAIN_SEED = C.SEED + 16
_LIB = None

EVENT_NAMES = (["err", "err_v", "err_bg", "margin", "peak_rms", "e_frac", "ev_frac", "eb_frac", "snr", "n_min",
                "order", "n_events", "is_top", "rms_bg_min", "rms_bg_2nd", "rms_v_q10", "tilt_v", "tilt_bg",
                "prev_ratio", "next_ratio", "n_bands_w"]
               + [f"rms_bg_rec{i:02d}" for i in range(16)] + [f"rms_v_top{i}" for i in range(5)]
               + [f"shape_{i:02d}" for i in range(C.N_BANDS)])
WIN_NAMES = ["ev_share_soft", "ev_share_soft_all", "ev_share_hard", "ev_p_top", "ev_p_max", "ev_p_sum",
             "ev_share_soft_sq"]
EVT_PARAMS = {**zoo.LGB_BASE, "objective": "cross_entropy", "num_leaves": 31, "min_data_in_leaf": 50}


def _lib():
    global _LIB
    if _LIB is None:
        from src.models import round9_match
        _LIB = round9_match.Library()
    return _LIB


def event_rows(W, parts=None):
    """(n_events, len(EVENT_NAMES)) features, per-event energies / M, labels (or None)."""
    ev, M, _ = matcher_v3.analyse(W, _lib(), with_extra=True)
    rows, en, lab = [], [], []
    top = int(np.argmax([e["energy"] for e in ev])) if ev else -1
    for i, e in enumerate(ev):
        rb = np.sort(e["rms_bg_rec"])
        rows.append([np.sqrt(e["err"]), np.sqrt(e["err_vessel"]), np.sqrt(e["err_bg"]),
                     np.sqrt(e["err_bg"]) - np.sqrt(e["err_vessel"]), e["peak_rms"], e["energy"] / M,
                     e["energy_vessel"] / M, e["energy_bg"] / M, e["peak_snr_db"], e["n_minutes"], i, len(ev),
                     float(i == top), rb[0], rb[1], e["rms_v_q10"], e["tilt_v"], e["tilt_bg"],
                     e["prev_ratio"], e["next_ratio"], e["n_bands_w"]]
                    + list(e["rms_bg_rec"]) + list(e["rms_v_top"]) + list(e["ex_shape"]))
        en.append((e["energy"] / M, e["energy_vessel"] / M))
        if parts is not None:
            # Label: vessel fraction of the excess in the event's minutes (distractor
            # and natural-burst energy above the window's median minute count against it).
            Bp, Dp, Vp = parts
            m = e["mins"]
            burst = np.clip(Bp[m] - np.median(Bp[Bp > 0]), 0, None).sum()
            v = Vp[m].sum()
            lab.append(v / max(v + Dp[m].sum() + burst, 1e-30))
    F = np.array(rows, float).reshape(-1, len(EVENT_NAMES))
    return F, np.array(en, float).reshape(-1, 2), (np.array(lab, float) if parts is not None else None)


def _chunk(X, P):
    return [event_rows(W, None if P is None else P[i]) for i, W in enumerate(X)]


def extract(X, P=None, n_jobs=11, chunk=200):
    parts = Parallel(n_jobs=n_jobs)(delayed(_chunk)(X[i:i + chunk], None if P is None else P[i:i + chunk])
                                    for i in range(0, len(X), chunk))
    res = [r for p in parts for r in p]
    out = dict(win=np.concatenate([np.full(len(r[0]), i, int) for i, r in enumerate(res)]),
               F=np.concatenate([r[0] for r in res]), E=np.concatenate([r[1] for r in res]), n=len(X))
    if P is not None:
        out["y"] = np.concatenate([r[2] for r in res])
    return out


def _save(path, d):
    np.savez_compressed(path, **d)


def _load(path):
    z = np.load(path)
    return {k: (z[k].item() if z[k].ndim == 0 else z[k]) for k in z.files}


def etrain_cache(variant):
    path = C.INTERIM / f"evt_train_{variant}_{ETRAIN[variant]}{matcher_v3.SUFFIX}.npz"
    if not path.exists():
        d = minute_dataset.generate(variant, ETRAIN[variant], seed=ETRAIN_SEED, with_parts=True)
        e = extract(d["X"].astype(float), d["parts"].astype(float))
        e["bg_fold"], e["clip_fold"] = d["bg_fold"][e["win"]], d["clip_fold"][e["win"]]
        _save(path, e)
    return _load(path)


def window_cache(variant, per=2000):
    path = C.INTERIM / f"evt_{variant}_{per}{matcher_v3.SUFFIX}.npz"
    if not path.exists():
        d = dataset.load(variant, per)
        e = extract(d["X"].astype(float))
        e["bg_fold"], e["clip_fold"] = d["bg_fold"], d["clip_fold"]
        _save(path, e)
    return _load(path)


def test_cache():
    path = C.INTERIM / f"evt_test{matcher_v3.SUFFIX}.npz"
    if not path.exists():
        _save(path, extract(io.table_to_cube(io.load_test())))
    return _load(path)


def _etrain_all():
    T = {v: etrain_cache(v) for v in ETRAIN}
    return {k: np.concatenate([T[v][k] for v in ETRAIN]) for k in ["F", "E", "y", "bg_fold", "clip_fold"]}


def fit_event_model(T, keep):
    w = T["E"][keep, 0] + 0.02
    return lgb.train(EVT_PARAMS, lgb.Dataset(T["F"][keep], T["y"][keep], weight=w, feature_name=EVENT_NAMES), 600)


def aggregate(e, p):
    """Window features from per-event vessel fractions p."""
    W = np.zeros((e["n"], len(WIN_NAMES)))
    win, en, env = e["win"], e["E"][:, 0], e["E"][:, 1]
    np.add.at(W[:, 0], win, p * env)
    np.add.at(W[:, 1], win, p * en)
    np.add.at(W[:, 2], win, (p > 0.5) * env)
    np.maximum.at(W[:, 4], win, p)
    np.add.at(W[:, 5], win, p)
    np.add.at(W[:, 6], win, p ** 2 * env)
    top = e["F"][:, EVENT_NAMES.index("is_top")] > 0
    W[win[top], 3] = p[top]
    return W


def window_features_cv(variants):
    """Per window: event model excluding the window's (site fold, hull fold) block."""
    T = _etrain_all()
    eds = {v: window_cache(v) for v in variants}
    p = {v: np.full(len(eds[v]["win"]), np.nan) for v in variants}
    for a in range(splits.N_FOLDS):
        for b in range(splits.N_FOLDS):
            m = fit_event_model(T, (T["bg_fold"] != a) & (T["clip_fold"] != b))
            for v in variants:
                e = eds[v]
                sel = (e["bg_fold"][e["win"]] == a) & (e["clip_fold"][e["win"]] == b)
                p[v][sel] = m.predict(e["F"][sel])
        print("event models for site fold", a, "done", flush=True)
    return {v: aggregate(eds[v], p[v]) for v in variants}


def event_cv_report():
    """Held-out (site fold, hull fold) quality of the event model on the event-training sets."""
    from sklearn.metrics import roc_auc_score
    A = _etrain_all()
    pred = np.full(len(A["y"]), np.nan)
    for k in range(splits.N_FOLDS):
        m = fit_event_model(A, (A["bg_fold"] != k) & (A["clip_fold"] != k))
        va = (A["bg_fold"] == k) & (A["clip_fold"] == k)
        pred[va] = m.predict(A["F"][va])
    ok = np.isfinite(pred)
    y, w, p = A["y"][ok], A["E"][ok, 0], pred[ok]
    margin = A["F"][ok, EVENT_NAMES.index("margin")]
    lab = y > 0.5
    out = dict(n=int(ok.sum()), auc_model=roc_auc_score(lab, p), auc_margin=roc_auc_score(lab, margin),
               wauc_model=roc_auc_score(lab, p, sample_weight=w), wauc_margin=roc_auc_score(lab, margin, sample_weight=w),
               wrmse_frac=float(np.sqrt(np.average((p - y) ** 2, weights=w))))
    out = {k: round(float(v), 4) for k, v in out.items()}
    print(out, flush=True)
    (C.REPORTS / "tables" / "round16_event_cv.json").write_text(json.dumps(out, indent=1))
    return out


def install(variants):
    """round12.load also returns the round-16 window features; fs 'r11+v3+ev' appends them."""
    round14.install()
    WF = window_features_cv(list(variants))
    base_load, base_assemble = round12.load, round12.assemble

    def load(variant, per=None):
        keep, F, names, MF, D, dn = base_load(variant, per)
        return keep, F, names, MF, (D, WF[variant]), dn

    def assemble(F, names, MF, D, dn, fs):
        D0, EV = D
        X, n = base_assemble(F, names, MF, D0, dn, "r11+v3")
        if fs == "r11+v3+ev":
            X, n = np.c_[X, EV], n + WIN_NAMES
        return X, n
    round12.load, round12.assemble = load, assemble


def final():
    """Train on all four constructions (fold-excluded event features), predict test."""
    import pandas as pd
    from src.features import acoustic, decompose
    from src.inference import submission
    from src.models import round11
    install(round14.SETS_ALL)
    data = {v: round12.load(v, round14.SETS_ALL[v]) for v in round14.SETS_ALL}
    mats = {v: round12.assemble(*data[v][1:], "r11+v3+ev") for v in round14.SETS_ALL}
    names = mats["m11"][1]
    X = np.concatenate([mats[v][0] for v in round14.SETS_ALL])
    y = np.concatenate([data[v][0]["y"] for v in round14.SETS_ALL])
    pres = np.concatenate([data[v][0]["present"] for v in round14.SETS_ALL])
    reg = zoo.LGBMRegressor("cross_entropy").fit(X, y, None, names)
    clf = lgb.train({**zoo.LGB_BASE, "objective": "binary"}, lgb.Dataset(X, pres.astype(float)), 800)
    T = _etrain_all()
    em = fit_event_model(T, np.ones(len(T["y"]), bool))
    out_dir = C.ARTIFACTS / "round16"
    out_dir.mkdir(parents=True, exist_ok=True)
    reg.b.save_model(str(out_dir / "share_lgb.txt")); clf.save_model(str(out_dir / "presence_lgb.txt"))
    em.save_model(str(out_dir / "event_lgb.txt"))
    (out_dir / "config.json").write_text(json.dumps({"feature_names": names, "train": list(round14.SETS_ALL)}, indent=1))
    t = io.load_test(); Xt = io.table_to_cube(t)
    Fa, an = acoustic.compute(Xt); MFt = round11.test_match_features()
    Dt, dn = decompose.compute(Xt, MFt, round11.MATCH_NAMES)
    et = test_cache()
    EVt = aggregate(et, em.predict(et["F"]))
    Ft, tn = round12.assemble(Fa, an, MFt, ((Dt, round14.v3_test()), EVt), dn, "r11+v3+ev")
    assert tn == names
    share, score = np.clip(reg.b.predict(Ft), 0, 1), np.clip(clf.predict(Ft), 0, 1)
    out = C.SUBMISSIONS / "submission_round16.csv"
    checks = submission.write(submission.build(t[C.ID_COL], share, score), out, out.with_suffix(".validation.json"))
    prev = pd.read_csv(C.SUBMISSIONS / "submission_round14.csv").set_index("ID").loc[t[C.ID_COL], C.TARGET].to_numpy()
    print("written", out, checks.get("all_passed"), "mean", round(float(share.mean()), 3),
          "corr r14", round(float(np.corrcoef(share, prev)[0, 1]), 3), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("steps", nargs="+", choices=["events", "evcv", "ab", "events_all", "final"])
    a = ap.parse_args()
    for s in a.steps:
        if s == "events":
            for v in ETRAIN:
                etrain_cache(v); print("etrain ready", v, flush=True)
            test_cache(); print("test ready", flush=True)
            for v in round14.SETS_AB:
                window_cache(v); print("window events ready", v, flush=True)
        elif s == "evcv":
            event_cv_report()
        elif s == "ab":
            install(round14.SETS_AB)
            piv = round12.cross_validate(("r11+v3", "r11+v3+ev"), round14.SETS_AB, list(round14.SETS_AB), "round16_ab")
            print(piv.round(4).to_string(), flush=True)
        elif s == "events_all":
            for v in ("m11_alt", "m13_alt"):
                window_cache(v); print("window events ready", v, flush=True)
        else:
            final()
