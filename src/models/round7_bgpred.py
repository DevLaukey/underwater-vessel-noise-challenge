"""Round 7: background prediction from real South African windows only.

The target is added / mixture energy = 1 - background / mixture energy. So an
estimate of the window's background energy gives the share directly. The
background model is trained on real SA windows with no simulated addition:
for each band, the K quietest observed minutes predict the band's mean energy
over all observed minutes. An addition only raises levels, so when it covers
at most 15 - K minutes the quiet minutes still describe the background. No
assumption about addition loudness, length or spectrum enters the estimate.

Evaluation: one model per SA site fold, trained on the other folds' bank
windows and scored on constructed windows whose backgrounds come from the
held-out fold. Constructed labels are used only for scoring.

Run: python -m src.models.round7_bgpred eval   (fold models, scores on constructed sets)
     python -m src.models.round7_bgpred final  (all-fold model -> artifacts/round7/)
"""
from __future__ import annotations

import argparse
import json

import lightgbm as lgb
import numpy as np
import pandas as pd

from src import config as C
from src.data import sa_windows
from src.evaluation import metrics, splits
from src.synth import dataset

OUT = C.ARTIFACTS / "round7"
K = 8
EVAL_SETS = ["m3_base_6000", "eval_default", "eval_low_snr", "eval_high_snr", "eval_p30", "eval_p90",
             "eval_strong_channel", "eval_envelope_only", "eval_eval_whole_clip", "eval_eval_hms",
             "eval_eval_bgshift", "eval_eval_bgshift_strongchan"]
PARAMS = dict(objective="l2", learning_rate=0.05, num_leaves=63, min_data_in_leaf=200,
              feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0,
              verbose=-1, seed=C.SEED, deterministic=True, num_threads=0)
N_ROUNDS = 600


def band_features(X, k=K):
    """(n, 15, 25) dB with NaN minutes -> per (window, band) rows.

    Returns F (n*25, f), L1 (n, 25) quietest level per band, n_obs (n,).
    """
    n = len(X)
    S = np.sort(X, axis=1)                        # NaN minutes sort last
    n_obs = np.isfinite(X[:, :, 0]).sum(1)
    low = S[:, :k, :]                             # (n, k, 25)
    L1 = low[:, 0, :]
    rel = low[:, 1:, :] - L1[:, None, :]          # (n, k-1, 25)
    cross = L1[:, None, :] - L1[:, :, None]       # (n, 25 own, 25 other)
    broad_rel = rel.mean(2)                       # (n, k-1)
    band = np.broadcast_to(np.arange(C.N_BANDS), (n, C.N_BANDS))
    F = np.concatenate([
        band[..., None].astype(float),
        L1[..., None],
        np.transpose(rel, (0, 2, 1)),
        cross,
        np.broadcast_to(broad_rel[:, None, :], (n, C.N_BANDS, k - 1)),
        np.broadcast_to(n_obs[:, None, None].astype(float), (n, C.N_BANDS, 1)),
    ], axis=2)
    return F.reshape(n * C.N_BANDS, -1), L1, n_obs


def band_mean_db(X):
    """Energy-mean level per band over observed minutes, (n, 25)."""
    with np.errstate(invalid="ignore"):
        return 10 * np.log10(np.nanmean(10 ** (X / 10), axis=1))


def fit(Xbg):
    F, L1, _ = band_features(Xbg)
    y = (band_mean_db(Xbg) - L1).reshape(-1)
    return lgb.train(PARAMS, lgb.Dataset(F, y, free_raw_data=True), N_ROUNDS)


def predict_share(model, X):
    F, L1, n_obs = band_features(X)
    bdb = model.predict(F).reshape(len(X), C.N_BANDS) + L1
    B = (10 ** (bdb / 10)).sum(1) * n_obs
    M = np.nansum(10 ** (X / 10), axis=(1, 2))
    return np.clip(1 - B / M, 0, 1)


def _bank():
    bg, meta = sa_windows.load_bank()
    return bg, splits.site_fold(meta["site_id"])


def _load_eval(name):
    z = np.load(C.INTERIM / f"synth_{name}.npz")
    d = {k: z[k] for k in ["X", "y", "present", "bg_fold", "clip_fold"]}
    if name.startswith("m3_"):                    # block-structured set: keep held-out diagonal
        keep = d["bg_fold"] == d["clip_fold"]
        d = {k: v[keep] for k, v in d.items()}
    return d


def evaluate():
    bg, fold = _bank()
    OUT.mkdir(parents=True, exist_ok=True)
    models = {}
    for k in range(splits.N_FOLDS):
        models[k] = fit(bg[fold != k])
        models[k].save_model(str(OUT / f"bgpred_fold{k}.txt"))
        print("fold model", k, "trained on", int((fold != k).sum()), "windows", flush=True)
    rows = []
    for name in EVAL_SETS:
        path = C.INTERIM / f"synth_{name}.npz"
        if not path.exists():
            print("skip", name); continue
        d = _load_eval(name)
        p = np.empty(len(d["y"]))
        for k in range(splits.N_FOLDS):
            m = d["bg_fold"] == k
            if m.any():
                p[m] = predict_share(models[k], d["X"][m])
        rep = metrics.regression_report(d["y"], p)
        rep.update(set=name, auc=metrics.auc(d["present"], p), mean_y=float(d["y"].mean()),
                   mean_p=float(p.mean()), corr=float(np.corrcoef(d["y"], p)[0, 1]))
        rows.append(rep)
        np.save(OUT / f"pred_{name}.npy", p)
        print(f"{name:28s} rmse {rep['rmse']:.4f} bias {rep['bias']:+.3f} corr {rep['corr']:.3f} "
              f"auc {rep['auc']:.3f}", flush=True)
    tab = pd.DataFrame(rows)
    tab.to_csv(C.REPORTS / "tables" / "round7_bgpred_suite.csv", index=False)
    return tab


def final():
    bg, _ = _bank()
    OUT.mkdir(parents=True, exist_ok=True)
    m = fit(bg)
    m.save_model(str(OUT / "bgpred_all.txt"))
    (OUT / "config.json").write_text(json.dumps({"K": K, "params": PARAMS, "rounds": N_ROUNDS}, indent=2))
    return m


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("steps", nargs="+", choices=["eval", "final"])
    for s in ap.parse_args().steps:
        {"eval": evaluate, "final": final}[s]()
