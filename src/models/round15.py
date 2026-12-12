"""Round 15: learner, blend and data-volume A/B on the round-14 features.

Same data and grouped folds as the round-14 A/B (train m11 + m13, SA site fold
AND VTUAD hull fold held out, validated on each). Blends use fixed equal
weights, not fitted. Test inputs and leaderboard scores play no part here.

Run: python -m src.models.round15 cv
"""
from __future__ import annotations

import argparse
import time

import lightgbm as lgb
import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.preprocessing import QuantileTransformer

from src import config as C
from src.evaluation import metrics, splits
from src.models import round12, round14, zoo

OUT = C.ARTIFACTS / "round15"
FS = "r11+v3"
SEED = 20261017


def fit_lgb(Xtr, ytr, Xva, objective="cross_entropy", rounds=800, frac=1.0, **kw):
    if frac < 1:
        keep = np.random.default_rng(SEED).random(len(ytr)) < frac
        Xtr, ytr = Xtr[keep], ytr[keep]
    params = {**zoo.LGB_BASE, "objective": objective, **kw}
    return np.clip(lgb.train(params, lgb.Dataset(Xtr, ytr), rounds).predict(Xva), 0, 1)


def fit_et(Xtr, ytr, Xva):
    med = np.nanmedian(Xtr, 0)
    fill = lambda X: np.where(np.isfinite(X), X, med)
    m = ExtraTreesRegressor(400, min_samples_leaf=3, max_features=0.33, n_jobs=-1, random_state=SEED)
    return np.clip(m.fit(fill(Xtr), ytr).predict(fill(Xva)), 0, 1)


def fit_mlp(Xtr, ytr, Xva, epochs=40, batch=512, width=512):
    med = np.nanmedian(Xtr, 0)
    fill = lambda X: np.where(np.isfinite(X), X, med)
    q = QuantileTransformer(output_distribution="normal", subsample=20000, random_state=SEED).fit(fill(Xtr))
    A, B = (torch.tensor(q.transform(fill(x)), dtype=torch.float32) for x in (Xtr, Xva))
    t = torch.tensor(ytr, dtype=torch.float32)
    torch.manual_seed(SEED)
    net = torch.nn.Sequential(torch.nn.Linear(A.shape[1], width), torch.nn.GELU(), torch.nn.Dropout(0.2),
                              torch.nn.Linear(width, width), torch.nn.GELU(), torch.nn.Dropout(0.2),
                              torch.nn.Linear(width, width // 2), torch.nn.GELU(), torch.nn.Linear(width // 2, 1))
    opt = torch.optim.AdamW(net.parameters(), 2e-3, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 4e-3, total_steps=epochs * (len(A) // batch + 1))
    for _ in range(epochs):
        net.train()
        for i in torch.randperm(len(A)).split(batch):
            opt.zero_grad()
            torch.nn.functional.binary_cross_entropy_with_logits(net(A[i])[:, 0], t[i]).backward()
            opt.step(); sched.step()
    net.eval()
    with torch.no_grad():
        return torch.sigmoid(net(B)[:, 0]).numpy()


LEARNERS = {
    "lgb_base": lambda a, b, c: fit_lgb(a, b, c),
    "lgb_half_data": lambda a, b, c: fit_lgb(a, b, c, frac=0.5),
    "lgb_l2": lambda a, b, c: fit_lgb(a, b, c, "regression"),
    "lgb_slow": lambda a, b, c: fit_lgb(a, b, c, rounds=2500, learning_rate=0.015, num_leaves=127,
                                        min_data_in_leaf=50, feature_fraction=0.3),
    "extratrees": fit_et,
    "mlp": fit_mlp,
}
BLENDS = {"lgb_slow+mlp": ["lgb_slow", "mlp"], "lgb_slow+et": ["lgb_slow", "extratrees"],
          "lgb_slow+et+mlp": ["lgb_slow", "extratrees", "mlp"]}


def cross_validate():
    round14.install()
    sets = round14.SETS_AB
    data = {v: round12.load(v, sets[v]) for v in sets}
    mats = {v: round12.assemble(*data[v][1:], FS)[0] for v in sets}
    OUT.mkdir(parents=True, exist_ok=True)
    oof = {n: {v: np.full(len(data[v][0]["y"]), np.nan) for v in sets} for n in LEARNERS}
    for k in range(splits.N_FOLDS):
        Xtr, ytr, va = [], [], {}
        for v in sets:
            d = data[v][0]
            tr = (d["bg_fold"] != k) & (d["clip_fold"] != k)
            va[v] = (d["bg_fold"] == k) & (d["clip_fold"] == k)
            Xtr.append(mats[v][tr]); ytr.append(d["y"][tr])
        Xtr, ytr = np.concatenate(Xtr), np.concatenate(ytr)
        Xva = np.concatenate([mats[v][va[v]] for v in sets])
        for n, f in LEARNERS.items():
            t0 = time.time()
            p, at = f(Xtr, ytr, Xva), 0
            for v in sets:
                m = int(va[v].sum())
                oof[n][v][va[v]] = p[at:at + m]; at += m
            print(f"fold {k} {n} {time.time() - t0:.0f}s", flush=True)
    for n, members in BLENDS.items():
        oof[n] = {v: np.mean([oof[m][v] for m in members], 0) for v in sets}
    rows = []
    for n in oof:
        for v in sets:
            y, p = data[v][0]["y"], oof[n][v]
            ok = np.isfinite(p)
            hi = ok & (y >= 0.6)
            rows.append(dict(model=n, validate_on=v, **metrics.regression_report(y[ok], p[ok]),
                             bias_hi=float(np.mean(p[hi] - y[hi]))))
            np.save(OUT / f"oof_{n.replace('+', 'p')}_{v}.npy", p)
    tab = pd.DataFrame(rows)
    tab.to_csv(C.REPORTS / "tables" / "round15_cv.csv", index=False)
    piv = tab.pivot(index="model", columns="validate_on", values="rmse")
    piv["worst"] = piv.max(1)
    print(piv.sort_values("worst").round(4).to_string(), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("steps", nargs="+", choices=["cv"])
    a = ap.parse_args()
    for s in a.steps:
        cross_validate()
