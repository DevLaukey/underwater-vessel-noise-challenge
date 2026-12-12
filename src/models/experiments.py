"""Experiment driver. Each experiment is logged to reports/experiments.csv and
its out-of-fold predictions saved to artifacts/oof/<exp_id>.npz.

Run: python -m src.models.experiments <group>   (groups: baselines, regimes, ablations, ...)
"""
from __future__ import annotations

import sys

import numpy as np

from src import config as C
from src.evaluation import cv, registry
from src.features import acoustic
from src.models import zoo
from src.synth import dataset

OOF_DIR = C.ARTIFACTS / "oof"


def load(variant="default", per_block=6000):
    data = dataset.load(variant, per_block)
    F, names = cv.feature_cache(data, C.INTERIM / f"feat_{variant}_{per_block}.npz")
    return data, F, names


def run_exp(exp_id, hypothesis, data, F, names, model, regime="grouped", families=None,
            exclude=(), variant="default", notes="", decision="", track_memory=False,
            train_variant=None):
    cols = cv.select(names, families, exclude)
    fam = sorted({acoustic.family_of(names[i]) for i in cols})
    td = tF = None
    if train_variant:
        td, tF, tnames = load(train_variant)
        assert tnames == names
    rep, oof, score = cv.run(data, F, names, zoo.MODELS[model], regime, cols, track_memory=track_memory,
                             train_data=td, train_F=tF)
    OOF_DIR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OOF_DIR / f"{exp_id}.npz", oof=oof, score=score)
    dname = f"train=synth_{train_variant} val=synth_{variant}" if train_variant else f"synth_{variant}"
    registry.log(exp_id=exp_id, hypothesis=hypothesis, data=dname + " 6000x25 blocks",
                 features="+".join(fam) + f" ({len(cols)})", split=regime, model=model,
                 params=getattr(zoo.MODELS[model](), "params", {}), seed=C.SEED,
                 rmse=round(rep["rmse"], 5), score=round(rep["score"], 5), mae=round(rep["mae"], 5),
                 bias=round(rep["bias"], 5), auc=round(rep["auc"], 4), rmse_ci95=rep["rmse_ci95"],
                 fold_rmse=rep["fold_rmse"], train_s=rep["train_s"], peak_mem_mb=rep["peak_mem_mb"],
                 notes=notes, decision=decision)
    print(f"{exp_id:28s} {model:14s} {regime:8s} rmse={rep['rmse']:.4f} score={rep['score']:.4f} "
          f"mae={rep['mae']:.4f} bias={rep['bias']:+.4f} auc={rep['auc']:.3f} folds={rep['fold_rmse']} "
          f"ci={rep['rmse_ci95']} t={rep['train_s']}s", flush=True)
    return rep, oof, score


NON_RAW = ("rawnorm",)


def baselines():
    data, F, names = load()
    H = "baseline ladder on primary (site x hull) grouped CV"
    run_exp("B00_const_mean", H, data, F, names, "const_mean")
    run_exp("B01_const_median", H, data, F, names, "const_median")
    run_exp("B02_physics_raw", H + "; untrained p25-floor excess estimator", data, F, names, "physics_raw")
    run_exp("B03_physics_iso", H + "; isotonic-calibrated physics estimator", data, F, names, "physics_iso")
    run_exp("B04_ridge", H, data, F, names, "ridge", exclude=NON_RAW)
    run_exp("B05_lgb_l2", H, data, F, names, "lgb_l2", exclude=NON_RAW, track_memory=True)


def models():
    data, F, names = load()
    H = "objective / architecture comparison, engineered features"
    run_exp("M01_lgb_xent", H + "; bounded cross-entropy objective", data, F, names, "lgb_xent", exclude=NON_RAW)
    run_exp("M02_lgb_two_stage", H + "; presence x conditional share", data, F, names, "lgb_two_stage", exclude=NON_RAW)
    run_exp("M03_lgb_xent_all", H + "; + rawnorm 375 cells", data, F, names, "lgb_xent")


def regimes():
    data, F, names = load()
    H = "how optimistic are weaker validation designs?"
    run_exp("R01_site_only", H, data, F, names, "lgb_xent", regime="site", exclude=NON_RAW)
    run_exp("R02_random", H, data, F, names, "lgb_xent", regime="random", exclude=NON_RAW)


def bgaug():
    data, F, names = load()
    H = "background spectral/gain augmentation in training improves held-out-site generalisation"
    run_exp("G01_bgaug_xent", H, data, F, names, "lgb_xent", exclude=NON_RAW, train_variant="bgaug")


def run_cube_exp(exp_id, hypothesis, model_factory, train_variant="bgaug", folds=range(5), notes=""):
    """CV for models that consume the raw cube (CNN). Same folds/val examples."""
    import time
    from src.evaluation import metrics, splits
    data = dataset.load("default")
    td = dataset.load(train_variant) if train_variant else data
    y, pres = data["y"], data["present"]
    oof = np.full(len(y), np.nan); score = np.full(len(y), np.nan)
    fr, t0 = [], time.time()
    for k in folds:
        _, va = splits.grouped_masks(data["bg_fold"], data["clip_fold"], k)
        tr, _ = splits.grouped_masks(td["bg_fold"], td["clip_fold"], k)
        m = model_factory().fit(td["X"][tr], td["y"][tr], td["present"][tr])
        oof[va] = m.predict(data["X"][va]); score[va] = m.predict_proba(data["X"][va])
        fr.append(metrics.regression_report(y[va], oof[va])["rmse"])
        print(f"  fold {k} rmse={fr[-1]:.4f} ({time.time() - t0:.0f}s)", flush=True)
    v = np.isfinite(oof)
    rep = metrics.regression_report(y[v], oof[v])
    rep["auc"] = metrics.auc(pres[v], score[v])
    ci = metrics.bootstrap_rmse_ci(y[v], oof[v], groups=data["clip"][v], n_boot=500)
    OOF_DIR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OOF_DIR / f"{exp_id}.npz", oof=oof, score=score)
    registry.log(exp_id=exp_id, hypothesis=hypothesis,
                 data=f"train=synth_{train_variant} val=synth_default 6000x25 blocks",
                 features="raw cube (rel dB + mask) + window level", split="grouped" if len(fr) == 5 else f"grouped folds {list(folds)}",
                 model="cnn", params=model_factory().params, seed=C.SEED, rmse=round(rep["rmse"], 5),
                 score=round(rep["score"], 5), mae=round(rep["mae"], 5), bias=round(rep["bias"], 5),
                 auc=round(rep["auc"], 4), rmse_ci95=[round(c, 5) for c in ci],
                 fold_rmse=[round(r, 5) for r in fr], train_s=round(time.time() - t0, 1), notes=notes)
    print(f"{exp_id} rmse={rep['rmse']:.4f} score={rep['score']:.4f} bias={rep['bias']:+.4f} auc={rep['auc']:.3f} folds={fr} ci={ci}")


def cnn():
    from src.models.cnn import CNNModel
    run_cube_exp("C01_cnn_bgaug", "CNN on raw time-frequency cube learns structure beyond engineered features",
                 CNNModel)


def ablations():
    data, F, names = load()
    fams = [f for f in acoustic.FAMILIES if f != "rawnorm"]
    for f in fams:
        run_exp(f"A_drop_{f}", f"leave-one-family-out: is {f} needed?", data, F, names, "lgb_xent",
                exclude=NON_RAW + (f,), train_variant="bgaug")
    for f in fams:
        run_exp(f"A_only_{f}", f"single family: how much does {f} carry alone?", data, F, names, "lgb_xent",
                families=(f,), train_variant="bgaug")


if __name__ == "__main__":
    for g in sys.argv[1:]:
        globals()[g]()
