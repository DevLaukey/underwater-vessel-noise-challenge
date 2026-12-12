"""Candidate models with a common fit(X, y, present, names) / predict(X) interface.

All outputs are clipped to [0, 1] (the target's support); bounded objectives
(cross-entropy) are compared against plain L2 + clipping in the experiments.
"""
from __future__ import annotations

import lightgbm as lgb
import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src import config as C


class ConstantMean:
    def fit(self, X, y, present=None, names=None):
        self.c = float(np.mean(y)); return self

    def predict(self, X):
        return np.full(len(X), self.c)


class ConstantMedian(ConstantMean):
    def fit(self, X, y, present=None, names=None):
        self.c = float(np.median(y)); return self


class PhysicsRaw:
    """Untrained physical estimator: share of energy above the per-band p25 floor."""
    feature = "physics_excess_p25"

    def fit(self, X, y, present=None, names=None):
        self.i = names.index(self.feature); return self

    def predict(self, X):
        return np.clip(np.nan_to_num(X[:, self.i]), 0, 1)


class PhysicsIsotonic(PhysicsRaw):
    """Monotone calibration of the physical estimator on training data."""

    def fit(self, X, y, present=None, names=None):
        super().fit(X, y, present, names)
        self.iso = IsotonicRegression(y_min=0, y_max=1, out_of_bounds="clip").fit(
            np.nan_to_num(X[:, self.i]), y)
        return self

    def predict(self, X):
        return self.iso.predict(np.nan_to_num(X[:, self.i]))


class RidgeModel:
    def __init__(self, alpha=10.0):
        self.alpha = alpha

    def fit(self, X, y, present=None, names=None):
        self.m = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                               Ridge(alpha=self.alpha)).fit(X, y)
        return self

    def predict(self, X):
        return np.clip(self.m.predict(X), 0, 1)


LGB_BASE = dict(learning_rate=0.05, num_leaves=63, min_data_in_leaf=100, feature_fraction=0.5,
                bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0, verbose=-1,
                num_threads=0, seed=C.SEED, deterministic=True, force_row_wise=True)


class LGBMRegressor:
    def __init__(self, objective="regression", rounds=800, **kw):
        self.params = {**LGB_BASE, "objective": objective, **kw}
        self.rounds = rounds

    def fit(self, X, y, present=None, names=None):
        self.b = lgb.train(self.params, lgb.Dataset(X, y, feature_name=names or "auto",
                                                    free_raw_data=True), self.rounds)
        return self

    def predict(self, X):
        return np.clip(self.b.predict(X), 0, 1)


class LGBMTwoStage:
    """P(addition present) x E[share | present]; both LightGBM."""

    def __init__(self, rounds=800):
        self.rounds = rounds

    def fit(self, X, y, present, names=None):
        pc = {**LGB_BASE, "objective": "binary"}
        pr = {**LGB_BASE, "objective": "cross_entropy"}
        self.clf = lgb.train(pc, lgb.Dataset(X, present.astype(float)), self.rounds)
        self.reg = lgb.train(pr, lgb.Dataset(X[present], y[present]), self.rounds)
        return self

    def predict_proba(self, X):
        return self.clf.predict(X)

    def predict(self, X):
        return np.clip(self.clf.predict(X) * self.reg.predict(X), 0, 1)


MODELS = {
    "const_mean": ConstantMean,
    "const_median": ConstantMedian,
    "physics_raw": PhysicsRaw,
    "physics_iso": PhysicsIsotonic,
    "ridge": RidgeModel,
    "lgb_l2": lambda: LGBMRegressor("regression"),
    "lgb_xent": lambda: LGBMRegressor("cross_entropy"),
    "lgb_two_stage": LGBMTwoStage,
}
