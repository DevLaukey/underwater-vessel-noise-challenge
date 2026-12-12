"""Automated checks: schema, representation, features, simulator target, splits, submission.

Run: python -m pytest -q tests
"""
import numpy as np
import pandas as pd
import pytest

from src import config as C
from src.data import io, sa_windows
from src.evaluation import splits
from src.features import acoustic
from src.inference import submission
from src.synth import simulator


@pytest.fixture(scope="module")
def test_df():
    return io.load_test()


# ---------- data loading and representation ----------
def test_test_schema_and_ids(test_df):
    sample = io.load_sample_submission()
    assert test_df.shape == (1500, 376)
    assert test_df[C.ID_COL].tolist() == sample[C.ID_COL].tolist()


def test_band_centres_match_column_names():
    # Column labels are the centres rounded to 0.1 Hz.
    assert np.allclose(C.BAND_CENTRES_HZ, [float(b) for b in C.BAND_LABELS], rtol=0, atol=0.05)


def test_cube_roundtrip(test_df):
    cube = io.table_to_cube(test_df)
    assert cube.shape == (1500, 15, 25)
    assert cube[0, 0, 0] == test_df.loc[0, "m01_TOL_31.6"]
    assert np.isnan(cube[3, 14, 24]) == np.isnan(test_df.loc[3, "m15_TOL_7943.3"])
    assert cube[7, 9, 13] == test_df.loc[7, "m10_TOL_631"] or np.isnan(cube[7, 9, 13])
    back = io.cube_to_table(cube, test_df[C.ID_COL])
    pd.testing.assert_frame_equal(back, test_df, check_dtype=False)


def test_test_missingness_is_whole_minutes(test_df):
    cube = io.table_to_cube(test_df)
    nan = np.isnan(cube)
    assert ((nan.any(2)) == (nan.all(2))).all()


def test_db_energy_inverse():
    L = np.array([0.0, 10.0, 93.7])
    assert np.allclose(io.energy_to_db(io.db_to_energy(L)), L)
    assert np.isclose(io.energy_to_db(io.db_to_energy(80) + io.db_to_energy(80)), 80 + 10 * np.log10(2))


# ---------- SA screening ----------
def test_screening_rejects_invalid_minutes():
    base = {c: 70.0 + i for i, c in enumerate(C.TOL_COLUMNS)}
    alt = {c: 71.0 + i for i, c in enumerate(C.TOL_COLUMNS)}
    rows = [dict(alt, dur=60.0),  # first record of the run: start-up transient
            dict(base, dur=60.0), dict(alt, dur=30.0),  # short
            dict({c: -5.0 for c in C.TOL_COLUMNS}, dur=60.0),  # sentinel, also first full after short
            dict({c: 60.0 for c in C.TOL_COLUMNS}, dur=60.0),  # constant
            dict(base, dur=60.0),  # previous is constant row -> fine
            dict(alt, dur=60.0),  # first record after a 10 min gap
            dict(base, dur=60.0)]
    t = pd.to_datetime("2024-01-01") + pd.to_timedelta([0, 60, 120, 180, 240, 300, 900, 960], unit="s")
    df = pd.DataFrame(rows).assign(t=t)
    ok = sa_windows.screen_minutes(df)
    assert ok.tolist() == [False, True, False, False, False, True, False, True]


# ---------- features ----------
def _toy(n=4, seed=0):
    rng = np.random.default_rng(seed)
    cube = 70 + rng.normal(0, 3, (n, 15, 25))
    if n > 2:
        cube[1, 0] = np.nan
        cube[2, [0, 14]] = np.nan
    return cube


def test_features_shape_consistent_and_finite():
    X1, n1 = acoustic.compute(_toy())
    X2, n2 = acoustic.compute(_toy(seed=1))
    assert n1 == n2 and X1.shape == (4, len(n1))
    non_raw = [i for i, n in enumerate(n1) if not n.startswith("rawnorm")]
    assert np.isfinite(X1[:, non_raw]).all()
    assert not np.isinf(X1).any()


def test_missing_minute_is_not_silence():
    cube = _toy(1)
    X_full, names = acoustic.compute(cube)
    c2 = cube.copy(); c2[0, 5] = np.nan
    X_nan, _ = acoustic.compute(c2)
    c3 = cube.copy(); c3[0, 5] = 0.0  # 0 dB would be (wrongly) near-silence
    X_zero, _ = acoustic.compute(c3)
    i = names.index("level_win_db")
    assert abs(X_nan[0, i] - X_full[0, i]) < 1.0
    assert X_zero[0, i] < X_nan[0, i] - 0.1


def test_level_invariance_of_shape_features():
    cube = _toy(1)
    X1, names = acoustic.compute(cube)
    X2, _ = acoustic.compute(cube + 12.0)
    for fam in ("shape", "bandstat", "temporal", "physics", "rawnorm"):
        idx = [j for j, n in enumerate(names) if n.startswith(fam)]
        assert np.allclose(np.nan_to_num(X1[:, idx]), np.nan_to_num(X2[:, idx]), atol=1e-3), fam


# ---------- simulator target definition ----------
def test_simulator_target_matches_definition():
    rng = np.random.default_rng(3)
    bg = 70 + rng.normal(0, 2, (15, 25)); bg[0] = np.nan
    clip = np.abs(rng.normal(1, .2, (200, 25)))
    cfg = simulator.SimConfig(p_present=1.0, round_db=0.0, p_mask_first=0, p_mask_last=0)
    mix, share, present, info = simulator.simulate_one(bg, clip, np.random.default_rng(5), cfg)
    obs = np.isfinite(bg).all(1)
    B = io.db_to_energy(bg[obs]); M = io.db_to_energy(mix[obs])
    V = M - B
    assert present and np.isclose(share, V.sum() / M.sum(), rtol=1e-9)
    assert np.isclose(share, 1 / (1 + 10 ** (-info["snr_db"] / 10)))
    assert np.isnan(mix[0]).all()


def test_simulator_absent_and_bounds():
    rng = np.random.default_rng(0)
    bg = 70 + rng.normal(0, 2, (15, 25)); clip = np.ones((100, 25))
    mix, share, present, _ = simulator.simulate_one(bg, clip, rng, simulator.SimConfig(p_present=0.0))
    assert share == 0.0 and not present
    assert np.allclose(np.round(mix * 10), mix * 10, equal_nan=True)
    for s in range(20):
        _, sh, _, _ = simulator.simulate_one(bg, clip, np.random.default_rng(s), simulator.DEFAULT)
        assert 0.0 <= sh <= 1.0


def test_recolour_keeps_trajectory_and_sets_mean_shape():
    rng = np.random.default_rng(1)
    seg = rng.gamma(2.0, 1.0, (60, 25)) * np.linspace(1, 5, 60)[:, None]
    shape = rng.uniform(0.1, 1.0, 25)
    out = simulator.recolour(seg, shape)
    assert np.isclose(out.sum(), seg.sum())
    assert np.allclose(out.sum(0) / out.sum(), shape / shape.sum())
    ratio = out / seg  # one constant gain per band
    assert np.allclose(ratio, ratio[:1])


# ---------- validation split integrity ----------
def test_grouped_split_disjoint():
    rng = np.random.default_rng(0)
    bgf, clf = rng.integers(0, 5, 1000), rng.integers(0, 5, 1000)
    for k in range(5):
        tr, va = splits.grouped_masks(bgf, clf, k)
        assert not (tr & va).any()
        assert set(bgf[tr]).isdisjoint(set(bgf[va])) and set(clf[tr]).isdisjoint(set(clf[va]))


def test_site_folds_cover_all_sites_and_keep_sites_whole():
    assert set(splits.SITE_FOLD) == {1, 2, 3, 4, 5, 6, 7, 9, 10, 13}
    hf = splits.hull_fold(["H001", "H002", "H001"])
    assert hf[0] == hf[2]


# ---------- submission ----------
def test_submission_validator(tmp_path):
    sample = io.load_sample_submission()
    good = submission.build(sample[C.ID_COL][::-1], np.full(1500, 0.2), np.full(1500, 0.7))
    assert good[C.ID_COL].tolist() == sample[C.ID_COL].tolist()
    checks = submission.write(good, tmp_path / "s.csv")
    assert checks["all_passed"]
    bad = good.copy(); bad.loc[0, C.TARGET] = 1.5
    bad.to_csv(tmp_path / "b.csv", index=False)
    assert not submission.validate_file(tmp_path / "b.csv")["all_passed"]
    bad2 = good.iloc[:-1]; bad2.to_csv(tmp_path / "c.csv", index=False)
    assert not submission.validate_file(tmp_path / "c.csv")["all_passed"]


# ---------- deterministic inference from saved artifacts ----------
@pytest.mark.skipif(not (C.ARTIFACTS / "cnn" / "cnn.pt").exists(), reason="artifacts not built")
def test_inference_deterministic_and_bounded(test_df):
    from src.inference import predict
    cube = io.table_to_cube(test_df.iloc[:200])
    s1, p1 = predict.predict_ensemble(cube)
    s2, p2 = predict.predict_ensemble(cube)
    assert np.array_equal(s1, s2) and np.array_equal(p1, p2)
    for v in (s1, p1):
        assert np.isfinite(v).all() and (v >= 0).all() and (v <= 1).all()


@pytest.mark.skipif(not (C.SUBMISSIONS / "submission.csv").exists(), reason="no submission yet")
def test_final_submission_file_valid():
    assert submission.validate_file(C.SUBMISSIONS / "submission.csv")["all_passed"]
