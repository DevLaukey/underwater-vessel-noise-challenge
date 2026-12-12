"""Real South African measurements: what does the model respond to?

The model is trained to estimate the share of *added VTUAD passage-reference
energy*. Applied to unaltered SA windows, its output is a relative
"VTUAD-passage-like energy" index -- NOT a calibrated vessel probability and
NOT a confirmed detection. All real-window predictions here come from fold
models that never saw the window's site (station holdout).

Analyses:
  1. index distribution per site/recorder, held-out-site predictions
  2. does the index merely track loudness? (Spearman vs broadband / shipping-band
     level / physics estimator, pooled and within recorder)
  3. acoustic evidence: mean relative spectrograms for high / mid / low index
  4. control: additions built from VTUAD *background* clips (no AIS vessel in
     radius) -- does the model 'detect' them as readily as vessel clips?
  5. relative activity maps and site x month / hour-of-day summaries
Run: python -m src.analysis.real_data
"""
from __future__ import annotations

import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from src import config as C
from src.data import io, sa_windows
from src.evaluation import cv, metrics, splits
from src.features import acoustic
from src.models import robustness
from src.synth import dataset, simulator

TABLES = C.REPORTS / "tables"
NE_LAND = C.ROOT / "data" / "external" / "naturalearth" / "ne_50m_land.geojson"


def heldout_predictions(cube, meta, names, cols, models):
    F, fn = acoustic.compute(cube)
    assert fn == names
    fold = splits.site_fold(meta["site_id"])
    pred = np.full(len(cube), np.nan)
    for k, m in enumerate(models):
        sel = fold == k
        pred[sel] = m.predict(F[sel][:, cols])
    return pred, F


def control_background_additions(models, cols, names, sources, n_per_fold=3000):
    """Additions made from VTUAD vessel clips vs VTUAD background (ambient-only) clips."""
    bg, meta, bg_fold, clips, cmeta, clip_fold, vessel = sources
    amb = np.flatnonzero(cmeta["kind"].to_numpy() == "background")
    rows = []
    for name, pool in [("vessel_clips(held-out hulls)", None), ("vtuad_background_clips", amb)]:
        rng = np.random.default_rng(C.SEED + 99)
        cfg = simulator.replace(simulator.DEFAULT, p_present=1.0)
        ys, ps = [], []
        for k in range(splits.N_FOLDS):
            bpool = np.flatnonzero(bg_fold == k)
            bsel = rng.choice(bpool, n_per_fold)
            cpool = vessel[clip_fold[vessel] == k] if pool is None else pool
            X, y, _, _ = simulator._simulate_n(bg, bsel, clips, cpool, rng, cfg, n=n_per_fold)
            F, _ = acoustic.compute(X)
            ps.append(models[k].predict(F[:, cols])); ys.append(y)
        y, p = np.concatenate(ys), np.concatenate(ps)
        r = metrics.regression_report(y, p)
        r.update(addition_source=name, mean_true=float(y.mean()), mean_pred=float(p.mean()),
                 spearman=float(spearmanr(y, p)[0]))
        rows.append(r)
    return pd.DataFrame(rows)


def land_patches(ax):
    gj = json.loads(NE_LAND.read_text())
    for f in gj["features"]:
        g = f["geometry"]
        polys = g["coordinates"] if g["type"] == "MultiPolygon" else [g["coordinates"]]
        for poly in polys:
            xy = np.array(poly[0])
            if xy[:, 0].max() < 10 or xy[:, 0].min() > 40 or xy[:, 1].max() < -40 or xy[:, 1].min() > -20:
                continue
            ax.fill(xy[:, 0], xy[:, 1], color="#d9d4c7", lw=0.4, ec="#8a8578", zorder=0)


def main():
    TABLES.mkdir(parents=True, exist_ok=True)
    sources = dataset.load_sources()
    cube, meta = sa_windows.load_bank()
    ev = robustness.eval_set("default", sources)
    names = ev[2]
    cols = cv.select(names, exclude=("rawnorm",))
    models = robustness.fold_models("bgaug", cols, names)

    pred, F = heldout_predictions(cube, meta, names, cols, models)
    meta = meta.copy()
    meta["index"] = pred
    meta["win_db"] = F[:, names.index("level_win_db")]
    E = io.db_to_energy(cube)
    ship = slice(3, 12)  # 63 - 398 Hz: typical shipping-noise band
    meta["ship_db"] = io.energy_to_db(np.nanmean(np.nansum(E[:, :, ship], 2), 1))
    meta["physics_p25"] = F[:, names.index("physics_excess_p25")]
    meta["hilo_db"] = F[:, names.index("shape_high_minus_low")]
    meta["month"] = pd.to_datetime(meta["start"]).dt.to_period("M").astype(str)
    meta["hour"] = pd.to_datetime(meta["start"]).dt.hour
    meta.to_parquet(C.INTERIM / "real_window_index.parquet", index=False)

    # 1-2. Site summaries and loudness controls.
    def corr(g, a, b):
        return spearmanr(g[a], g[b])[0] if len(g) > 10 else np.nan
    summ = meta.groupby(["site_id", "site", "recorder"]).apply(lambda g: pd.Series({
        "n_windows": len(g), "index_median": g["index"].median(), "index_p90": g["index"].quantile(.9),
        "frac_index_gt_0.3": (g["index"] > 0.3).mean(), "broadband_db_median": g["win_db"].median(),
        "rho_index_broadband": corr(g, "index", "win_db"), "rho_index_shipband": corr(g, "index", "ship_db"),
        "rho_index_physics": corr(g, "index", "physics_p25"), "rho_index_hilo_shape": corr(g, "index", "hilo_db"),
    })).reset_index()
    summ.to_csv(TABLES / "real_site_recorder_summary.csv", index=False)
    pooled = {k: float(spearmanr(meta["index"], meta[k])[0]) for k in ["win_db", "ship_db", "physics_p25", "hilo_db"]}
    (TABLES / "real_pooled_spearman.json").write_text(json.dumps(pooled, indent=2))

    # 4. Control.
    ctrl = control_background_additions(models, cols, names, sources)
    ctrl.to_csv(TABLES / "real_control_vtuad_background.csv", index=False)
    sm = make_figures(meta, cube, F, names)
    print(summ.round(3).to_string()); print(pooled); print(ctrl.round(4).to_string()); print(sm.round(3).to_string())


def make_figures(meta, cube, F, names):
    # 3. Acoustic evidence figure (sites: two typical + St Francis, the high-index site).
    fig, axes = plt.subplots(3, 4, figsize=(18, 10), gridspec_kw={"width_ratios": [1, 1, 1, 1.2]})
    for r, site in enumerate([1, 5, 7]):
        m = (meta["site_id"] == site).to_numpy()
        q = meta.loc[m, "index"].quantile([.2, .45, .55, .95]).to_numpy()
        groups = [("low (<p20)", meta["index"] < q[0]), ("mid (p45-p55)", meta["index"].between(q[1], q[2])),
                  ("high (>p95)", meta["index"] > q[3])]
        for c, (lab, g) in enumerate(groups):
            sel = m & g.to_numpy()
            rel = cube[sel] - meta["win_db"].to_numpy()[sel][:, None, None]
            im = axes[r, c].imshow(np.nanmean(rel, 0).T, origin="lower", aspect="auto", cmap="magma",
                                   vmin=-35, vmax=-5, extent=[0.5, 15.5, -0.5, 24.5])
            axes[r, c].set_title(f"site {site}: {lab} index, n={sel.sum()}", fontsize=9)
            axes[r, c].set_yticks([0, 5, 10, 15, 20, 24]); axes[r, c].set_yticklabels(
                [C.BAND_LABELS[i] for i in [0, 5, 10, 15, 20, 24]], fontsize=7)
            axes[r, c].set_xlabel("minute in window", fontsize=8)
        a = axes[r, 3]
        for lab, g in groups:
            sel = m & g.to_numpy()
            shp = np.nanmean(F[sel][:, [names.index(f"shape_b{b:02d}") for b in range(25)]], 0)
            a.plot(C.BAND_CENTRES_HZ, shp, label=lab)
        a.set_xscale("log"); a.set_xlabel("Hz", fontsize=8)
        a.set_title(f"site {site}: mean spectral shape (dB re total)", fontsize=9); a.legend(fontsize=7)
        axes[r, 0].set_ylabel("band centre (Hz)")
    fig.tight_layout()
    fig.colorbar(im, ax=axes[:, :3], shrink=0.6, label="dB re window level")
    fig.savefig(C.FIGURES / "real_acoustic_evidence.png", dpi=120, bbox_inches="tight"); plt.close(fig)

    # Index vs loudness scatter.
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.5))
    smp = meta.sample(min(len(meta), 15000), random_state=0)
    for a, col, lab in zip(ax, ["win_db", "ship_db", "hilo_db"],
                           ["broadband level (dB)", "63-398 Hz level (dB)", "high-minus-low band share (dB)"]):
        sc = a.scatter(smp[col], smp["index"], c=smp["site_id"], s=2, cmap="tab10", alpha=.5)
        a.set_xlabel(lab); a.set_ylabel("held-out model index"); a.set_title(f"Spearman pooled = {spearmanr(meta['index'], meta[col])[0]:.2f}")
    fig.tight_layout(); fig.savefig(C.FIGURES / "real_index_vs_loudness.png", dpi=120); plt.close(fig)

    # 5. Maps.
    st = pd.read_csv(C.SA_STATIONS_CSV)
    st["site_id"] = st["site"].str.extract(r"^(\d+)")[0].astype(int)
    rng = np.random.default_rng(0)
    rows = []
    for sid, g in meta.groupby("site_id"):
        day = pd.to_datetime(g["start"]).dt.floor("D").to_numpy()
        ud, inv = np.unique(day, return_inverse=True)
        v = g["index"].to_numpy(); b = g["win_db"].to_numpy()
        per_day = [v[inv == d] for d in range(len(ud))]
        boots = []
        for _ in range(500):  # day-block bootstrap of the site median
            s = rng.integers(0, len(ud), len(ud))
            boots.append(np.median(np.concatenate([per_day[d] for d in s])))
        rows.append({"site_id": sid, "n_windows": len(g), "n_days": len(ud), "index_median": np.median(v),
                     "index_ci_lo": np.percentile(boots, 2.5), "index_ci_hi": np.percentile(boots, 97.5),
                     "broadband_median_db": np.median(b)})
    sm = pd.DataFrame(rows).merge(st[["site_id", "site_name", "latitude_candidate", "longitude_candidate",
                                      "latitude_alternative", "longitude_alternative"]], on="site_id")
    sm.to_csv(TABLES / "real_site_map_values.csv", index=False)
    fig, ax = plt.subplots(1, 2, figsize=(16, 6))
    for a, col, lab, cmap in [(ax[0], "broadband_median_db", "Median 25-band level (dB, uncalibrated, recorder-dependent)", "viridis"),
                              (ax[1], "index_median", "Median held-out model index (relative, VTUAD-passage-like energy share)", "inferno")]:
        land_patches(a)
        sc = a.scatter(sm["longitude_candidate"], sm["latitude_candidate"], c=sm[col], s=40 + sm["n_days"] / 2,
                       cmap=cmap, ec="k", zorder=3)
        alt = sm.dropna(subset=["latitude_alternative"])
        a.scatter(alt["longitude_alternative"], alt["latitude_alternative"], marker="x", c="k", zorder=3,
                  label="site 13 alternative coordinate")
        # Short numeric labels on the map (Eastern Cape sites are only km apart), full values in a side table.
        offsets = {3: (-14, -12), 4: (8, 4), 5: (-4, 9), 6: (6, -12), 7: (-14, -4)}
        for r in sm.itertuples():
            a.annotate(str(r.site_id), (r.longitude_candidate, r.latitude_candidate), fontsize=8, weight="bold",
                       xytext=offsets.get(r.site_id, (6, 4)), textcoords="offset points")
        if col == "index_median":
            lines = [f"{r.site_id:>2} {r.site_name:<13} {r.index_median:.3f} [{r.index_ci_lo:.3f},{r.index_ci_hi:.3f}] d={r.n_days}"
                     for r in sm.sort_values("site_id").itertuples()]
            head = "id site          median [95% day-bootstrap CI]"
        else:
            lines = [f"{r.site_id:>2} {r.site_name:<13} {r.broadband_median_db:6.1f} dB  d={r.n_days}"
                     for r in sm.sort_values("site_id").itertuples()]
            head = "id site          median level"
        a.text(0.02, 0.98, "\n".join([head] + lines), transform=a.transAxes, va="top", fontsize=6.5,
               family="monospace", bbox=dict(fc="white", alpha=.85, ec="0.6"))
        a.set_xlim(16.5, 33.5); a.set_ylim(-35.5, -27.5); a.set_aspect(1 / np.cos(np.deg2rad(31)))
        a.set_xlabel("longitude (WGS84 deg, working site coordinates)"); a.set_ylabel("latitude")
        a.set_title(lab, fontsize=9); fig.colorbar(sc, ax=a, shrink=.7); a.legend(fontsize=7, loc="lower right")
    fig.suptitle("Site-level summaries, no spatial interpolation (10 points along ~1,500 km of coast); "
                 "periods differ between sites (2015-2025)", fontsize=10)
    fig.savefig(C.FIGURES / "real_activity_map.png", dpi=130, bbox_inches="tight"); plt.close(fig)

    # Temporal: site x month heatmap and hour profile.
    hm = meta.pivot_table(index="site_id", columns="month", values="index", aggfunc="median")
    fig, ax = plt.subplots(2, 1, figsize=(18, 9))
    im = ax[0].imshow(hm.to_numpy(), aspect="auto", cmap="inferno", interpolation="nearest")
    ax[0].set_yticks(range(len(hm))); ax[0].set_yticklabels(hm.index)
    step = max(1, len(hm.columns) // 30)
    ax[0].set_xticks(range(0, len(hm.columns), step)); ax[0].set_xticklabels(hm.columns[::step], rotation=90, fontsize=7)
    ax[0].set_title("Median held-out index by site and month (blank = no usable windows)")
    fig.colorbar(im, ax=ax[0])
    hp = meta.groupby(["site_id", "hour"])["index"].median().unstack(0)
    hp.plot(ax=ax[1]); ax[1].set_xlabel("hour of day (export clock; timezone NOT verified)")
    ax[1].set_ylabel("median index"); ax[1].set_title("Diurnal profile per site")
    fig.tight_layout(); fig.savefig(C.FIGURES / "real_temporal.png", dpi=120); plt.close(fig)
    return sm


def plots_only():
    """Redraw figures from the saved per-window index (no model training)."""
    meta = pd.read_parquet(C.INTERIM / "real_window_index.parquet")
    cube, _ = sa_windows.load_bank()
    F, names = acoustic.compute(cube)
    make_figures(meta, cube, F, names)


if __name__ == "__main__":
    import sys
    plots_only() if "plots" in sys.argv[1:] else main()
