"""Comprehensive label-free EDA of the test windows (round 11).

Compares Test.csv with real SA background windows and with constructed sets
(m3_base: vessel excerpts only; m10_dist100: plus uncounted background-class
excerpts). Test inputs are only described here; nothing is fitted on them.

Outputs: reports/tables/eda_*.csv, figures/eda_test_*.png, printed summary.
Run: python -m src.analysis.test_eda
"""
from __future__ import annotations

import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.neighbors import KNeighborsClassifier

from src import config as C
from src.data import io, sa_windows
from src.models import round9_match as r9
from src.synth import dataset

TAB, FIG = C.REPORTS / "tables", C.FIGURES
BLUE, ORANGE, AQUA, YELLOW, GREY = "#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#8a8984"
INK, INK2, SURF = "#0b0b0b", "#52514e", "#fcfcfb"
HB = (C.BAND_CENTRES_HZ >= 1000) & (C.BAND_CENTRES_HZ <= 4000)
TAU = 1.5   # permissive: every event is kept with its fit quality, filtered later
plt.rcParams.update({"figure.facecolor": SURF, "axes.facecolor": SURF, "axes.edgecolor": "#c8c7c2",
                     "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
                     "axes.grid": True, "grid.color": "#e6e5e0", "grid.linewidth": 0.6, "axes.spines.top": False,
                     "axes.spines.right": False, "font.size": 9, "axes.titlesize": 10, "legend.frameon": False})


# ----------------------------------------------------------------- window level
def broadband_hb(X):
    b = 10 * np.log10(np.nansum(10 ** (X[:, :, HB] / 10), 2))
    b[~np.isfinite(X[:, :, 0])] = np.nan
    return b


def window_table(X):
    obs = np.isfinite(X[:, :, 0])
    b = broadband_hb(X)
    med = np.nanmedian(b, 1)
    contrast = np.nanmax(b, 1) - med
    above = b >= med[:, None] + 6
    runs = np.array([np.sum(np.diff(np.r_[0, a.astype(int), 0]) == 1) for a in np.nan_to_num(above)])
    width = above.sum(1)
    floor = np.nanpercentile(X, 25, axis=1)
    slope = np.polyfit(np.log10(C.BAND_CENTRES_HZ), floor.T, 1)[0]
    tot = 10 * np.log10(np.nansum(10 ** (X / 10), (1, 2)) / (obs.sum(1) * C.N_BANDS))
    return pd.DataFrame(dict(
        n_missing=(~obs).sum(1), miss_first=~obs[:, 0], miss_last=~obs[:, -1],
        level_db=tot, floor_db=10 * np.log10((10 ** (floor / 10)).sum(1)),
        floor_slope_db_per_dec=slope, contrast_db=contrast, n_burst_runs=runs, minutes_6db=width,
        peak_minute=np.nanargmax(b, 1) + 1,
        typology=np.select([contrast < 6, runs <= 1, runs >= 2], ["flat", "single", "multi"], "other")))


# ------------------------------------------------------------------ event level
def event_table(X, lib, label):
    rows = []
    for i, W in enumerate(X):
        _, info = r9.reconstruct(W, lib, TAU, return_info=True)
        M = np.nansum(10 ** (W / 10))
        for k, ev in enumerate(info):
            c = ev["clip"]
            rows.append(dict(set=label, window=i, order=k, clip=c, kind=lib.cmeta["kind"].iat[c],
                             vtuad_label=lib.cmeta["label"].iat[c], hull=lib.cmeta["hull_id"].iat[c],
                             span_min=ev["last"] - ev["first"] + 1, start_minute=ev["first"] + 1,
                             peak_minute=ev["minute"] + 1, energy_frac=ev["energy"] / M,
                             margin_db=ev["rms_bg"] - ev["rms_vessel"],
                             **{k2: ev[k2] for k2 in ["rms", "rms_vessel", "rms_bg", "tilt", "offset",
                                                     "peak_snr_db", "n_bands", "pos"]}))
    return pd.DataFrame(rows)


# --------------------------------------------------------------- station level
def floor_features(X):
    f = np.nanpercentile(X, 25, axis=1)
    return np.c_[f - f.mean(1, keepdims=True), f.mean(1)]


def site_fingerprint(test, bank, meta):
    knn = KNeighborsClassifier(n_neighbors=25, weights="distance")
    Fb = floor_features(bank)
    ok = np.isfinite(Fb).all(1)
    knn.fit(Fb[ok], meta["site"].to_numpy()[ok])
    Ft = floor_features(test)
    P = knn.predict_proba(Ft)
    dist, _ = knn.kneighbors(Ft, n_neighbors=1)
    db, _ = knn.kneighbors(Fb[ok][::20], n_neighbors=2)     # self-excluded nearest distance for SA
    return pd.DataFrame(P, columns=knn.classes_), dist[:, 0], db[:, 1]


def duplicate_minutes(test):
    rows = test.reshape(-1, C.N_BANDS)
    ok = np.isfinite(rows).all(1)
    keys = pd.Series([r.tobytes() for r in np.round(rows[ok], 1)])
    vc = keys.value_counts()
    win = np.repeat(np.arange(len(test)), C.N_MINUTES)[ok]
    dup_keys = set(vc[vc > 1].index)
    is_dup = keys.isin(dup_keys).to_numpy()
    return dict(minute_rows=int(ok.sum()), duplicated_rows=int(is_dup.sum()),
                distinct_dup_vectors=int(len(dup_keys)), windows_with_dup=int(len(set(win[is_dup]))))


# ----------------------------------------------------------------------- plots
def save(fig, name):
    fig.tight_layout()
    fig.savefig(FIG / f"eda_test_{name}.png", dpi=150)
    plt.close(fig)


def plots(W, Wsim, E, site_P, nn_test, nn_sa):
    # 1. Typology and contrast.
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.4))
    bins = np.arange(0, 50, 2)
    for df, col, lab in [(W, BLUE, "Test"), (Wsim["m10_dist100"], ORANGE, "m10_dist100 (sim)"),
                         (Wsim["SA bank"], GREY, "SA background only")]:
        ax[0].hist(df["contrast_db"].clip(upper=48), bins=bins, density=True, histtype="step", lw=2, color=col, label=lab)
    ax[0].set(xlabel="peak-minute contrast, 1-4 kHz (dB)", ylabel="density", title="Burst contrast")
    ax[0].legend()
    t = pd.crosstab(W["typology"], W["n_missing"])
    order = ["flat", "single", "multi"]
    vals = W["typology"].value_counts().reindex(order).fillna(0)
    ax[1].barh(order, vals, color=BLUE, height=0.6)
    for y, v in enumerate(vals):
        ax[1].text(v + 5, y, f"{int(v)}", va="center", color=INK2)
    ax[1].set(xlabel="test windows", title="Window typology (6 dB runs)")
    save(fig, "typology")

    # 2. Event source: vessel vs background-class fit margin.
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.4))
    bins = np.arange(-2, 2.01, 0.1)
    for s, col, lab in [("TEST", BLUE, "Test events"), ("m3_base", GREY, "Sim: vessel excerpts only"),
                        ("m10_dist100", ORANGE, "Sim: + background excerpts")]:
        m = E["set"] == s
        ax[0].hist(E.loc[m, "margin_db"].clip(-2, 2), bins=bins, density=True, histtype="step", lw=2, color=col, label=lab)
    ax[0].axvline(0, color=INK2, lw=0.8, ls="--")
    ax[0].set(xlabel="rms(best background clip) - rms(best vessel clip), dB\n< 0: fits a background recording better",
              ylabel="density", title="Which kind of VTUAD recording explains each event?")
    ax[0].legend(fontsize=8)
    te = E[E["set"] == "TEST"]
    for kind, col in [("vessel", BLUE), ("background", ORANGE)]:
        m = te["kind"] == kind
        ax[1].scatter(te.loc[m, "peak_snr_db"], te.loc[m, "rms"], s=9, color=col, alpha=0.6, label=f"{kind} clip ({m.sum()})")
    ax[1].set(xlabel="event peak SNR over floor (dB)", ylabel="match residual (dB)", title="Test events: fit quality vs strength")
    ax[1].legend(fontsize=8)
    save(fig, "event_source")

    # 3. Event properties by kind (test).
    fig, ax = plt.subplots(2, 2, figsize=(10, 6))
    props = [("peak_snr_db", np.arange(0, 40, 2), "peak SNR over floor (dB)"),
             ("span_min", np.arange(0.5, 8.5, 1), "event span (minutes)"),
             ("peak_minute", np.arange(0.5, 15.6, 1), "peak minute in window"),
             ("tilt", np.arange(-10, 10.1, 1), "fitted channel tilt (dB/decade)")]
    for a, (col, bins, lab) in zip(ax.ravel(), props):
        for kind, c in [("vessel", BLUE), ("background", ORANGE)]:
            v = te.loc[te["kind"] == kind, col]
            a.hist(v, bins=bins, density=True, histtype="step", lw=2, color=c, label=f"{kind} clip")
        a.set(xlabel=lab, ylabel="density")
    ax[0, 0].legend()
    fig.suptitle("Test events by matched source kind", color=INK)
    save(fig, "event_props")

    # 4. Clip reuse.
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
    for a, kind, c in [(ax[0], "vessel", BLUE), (ax[1], "background", ORANGE)]:
        vc = te.loc[(te["kind"] == kind) & (te["rms"] <= 1.0), "clip"].value_counts()
        a.bar(np.arange(len(vc[:30])), vc.values[:30], color=c, width=0.7)
        a.set(xlabel=f"{kind} clips, ranked (top 30 of {len(vc)})", ylabel="test events (rms <= 1 dB)",
              title=f"Reuse of {kind} clips")
    save(fig, "clip_reuse")

    # 5. Station fingerprint.
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
    top = site_P.idxmax(1).value_counts()
    ax[0].barh(top.index[::-1], top.values[::-1], color=BLUE, height=0.6)
    ax[0].set(xlabel="test windows", title="Nearest SA site by floor spectrum (kNN)")
    bins = np.linspace(0, np.percentile(np.r_[nn_test, nn_sa], 99), 40)
    ax[1].hist(nn_sa, bins=bins, density=True, histtype="step", lw=2, color=GREY, label="SA windows (to other SA)")
    ax[1].hist(nn_test, bins=bins, density=True, histtype="step", lw=2, color=BLUE, label="Test windows (to SA)")
    ax[1].set(xlabel="distance to nearest SA floor (dB units)", ylabel="density", title="How familiar are test backgrounds?")
    ax[1].legend()
    save(fig, "stations")

    # 6. Mean spectra of events by kind (offset-normalised library spectra of matched clips).
    fig, ax = plt.subplots(figsize=(6, 3.4))
    lib_spec = {}
    for kind, c in [("vessel", BLUE), ("background", ORANGE)]:
        sub = te[(te["kind"] == kind) & (te["rms"] <= 1.0)]
        S = []
        for _, rw in sub.iterrows():
            s = r9_lib.clips[int(rw["clip"])][int(rw["pos"]):int(rw["pos"]) + 30].mean(0)
            L = 10 * np.log10(s); S.append(L - L.mean() + rw["tilt"] * r9.X_LOG)
        S = np.array(S); lib_spec[kind] = np.median(S, 0)
        ax.plot(C.BAND_CENTRES_HZ, np.median(S, 0), color=c, lw=2, label=f"{kind} clips (n={len(S)})")
        ax.fill_between(C.BAND_CENTRES_HZ, *np.percentile(S, [25, 75], 0), color=c, alpha=0.15, lw=0)
    ax.set(xscale="log", xlabel="band centre (Hz)", ylabel="dB re spectrum mean", title="Added-event spectra in test, by kind")
    ax.legend()
    save(fig, "event_spectra")


r9_lib = None


def main():
    global r9_lib
    test = io.table_to_cube(io.load_test())
    bank, meta = sa_windows.load_bank()
    sims = {v: dataset.load(v, 3000 if v.startswith("m10") else 6000) for v in ["m3_base", "m10_dist100"]}
    rng = np.random.default_rng(0)
    simX = {v: d["X"][rng.choice(len(d["X"]), 1500, replace=False)].astype(float) for v, d in sims.items()}

    W = window_table(test)
    Wsim = {"SA bank": window_table(bank[rng.choice(len(bank), 4000, replace=False)])}
    Wsim.update({v: window_table(X) for v, X in simX.items()})

    r9_lib = r9.Library()
    E = pd.concat([event_table(test, r9_lib, "TEST")] + [event_table(X, r9_lib, v) for v, X in simX.items()])
    site_P, nn_test, nn_sa = site_fingerprint(test, bank, meta)
    dups = duplicate_minutes(test)

    W.to_csv(TAB / "eda_test_windows.csv", index=False)
    E.to_csv(TAB / "eda_events.csv", index=False)
    site_P.to_csv(TAB / "eda_test_site_probs.csv", index=False)
    plots(W, Wsim, E, site_P, nn_test, nn_sa)

    # ---------------------------------------------------------------- summary
    out = {}
    out["windows"] = {
        "typology": W["typology"].value_counts().to_dict(),
        "missing_minutes": W["n_missing"].value_counts().sort_index().to_dict(),
        "miss_first": float(W["miss_first"].mean()), "miss_last": float(W["miss_last"].mean()),
        "contrast_p10_50_90": np.percentile(W["contrast_db"], [10, 50, 90]).round(1).tolist(),
        "burst_runs": W["n_burst_runs"].value_counts().sort_index().to_dict(),
        "peak_minute_counts": W["peak_minute"].value_counts().sort_index().to_dict()}
    for nm, df in Wsim.items():
        out.setdefault("reference_windows", {})[nm] = {
            "typology": df["typology"].value_counts(normalize=True).round(3).to_dict(),
            "contrast_p10_50_90": np.percentile(df["contrast_db"], [10, 50, 90]).round(1).tolist()}
    ev = {}
    for s, df in E.groupby("set"):
        good = df[df["rms"] <= 1.0]
        per_win = good.groupby("window")["kind"].agg(lambda k: "+".join(sorted(set(k))))
        n_win = 1500
        ev[s] = {"events_rms<=1": int(len(good)), "windows_with_event": int(per_win.size),
                 "bg_kind_frac": round(float((good["kind"] == "background").mean()), 3),
                 "window_composition": per_win.value_counts().to_dict(),
                 "no_event_windows": int(n_win - per_win.size),
                 "events_per_window": good.groupby("window").size().value_counts().sort_index().to_dict(),
                 "by_kind": good.groupby("kind")[["peak_snr_db", "span_min", "tilt", "energy_frac", "rms", "margin_db"]]
                 .median().round(3).to_dict(orient="index")}
    out["events"] = ev
    te = E[(E["set"] == "TEST") & (E["rms"] <= 1.0)]
    out["clip_reuse"] = {k: {"events": int((te["kind"] == k).sum()), "distinct_clips": int(te.loc[te["kind"] == k, "clip"].nunique()),
                             "max_reuse": int(te.loc[te["kind"] == k, "clip"].value_counts().max() if (te["kind"] == k).any() else 0)}
                         for k in ["vessel", "background"]}
    out["vessel_types_matched"] = te.loc[te["kind"] == "vessel", "vtuad_label"].value_counts().to_dict()
    out["vessel_types_library"] = r9_lib.cmeta.loc[r9_lib.cmeta["kind"] == "vessel", "label"].value_counts().to_dict()
    out["stations"] = {"nearest_site": site_P.idxmax(1).value_counts().to_dict(),
                       "max_prob_median": float(site_P.max(1).median()),
                       "nn_dist_median_test": float(np.median(nn_test)), "nn_dist_median_sa": float(np.median(nn_sa)),
                       "test_frac_beyond_sa_p95": float(np.mean(nn_test > np.percentile(nn_sa, 95)))}
    out["duplicates"] = dups
    (TAB / "eda_summary.json").write_text(json.dumps(out, indent=1, default=str))
    print(json.dumps(out, indent=1, default=str))


if __name__ == "__main__":
    main()


# ------------------------------------------------------------- deeper questions
def deeper():
    """Scaling law, excerpt position in clips, reuse consistency, co-occurrence, station effects."""
    test = io.table_to_cube(io.load_test())
    lib = r9.Library()
    E = pd.read_csv(TAB / "eda_events.csv")
    W = pd.read_csv(TAB / "eda_test_windows.csv")
    site_P = pd.read_csv(TAB / "eda_test_site_probs.csv")
    out = {}
    for s in ["TEST", "m3_base", "m10_dist100"]:
        e = E[(E["set"] == s) & (E["rms"] <= 1.0)].copy()
        if s == "TEST":
            X = test
        else:
            d = dataset.load(s, 3000 if s.startswith("m10") else 6000)
            X = d["X"][np.random.default_rng(0).choice(len(d["X"]), 1500, replace=False)].astype(float)
        floor_hb = np.array([10 * np.log10(np.nansum(10 ** (np.nanmedian(X[w], 0)[HB] / 10))) for w in e["window"]])
        floor_all = np.array([10 * np.log10(np.nansum(10 ** (np.nanmedian(X[w], 0) / 10))) for w in e["window"]])
        lib_hb = np.array([10 * np.log10((lib.clips[int(c)][int(p):int(p) + 30].mean(0) * 10 ** ((o + t * r9.X_LOG) / 10))[HB].sum())
                           for c, p, o, t in e[["clip", "pos", "offset", "tilt"]].to_numpy()])
        raw_hb = np.array([10 * np.log10(lib.clips[int(c)][int(p):int(p) + 30].mean(0)[HB].sum()) for c, p in e[["clip", "pos"]].to_numpy()])
        e["event_db"], e["floor_hb_db"], e["floor_db"], e["gain_db"] = lib_hb, floor_hb, floor_all, lib_hb - raw_hb
        res = {}
        for kind, g in e.groupby("kind"):
            if len(g) < 20:
                continue
            sl_event = np.polyfit(g["floor_hb_db"], g["event_db"], 1)[0]
            sl_gain = np.polyfit(g["floor_hb_db"], g["gain_db"], 1)[0]
            res[kind] = dict(n=len(g), slope_event_vs_floor=round(float(sl_event), 3),
                             corr_event_floor=round(float(np.corrcoef(g["floor_hb_db"], g["event_db"])[0, 1]), 3),
                             slope_gain_vs_floor=round(float(sl_gain), 3),
                             snr_p10_50_90=np.percentile(g["event_db"] - g["floor_hb_db"], [10, 50, 90]).round(1).tolist())
        out[f"scaling_{s}"] = res
        if s == "TEST":
            Et = e
    # Excerpt position inside vessel clips relative to the loudest minute (CPA proxy).
    rel = []
    for c, p in Et.loc[Et["kind"] == "vessel", ["clip", "pos"]].to_numpy():
        seg = lib.clips[int(c)]
        cs = np.cumsum(np.r_[0, seg[:, HB].sum(1)])
        m = (cs[30:] - cs[:-30])
        n = len(m)
        rel.append(dict(rel_to_peak_min=(int(p) - int(np.argmax(m))) / 30.0, frac_pos=int(p) / max(n - 1, 1),
                        rank_loudness=float((m < m[int(p)]).mean())))
    rel = pd.DataFrame(rel)
    out["vessel_excerpt_position"] = {
        "minutes_from_clip_loudest_p10_50_90": rel["rel_to_peak_min"].quantile([.1, .5, .9]).round(2).tolist(),
        "loudness_rank_of_excerpt_mean": round(float(rel["rank_loudness"].mean()), 3),
        "loudness_rank_frac_top20pct": round(float((rel["rank_loudness"] >= 0.8).mean()), 3)}
    bgp = []
    for c, p in Et.loc[Et["kind"] == "background", ["clip", "pos"]].to_numpy():
        seg = lib.clips[int(c)]; cs = np.cumsum(np.r_[0, seg[:, HB].sum(1)]); m = cs[30:] - cs[:-30]
        bgp.append(dict(frac_pos=int(p) / max(len(m) - 1, 1), rank_loudness=float((m < m[int(p)]).mean())))
    bgp = pd.DataFrame(bgp)
    out["background_excerpt_position"] = {"frac_pos_p10_50_90": bgp["frac_pos"].quantile([.1, .5, .9]).round(2).tolist(),
                                          "loudness_rank_mean": round(float(bgp["rank_loudness"].mean()), 3),
                                          "loudness_rank_frac_top20pct": round(float((bgp["rank_loudness"] >= 0.8).mean()), 3)}
    # Reuse consistency: the same clip's gain spread (absolute scaling would give small spread).
    g = Et.groupby(["kind", "clip"])["gain_db"].agg(["count", "std"])
    out["reuse_gain_sd_db"] = {k: round(float(v[v["count"] >= 4]["std"].median()), 2) for k, v in g.groupby(level=0)}
    out["floor_level_sd_db"] = round(float(Et.groupby("window")["floor_hb_db"].first().std()), 2)
    # Co-occurrence.
    comp = Et.groupby("window")["kind"].agg(lambda k: set(k))
    pv = np.mean([("vessel" in s) for s in comp.reindex(range(1500)).fillna("").apply(lambda s: s if isinstance(s, set) else set())])
    pb = np.mean([("background" in s) for s in comp.reindex(range(1500)).apply(lambda s: s if isinstance(s, set) else set())])
    pboth = np.mean([({"vessel", "background"} <= s) for s in comp.reindex(range(1500)).apply(lambda s: s if isinstance(s, set) else set())])
    out["cooccurrence"] = dict(p_vessel=round(pv, 3), p_background=round(pb, 3), p_both=round(pboth, 3),
                               p_both_if_independent=round(pv * pb, 3))
    # Station effects.
    site = site_P.idxmax(1)
    kinds = comp.reindex(range(1500)).apply(lambda s: "+".join(sorted(s)) if isinstance(s, set) else "none")
    tab = pd.crosstab(site, kinds, normalize="index").round(3)
    tab["n"] = site.value_counts()
    out["composition_by_nearest_site"] = tab[tab["n"] >= 50].to_dict(orient="index")
    W["kinds"] = kinds.values
    out["typology_by_kinds"] = pd.crosstab(W["kinds"], W["typology"]).to_dict(orient="index")
    out["missing_first_by_kinds"] = W.groupby("kinds")["miss_first"].mean().round(3).to_dict()
    Et.to_csv(TAB / "eda_events_test_scaled.csv", index=False)
    rel.to_csv(TAB / "eda_vessel_excerpt_position.csv", index=False)
    (TAB / "eda_deeper.json").write_text(json.dumps(out, indent=1, default=str))
    print(json.dumps(out, indent=1, default=str))

    # Figures: scaling law and excerpt position.
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
    for kind, c in [("vessel", BLUE), ("background", ORANGE)]:
        m = Et["kind"] == kind
        ax[0].scatter(Et.loc[m, "floor_hb_db"], Et.loc[m, "event_db"], s=8, color=c, alpha=0.5, label=f"{kind} clip")
    lo, hi = Et["floor_hb_db"].min(), Et["floor_hb_db"].max()
    ax[0].plot([lo, hi], [lo + 11, hi + 11], color=INK2, lw=1, ls="--", label="slope 1 (relative scaling)")
    ax[0].set(xlabel="window floor, 1-4 kHz (dB)", ylabel="event peak level, 1-4 kHz (dB)", title="Is the addition scaled to the background?")
    ax[0].legend(fontsize=8)
    ax[1].hist(rel["rank_loudness"], bins=np.linspace(0, 1, 21), color=BLUE, alpha=0.85, rwidth=0.9)
    ax[1].set(xlabel="loudness rank of the matched minute within its vessel clip (1 = loudest)",
              ylabel="test events", title="Which part of a vessel clip is used?")
    save(fig, "scaling_position")


if __name__ == "__main__" and False:
    pass
