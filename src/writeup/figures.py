"""Figures of the research write-up from the saved tables and per-window results.

Run after real_eval: python -m src.writeup.figures
"""
from __future__ import annotations

import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

from src import config as C
from src.data import sa_windows
from src.writeup.real_eval import ART, GROUPS, NAMES, TAB

OUT = C.ROOT / "writeup" / "figures"
LAND = C.ROOT / "data" / "external" / "naturalearth" / "ne_50m_land.geojson"
BLUE, ORANGE, AQUA, INK, INK2, GRID = "#257de0", "#f47230", "#00b894", "#191919", "#666666", "#e7e7e7"
SEQ = LinearSegmentedColormap.from_list("seq", ["#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"])
plt.rcParams.update({"font.family": "serif", "font.size": 8, "axes.edgecolor": "#c2c2c2", "axes.labelcolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK2, "text.color": INK, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.titlesize": 8, "axes.titleweight": "bold", "axes.titlelocation": "left",
                     "axes.grid": False, "legend.frameon": False, "legend.fontsize": 7, "savefig.dpi": 220, "pdf.fonttype": 42})


def save(fig, name):
    fig.savefig(OUT / f"{name}.png", bbox_inches="tight"); fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight", dpi=220)
    plt.close(fig)


def recovery():
    T = pd.read_csv(TAB / "injection_sites.csv").sort_values("rmse_model"); S = pd.read_csv(TAB / "injection_strata.csv")
    fig, ax = plt.subplots(1, 2, figsize=(6.3, 2.75), gridspec_kw={"width_ratios": [1.25, 1], "wspace": .3})
    a = ax[0]; y = np.arange(len(T))
    a.hlines(y, 0, 1, color=GRID, lw=.6, zorder=0)
    a.errorbar(T["rmse_model"], y, xerr=[T["rmse_model"] - T["lo"], T["hi"] - T["rmse_model"]], fmt="none", ecolor=BLUE, lw=1.2)
    for c, col, m, lab in [("rmse_level", AQUA, "s", "received level"), ("rmse_excess", ORANGE, "D", "excess over floor"),
                           ("rmse_model", BLUE, "o", "CNN (95 % day bootstrap)")]:
        a.scatter(T[c], y, c=col, marker=m, s=24, ec="white", lw=.6, zorder=3, label=lab)
    a.set_yticks(y, T["site"]); a.set_xlim(0, max(.4, 1.04 * T[["rmse_level", "rmse_excess"]].max().max())); a.set_xlabel("RMSE of added-energy share")
    a.set_title("a. Held-out stations"); a.legend(loc="upper center", bbox_to_anchor=(.4, -.2), ncol=3, columnspacing=.8, handletextpad=.2)
    a = ax[1]; g = S[S["stratum"].str.contains("dB") | (S["stratum"] == "no addition")]; x = np.arange(len(g))
    for c, col, m in [("level", AQUA, "s"), ("excess", ORANGE, "D"), ("model", BLUE, "o")]:
        a.plot(x, g[c], color=col, marker=m, ms=4.5, lw=1.4, mec="white", mew=.6)
    a.set_xticks(x, [s.replace(" to ", "/").replace(" dB", "").replace("no addition", "none") for s in g["stratum"]], rotation=45)
    a.set_xlabel("added-to-background ratio (dB)"); a.set_ylabel("RMSE"); a.set_ylim(0); a.yaxis.grid(True, color=GRID, lw=.6)
    a.set_title("b. By strength of the addition")
    save(fig, "recovery")


def cases():
    X, _ = sa_windows.load_bank(); D = pd.read_csv(TAB / "cases.csv", parse_dates=["start"])
    sites = list(dict.fromkeys(D["site_id"])); rules = [("p99", "99th percentile"), ("p50", "median"), ("loud_low_index", "loud, lowest index")]
    fig, ax = plt.subplots(3, 4, figsize=(6.3, 5.0), sharex=True, sharey=True, gridspec_kw={"hspace": .62, "wspace": .12})
    for r, (rule, lab) in enumerate(rules):
        for c, s in enumerate(sites):
            d = D[(D["site_id"] == s) & (D["rule"] == rule)].iloc[0]; x = X[int(d["row"])]
            rel = x - np.nanpercentile(x, 20, axis=0)[None, :]
            im = ax[r, c].imshow(np.ma.masked_invalid(rel.T), origin="lower", aspect="auto", cmap=SEQ, vmin=0, vmax=20, extent=[.5, 15.5, -.5, 24.5])
            ax[r, c].set_facecolor("#bdbdbd")
            ax[r, c].set_title(f"{NAMES[s]}\n{d['start']:%Y-%m-%d %H:%M}\nindex {d['index']:.2f}, floor {d['excess']:.2f}", fontsize=5.8, fontweight="normal")
            ax[r, c].set_yticks([0, 5, 10, 15, 20], ["32", "100", "316", "1k", "3.2k"], fontsize=6); ax[r, c].set_xticks([1, 8, 15])
            ax[r, c].tick_params(labelsize=6)
        ax[r, 0].set_ylabel(f"{lab}\nband centre (Hz)", fontsize=6.5)
    for a in ax[-1]:
        a.set_xlabel("minute", fontsize=6.5)
    cb = fig.colorbar(im, ax=ax, shrink=.5, pad=.02); cb.set_label("dB above the band's floor in the window", fontsize=6.5); cb.ax.tick_params(labelsize=6)
    save(fig, "cases")


def land(a):
    for f in json.loads(LAND.read_text())["features"]:
        g = f["geometry"]
        for poly in (g["coordinates"] if g["type"] == "MultiPolygon" else [g["coordinates"]]):
            xy = np.array(poly[0])
            if xy[:, 0].max() > 10 and xy[:, 0].min() < 40 and xy[:, 1].min() < -20:
                a.fill(xy[:, 0], xy[:, 1], color="#f0eee9", ec="#a8a39a", lw=.5, zorder=0)


def maps():
    T = pd.read_csv(TAB / "real_sites.csv"); st = pd.read_csv(C.SA_STATIONS_CSV)
    st["site_id"] = st["site"].str.extract(r"^(\d+)")[0].astype(int)
    T = T.merge(st[["site_id", "latitude_candidate", "longitude_candidate"]], on="site_id")
    fig, ax = plt.subplots(2, 2, figsize=(6.3, 3.6), gridspec_kw={"width_ratios": [1.35, 1], "hspace": .3, "wspace": .24})
    wide = {1: (-58, 2), 2: (-42, 2), 9: (-12, -13), 10: (-46, -4), 13: (6, 1)}
    near = {3: (-10, -17), 4: (-8, 8), 5: (-50, 6), 6: (7, -8), 7: (-28, -13)}
    for r, (col, lab, sc, tit) in enumerate([
            ("level_rel_median", "median level\n(dB above recorder P10)", 1, "Acoustic pressure proxy: all sound"),
            ("frac_gt_02", "windows with\nindex > 0.2 (%)", 100, "Inferred passage-like activity")]):
        v = T[col] * sc; vmax = v.max()
        for c, ext in enumerate([(11.0, 34.2, -36.8, -27.4), (24.0, 27.9, -34.95, -33.4)]):
            a = ax[r, c]; land(a)
            p = a.scatter(T["longitude_candidate"], T["latitude_candidate"], c=v, cmap=SEQ, vmin=0, vmax=vmax, s=20 + T["days"] / 6, ec=INK, lw=.6, zorder=3)
            for t in T.itertuples():
                inb = 24.6 < t.longitude_candidate < 26.6
                if bool(c) != inb:
                    continue
                val = getattr(t, col) * sc
                txt = f"{t.site} {val:.1f}"
                o = near[t.site_id] if c else wide[t.site_id]
                a.annotate(txt, (t.longitude_candidate, t.latitude_candidate), xytext=o, textcoords="offset points", fontsize=5.8, zorder=4)
            a.set_xlim(ext[:2]); a.set_ylim(ext[2:]); a.set_aspect(1 / np.cos(np.deg2rad(-np.mean(ext[2:])))); a.tick_params(labelsize=6)
            km = 200 if not c else 25; x0 = ext[0] + (ext[1] - ext[0]) * (.68 if not c else .78); y0 = ext[2] + (ext[3] - ext[2]) * .07
            dx = km / (111.32 * np.cos(np.deg2rad(-y0))); a.plot([x0, x0 + dx], [y0, y0], color=INK, lw=1.4)
            a.text(x0 + dx / 2, y0 + (ext[3] - ext[2]) * .025, f"{km} km", ha="center", fontsize=5.8)
            a.set_title(("ac" if not c else "bd")[r] + ". " + (tit if not c else "Eastern Cape detail"))
        cb = fig.colorbar(p, ax=ax[r], shrink=.85, pad=.02); cb.set_label(lab, fontsize=6.3); cb.ax.tick_params(labelsize=6)
        ax[r, 0].set_ylabel("latitude (deg)", fontsize=6.5)
    for a in ax[1]:
        a.set_xlabel("longitude (deg)", fontsize=6.5)
    save(fig, "maps")


def months():
    M = pd.read_csv(TAB / "real_months.csv"); M = M[M["windows"] >= 20]
    cols = sorted(M["month"].unique()); sites = sorted(M["site_id"].unique())
    fig, ax = plt.subplots(2, 1, figsize=(6.3, 3.9), sharex=True, gridspec_kw={"hspace": .22})
    for a, (c, lab, sc, t) in zip(ax, [("level_rel", "dB above recorder's\n10th percentile", 1, "a. Received level, all sound (median)"),
                                       ("frac_gt_02", "% of windows", 100, "b. Inferred passage-like activity (index > 0.2)")]):
        Z = M.pivot(index="site_id", columns="month", values=c).reindex(index=sites, columns=cols).to_numpy() * sc
        im = a.imshow(np.ma.masked_invalid(Z), aspect="auto", cmap=SEQ, vmin=0, vmax=np.nanpercentile(Z, 97), interpolation="nearest")
        a.set_facecolor("#f4f4f4"); a.set_yticks(range(len(sites)), [NAMES[s] for s in sites], fontsize=6.3); a.set_title(t)
        a.set_xticks(np.arange(-.5, len(cols)), minor=True); a.set_yticks(np.arange(-.5, len(sites)), minor=True)
        a.grid(which="minor", color="white", lw=.7); a.tick_params(which="minor", length=0)
        cb = fig.colorbar(im, ax=a, pad=.015, extend="max"); cb.set_label(lab, fontsize=6.3); cb.ax.tick_params(labelsize=6)
    step = max(1, len(cols) // 26)
    ax[1].set_xticks(range(0, len(cols), step), cols[::step], rotation=90, fontsize=6)
    save(fig, "months")


def controls():
    S = pd.read_csv(TAB / "source_control_sites.csv"); O = pd.read_csv(TAB / "real_controls.csv").set_index("control")
    I = pd.read_csv(TAB / "occlusion_injected.csv")
    fig, ax = plt.subplots(1, 2, figsize=(6.3, 2.4), gridspec_kw={"wspace": .5, "width_ratios": [1, 1.1]})
    a = ax[0]; g = S.groupby(["source", "db"])[["added", "before", "after"]].mean()
    v = g.loc["vessel"]; a.plot(v.index, v["added"], color=INK2, lw=1, ls="--", label="energy added")
    for s, col, m, lab in [("vessel", BLUE, "o", "VTUAD vessel (held out)"), ("background", ORANGE, "D", "VTUAD background (seen)"),
                            ("other station", AQUA, "s", "other SA station"), ("wind-like noise", "#6a4ce2", "^", "wind-like noise")]:
        q = g.loc[s]; a.plot(q.index, q["after"], color=col, marker=m, ms=4.5, lw=1.4, mec="white", mew=.6, label=lab)
    a.set_xlabel("added-to-background ratio (dB)"); a.set_ylabel("mean index"); a.set_ylim(0); a.yaxis.grid(True, color=GRID, lw=.6)
    a.set_title("a. Same energy, different source"); a.legend(loc="upper center", bbox_to_anchor=(.5, -.24), ncol=2, columnspacing=.8)
    a = ax[1]; y = np.arange(len(GROUPS)); real = [O.loc["occ_" + k, "high_after"] - O.loc["occ_" + k, "high_before"] for k in GROUPS]
    a.axvline(0, color="#c2c2c2", lw=.8)
    a.barh(y - .19, I["mean_change_present"], .34, color=BLUE, label="windows with an addition"); a.barh(y + .19, real, .34, color=ORANGE, label="unaltered windows, index > 0.2")
    a.set_yticks(y, list(GROUPS)); a.set_xlabel("change of mean index")
    a.set_title("b. Effect of flattening a band group"); a.legend(loc="upper center", bbox_to_anchor=(.4, -.24), ncol=1)
    save(fig, "controls")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    for f in (recovery, cases, maps, months, controls):
        f(); print(f.__name__, "ok", flush=True)
