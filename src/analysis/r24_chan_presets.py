"""Label-free (round 24): do test channel curves cluster into a few presets? PCA / nearest-neighbour of the
best-fit channel shape (Legendre deg 5, bands 63 Hz-4 kHz) for loud test events vs m19 / m19_alt / m17."""
import sys, os, json, numpy as np
sys.path.insert(0, "src/analysis")
from src import config as C
from src.data import io
from src.models import round9_match
from src.synth import dataset
from r18_fullprobe import peak_event
from numpy.polynomial import legendre
BL, BH = 3, 22                       # 63 Hz .. 3.98 kHz must all be observed above bg
xb = np.linspace(-1, 1, C.N_BANDS); P = legendre.legvander(xb, 5)
def curves(X, lib, nmax):
    out = []
    for W in X:
        e_db, w, snr = peak_event(W)
        if snr < 15 or not w[BL:BH].all(): continue
        w2 = np.zeros(25, bool); w2[BL:BH] = True
        A = P[w2]; D = e_db[w2][None] - lib.L[:, w2]
        coef, *_ = np.linalg.lstsq(A, D.T, rcond=None); R = D - (A @ coef).T
        rms = np.sqrt((R**2).mean(1)); j = int(np.argmin(rms))
        c = (P @ coef[:, j])[BL:BH]; out.append(np.r_[c - c.mean(), rms[j]])
        if len(out) >= nmax: break
    return np.array(out)
def stats(Cv):
    shp = Cv[:, :-1]; sp = np.sqrt((shp**2).mean(1)); keep = sp < np.quantile(sp, .95); shp = shp[keep]
    ev = np.linalg.svd(shp - shp.mean(0), compute_uv=False)**2; ev /= ev.sum()
    d = np.sqrt(((shp[:, None]-shp[None])**2).mean(-1)); np.fill_diagonal(d, np.inf)
    return dict(n=len(shp), spread_med=round(float(np.median(sp)), 2), nn_med=round(float(np.median(d.min(1))), 3),
                pca=[round(float(x), 3) for x in ev[:6]], fit_rms=round(float(np.median(Cv[:, -1])), 3))
lib = round9_match.Library(); rep = {}
Ct = curves(io.table_to_cube(io.load_test()), lib, 10**9); rep["test"] = stats(Ct); pass
rng = np.random.default_rng(0)
for v in ["m19", "m19_alt", "m17"]:
    d = dataset.load(v, 2000); s = rng.choice(len(d["y"]), 8000, replace=False)
    Cv = curves(d["X"][s].astype(float), lib, len(Ct)); rep[v] = stats(Cv)
print(json.dumps(rep, indent=1)); (C.REPORTS / "tables" / "round24_chan_presets.json").write_text(json.dumps(rep, indent=1))
