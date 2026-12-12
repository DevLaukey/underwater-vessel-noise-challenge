"""Small 2-D CNN on the (15 minute x 25 band) window.

Input channels: band level minus the window energy-mean level (dB/10; absolute
calibration differs between recorders, so the absolute level enters only as one
scalar), and an observed-minute mask. Missing minutes are zero-filled AND
flagged by the mask -- never interpreted as silence. Output: sigmoid share,
trained with soft-label binary cross-entropy (proper scoring for a [0,1]
target). Optional auxiliary head predicts presence for score_added_vessel.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

from src import config as C

DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")   # weights are always saved on the CPU


def excess_channels(cube, chunk=20000):
    """Two maps relative to the window's own floor (20th percentile of each band's linear energy over observed
    minutes, as in features/excess.py): level above floor, and excess energy relative to the window mean (log10)."""
    out = np.zeros((len(cube), 2, *cube.shape[1:]), np.float32)
    for i in range(0, len(cube), chunk):
        c = np.asarray(cube[i:i + chunk], np.float64)
        obs = np.isfinite(c).all(2)
        M = np.where(obs[:, :, None], np.power(10.0, c / 10.0), np.inf)
        S = np.sort(M, 1)                                       # unobserved minutes sort last
        q = 0.2 * np.maximum(obs.sum(1) - 1, 0)
        lo = np.floor(q).astype(int); r = np.arange(len(c))
        hi = np.minimum(lo + 1, np.maximum(obs.sum(1) - 1, 0))
        w = (q - lo)[:, None]
        B = (S[r, lo] * (1 - w) + S[r, hi] * w)[:, None, :]
        M = np.where(obs[:, :, None], M, np.nan)
        tot = np.nanmean(np.nansum(M, 2) * np.where(obs, 1, np.nan), 1)[:, None, None]
        with np.errstate(divide="ignore", invalid="ignore"):
            a = np.clip(np.log10(M / B), -1, 6)
            b = np.clip(np.log10(np.maximum(M - B, 0) / tot), -6, 1) / 3 + 1
        out[i:i + chunk, 0] = np.nan_to_num(a)
        out[i:i + chunk, 1] = np.nan_to_num(b)
    return out


def prepare(cube, excess=False):
    cube = np.asarray(cube, np.float64)
    obs = np.isfinite(cube).all(2)
    E = np.power(10.0, cube / 10.0)
    win_db = 10 * np.log10(np.nanmean(np.nansum(E, 2) * np.where(obs, 1, np.nan), 1))
    rel = (cube - win_db[:, None, None]) / 10.0
    rel = np.where(np.isfinite(rel), rel, 0.0)
    x = np.stack([rel, np.repeat(obs[:, :, None], C.N_BANDS, 2).astype(float)], 1)
    s = ((win_db - 90.0) / 15.0)[:, None]
    x = torch.tensor(x, dtype=torch.float32)
    if excess:
        x = torch.cat([x, torch.from_numpy(excess_channels(cube))], 1)
    return x, torch.tensor(s, dtype=torch.float32)


class Net(nn.Module):
    """Conv over (time, frequency); frequency pooled twice. ~4M MACs/window."""

    def __init__(self, width=16, n_in=2):
        super().__init__()
        w = width

        def conv(i, o):
            return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU())
        self.f = nn.Sequential(conv(n_in, w), conv(w, 2 * w), nn.MaxPool2d((1, 2)),
                               conv(2 * w, 2 * w), nn.MaxPool2d((1, 2)), conv(2 * w, 2 * w))
        self.head = nn.Sequential(nn.Linear(4 * w + 1, 64), nn.ReLU(), nn.Linear(64, 2))

    def forward(self, x, s):
        h = self.f(x)
        h = torch.cat([h.mean((2, 3)), h.amax((2, 3)), s], 1)
        return self.head(h)  # logits: [share, presence]


class CNNModel:
    def __init__(self, epochs=12, batch=512, lr=3e-3, width=16, seed=C.SEED, aux_weight=0.3, excess=False):
        self.epochs, self.batch, self.lr, self.width = epochs, batch, lr, width
        self.seed, self.aux_weight, self.excess = seed, aux_weight, excess
        self.params = dict(epochs=epochs, batch=batch, lr=lr, width=width, aux_weight=aux_weight, excess=excess)

    def fit(self, cube, y, present):
        torch.manual_seed(self.seed)
        rng = np.random.default_rng(self.seed)
        x, s = prepare(cube, self.excess)
        yt = torch.tensor(y, dtype=torch.float32)
        pt = torch.tensor(present, dtype=torch.float32)
        x, s, yt, pt = (a.to(DEV) for a in (x, s, yt, pt))
        self.net = Net(self.width, 4 if self.excess else 2).to(DEV)
        opt = torch.optim.AdamW(self.net.parameters(), lr=self.lr, weight_decay=1e-4)
        n = len(y)
        steps = self.epochs * int(np.ceil(n / self.batch))
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, self.lr, total_steps=steps)
        bce = nn.BCEWithLogitsLoss()
        self.net.train()
        for ep in range(self.epochs):
            perm = rng.permutation(n)
            for i in range(0, n, self.batch):
                idx = torch.from_numpy(perm[i:i + self.batch]).to(DEV)
                xb = x[idx]
                flip = torch.from_numpy(rng.random(len(idx)) < 0.5).to(DEV)
                xb[flip] = xb[flip].flip(2)  # time reversal (physically symmetric)
                out = self.net(xb, s[idx])
                loss = bce(out[:, 0], yt[idx]) + self.aux_weight * bce(out[:, 1], pt[idx])
                opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        return self

    @torch.no_grad()
    def _logits(self, cube):
        self.net.eval()
        x, s = prepare(cube, self.excess)
        dev = next(self.net.parameters()).device
        run = lambda a, b: self.net(a.to(dev), b.to(dev)).cpu()  # noqa: E731
        o = torch.cat([run(x[i:i + 4096], s[i:i + 4096]) for i in range(0, len(x), 4096)])
        # Test-time averaging over time reversal.
        outs_f = [run(x[i:i + 4096].flip(2), s[i:i + 4096]) for i in range(0, len(x), 4096)]
        return (o + torch.cat(outs_f)) / 2

    def predict(self, cube):
        return torch.sigmoid(self._logits(cube)[:, 0]).numpy().astype(np.float64)

    def predict_proba(self, cube):
        return torch.sigmoid(self._logits(cube)[:, 1]).numpy().astype(np.float64)

    def save(self, path):
        torch.save({"state": {k: v.cpu() for k, v in self.net.state_dict().items()}, "params": self.params}, path)

    @classmethod
    def load(cls, path):
        ck = torch.load(path, weights_only=False, map_location="cpu")
        m = cls(**{k: v for k, v in ck["params"].items()})
        m.net = Net(m.width, 4 if m.excess else 2); m.net.load_state_dict(ck["state"]); m.net.to(DEV); return m
