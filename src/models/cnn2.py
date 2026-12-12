"""Round 29: multi-task CNN. Same input and trunk as src/models/cnn.py, plus auxiliary heads trained on
simulator ground truth (training data only): total added share t = (V + D) / M, and per-minute vessel and
uncounted fractions V_m / M_m and D_m / M_m (observed minutes only). At inference only the share head is used.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

from src import config as C
from src.models.cnn import prepare

N = C.N_MINUTES


class Net2(nn.Module):
    def __init__(self, width=16):
        super().__init__()
        w = width

        def conv(i, o):
            return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU())
        self.f = nn.Sequential(conv(2, w), conv(w, 2 * w), nn.MaxPool2d((1, 2)),
                               conv(2 * w, 2 * w), nn.MaxPool2d((1, 2)), conv(2 * w, 2 * w))
        self.head = nn.Sequential(nn.Linear(4 * w + 1, 64), nn.ReLU(), nn.Linear(64, 3))   # share, presence, t
        self.minute = nn.Conv1d(2 * w, 2, 1)                                               # per-minute V, D fractions

    def forward(self, x, s):
        h = self.f(x)                                   # (n, 2w, 15, bands')
        g = self.head(torch.cat([h.mean((2, 3)), h.amax((2, 3)), s], 1))
        mm = self.minute(h.mean(3))                     # (n, 2, 15)
        return g, mm


class CNN2:
    def __init__(self, epochs=10, batch=512, lr=3e-3, width=16, seed=C.SEED, w_aux=0.3, w_t=0.5, w_min=0.5):
        self.epochs, self.batch, self.lr, self.width, self.seed = epochs, batch, lr, width, seed
        self.w_aux, self.w_t, self.w_min = w_aux, w_t, w_min
        self.params = dict(epochs=epochs, batch=batch, lr=lr, width=width, w_aux=w_aux, w_t=w_t, w_min=w_min)

    def fit(self, cube, y, present, parts):
        """parts: (n, 3, 15) per-minute B, D, V energies (zeros on unobserved minutes)."""
        torch.manual_seed(self.seed); rng = np.random.default_rng(self.seed)
        x, s = prepare(cube)
        tot = parts.sum(1)                                              # (n, 15)
        obs = tot > 0
        fm = np.stack([parts[:, 2], parts[:, 1]], 1) / np.where(obs, tot, 1.0)[:, None]
        t = (parts[:, 1].sum(1) + parts[:, 2].sum(1)) / tot.sum(1)
        T = lambda a: torch.tensor(np.asarray(a), dtype=torch.float32)   # noqa: E731
        yt, pt, tt, fmt, ot = T(y), T(present), T(t), T(fm), T(obs)
        self.net = Net2(self.width)
        opt = torch.optim.AdamW(self.net.parameters(), lr=self.lr, weight_decay=1e-4)
        n = len(y); steps = self.epochs * int(np.ceil(n / self.batch))
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, self.lr, total_steps=steps)
        bce = nn.BCEWithLogitsLoss(); bce_n = nn.BCEWithLogitsLoss(reduction="none")
        self.net.train()
        for _ in range(self.epochs):
            perm = rng.permutation(n)
            for i in range(0, n, self.batch):
                idx = torch.from_numpy(perm[i:i + self.batch])
                xb, fb, ob = x[idx], fmt[idx], ot[idx]
                flip = torch.from_numpy(rng.random(len(idx)) < 0.5)
                xb[flip] = xb[flip].flip(2); fb[flip] = fb[flip].flip(2); ob[flip] = ob[flip].flip(1)
                g, mm = self.net(xb, s[idx])
                lm = (bce_n(mm, fb) * ob[:, None]).sum() / (2 * ob.sum()).clamp(min=1)
                loss = (bce(g[:, 0], yt[idx]) + self.w_aux * bce(g[:, 1], pt[idx])
                        + self.w_t * bce(g[:, 2], tt[idx]) + self.w_min * lm)
                opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        return self

    @torch.no_grad()
    def predict(self, cube):
        self.net.eval(); x, s = prepare(cube); out = []
        for i in range(0, len(x), 4096):
            a = self.net(x[i:i + 4096], s[i:i + 4096])[0][:, 0]
            b = self.net(x[i:i + 4096].flip(2), s[i:i + 4096])[0][:, 0]
            out.append((a + b) / 2)
        return torch.sigmoid(torch.cat(out)).numpy().astype(np.float64)

    def save(self, path):
        torch.save({"state": self.net.state_dict(), "params": self.params}, path)
