"""The network: a residual U-Net that corrects the moving-cloud forecast.

For every lead time it gives four maps of the clear-sky index: the mean, and the 10 %, 50 % and 90 %
quantiles. All start from the ``cmv`` input channel of that lead, so an untrained network is already as
good as the classical method, and training only adds corrections. The quantiles cannot cross.

The normalisation (means and spreads of the training patches) is stored inside the model.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

QUANTILES = (0.1, 0.5, 0.9)


def _groups(c: int) -> int:
    return next(g for g in (8, 4, 2, 1) if c % g == 0)


class ResBlock(nn.Module):
    def __init__(self, cin, cout, dropout=0.0):
        super().__init__()
        self.n1, self.c1 = nn.GroupNorm(_groups(cin), cin), nn.Conv2d(cin, cout, 3, padding=1)
        self.n2, self.c2 = nn.GroupNorm(_groups(cout), cout), nn.Conv2d(cout, cout, 3, padding=1)
        self.drop = nn.Dropout2d(dropout) if dropout > 0 else nn.Identity()
        self.skip = nn.Conv2d(cin, cout, 1) if cin != cout else nn.Identity()

    def forward(self, x):
        h = self.c1(F.silu(self.n1(x)))
        return self.c2(self.drop(F.silu(self.n2(h)))) + self.skip(x)


class UNet(nn.Module):
    def __init__(self, in_channels: int, leads: int, base=32, depth=4, dropout=0.1, mean=None, std=None):
        super().__init__()
        self.config = {"in_channels": in_channels, "leads": leads, "base": base, "depth": depth, "dropout": dropout}
        self.leads, self.depth = leads, depth
        self.register_buffer("mean", torch.zeros(in_channels) if mean is None else torch.as_tensor(mean, dtype=torch.float32))
        self.register_buffer("std", torch.ones(in_channels) if std is None else torch.as_tensor(std, dtype=torch.float32))
        w = [base * 2 ** min(i, 3) for i in range(depth + 1)]
        self.stem = nn.Conv2d(in_channels, w[0], 3, padding=1)
        self.enc, self.down, self.up, self.dec = nn.ModuleList(), nn.ModuleList(), nn.ModuleList(), nn.ModuleList()
        for i in range(depth + 1):
            d = dropout if i >= depth - 1 else 0.0
            self.enc.append(nn.Sequential(ResBlock(w[max(i - 1, 0)], w[i], d), ResBlock(w[i], w[i], d)))
            if i < depth:
                self.down.append(nn.Conv2d(w[i], w[i], 3, stride=2, padding=1))
        for i in reversed(range(depth)):
            self.up.append(nn.ConvTranspose2d(w[i + 1], w[i], 2, stride=2))
            self.dec.append(nn.Sequential(ResBlock(2 * w[i], w[i]), ResBlock(w[i], w[i])))
        last = nn.Conv2d(w[0], 4 * leads, 1)
        nn.init.zeros_(last.weight)
        nn.init.zeros_(last.bias)
        self.head = nn.Sequential(nn.GroupNorm(_groups(w[0]), w[0]), nn.SiLU(), last)

    def forward(self, x):
        """x: (B, C, H, W) physical values; H, W multiples of 2**depth. Returns (B, leads, 4, H, W): mean, q10, q50, q90."""
        cmv = x[:, -self.leads:]
        h = self.stem((x - self.mean[None, :, None, None]) / self.std[None, :, None, None])
        skips = []
        for i, blk in enumerate(self.enc):
            h = blk(h)
            if i < self.depth:
                skips.append(h)
                h = self.down[i](h)
        for up, dec in zip(self.up, self.dec):
            h = dec(torch.cat([up(h), skips.pop()], 1))
        o = self.head(h).view(x.shape[0], self.leads, 4, *x.shape[-2:]).float()
        q50 = cmv + o[:, :, 2]
        return torch.stack([cmv + o[:, :, 0], q50 - F.softplus(o[:, :, 1] - 2), q50, q50 + F.softplus(o[:, :, 3] - 2)], 2)

    @torch.no_grad()
    def full(self, x):
        """Any size: padded to a multiple of 2**depth, then cut back."""
        m = 2 ** self.depth
        h, w = x.shape[-2:]
        x = F.pad(x, (0, (-w) % m, 0, (-h) % m), mode="replicate")
        return self(x)[..., :h, :w]

    def n_params(self):
        return sum(p.numel() for p in self.parameters())


def loss_fn(out, y):
    """Squared error of the mean + pinball loss of the quantiles, only where the truth is known (y: B, leads, H, W)."""
    ok = torch.isfinite(y)
    n = ok.sum().clamp(min=1)
    y0 = torch.where(ok, y, torch.zeros_like(y))
    e = (y0 - out[:, :, 0]) * ok
    total = 2.0 * (e * e).sum() / n
    for k, q in enumerate(QUANTILES):
        d = (y0 - out[:, :, k + 1]) * ok
        total = total + torch.maximum(q * d, (q - 1) * d).sum() / n
    return total


def save(model: UNet, path, **extra):
    torch.save({"state_dict": model.state_dict(), "config": model.config, **extra}, path)


def load(path, device="cpu"):
    ck = torch.load(path, map_location=device, weights_only=False)
    m = UNet(**ck["config"])
    m.load_state_dict(ck["state_dict"])
    return m.eval().to(device), ck
