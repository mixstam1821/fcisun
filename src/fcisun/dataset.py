"""Training and validation patches. The test period is never turned into patches."""

from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from .config import Config

if TYPE_CHECKING:                   # training must not need the satellite packages (Kaggle)
    from .scenes import Scenes

SHARD = 64


def build(cfg: Config, sc: Scenes, progress=print) -> dict:
    s = cfg.sample
    P = s.patch
    if sc.h < P or sc.w < P:
        raise ValueError(f"the area ({sc.h} x {sc.w} px) is smaller than sample.patch = {P}")
    rng = np.random.default_rng(s.seed)
    names = sc.layout()
    L = len(cfg.target.leads)
    rep = {"layout": names, "leads": cfg.target.leads, "patch": P}
    m1 = np.zeros(len(names))
    m2 = np.zeros(len(names))
    cnt = 0
    for split in ("train", "val"):
        d = cfg.patches_path / split
        d.mkdir(parents=True, exist_ok=True)
        for f in d.glob("*.npy"):
            f.unlink()
        slots = np.array(sc.forecast_slots(split, s.stride_minutes))
        cap = s.max_patches if split == "train" else max(1, s.max_patches // 4)
        # spread the patch budget over all scenes, so that a cap never cuts off the last months
        if len(slots) * s.per_scene > cap:
            slots = np.sort(rng.choice(slots, max(1, cap // s.per_scene), replace=False))
        xs, ys, n, k, skipped = [], [], 0, 0, 0
        for c, i in enumerate(slots):
            x = sc.inputs(int(i))
            yy = [sc.target(int(i), j) for j in range(L)]
            y = np.stack([np.full((sc.h, sc.w), np.nan, "float32") if a is None else a for a in yy])
            for _ in range(s.per_scene):
                r, q = int(rng.integers(0, sc.h - P + 1)), int(rng.integers(0, sc.w - P + 1))
                yp = y[:, r:r + P, q:q + P]
                ok = np.isfinite(yp)
                if ok.mean() < 0.1:
                    skipped += 1
                    continue
                if (yp[ok] < cfg.eval.exposed_kc).mean() < 0.02 and rng.random() > s.clear_keep:
                    skipped += 1
                    continue
                xp = x[:, r:r + P, q:q + P]
                xs.append(xp.astype("float16"))
                ys.append(yp.astype("float16"))
                n += 1
                if split == "train":
                    v = xp.reshape(len(names), -1).astype("float64")
                    m1 += v.mean(1)
                    m2 += (v**2).mean(1)
                    cnt += 1
                if len(xs) == SHARD:
                    np.save(d / f"x_{k:05d}.npy", np.stack(xs))
                    np.save(d / f"y_{k:05d}.npy", np.stack(ys))
                    xs, ys, k = [], [], k + 1
            if progress and c % 200 == 199:
                progress(f"  {split}: {c + 1}/{len(slots)} scenes, {n} patches")
        if xs:
            np.save(d / f"x_{k:05d}.npy", np.stack(xs))
            np.save(d / f"y_{k:05d}.npy", np.stack(ys))
        rep[split] = {"scenes": len(slots), "days": len({sc.issue(int(i)).date() for i in slots}), "patches": n, "skipped": skipped}
        if progress:
            progress(f"  {split}: {n} patches from {len(slots)} scenes on {rep[split]['days']} days ({skipped} cloud-free or empty ones left out)")
        if n == 0:
            raise ValueError(f"no {split} patches: check [split], the truth and the cube")
    mean = m1 / cnt
    rep["mean"], rep["std"] = mean.tolist(), np.sqrt(np.maximum(m2 / cnt - mean**2, 1e-4)).tolist()
    (cfg.patches_path / "stats.json").write_text(json.dumps(rep, indent=1))
    return rep


class PatchDataset:
    def __init__(self, root, split, augment=False):
        d = Path(root) / split
        xs = sorted(d.glob("x_*.npy"))
        if not xs:
            raise FileNotFoundError(f"no patches in {d}: run `fcisun dataset` first")
        self.x = [np.load(f, mmap_mode="r") for f in xs]
        self.y = [np.load(f.with_name(f.name.replace("x_", "y_")), mmap_mode="r") for f in xs]
        self.index = [(k, j) for k, a in enumerate(self.x) for j in range(len(a))]
        self.augment = augment

    def __len__(self):
        return len(self.index)

    def __getitem__(self, n):
        import torch

        k, j = self.index[n]
        x, y = np.asarray(self.x[k][j], "float32"), np.asarray(self.y[k][j], "float32")
        if self.augment:                    # mirrored weather is still valid weather
            if torch.rand(1).item() < 0.5:
                x, y = x[..., ::-1], y[..., ::-1]
            if torch.rand(1).item() < 0.5:
                x, y = x[..., ::-1, :], y[..., ::-1, :]
        return torch.from_numpy(np.ascontiguousarray(x)), torch.from_numpy(np.ascontiguousarray(y))
