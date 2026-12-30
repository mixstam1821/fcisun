"""Training: AdamW, warm-up then cosine decay, early stopping on the validation loss, best model kept.

``init`` starts from an existing model instead of from zero (fine-tuning on a new country)."""

from __future__ import annotations

import csv
import json
import math
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from . import __version__
from .config import Config
from .dataset import PatchDataset
from .model import UNet, load, loss_fn, save


def device_of(name: str):
    import torch

    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def train(cfg: Config, run_dir, init=None, progress=print) -> dict:
    import torch
    from torch.utils.data import DataLoader

    tc = cfg.train
    torch.manual_seed(tc.seed)
    np.random.seed(tc.seed)
    run = Path(run_dir)
    run.mkdir(parents=True, exist_ok=True)
    stats = json.loads((cfg.patches_path / "stats.json").read_text())
    dev = device_of(tc.device)
    tr, va = PatchDataset(cfg.patches_path, "train", tc.augment), PatchDataset(cfg.patches_path, "val")
    g = torch.Generator()
    g.manual_seed(tc.seed)
    dl = DataLoader(tr, tc.batch, shuffle=True, num_workers=tc.workers, drop_last=len(tr) > tc.batch, generator=g,
                    persistent_workers=tc.workers > 0, pin_memory=dev.type == "cuda")
    dv = DataLoader(va, tc.batch, num_workers=tc.workers)
    if init:
        model, ck = load(init, dev)
        if ck["layout"] != stats["layout"]:
            raise ValueError("--init: that model uses other [features] or [target] settings")
    else:
        model = UNet(len(stats["layout"]), len(stats["leads"]), cfg.model.base, cfg.model.depth, cfg.model.dropout, stats["mean"], stats["std"]).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=tc.lr, weight_decay=tc.weight_decay)
    steps, warm = max(1, tc.epochs * len(dl)), max(1, tc.warmup_epochs * len(dl))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / steps))))
    amp = dev.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    info = {"fcisun": __version__, "started": datetime.now(timezone.utc).isoformat(timespec="seconds"), "device": str(dev), "torch": torch.__version__,
            "parameters": model.n_params(), "train_patches": len(tr), "val_patches": len(va), "init": str(init) if init else None, "config": cfg.saved()}

    def validate():
        model.eval()
        tot = n = 0
        se = np.zeros((2, len(stats["leads"])))
        cnt = np.zeros(len(stats["leads"]))
        with torch.no_grad():
            for x, y in dv:
                x, y = x.to(dev), y.to(dev)
                o = model(x)
                tot += loss_fn(o, y).item() * len(x)
                n += len(x)
                ok = torch.isfinite(y)
                for j, p in enumerate((o[:, :, 0], x[:, -model.leads:])):
                    se[j] += torch.where(ok, (p - y) ** 2, 0.0).sum((0, 2, 3)).cpu().numpy()
                cnt += ok.sum((0, 2, 3)).cpu().numpy()
        r = np.sqrt(se.sum(1) / max(cnt.sum(), 1))
        return tot / max(n, 1), r[0], 100 * (1 - r[0] / max(r[1], 1e-9))

    if progress:
        progress(f"training on {dev}: {model.n_params():,} parameters, {len(tr)} training / {len(va)} validation patches")
    best, bad, hist = math.inf, 0, []
    keep = {"layout": stats["layout"], "experiment": cfg.saved(), "fcisun": __version__}
    if init:                                # the starting point is the first candidate: fine-tuning can never make it worse on validation
        best, r, gain = validate()
        save(model, run / "best.pt", epoch=0, **keep)
        if progress:
            progress(f"  before     val {best:.4f}  RMSE(kc) {r:.4f}  vs cmv {gain:+.1f} %")
    for ep in range(1, tc.epochs + 1):
        t = time.time()
        model.train()
        tot = n = 0
        for x, y in dl:
            x, y = x.to(dev, non_blocking=True), y.to(dev, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", enabled=amp):
                loss = loss_fn(model(x), y)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            tot += loss.item() * len(x)
            n += len(x)
        vl, r, gain = validate()
        row = {"epoch": ep, "train_loss": tot / max(n, 1), "val_loss": vl, "val_rmse_kc": r, "gain_vs_cmv_pct": gain, "seconds": time.time() - t}
        hist.append(row)
        better = vl < best - 1e-5
        if better:
            best, bad = vl, 0
            save(model, run / "best.pt", epoch=ep, **keep)
        else:
            bad += 1
        if progress:
            progress(f"  epoch {ep:3d}  train {row['train_loss']:.4f}  val {vl:.4f}  RMSE(kc) {r:.4f}  vs cmv {gain:+.1f} %  {row['seconds']:.0f}s{'  *' if better else ''}")
        with open(run / "history.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(row))
            w.writeheader()
            w.writerows(hist)
        if bad >= tc.patience:
            if progress:
                progress(f"  early stop: no improvement for {tc.patience} epochs")
            break
    info.update({"finished": datetime.now(timezone.utc).isoformat(timespec="seconds"), "best_val_loss": best, "epochs_run": len(hist)})
    (run / "run.json").write_text(json.dumps(info, indent=1, default=str))
    return info
