"""The forecasts that the U-Net has to beat, and one common interface for all of them.

* **persistence**: the clouds of now stay where they are (kc_now);
* **cmv**: the clouds of now move on with the present wind (cloud motion vectors);
* **lightgbm**: gradient-boosted trees that correct the cmv forecast with a few hand-made features;
* **unet**: the network.

All of them start from the same estimate of the present clouds, made from the image alone. So the
comparison is fair, and it is what you could really run in real time.

Every predictor returns a dict with arrays (leads, H, W): ``mean`` (best for RMSE) and, for the U-Net,
``q10``, ``q50``, ``q90``. The simple models get their uncertainty from the validation errors
(evaluate.Calibration).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.ndimage import uniform_filter

from .config import Config
from .scenes import Scenes, background_path, make_background
from .sun import KC_MAX, cos_sza


class Persistence:
    name = "persistence"

    def __call__(self, sc: Scenes, i: int) -> dict:
        return {"mean": np.repeat(sc.kc_now(i)[None], len(sc.cfg.target.leads), 0)}


class CMV:
    name = "cmv"

    def __call__(self, sc, i):
        return {"mean": sc.advect(i)}


LGB_NAMES = ["cmv", "kc_now", "cmv_mean_7px", "cmv_mean_25px", "kc_mean_25px", "kc_std_9px", "kc_change", "ir_105", "split_window", "wv_63",
             "ir_105_change", "background_vis", "cos_sza_now", "cos_sza_then", "lead"]


def lgb_features(sc: Scenes, i: int, k: int) -> np.ndarray:
    from datetime import timedelta

    f = sc.cfg.features
    now, cmv = sc.kc_now(i), sc.advect(i)[k]
    before = sc.kc_now(i - f.flow_lag // 10)
    ir, ir0 = sc.channel(i, "ir_105"), sc.channel(i - f.flow_lag // 10, "ir_105")
    m9 = uniform_filter(now, 9)
    T = sc.issue(i)
    lead = sc.cfg.target.leads[k]
    planes = [cmv, now, uniform_filter(cmv, 7), uniform_filter(cmv, 25), uniform_filter(now, 25), np.sqrt(np.maximum(uniform_filter(now * now, 9) - m9**2, 0)),
              uniform_filter(now - before, 9), ir, ir - sc.channel(i, "ir_123"), sc.channel(i, "wv_63") if "wv_63" in f.bt else np.zeros_like(ir), ir - ir0,
              sc.background[0], cos_sza(sc.lon, sc.lat, T), cos_sza(sc.lon, sc.lat, T + timedelta(minutes=lead)), np.full_like(ir, lead)]
    return np.stack(planes).astype("float32")


class LGBM:
    name = "lightgbm"

    def __init__(self, booster):
        self.b = booster

    def __call__(self, sc, i):
        out = []
        for k in range(len(sc.cfg.target.leads)):
            X = lgb_features(sc, i, k)
            d = self.b.predict(X.reshape(len(X), -1).T, num_threads=0).reshape(sc.h, sc.w)
            out.append(np.clip(X[0] + d, 0, KC_MAX))
        return {"mean": np.stack(out).astype("float32")}


class CNN:
    name = "unet"

    def __init__(self, path, device="auto"):
        from .model import load
        from .train import device_of

        self.dev = device_of(device)
        self.model, self.ckpt = load(path, self.dev)

    def __call__(self, sc, i):
        import torch

        if self.ckpt.get("layout") != sc.layout():
            raise ValueError("[features] or [target] changed since the U-Net was trained: train again or restore the settings")
        with torch.no_grad():
            y = self.model.full(torch.from_numpy(sc.inputs(i)[None]).to(self.dev))[0].float().cpu().numpy()
        y = np.clip(y, 0, KC_MAX)
        return {"mean": y[:, 0], "q10": y[:, 1], "q50": y[:, 2], "q90": y[:, 3]}


# --------------------------------------------------------------------------------------------- fitting
def _params(cfg):
    return {"objective": "regression", "learning_rate": 0.1, "num_leaves": 31, "min_data_in_leaf": 1000, "feature_fraction": 0.9,
            "bagging_fraction": 0.8, "bagging_freq": 1, "lambda_l2": 5.0, "seed": cfg.sample.seed, "verbosity": -1, "num_threads": 0}


def _fit(cfg, tr, va, names, rounds=150):          # few trees: they run on every pixel of every scan
    import lightgbm as lgb

    d = lgb.Dataset(tr[0], tr[1], feature_name=names)
    b = lgb.train(_params(cfg), d, rounds, valid_sets=[lgb.Dataset(va[0], va[1], reference=d)], callbacks=[lgb.early_stopping(15, verbose=False)])
    return b


def _sample(rng, ok, n):
    idx = np.flatnonzero(ok)
    return idx if len(idx) <= n else rng.choice(idx, n, replace=False)


def fit_baselines(cfg: Config, cube, run_dir, truth, progress=print) -> dict:
    """Background, kc_now and the LightGBM forecast. Fitted on the training days; the validation days only stop the training."""
    run = Path(run_dir)
    run.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(cfg.sample.seed)
    sc = Scenes(cfg, cube, truth=truth)
    tr = sc.forecast_slots("train", 30)
    va = sc.forecast_slots("val", 30)
    if not tr or not va:
        raise ValueError(f"{len(tr)} training and {len(va)} validation scenes: check [split], the truth files and the cube")
    bg, n, nd = make_background(sc, tr)
    cfg.work.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(background_path(cfg), background=bg)
    sc.background = bg
    if progress:
        progress(f"ground reflectance from {n} scans on {nd} days" + ("  (few days: some pixels may never be cloud-free)" if nd < 12 else ""))

    # 1. the present: kc_now from the image
    def now_set(slots, per):
        X, Y = [], []
        for i in slots:
            y = sc.truth_now(i)
            if y is None:
                continue
            j = _sample(rng, np.isfinite(y).ravel(), per)
            F, names = sc.retrieval_features(i)
            X.append(F.reshape(len(F), -1)[:, j].T)
            Y.append(y.ravel()[j])
        return (np.concatenate(X), np.concatenate(Y)), names

    per = max(200, min(3000, 1_500_000 // max(len(tr), 1)))
    a, names = now_set(tr, per)
    b, _ = now_set(va, per)
    sc.retrieval = _fit(cfg, a, b, names)
    sc.retrieval.save_model(str(run / "kc_now.txt"))
    e = np.clip(sc.retrieval.predict(b[0]), 0, KC_MAX) - b[1]
    info = {"kc_now_val_rmse": float(np.sqrt(np.mean(e**2))), "kc_now_val_bias": float(e.mean()), "kc_now_val_corr": float(np.corrcoef(e + b[1], b[1])[0, 1])}
    if progress:
        progress(f"kc_now: validation RMSE {info['kc_now_val_rmse']:.3f}, bias {info['kc_now_val_bias']:+.3f}, correlation {info['kc_now_val_corr']:.3f}")
    sc._kc.clear()

    # 2. the future: LightGBM corrects cmv
    L = len(cfg.target.leads)

    def fc_set(slots, per):
        X, Y = [], []
        for i in slots:
            for k in range(L):
                y = sc.target(i, k)
                if y is None:
                    continue
                j = _sample(rng, np.isfinite(y).ravel(), per)
                if not len(j):
                    continue
                F = lgb_features(sc, i, k).reshape(len(LGB_NAMES), -1)[:, j].T
                X.append(F)
                Y.append(y.ravel()[j] - F[:, 0])
        return np.concatenate(X), np.concatenate(Y)

    per = max(100, min(1500, 3_000_000 // max(len(tr) * L, 1)))
    a, b = fc_set(tr, per), fc_set(va, per)
    m = _fit(cfg, a, b, LGB_NAMES)
    m.save_model(str(run / "lightgbm.txt"))
    imp = sorted(zip(LGB_NAMES, m.feature_importance("gain")), key=lambda x: -x[1])
    tot = sum(x[1] for x in imp) or 1
    info.update({"train_scenes": len(tr), "val_scenes": len(va), "train_pixels": len(a[0]), "trees": m.best_iteration,
                 "importance": {k: round(float(v / tot), 3) for k, v in imp}})
    (run / "baselines.json").write_text(json.dumps(info, indent=1))
    if progress:
        progress(f"lightgbm: {len(a[0]):,} training pixels, {m.best_iteration} trees; most useful: " + ", ".join(f"{k} {v / tot:.0%}" for k, v in imp[:5]))
    return info


def load_predictors(cfg: Config, run_dir, unet: bool | None = None) -> dict:
    """``unet``: True (must exist), False (skip it) or None (use it if it is there)."""
    import lightgbm as lgb

    run = Path(run_dir)
    out = {"persistence": Persistence(), "cmv": CMV()}
    if not (run / "lightgbm.txt").exists():
        raise ValueError(f"{run}/lightgbm.txt missing: run `fcisun baselines` first")
    out["lightgbm"] = LGBM(lgb.Booster(model_file=str(run / "lightgbm.txt")))
    if unet is not False and (run / "best.pt").exists():
        out["unet"] = CNN(run / "best.pt", cfg.train.device)
    elif unet:
        raise ValueError(f"{run}/best.pt missing: run `fcisun train` first")
    return out
