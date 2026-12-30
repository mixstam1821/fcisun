"""Calibration on the validation days, the go/no-go test, and the final test.

* Uncertainty bands and the ramp threshold are fitted on **validation** and applied unchanged to the test.
* Scores are in W/m2 on **full scenes**, never on chosen patches.
* Scores are given for all pixels and for **cloud-exposed** pixels: those with a cloud nearby *at forecast
  time*. In a Greek summer most pixels are cloud-free, every method is right there, and an average over all
  of them hides the differences.
* Every score has a 95 % interval from resampling whole days.
"""

from __future__ import annotations

import json
from datetime import timedelta
from pathlib import Path

import numpy as np

from .config import Config
from .metrics import SUBSETS, Acc, best_ramp_threshold, bootstrap, ci, ramp_scores, scores
from .predictors import load_predictors
from .scenes import Scenes, load_scenes
from .sun import KC_MAX

NBIN = 15                   # forecast values are cut into this many bins with equal numbers of pixels


class Calibration:
    """Simple models: quantiles of the validation errors, per lead and forecast value. U-Net: one shift per
    lead for each of its own quantiles, so that they are right on validation."""

    def __init__(self, d: dict | None = None):
        self.d = d or {}

    def __call__(self, name: str, f: dict) -> dict:
        c = self.d.get(name)
        if c is None:
            raise ValueError(f"{name} is not calibrated: run `fcisun calibrate`")
        m = np.clip(f["mean"], 0, KC_MAX)
        out = {"mean": m}
        L = len(m)
        if "q50" in f:
            for q in ("q10", "q50", "q90"):
                out[q] = f[q] + np.asarray(c[q], "float32").reshape(L, 1, 1)
        else:
            for q in ("q10", "q50", "q90"):
                out[q] = np.stack([m[k] + np.interp(m[k], c["at"][k], c[q][k]) for k in range(L)]).astype("float32")
        out["q50"] = np.clip(out["q50"], 0, KC_MAX)
        out["q10"] = np.clip(np.minimum(out["q10"], out["q50"]), 0, KC_MAX)
        out["q90"] = np.clip(np.maximum(out["q90"], out["q50"]), 0, KC_MAX)
        return out

    def ramp(self, name):
        return float(self.d[name]["ramp_threshold"])

    def best(self) -> str:
        """The learned model with the smallest error on validation. The U-Net has to earn its place."""
        return min((m for m in ("lightgbm", "unet") if m in self.d), key=lambda m: self.d[m]["val_rmse_kc"])

    def save(self, p):
        Path(p).write_text(json.dumps(self.d, indent=1))

    @classmethod
    def load(cls, p):
        p = Path(p)
        if not p.exists():
            raise ValueError(f"{p} missing: run `fcisun calibrate` first")
        return cls(json.loads(p.read_text()))


def _margin(cfg, h, w):
    m = np.zeros((h, w), bool)
    k = cfg.eval.margin_px
    m[k:h - k, k:w - k] = True
    return m


def _loop(sc: Scenes, slots, preds, fn, progress=None):
    """Runs all models on full scenes: fn(i, forecasts, targets, known-pixel mask)."""
    keep = _margin(sc.cfg, sc.h, sc.w)
    L = len(sc.cfg.target.leads)
    for n, i in enumerate(slots):
        ys = [sc.target(i, k) for k in range(L)]
        ys = [None if y is None else np.where(keep, y, np.nan) for y in ys]
        fn(i, {m: p(sc, i) for m, p in preds.items()}, ys)
        if progress and n % 50 == 49:
            progress(f"  {n + 1}/{len(slots)} scenes")


def ramp_inputs(sc: Scenes, i: int, f: dict, y):
    """Predicted fall of kc within the hour, and whether it really happened (needs the truth of now)."""
    e = sc.cfg.eval
    k = sc.cfg.target.leads.index(e.ramp_lead)
    now = sc.truth_now(i)
    if now is None or y[k] is None:
        return None
    ok = np.isfinite(now) & np.isfinite(y[k])
    event = (now - y[k] >= e.ramp_drop)[ok]
    est = sc.kc_now(i)[ok]
    return {m: est - np.clip(p["mean"][k], 0, KC_MAX)[ok] for m, p in f.items()}, event


def calibrate(cfg: Config, cube, run_dir, unet=None, progress=print, fraction: float = 0.04) -> Calibration:
    sc = load_scenes(cfg, cube, run_dir, need_truth=True)
    preds = load_predictors(cfg, run_dir, unet)
    slots = sc.forecast_slots("val", cfg.eval.stride_minutes)
    if not slots:
        raise ValueError("no validation scenes")
    L = len(cfg.target.leads)
    rng = np.random.default_rng(0)
    data = {m: [[] for _ in range(L)] for m in preds}
    acc = {m: Acc(L) for m in preds}

    def fn(i, f, ys):
        for k, y in enumerate(ys):
            if y is None:
                continue
            j = np.flatnonzero((np.isfinite(y) & (rng.random(y.shape) < fraction)).ravel())
            for m, p in f.items():
                cols = [p[q][k].ravel()[j] for q in ("mean", "q10", "q50", "q90") if q in p]
                data[m][k].append(np.stack([y.ravel()[j], *cols]))
        r = ramp_inputs(sc, i, f, ys)
        if r:
            for m, fall in r[0].items():
                acc[m].add_ramp("val", fall, r[1])

    if progress:
        progress(f"calibrating {', '.join(preds)} on {len(slots)} validation scenes")
    _loop(sc, slots, preds, fn, progress)
    cal = {}
    for m in preds:
        c = {"q10": [], "q50": [], "q90": []}
        mse = []
        for k in range(L):
            a = np.concatenate(data[m][k], 1) if data[m][k] else np.zeros((5, 0))
            if a.shape[1] < 100:
                raise ValueError(f"too little validation truth at +{cfg.target.leads[k]} min")
            mse.append(float(np.mean((a[0] - np.clip(a[1], 0, KC_MAX)) ** 2)))
            if a.shape[0] == 5:
                for n, q in enumerate((0.1, 0.5, 0.9)):
                    c[f"q{int(q * 100)}"].append(float(np.quantile(a[0] - a[2 + n], q)))
            else:                               # sort by forecast value, cut into equal parts, quantiles of the error in each
                parts = np.array_split(np.argsort(a[1], kind="stable"), min(NBIN, max(1, a.shape[1] // 100)))
                c.setdefault("at", []).append([float(np.median(a[1][j])) for j in parts])
                for q in (0.1, 0.5, 0.9):
                    c[f"q{int(q * 100)}"].append([float(np.quantile((a[0] - a[1])[j], q)) for j in parts])
        c["ramp_threshold"] = best_ramp_threshold(acc[m].ramp["val"]) if acc[m].ramp else 0.3
        c["val_rmse_kc"] = float(np.sqrt(np.mean(mse)))
        cal[m] = c
    c = Calibration(cal)
    if progress:
        progress("validation error of kc, all lead times: " + ", ".join(f"{m} {x['val_rmse_kc']:.4f}" for m, x in cal.items()) + f"  -> 'auto' uses {c.best()}")
    c.save(Path(run_dir) / "calibration.json")
    return c


def evaluate(cfg: Config, cube, run_dir, split="test", out=None, unet=None, progress=print, examples: int = 3) -> dict:
    """Scores all models. ``split``: train, val, test, or "all" (every scene of the cube: use it for a new country)."""
    run = Path(run_dir)
    sc = load_scenes(cfg, cube, run, need_truth=True)
    preds = load_predictors(cfg, run, unet)
    calib = Calibration.load(run / "calibration.json")
    preds = {m: p for m, p in preds.items() if m in calib.d}
    slots = sc.forecast_slots(None if split == "all" else split, cfg.eval.stride_minutes)
    if not slots:
        raise ValueError(f"no {split} scenes: check [split], the truth and the cube")
    L = len(cfg.target.leads)
    accs = {m: Acc(L) for m in preds}
    cases = []

    def fn(i, f, ys):
        day = f"{sc.issue(i):%Y-%m-%d}"
        exposed = sc.exposed(i)
        r = ramp_inputs(sc, i, f, ys)
        for m, p in f.items():
            p = calib(m, p)
            for k, y in enumerate(ys):
                if y is not None:
                    accs[m].add(day, k, {q: v[k] for q, v in p.items()}, y, sc.clear(sc.issue(i) + timedelta(minutes=cfg.target.leads[k])), exposed)
            if r:
                accs[m].add_ramp(day, r[0][m], r[1])
        if r is not None and r[1].size:
            cases.append((float(r[1].mean()) * float(sc.clear(sc.issue(i)).mean()), i))     # big changes under a high sun are easy to see

    if progress:
        progress(f"evaluating {', '.join(preds)} on {len(slots)} {split} scenes ({sc.issue(slots[0]):%Y-%m-%d} .. {sc.issue(slots[-1]):%Y-%m-%d})")
    _loop(sc, slots, preds, fn, progress)
    res = summarise(cfg, accs, {m: calib.ramp(m) for m in accs})
    res.update({"split": split, "scenes": len(slots)})
    d = Path(out) if out else run / f"eval_{split}"
    d.mkdir(parents=True, exist_ok=True)
    (d / "metrics.json").write_text(json.dumps(res, indent=1, default=float))
    from .report import example_maps, figures, write_report

    figs = figures(res, d)
    cases.sort(reverse=True)
    figs += example_maps(sc, preds, calib, [i for _, i in cases[:examples]], d)
    write_report(res, figs, d / "report.md", cfg)
    if progress:
        progress(f"wrote {d / 'report.md'}")
    return res


def summarise(cfg: Config, accs: dict, thr: dict) -> dict:
    days = sorted(next(iter(accs.values())).days)
    boot = bootstrap(accs, cfg.eval.bootstrap, thresholds=thr)
    leads = cfg.target.leads
    res = {"leads": leads, "days": len(days), "models": list(accs), "scores": {}, "gain": {}, "ramp": {}, "daily": {}}
    tot = {m: sum(a.days.values()) for m, a in accs.items()}
    S = {m: scores(t) for m, t in tot.items()}
    simple = [m for m in ("persistence", "cmv") if m in accs]
    for si, sub in enumerate(SUBSETS):
        res["scores"][sub] = {m: {q: [float(v) for v in S[m][q][:, si]] for q in S[m]} for m in accs}
        # gain of each model against the best simple baseline of that lead, and against each other model
        g = {}
        for m in accs:
            for ref in accs:
                if m == ref:
                    continue
                pt = 100 * (1 - S[m]["rmse"][:, si] / np.maximum(S[ref]["rmse"][:, si], 1e-9))
                bt = 100 * (1 - boot[m]["rmse"][:, :, si] / np.maximum(boot[ref]["rmse"][:, :, si], 1e-9))
                pb = 100 * (1 - S[m]["pinball"][:, si] / np.maximum(S[ref]["pinball"][:, si], 1e-9))
                g.setdefault(m, {})[ref] = {"rmse_pct": [float(v) for v in pt], "ci": [ci(bt[:, k]) for k in range(len(leads))], "pinball_pct": [float(v) for v in pb]}
        res["gain"][sub] = g
        res.setdefault("best_simple", {})[sub] = [min(simple, key=lambda m: S[m]["rmse"][k, si]) for k in range(len(leads))]
    for m, a in accs.items():
        if a.ramp:
            r = ramp_scores(sum(a.ramp.values()), thr[m])
            res["ramp"][m] = {**{q: float(v) for q, v in r.items()}, "csi_ci": ci(boot[m]["ramp"]["csi"]), "threshold": thr[m]}
        k = leads.index(cfg.eval.ramp_lead)
        res["daily"][m] = {d: float(scores(a.days[d])["rmse"][k, 0]) for d in days}
    return res


def verdict(cfg: Config, res: dict, model: str = "lightgbm") -> dict:
    """The rule of the go/no-go test, at the main lead time (60 min) on cloud-exposed pixels."""
    k = cfg.target.leads.index(cfg.eval.ramp_lead)
    ref = res["best_simple"]["exposed"][k]
    g = res["gain"]["exposed"][model][ref]
    gain, (lo, hi) = g["rmse_pct"][k], g["ci"][k]
    need = cfg.eval.gonogo_gain
    if gain >= need and lo > 0:
        v, why = "GO", "machine learning clearly beats simple cloud motion: build and train the U-Net"
    elif lo > 0:
        v, why = "UNSURE", "the gain is real but small: the U-Net may add more, or not. Train it once with few epochs before you invest weeks"
    elif gain > 0 and hi >= need:
        v, why = "UNSURE", "too few days to be sure: add 5-10 days with broken clouds to training and validation, and run it again"
    else:
        v, why = "STOP", "simple methods are as good: first check the truth and its timing (fcisun check); if they are right, this idea is not worth more time"
    return {"verdict": v, "why": why, "lead": cfg.eval.ramp_lead, "reference": ref, "gain_pct": gain, "ci": [lo, hi], "needed_pct": need, "days": res["days"]}


def gonogo(cfg: Config, cube, run_dir, progress=print) -> dict:
    """The cheap test before any deep learning: no GPU, no patches, validation days only (the test days stay untouched)."""
    from .predictors import fit_baselines
    from .truth import Truth

    p = Truth.path_of(cfg)
    if not p.exists():
        raise ValueError(f"{p} missing: run `fcisun labels` first")
    fit_baselines(cfg, cube, run_dir, Truth(p), progress)
    calibrate(cfg, cube, run_dir, unet=False, progress=progress)
    res = evaluate(cfg, cube, run_dir, "val", out=Path(run_dir) / "gonogo", unet=False, progress=progress)
    v = verdict(cfg, res)
    (Path(run_dir) / "gonogo" / "verdict.json").write_text(json.dumps(v, indent=1))
    if progress:
        k = cfg.target.leads.index(v["lead"])
        progress(f"\nError at +{v['lead']} min, cloud-exposed pixels (RMSE, W/m2):")
        for m in res["models"]:
            progress(f"  {m:12s} {res['scores']['exposed'][m]['rmse'][k]:6.1f}")
        progress(f"LightGBM against {v['reference']}: {v['gain_pct']:+.1f} %  (95 % interval {v['ci'][0]:+.1f} .. {v['ci'][1]:+.1f}, {v['days']} days; needed: {v['needed_pct']:.0f} %)")
        progress(f"VERDICT: {v['verdict']} - {v['why']}")
        if v["days"] < 6:
            progress("Note: with so few validation days the interval is only a rough guide.")
    return v
