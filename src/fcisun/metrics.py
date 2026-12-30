"""Scores from per-day sums, so that 95 % intervals can come from resampling whole days.
Neighbouring pixels and scans are almost copies of each other; days are much more independent."""

from __future__ import annotations

import numpy as np

STATS = ["n", "se", "ae", "e", "p10", "p50", "p90", "inside", "truth"]
SUBSETS = ["all", "exposed"]
NB = 200                    # bins of the predicted fall of kc, from -1 to 1


class Acc:
    """Sums for one model: day -> (leads, subsets, stats), plus the ramp histograms."""

    def __init__(self, leads: int):
        self.L = leads
        self.days: dict = {}
        self.ramp: dict = {}

    def add(self, day: str, k: int, f: dict, y, clear, exposed):
        """One scene and lead. f: kc maps mean, q10, q50, q90; y: true kc (NaN unknown); clear: W/m2."""
        d = self.days.setdefault(day, np.zeros((self.L, 2, len(STATS))))
        ok = np.isfinite(y)
        for s, m in enumerate((ok, ok & exposed)):
            if not m.any():
                continue
            c, t = clear[m].astype("float64"), y[m]
            e = (f["mean"][m] - t) * c
            q = [(t - f[n][m]) * c for n in ("q10", "q50", "q90")]
            pin = [np.maximum(a * v, (a - 1) * v).sum() for a, v in zip((0.1, 0.5, 0.9), q)]
            d[k, s] += [m.sum(), (e**2).sum(), np.abs(q[1]).sum(), e.sum(), *pin, ((q[0] >= 0) & (q[2] <= 0)).sum(), (t * c).sum()]

    def add_ramp(self, day: str, fall, event):
        r = self.ramp.setdefault(day, np.zeros((2, NB)))
        b = np.clip(((fall + 1) / 2 * NB).astype(int), 0, NB - 1)
        r[0] += np.bincount(b[event], minlength=NB)
        r[1] += np.bincount(b[~event], minlength=NB)


def scores(t: np.ndarray) -> dict:
    """t: (..., stats) -> arrays of scores (W/m2, fractions)."""
    n = np.maximum(t[..., 0], 1)
    return {"n": t[..., 0], "rmse": np.sqrt(t[..., 1] / n), "mae": t[..., 2] / n, "bias": t[..., 3] / n,
            "pinball": (t[..., 4] + t[..., 5] + t[..., 6]) / 3 / n, "coverage": t[..., 7] / n, "mean_truth": t[..., 8] / n}


def ramp_scores(r: np.ndarray, threshold: float) -> dict:
    k = int(np.clip(round((threshold + 1) / 2 * NB), 0, NB - 1))
    tp, fp, P = r[..., 0, k:].sum(-1), r[..., 1, k:].sum(-1), r[..., 0, :].sum(-1)
    return {"pod": tp / np.maximum(P, 1), "far": fp / np.maximum(tp + fp, 1), "csi": tp / np.maximum(fp + P, 1), "events": P}


def best_ramp_threshold(r: np.ndarray) -> float:
    """The fall of kc that gives the best CSI (chosen on validation). At least 0.05: 'no change' is never a ramp."""
    tp, fp = np.cumsum(r[0][::-1])[::-1], np.cumsum(r[1][::-1])[::-1]
    csi = tp / np.maximum(fp + r[0].sum(), 1)
    k0 = int((0.05 + 1) / 2 * NB)
    return float(2 * (k0 + int(np.argmax(csi[k0:]))) / NB - 1)


def bootstrap(accs: dict, B: int, seed: int = 0, thresholds: dict | None = None):
    """For every model: totals of B resamples of the days (the same resample for all models, so differences are paired)."""
    days = sorted(next(iter(accs.values())).days)
    rng = np.random.default_rng(seed)
    W = np.stack([np.bincount(rng.integers(0, len(days), len(days)), minlength=len(days)) for _ in range(B)]).astype("float64")
    out = {}
    for m, a in accs.items():
        T = np.tensordot(W, np.stack([a.days[d] for d in days]), 1)
        R = np.tensordot(W, np.stack([a.ramp.get(d, np.zeros((2, NB))) for d in days]), 1)
        out[m] = {**scores(T), "ramp": ramp_scores(R, (thresholds or {}).get(m, 0.3))}
    return out


def ci(v) -> list:
    return [float(x) for x in np.nanpercentile(v, [2.5, 97.5])]
