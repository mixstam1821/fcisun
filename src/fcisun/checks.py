"""``fcisun check``: is the truth in the right place and at the right time?

A wrong time offset of 10 minutes or a shifted map does not crash anything: it only makes every score a bit
worse, and nobody notices. So this check is done before any training.

1. **Clouds**: bright clouds in the FCI image must be dark places in the truth. We move the truth by a few
   pixels and by some minutes and look for the best (most negative) correlation. It should be at zero shift.
2. **Sun**: under a clear sky, kc must stay flat from morning to evening. A slope means that the time offset
   of the truth or the clear-sky model is wrong.
"""

from __future__ import annotations

from datetime import timedelta
from pathlib import Path

import numpy as np

from .config import Config
from .scenes import Scenes
from .sun import cos_sza
from .truth import Truth


def _corr(a, b):
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 500:
        return np.nan
    a, b = a[ok] - a[ok].mean(), b[ok] - b[ok].mean()
    return float((a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum() + 1e-12))


def check(cfg: Config, cube, out=None, n: int = 24, progress=print) -> dict:
    p = Truth.path_of(cfg)
    if not p.exists():
        raise ValueError(f"{p} missing: run `fcisun labels` first")
    tr = Truth(p)
    sc = Scenes(cfg, cube, truth=tr)
    # scans with broken clouds and a high sun
    cand = []
    for i in np.flatnonzero(sc.avail)[::3]:
        i = int(i)
        if cos_sza(sc.lon, sc.lat, sc.seen(i)).mean() < 0.4:
            continue
        y = sc.truth_now(i)
        if y is not None and np.isfinite(y).mean() > 0.2:
            cand.append((float(np.nanstd(y)), i))
    if len(cand) < 3:
        raise ValueError("fewer than 3 daytime scans have truth: fetch the truth for the days that are in the cube")
    cand.sort(reverse=True)
    pick = [i for _, i in cand[:n]]
    minutes = list(range(-20, 21, 5))
    shifts = [(r, c) for r in range(-4, 5, 2) for c in range(-4, 5, 2)]
    T = {m: [] for m in minutes}
    S = {s: [] for s in shifts}
    for i in pick:
        vis = sc.channel(i, "vis_06")
        for m in minutes:
            y = tr.at(sc.seen(i) + timedelta(minutes=m))
            if y is not None:
                T[m].append(_corr(vis, y))
        y = tr.at(sc.seen(i))
        for r, c in shifts:
            S[(r, c)].append(_corr(vis, np.roll(y, (r, c), (0, 1))))
    tc = {m: float(np.nanmean(v)) for m, v in T.items() if len(v) >= max(1, len(pick) // 2)}
    sc_ = {s: float(np.nanmean(v)) for s, v in S.items()}
    best_t, best_s = min(tc, key=tc.get), min(sc_, key=sc_.get)
    # clear-sky slope: pixels that are nearly cloud-free all day
    slope, days = [], sorted({sc.time(i).date() for _, i in cand})
    for d in days:
        M, K = [], []
        for h in (7, 8, 9, 10, 11, 12, 13):
            t = sc.t0.replace(year=d.year, month=d.month, day=d.day, hour=h, minute=0)
            y = tr.at(t)
            if y is not None:
                M.append(h)
                K.append(np.where(sc.sun_up(t), y, np.nan))
        if len(K) >= 5:
            k = np.stack(K)
            good = (k > 0.85).all(0)
            if good.sum() > 200:
                slope.append(np.polyfit(M, k[:, good].mean(1), 1)[0])
    r = {"scenes": len(pick), "correlation": sc_[(0, 0)], "best_minutes": best_t, "best_shift_px": list(best_s),
         "clear_sky_slope_per_hour": float(np.median(slope)) if slope else None, "clear_days_used": len(slope), "by_minutes": tc}
    ok_t, ok_s, ok_c = abs(best_t) <= 5, max(map(abs, best_s)) <= 2, r["correlation"] < -0.5
    r["ok"] = bool(ok_t and ok_s and ok_c)
    from .report import _plt

    plt = _plt()
    i = pick[0]
    fig, axs = plt.subplots(1, 3, figsize=(15, 4.6), constrained_layout=True)
    axs[0].imshow(sc.channel(i, "vis_06"), cmap="gray", vmin=0, vmax=0.8)
    axs[0].set_title(f"FCI 0.6 µm, seen {sc.seen(i):%Y-%m-%d %H:%M} UTC")
    axs[1].imshow(tr.at(sc.seen(i)), cmap="inferno", vmin=0, vmax=1.05)
    axs[1].set_title("truth: clear-sky index (clouds are dark)")
    for a in axs[:2]:
        a.set(xticks=[], yticks=[])
        a.grid(False)
    axs[2].plot(list(tc), list(tc.values()), "o-", color="#c2570c")
    axs[2].set(xlabel="truth moved by (minutes)", ylabel="correlation image - truth", title="the lowest point should be at 0")
    f = Path(out or cfg.work / "check.png")
    f.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(f, dpi=100)
    plt.close(fig)
    r["png"] = str(f)
    if progress:
        good = lambda b: "ok " if b else "BAD"  # noqa: E731
        progress(f"{good(ok_c)} correlation between bright clouds and radiation: {r['correlation']:.2f} (expect below -0.5)")
        progress(f"{good(ok_t)} best time shift: {best_t:+d} min (expect -5 .. +5)" + ("" if ok_t else f". Try [truth] observation_minutes = {tr.obs - best_t:.0f}, delete {p} and run labels again"))
        progress(f"{good(ok_s)} best map shift: {best_s} pixels (expect 2 or less)")
        if slope:
            progress(f"    clear-sky kc changes by {r['clear_sky_slope_per_hour']:+.4f} per hour on {len(slope)} days (a value beyond 0.02 hints at a time error)")
        progress(f"look at the picture: {f}")
    return r
