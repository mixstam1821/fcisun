"""Everything known at forecast time T, for one FCI scan, and the truth to compare with.

Timing rule (the most important rule of the project). For the FCI slot that starts at *t*:

* the scan ends at **T = t + 10 min**: the earliest moment a forecast could be issued;
* the inputs are the scans t, t-10, t-30, t-60 min: all finished at or before T;
* the target is the truth at **T + lead**, never earlier than what the satellite sees after the scan.

From the raw channels this module makes, in order: brightness temperatures and sun-corrected
reflectances; ``kc_now``, the present clear-sky index estimated from the image (a small LightGBM model,
see predictors.py); the cloud motion between two scans; and ``cmv``: kc_now moved along this motion to
each lead time. ``cmv`` is a classical forecast, a baseline, **and** an input of the U-Net, so the network
only has to learn what simple motion gets wrong: clouds that grow, shrink or form.
"""

from __future__ import annotations

from collections import OrderedDict
from datetime import datetime, timedelta

import numpy as np
from scipy.ndimage import minimum_filter, uniform_filter

from fcicube.calibrate import brightness_temperature, reflectance

from .config import Config
from .sun import KC_MAX, ClearSky, cos_sza, fci_obs, scan_minutes
from .truth import Truth

CYCLE = timedelta(minutes=10)


class LRU(OrderedDict):
    def __init__(self, n):
        super().__init__()
        self.n = n

    def put(self, k, v):
        self[k] = v
        if len(self) > self.n:
            self.popitem(last=False)
        return v


class Scenes:
    def __init__(self, cfg: Config, cube, retrieval=None, background=None, truth: Truth | None = None):
        self.cfg, self.cube, self.retrieval, self.truth = cfg, cube, retrieval, truth
        self.ir, self.vis = cube.dataset("2km"), cube.dataset("1km")
        for grid, chans in ((self.ir, cfg.features.bt), (self.vis, cfg.features.solar)):
            missing = [c for c in chans if c not in grid]
            if missing:
                raise ValueError(f"the cube has no {missing}: create it with these channels (see docs/GUIDE.md, step 2)")
        self.avail = cube.available()
        self.t0 = cube.config.t0
        self.h, self.w = self.ir.sizes["y"], self.ir.sizes["x"]
        y = self.ir.y.values
        self.y_mean = float(y.mean())
        self.geos = cube.geos()
        self.lon, self.lat = self.geos.scan_to_lonlat(*np.meshgrid(self.ir.x.values, y))
        self.clear = ClearSky(self.lon, self.lat)
        self.background = np.zeros((2, self.h, self.w), "float32") if background is None else background
        self._align_1km()
        self._scan, self._kc, self._cmv = LRU(16), LRU(16), LRU(4)

    # ------------------------------------------------------------------ times
    def time(self, i: int) -> datetime:
        return self.t0 + i * CYCLE

    def issue(self, i: int) -> datetime:
        """T: the end of the scan."""
        return self.time(i) + CYCLE

    def seen(self, i: int) -> datetime:
        """The moment the satellite looked at the middle of the area."""
        return fci_obs(self.time(i), self.y_mean)

    def slot(self, t: datetime) -> int:
        return int(round((t - self.t0) / CYCLE))

    def ready(self, i: int) -> bool:
        k = [i - m // 10 for m in self.cfg.features.lags]
        return min(k) >= 0 and i < len(self.avail) and bool(self.avail[k].all())

    def sun_up(self, t: datetime) -> np.ndarray:
        return cos_sza(self.lon, self.lat, t) > self.cfg.target.min_cos_sza

    def forecast_slots(self, split: str | None, stride_minutes: int, need_truth: bool = True) -> list[int]:
        """Scans of a split with complete inputs, the sun up over most of the area, and at least one known target."""
        out = []
        step = max(1, stride_minutes // 10)
        for i in range(0, len(self.avail)):
            T = self.issue(i)
            if (T.hour * 60 + T.minute) // 10 % step or not self.ready(i):
                continue
            if split is not None and self.cfg.split_of(T) != split:
                continue
            if self.sun_up(T).mean() < 0.5:
                continue
            if need_truth and not any(self.target(i, k) is not None for k in range(len(self.cfg.target.leads))):
                continue
            out.append(i)
        return out

    # ------------------------------------------------------------------ raw scan
    def _align_1km(self):
        x2, y2, x1, y1 = self.ir.x.values, self.ir.y.values, self.vis.x.values, self.vis.y.values
        dx2, dy2, dx1, dy1 = x2[1] - x2[0], y2[1] - y2[0], x1[1] - x1[0], y1[1] - y1[0]
        c = np.round((x2 - dx2 / 4 - x1[0]) / dx1).astype(int)
        r = np.round((y2 - dy2 / 4 - y1[0]) / dy1).astype(int)
        self._c1, self._r1 = np.clip(c, 0, len(x1) - 2)[None, :], np.clip(r, 0, len(y1) - 2)[:, None]

    def scan(self, i: int) -> np.ndarray:
        """(channels, H, W): brightness temperatures (K), then reflectance / cos(sza) as a fraction (0 at night)."""
        if i in self._scan:
            return self._scan[i]
        one, onev = self.ir.isel(time=i), self.vis.isel(time=i)
        planes = [brightness_temperature(one, c).values.astype("float32") for c in self.cfg.features.bt]
        mu = cos_sza(self.lon, self.lat, self.seen(i))
        r, c = self._r1, self._c1
        for ch in self.cfg.features.solar:
            a = reflectance(onev, ch).values.astype("float32")
            v = 0.25 * (a[r, c] + a[r + 1, c] + a[r, c + 1] + a[r + 1, c + 1])
            planes.append(np.where(mu > 0.05, np.clip(v / 100.0 / np.maximum(mu, 0.05), 0, 1.5), 0).astype("float32"))
        a = np.stack(planes)
        for p in a:                                 # rare missing pixels: the scene's median
            bad = ~np.isfinite(p)
            if bad.any():
                p[bad] = np.nanmedian(p) if (~bad).any() else 0.0
        return self._scan.put(i, a)

    def channel(self, i: int, name: str) -> np.ndarray:
        f = self.cfg.features
        return self.scan(i)[(list(f.bt) + list(f.solar)).index(name)]

    # ------------------------------------------------------------------ kc now, motion, advection
    def retrieval_features(self, i: int) -> tuple[np.ndarray, list[str]]:
        """What the image says about the present cloud above each pixel."""
        f = self.cfg.features
        s = self.scan(i)
        names = list(f.bt) + list(f.solar)
        ch = dict(zip(names, s))
        mu = cos_sza(self.lon, self.lat, self.seen(i)).astype("float32")
        vis, bg = ch["vis_06"], self.background[0]
        m = uniform_filter(vis, 5)
        F = {**{n: ch[n] for n in names}, "background_vis": bg, "excess_vis": vis - bg,
             "cloud_index": np.clip((vis - bg) / np.maximum(0.85 - bg, 0.2), -0.2, 1.3), "excess_vis_5px": m - uniform_filter(bg, 5),
             "vis_std_5px": np.sqrt(np.maximum(uniform_filter(vis * vis, 5) - m * m, 0)), "split_window": ch["ir_105"] - ch["ir_123"], "cos_sza": mu}
        if "nir_16" in ch:
            F["background_nir"] = self.background[1]
        return np.stack(list(F.values())).astype("float32"), list(F)

    def kc_now(self, i: int) -> np.ndarray:
        if i in self._kc:
            return self._kc[i]
        if self.retrieval is None:
            raise ValueError("no kc_now model yet: run `fcisun baselines` first")
        X, _ = self.retrieval_features(i)
        k = self.retrieval.predict(X.reshape(len(X), -1).T, num_threads=0).reshape(self.h, self.w)
        return self._kc.put(i, np.clip(k, 0, KC_MAX).astype("float32"))

    def flow(self, i: int) -> np.ndarray:
        """Cloud motion (dx, dy) in pixels per minute, from two maps of kc_now (dense optical flow)."""
        import cv2

        lag = self.cfg.features.flow_lag
        to8 = lambda a: np.clip(a * 200, 0, 255).astype("uint8")  # noqa: E731
        fl = cv2.calcOpticalFlowFarneback(to8(self.kc_now(i - lag // 10)), to8(self.kc_now(i)), None,
                                          pyr_scale=0.5, levels=4, winsize=41, iterations=4, poly_n=7, poly_sigma=1.5, flags=0)
        # where the image has no structure the flow is not defined: spread the motion of the textured places
        k = self.kc_now(i)
        w = uniform_filter(np.abs(k - uniform_filter(k, 9)), 9) + 1e-3
        size = 61
        den = uniform_filter(w, size)
        return np.stack([uniform_filter(fl[..., j] * w, size) / den for j in (0, 1)]) / lag

    def advect(self, i: int) -> np.ndarray:
        """(leads, H, W): kc_now carried by the present motion to every T + lead (cloud motion vectors)."""
        if i in self._cmv:
            return self._cmv[i]
        import cv2

        k, v = self.kc_now(i), self.flow(i)
        yy, xx = np.mgrid[0:self.h, 0:self.w].astype("float32")
        out = []
        ahead = (self.issue(i) - self.seen(i)).total_seconds() / 60          # the image is a little older than T
        for lead in self.cfg.target.leads:
            m = lead + ahead
            # backward: which pixel will be here at T + lead? two half steps follow curved motion better
            mx, my = xx - v[0] * m / 2, yy - v[1] * m / 2
            v2x = cv2.remap(v[0].astype("float32"), mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            v2y = cv2.remap(v[1].astype("float32"), mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            out.append(cv2.remap(k, xx - v2x * m, yy - v2y * m, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE))
        return self._cmv.put(i, np.stack(out).astype("float32"))

    def exposed(self, i: int) -> np.ndarray:
        """Pixels with a cloud nearby now. Defined only from what is known at T, never from the outcome."""
        e = self.cfg.eval
        return minimum_filter(self.kc_now(i), size=2 * e.exposed_radius_px + 1) < e.exposed_kc

    # ------------------------------------------------------------------ U-Net input
    def layout(self) -> list[str]:
        f = self.cfg.features
        names = [f"{c}@t-{m}" for m in f.lags for c in list(f.bt) + list(f.solar)]
        return names + ["background_vis", "cos_sza", "kc_now"] + [f"cmv+{m}" for m in self.cfg.target.leads]

    def inputs(self, i: int) -> np.ndarray:
        if not self.ready(i):
            raise KeyError(f"{self.time(i):%Y-%m-%d %H:%M}: some of the scans T-{self.cfg.features.lags[-1]}..T are missing in the cube")
        parts = [self.scan(i - m // 10) for m in self.cfg.features.lags]
        parts += [self.background[:1], cos_sza(self.lon, self.lat, self.issue(i))[None], self.kc_now(i)[None], self.advect(i)]
        return np.nan_to_num(np.concatenate(parts)).astype("float32")

    # ------------------------------------------------------------------ truth
    def target(self, i: int, k: int):
        """True kc at T + leads[k]; NaN where unknown or the sun is too low. None if the files are missing."""
        t = self.issue(i) + timedelta(minutes=self.cfg.target.leads[k])
        a = self.truth.at(t) if self.truth is not None else None
        if a is None:
            return None
        return np.where(self.sun_up(t) & self.sun_up(self.issue(i)), a, np.nan).astype("float32")

    def truth_now(self, i: int):
        t = self.seen(i)
        a = self.truth.at(t) if self.truth is not None else None
        return None if a is None else np.where(self.sun_up(t), a, np.nan).astype("float32")


def make_background(sc: Scenes, slots, max_scenes: int = 250, percentile: float = 10.0) -> np.ndarray:
    """Reflectance of the cloud-free ground (vis_06, nir_16): a low percentile over many scans with a high sun."""
    good = [i for i in slots if sc.sun_up(sc.time(i)).all() and cos_sza(sc.lon, sc.lat, sc.time(i)).mean() > 0.35]
    if not good:
        good = list(slots)
    days = {sc.time(i).date() for i in good}
    if len(good) > max_scenes:
        good = [good[k] for k in np.linspace(0, len(good) - 1, max_scenes).astype(int)]
    solar = sc.cfg.features.solar
    out = np.zeros((2, sc.h, sc.w), "float32")
    for n, c in enumerate(["vis_06", "nir_16"]):
        if c in solar:
            out[n] = np.percentile(np.stack([sc.channel(i, c) for i in good]).astype("float16"), percentile, axis=0)
    return out, len(good), len(days)


def background_path(cfg: Config):
    return cfg.work / "background.npz"


def load_scenes(cfg: Config, cube, run_dir=None, need_truth: bool = False) -> Scenes:
    """Scenes with the background of this area and, if the run has it, the kc_now model."""
    from pathlib import Path

    p = background_path(cfg)
    if not p.exists():
        raise ValueError(f"{p} missing: run `fcisun baselines` (training area) or `fcisun background` (new area)")
    bg = np.load(p)["background"]
    truth = Truth(Truth.path_of(cfg)) if Truth.path_of(cfg).exists() else None
    if need_truth and truth is None:
        raise ValueError(f"{Truth.path_of(cfg)} missing: run `fcisun labels` first")
    retrieval = None
    if run_dir is not None and (Path(run_dir) / "kc_now.txt").exists():
        import lightgbm as lgb

        retrieval = lgb.Booster(model_file=str(Path(run_dir) / "kc_now.txt"))
    sc = Scenes(cfg, cube, retrieval, bg, truth)
    if bg.shape[1:] != (sc.h, sc.w):
        raise ValueError(f"{p} is for another area: delete it")
    return sc


__all__ = ["Scenes", "load_scenes", "make_background", "background_path", "scan_minutes"]
