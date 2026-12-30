"""A synthetic world: test the whole chain without any download.

It writes an **fcicube cube** (four thermal channels at 2 km, vis_06 and nir_16 at 1 km, packed as in the
real cube) and **truth files with the real LSA SAF name and layout** (DSSF_TOT, 0.05 degree, 15 min).

The clouds are invented, but the task is learnable and not trivial:

* cloud fields move with the wind of the day, which cloud motion can follow;
* they also slowly change shape, which it cannot;
* on some days clouds **form over the mountains around noon** and dissolve in the evening: nothing moves,
  so cloud motion fails, but the place, the hour and the first small clouds give them away;
* high thin cirrus is cold but lets most of the light through: "cold = dark" is wrong;
* the sea has no truth (unknown), some truth files are missing.

Good scores here prove that the code, the timing and the evaluation work. They say **nothing** about real skill.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates

from fcicube import create_cube
from fcicube.geos import Geos
from fcicube.grid import DiscGrid
from fcicube.testing import BT_A, BT_B, C1, C2, EXTENT, SOLAR, WAVENUMBER, bt_to_rad

from .sun import ClearSky, cos_sza, scan_minutes

IR = ["wv_63", "ir_87", "ir_105", "ir_123"]
VIS = ["vis_06", "nir_16"]


def _noise(rng, shape, sigma):
    a = gaussian_filter(rng.normal(size=shape).astype("float32"), sigma, mode="wrap")
    return (a - a.mean()) / a.std()


class Day:
    """The clouds of one day as a function of time (minutes since 00 UTC)."""

    def __init__(self, rng, h, w, relief):
        self.h, self.w, self.relief = h, w, relief
        H, W = h + 256, w + 256
        self.shape = (H, W)
        speed, ang = rng.uniform(1.0, 5.0), rng.uniform(-0.9, 0.9)          # px per 10 min, mostly from the west
        self.v = (speed * np.sin(ang) / 10, speed * np.cos(ang) / 10)       # px per min (row, col)
        self.kind = rng.choice(["clear", "broken", "overcast"], p=[0.2, 0.55, 0.25])
        self.level = {"clear": 1.6, "broken": rng.uniform(0.1, 0.7), "overcast": rng.uniform(-0.8, -0.3)}[self.kind]
        # shapes at 5 times: the field between them is a mix, so clouds slowly grow and shrink
        self.keys = [0.8 * _noise(rng, (H, W), 14) + 0.45 * _noise(rng, (H, W), 5) for _ in range(5)]
        self.cirrus = _noise(rng, (H, W), 26)
        self.has_cirrus = rng.random() < 0.4
        self.convection = rng.random() < 0.5
        self.cells = _noise(rng, (h, w), 5)
        self.onset = rng.uniform(560, 660)                                  # minute at which mountain clouds start

    def _take(self, a, m, drift=1.0):
        rr, cc = np.mgrid[0:self.h, 0:self.w].astype("float32")
        return map_coordinates(a, [rr - self.v[0] * m * drift, cc - self.v[1] * m * drift], order=1, mode="wrap")

    def tau(self, m):
        """Optical depth of the low/middle clouds and of the cirrus at minute m."""
        x = np.clip(m, 0, 1439) / 360.0
        k = min(int(x), 3)
        a = x - k
        f = ((1 - a) * self._take(self.keys[k], m) + a * self._take(self.keys[k + 1], m)) / np.sqrt((1 - a) ** 2 + a**2)
        t = 14.0 * np.clip(f - self.level, 0, 2.5) ** 1.2
        if self.convection:
            up = np.clip((m - self.onset) / 150.0, 0, 1) * np.clip((1000 - m) / 120.0, 0, 1)
            t = t + 22.0 * np.clip(self.relief * 1.6 + 0.5 * self.cells - 1.55 + 1.1 * up, 0, 1.5) * (up > 0)
        ci = np.clip(self._take(self.cirrus, m, 1.8) - 0.6, 0, 1.5) * 1.2 if self.has_cirrus else np.zeros_like(t)
        return t.astype("float32"), ci.astype("float32")


def transmission(tau, ci):
    """kc under a cloud."""
    return (1 - 0.88 * tau / (tau + 7.0)) * (1 - 0.12 * np.clip(ci, 0, 1.5)) + 0.0


def _write_truth(path, t, lat, lon, ghi):
    import xarray as xr

    a = np.where(np.isfinite(ghi), np.round(ghi * 10), -9999).astype("int16")
    da = xr.DataArray(a[None], dims=("time", "lat", "lon"), attrs={"scale_factor": 0.1, "add_offset": 0.0, "units": "W m-2", "long_name": "total DSSF"})
    ds = xr.Dataset({"DSSF_TOT": da}, coords={"lat": lat, "lon": lon}, attrs={"title": "synthetic (fcisun)", "time_coverage_start": t.isoformat()})
    ds.to_netcdf(path, engine="h5netcdf", encoding={"DSSF_TOT": {"_FillValue": np.int16(-9999), "zlib": True}})


def make_world(out, start_day="2026-06-01", days=20, bbox=(21.0, 37.0, 25.0, 40.0), hours=(5, 16), seed=1, truth_missing=0.01, progress=print) -> dict:
    out = Path(out)
    (out / "lsasaf").mkdir(parents=True, exist_ok=True)
    geos = Geos()
    day0 = datetime.fromisoformat(start_day).replace(tzinfo=timezone.utc)
    grids = {}
    for g, n in (("2km", 5568), ("1km", 11136)):
        s = 2 * EXTENT / n
        grids[g] = DiscGrid(-EXTENT + s / 2, s, n, -EXTENT + s / 2, s, n)
    scan = geos.scan_window(bbox)
    w2 = grids["2km"].window(scan)
    w1 = type(w2)(grids["1km"], 2 * w2.r0, 2 * w2.r1, 2 * w2.c0, 2 * w2.c1)
    h, w = w2.shape
    cube = create_cube(str(out / "cube.zarr"), bbox=list(bbox), channels=IR + VIS, start=day0)
    meta = {}
    for c in IR:
        s = bt_to_rad(340.0, c) / 4095
        meta[c] = {"scale": s, "offset": 0.0, "valid_range": [0, 4095],
                   "coeffs": {"wavenumber": WAVENUMBER[c], "a": BT_A[c], "b": BT_B[c], "c1": C1, "c2": C2}}
    for c in VIS:
        meta[c] = {"scale": SOLAR[c] / np.pi * 1.2 / 4095, "offset": 0.0, "valid_range": [0, 4095], "coeffs": {"solar_irradiance": SOLAR[c]}}
    cube.init_group("2km", w2, geos, meta)
    cube.init_group("1km", w1, geos, meta)
    lon, lat = geos.scan_to_lonlat(*np.meshgrid(w2.x(), w2.y()))
    rng = np.random.default_rng(seed)
    relief = np.clip((_noise(rng, (h, w), 11) + 1) / 2.5, 0, 1)
    land = _noise(rng, (h, w), 22) > -0.5
    bg = {"vis_06": np.where(land, 0.12 + 0.05 * _noise(rng, (h, w), 6), 0.04), "nir_16": np.where(land, 0.22 + 0.04 * _noise(rng, (h, w), 6), 0.02)}
    # the truth grid of the real product: 0.05 degrees
    tlat = np.round(np.arange(np.floor(bbox[1]) - 1, np.ceil(bbox[3]) + 1, 0.05), 3)[::-1]
    tlon = np.round(np.arange(np.floor(bbox[0]) - 1, np.ceil(bbox[2]) + 1, 0.05), 3)
    LO, LA = np.meshgrid(tlon, tlat)
    X, Y = geos.lonlat_to_scan(LO, LA)
    x2, y2 = w2.x(), w2.y()
    pc, pr = (X - x2[0]) / (x2[1] - x2[0]), (Y - y2[0]) / (y2[1] - y2[0])
    inside = (pc >= 0) & (pr >= 0) & (pc <= w - 1) & (pr <= h - 1)
    on_land = inside & land[np.clip(np.round(pr), 0, h - 1).astype(int), np.clip(np.round(pc), 0, w - 1).astype(int)]
    clear = ClearSky(LO, LA)
    ym = float(y2.mean())
    fci_off, truth_off = scan_minutes(ym, 10.0), scan_minutes(ym, 12.5)
    files = 0
    for d in range(days):
        day = day0 + timedelta(days=d)
        D = Day(rng, h, w, relief)
        turb = rng.uniform(0.97, 1.02)                      # haze of the day: clear sky is never perfect
        s0, s1 = d * 144 + hours[0] * 6, d * 144 + hours[1] * 6
        cube.ensure_slots(s1)
        tsurf = 288 + 6 * land
        for slot in range(s0, s1):
            t = day0 + slot * timedelta(minutes=10)
            m = (slot - d * 144) * 10 + fci_off
            seen = t + timedelta(minutes=fci_off)
            mu = np.clip(cos_sza(lon, lat, seen), 0, 1)
            tau, ci = D.tau(m)
            f = 1 - np.exp(-0.6 * tau)
            fc = 1 - np.exp(-1.2 * ci)
            top = 281 - 1.1 * np.clip(tau, 0, 30)
            ir = (tsurf + 9 * mu * land) * (1 - f) + top * f
            ir = ir * (1 - 0.5 * fc) + 228 * 0.5 * fc
            n = lambda s=0.2: rng.normal(0, s, (h, w))  # noqa: E731
            bt = {"ir_105": ir + n(), "ir_123": ir - 1.0 - 4.0 * fc * (1 - 0.5 * f) + n(), "ir_87": ir - 1.2 * (1 - f) + 1.0 * fc + n(),
                  "wv_63": np.minimum(239 - 9 * fc + n(), ir)}
            cl = tau / (tau + 7.0)
            refl = {"vis_06": bg["vis_06"] * (1 - cl) ** 2 + 0.8 * cl + 0.05 * fc, "nir_16": bg["nir_16"] * (1 - cl) ** 2 + 0.6 * cl + 0.02 * fc}
            for c in IR:
                cube.write_channel("2km", slot, c, np.clip(np.round(bt_to_rad(bt[c], c) / meta[c]["scale"]), 0, 4095).astype("uint16"))
            for c in VIS:
                r = np.repeat(np.repeat(refl[c] * mu * (1 + n(0.01)), 2, 0), 2, 1)
                cube.write_channel("1km", slot, c, np.clip(np.round(r * SOLAR[c] / np.pi / meta[c]["scale"]), 0, 4095).astype("uint16"))
            cube.write_record(slot, {"slot": slot, "time": t.isoformat(), "product": "synthetic"})
            for g in ("2km", "1km"):
                cube.commit_slot(g, slot, 1.0, t, t + timedelta(minutes=10))
        for q in range(hours[0] * 4, min(hours[1] * 4 + 13, 96)):
            if rng.random() < truth_missing:
                continue
            t = day + timedelta(minutes=15 * q)
            tau, ci = D.tau(15 * q + truth_off)
            kc = transmission(gaussian_filter(tau, 0.8), ci)
            v = map_coordinates(kc, [np.clip(pr, 0, h - 1), np.clip(pc, 0, w - 1)], order=1)
            ghi = np.where(on_land, v * clear(t + timedelta(minutes=truth_off)) * turb, np.nan)
            _write_truth(out / "lsasaf" / f"NETCDF4_LSASAF_MSG_MDSSFTD_MSG-Disk_{t:%Y%m%d%H%M}.nc", t, tlat, tlon, ghi)
            files += 1
        if progress:
            progress(f"  {day:%Y-%m-%d}: {D.kind}{', mountain clouds' if D.convection else ''}{', cirrus' if D.has_cirrus else ''}")
    return {"cube": str(out / "cube.zarr"), "truth_files": files, "shape": [h, w], "days": days}
