"""The truth: solar radiation at the ground from EUMETSAT's LSA SAF.

Two products, same quantity (DSSF_TOT, W/m2, direct + diffuse on a flat surface):

* ``msg``: MDSSFTD (LSA-207), made from the older SEVIRI imager. Every 15 min, 0.05 degree grid, 2004 to
  now. It covers all your FCI days, and it comes from **another instrument** than the model's input.
* ``mtg``: MTDSSFTD, made from FCI itself. Every 10 min, but it only starts on 2026-12-16.

``fetch`` downloads the daytime files, keeps your area only and deletes the big files. ``build`` turns
them into the clear-sky index on the cube's 2 km grid. A missing file or pixel stays *unknown*: it is
never used as "no sun".
"""

from __future__ import annotations

import logging
import os
import re
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import zarr

from .config import Config, utc
from .sun import KC_MAX, ClearSky, cos_sza, scan_minutes

log = logging.getLogger("fcisun.truth")
ROOT = "https://datalsasaf.lsasvcs.ipma.pt/PRODUCTS"
PRODUCTS = {
    "msg": {"step": 15, "scan": 12.5, "url": ROOT + "/MSG/MDSSFTD/NETCDF/{t:%Y/%m/%d}/NETCDF4_LSASAF_MSG_MDSSFTD_MSG-Disk_{t:%Y%m%d%H%M}.nc"},
    "mtg": {"step": 10, "scan": 10.0, "url": ROOT + "/MTG/MTDSSFTD/SUBDAILY/{t:%Y/%m/%d}/LSA-SAF_MTG_MTDSSFTD_MTG-FD_{t:%Y%m%d%H%M}.nc"},
}


# ------------------------------------------------------------------------------------- reading one file
def file_time(name: str) -> datetime:
    m = re.search(r"_(\d{12})(?!\d)", Path(name).name)
    if not m:
        raise ValueError(f"no YYYYMMDDHHMM time in the file name {name}")
    return datetime.strptime(m.group(1), "%Y%m%d%H%M").replace(tzinfo=timezone.utc)


def read_flux(path, bbox) -> dict:
    """lat (north to south), lon (west to east) and ghi (W/m2, NaN = unknown) of the area."""
    import xarray as xr

    with xr.open_dataset(path, engine="h5netcdf") as ds:
        names = {str(v).upper(): v for v in ds.data_vars}
        var = names.get("DSSF_TOT") or names.get("DSSF")
        lat = next((ds[c] for c in ("lat", "latitude") if c in ds.variables), None)
        lon = next((ds[c] for c in ("lon", "longitude") if c in ds.variables), None)
        if var is None or lat is None or lon is None or lat.ndim != 1 or lon.ndim != 1:
            raise ValueError(f"{Path(path).name}: expected DSSF_TOT on 1-D lat/lon axes, found variables {list(ds.variables)} with sizes "
                             f"{dict(ds.sizes)}. The product format is different from what fcisun knows: see `fcisun inspect-truth`")
        w, s, e, n = bbox
        jj = np.flatnonzero((lat.values >= s) & (lat.values <= n))
        ii = np.flatnonzero((lon.values >= w) & (lon.values <= e))
        if len(jj) < 2 or len(ii) < 2:
            raise ValueError(f"{Path(path).name}: the area {bbox} is outside the product")
        da = ds[var]
        for d in [d for d in da.dims if d not in (lat.dims[0], lon.dims[0])]:
            da = da.isel({d: 0})
        da = da.transpose(lat.dims[0], lon.dims[0])
        a = da[jj[0]:jj[-1] + 1, ii[0]:ii[-1] + 1].values.astype("float32")
        la, lo = lat.values[jj[0]:jj[-1] + 1], lon.values[ii[0]:ii[-1] + 1]
    if la[0] < la[-1]:
        la, a = la[::-1], a[::-1]
    a = np.where((a >= 0) & (a < 1500), a, np.nan)
    return {"lat": la.astype("float64"), "lon": lo.astype("float64"), "ghi": a}


# ------------------------------------------------------------------------------------- store: one file per day
class TruthStore:
    def __init__(self, root, product: str):
        self.dir = Path(root) / product
        self.product = product

    def path(self, day) -> Path:
        return self.dir / f"{day:%Y-%m-%d}.npz"

    def load(self, day) -> dict:
        p = self.path(day)
        if not p.exists():
            return {}
        z = np.load(p)
        g = z["ghi"].astype("float32")
        g[g < 0] = np.nan
        return {"lat": z["lat"], "lon": z["lon"], "slots": {int(m): g[k] for k, m in enumerate(z["minute"])}}

    def add(self, day, lat, lon, slots: dict) -> None:
        old = self.load(day)
        if old:
            if old["lat"].shape != lat.shape or old["lon"].shape != lon.shape or not np.allclose(old["lat"], lat) or not np.allclose(old["lon"], lon):
                raise ValueError(f"{self.path(day)} holds another area: use another [data] truth folder")
            slots = {**old["slots"], **slots}
        mm = sorted(slots)
        g = np.stack([np.where(np.isfinite(slots[m]), np.round(slots[m]), -1) for m in mm]).astype("int16")
        self.dir.mkdir(parents=True, exist_ok=True)
        tmp = self.path(day).with_suffix(".tmp.npz")
        np.savez_compressed(tmp, lat=lat, lon=lon, minute=np.array(mm, "int32"), ghi=g)
        tmp.replace(self.path(day))         # never leaves half a file behind

    def minutes(self, day) -> set:
        p = self.path(day)
        return set(int(m) for m in np.load(p)["minute"]) if p.exists() else set()

    def land(self) -> np.ndarray:
        """Cells that have a positive value at least once. The product writes 0 under very thick clouds, and it
        may also write 0 (or nothing) over the sea. A cell that is 0 on all days is not "dark", it is not observed."""
        out = None
        for d in self.days():
            z = np.load(self.path(d))
            pos = (z["ghi"] > 0).any(0)
            out = pos if out is None else out | pos
        return out

    def days(self) -> list:
        return sorted(datetime.strptime(p.name[:10], "%Y-%m-%d").date() for p in self.dir.glob("????-??-??.npz"))


def daylight_slots(day, product: str, bbox, min_cos: float = 0.05) -> list[datetime]:
    """File times of a day at which the sun is up somewhere in the area."""
    step = PRODUCTS[product]["step"]
    lo, la = np.meshgrid(np.linspace(bbox[0], bbox[2], 5), np.linspace(bbox[1], bbox[3], 5))
    t0 = datetime(day.year, day.month, day.day, tzinfo=timezone.utc)
    ts = [t0 + timedelta(minutes=k) for k in range(0, 1440, step)]
    return [t for t in ts if cos_sza(lo, la, t + timedelta(minutes=step)).max() > min_cos or cos_sza(lo, la, t).max() > min_cos]


def _session():
    import requests

    u, p = os.environ.get("LSASAF_USER"), os.environ.get("LSASAF_PASSWORD")
    if not (u and p):
        raise ValueError("set LSASAF_USER and LSASAF_PASSWORD (free account: https://lsa-saf.eumetsat.int)")
    s = requests.Session()
    s.auth = (u, p)
    return s


def download(session, url: str, out: Path, tries: int = 4) -> bool:
    """True if downloaded, False if the server does not have the file. The server is sometimes slow or
    answers 500/502, so these errors are tried again after a pause."""
    import requests

    for k in range(tries):
        try:
            with session.get(url, timeout=120, stream=True) as r:
                if r.status_code == 404:
                    return False
                if r.status_code in (401, 403):
                    raise PermissionError(f"LSA SAF refused the login (HTTP {r.status_code}): check LSASAF_USER / LSASAF_PASSWORD")
                r.raise_for_status()
                with open(out, "wb") as f:
                    for b in r.iter_content(1 << 20):
                        f.write(b)
            return True
        except requests.RequestException as e:
            if k == tries - 1:
                raise RuntimeError(f"{url}: {e}") from e
            time.sleep(3 * 2**k)
    return False


def fetch(store: TruthStore, days, bbox, parallel: int = 4, only=None, session=None, progress=print) -> dict:
    """Downloads the daytime files of the given days (skips what is already stored)."""
    s = session or _session()
    url = PRODUCTS[store.product]["url"]
    pad = (bbox[0] - 0.3, bbox[1] - 0.3, bbox[2] + 0.3, bbox[3] + 0.3)
    got = missing = failed = 0
    now = datetime.now(timezone.utc)
    for day in days:
        have = store.minutes(day)
        todo = [t for t in daylight_slots(day, store.product, bbox) if t <= now and t.hour * 60 + t.minute not in have
                and (only is None or t.hour * 60 + t.minute in only)]
        new, grid = {}, None
        with tempfile.TemporaryDirectory() as tmp:
            def one(t):
                f = Path(tmp) / f"{t:%H%M}.nc"
                try:
                    if not download(s, url.format(t=t), f):
                        return t, None, None
                    return t, read_flux(f, pad), None
                except PermissionError:
                    raise
                except Exception as e:  # noqa: BLE001  (one bad file must not stop a season)
                    return t, None, str(e)
                finally:
                    f.unlink(missing_ok=True)

            with ThreadPoolExecutor(parallel) as ex:
                for t, d, err in ex.map(one, todo):
                    if err:
                        failed += 1
                        log.warning("%s", err)
                        last_error = err
                    elif d is None:
                        missing += 1
                    else:
                        got += 1
                        grid = (d["lat"], d["lon"])
                        new[t.hour * 60 + t.minute] = d["ghi"]
        if new:
            store.add(day, *grid, new)
        if progress:
            progress(f"  {day}: {len(new)} new files, {len(have) + len(new)} stored" + (f"  (last error: {last_error})" if failed and not new and todo else ""))
    return {"files": got, "not_on_server": missing, "failed": failed}


def ingest(store: TruthStore, paths, bbox) -> dict:
    """The same for .nc files that you already have on disk."""
    pad = (bbox[0] - 0.3, bbox[1] - 0.3, bbox[2] + 0.3, bbox[3] + 0.3)
    files = []
    for p in map(Path, paths):
        files += sorted(p.rglob("*.nc")) if p.is_dir() else [p]
    by_day: dict = {}
    for f in files:
        by_day.setdefault(file_time(f.name).date(), []).append(f)
    n = 0
    for day, fs in sorted(by_day.items()):
        new = {}
        for f in fs:
            d = read_flux(f, pad)
            t = file_time(f.name)
            new[t.hour * 60 + t.minute] = d["ghi"]
        store.add(day, d["lat"], d["lon"], new)
        n += len(new)
    return {"files": n, "days": len(by_day)}


# ------------------------------------------------------------------------------------- on the cube grid
class Regrid:
    """Bilinear interpolation from the regular lat/lon grid to the cube's pixels. A pixel is unknown
    when less than half of the weight comes from known neighbours (coasts, gaps)."""

    def __init__(self, lat, lon, plat, plon):
        y = (plat - lat[0]) / (lat[1] - lat[0])
        x = (plon - lon[0]) / (lon[1] - lon[0])
        self.ok = np.isfinite(x) & np.isfinite(y) & (x >= 0) & (y >= 0) & (x <= len(lon) - 1) & (y <= len(lat) - 1)
        x, y = np.where(self.ok, x, 0), np.where(self.ok, y, 0)
        x0, y0 = np.minimum(x.astype(int), len(lon) - 2), np.minimum(y.astype(int), len(lat) - 2)
        fx, fy = (x - x0).astype("float32"), (y - y0).astype("float32")
        self.n = [(y0, x0, (1 - fy) * (1 - fx)), (y0, x0 + 1, (1 - fy) * fx), (y0 + 1, x0, fy * (1 - fx)), (y0 + 1, x0 + 1, fy * fx)]

    def __call__(self, a):
        num = den = 0.0
        for r, c, w in self.n:
            v = a[r, c]
            k = np.isfinite(v)
            num = num + np.where(k, v, 0) * w
            den = den + k * w
        return np.where(self.ok & (den >= 0.5), num / np.maximum(den, 1e-6), np.nan).astype("float32")


def observation_minutes(cfg: Config, y_mean: float) -> float:
    if cfg.truth.observation_minutes >= 0:
        return float(cfg.truth.observation_minutes)
    return scan_minutes(y_mean, PRODUCTS[cfg.truth.product]["scan"])


class Truth:
    """``truth.zarr``: clear-sky index per file time on the cube grid. ``at(t)`` interpolates in time."""

    SCALE = 10000.0

    def __init__(self, path):
        self.root = zarr.open_group(str(path), mode="r")
        a = dict(self.root.attrs)
        self.step, self.obs, self.t0 = a["step_minutes"], a["observation_minutes"], datetime.fromisoformat(a["t0"])
        self.ok = self.root["ok"][:]
        self._cache: dict = {}

    @staticmethod
    def path_of(cfg: Config) -> Path:
        return cfg.work / f"truth_{cfg.truth.product}.zarr"

    def _get(self, k: int):
        if k in self._cache:
            return self._cache[k]
        a = self.root["kc"][k]
        v = np.where(a == 65535, np.nan, a / self.SCALE).astype("float32")
        if len(self._cache) > 40:
            self._cache.pop(next(iter(self._cache)))
        self._cache[k] = v
        return v

    def at(self, t: datetime):
        """kc at time t from the observations just before and after it. None if one is missing."""
        x = ((t - self.t0).total_seconds() / 60 - self.obs) / self.step
        k = int(np.floor(x + 1e-9))
        w = x - k
        if k < 0 or k >= len(self.ok) or not self.ok[k]:
            return None
        if w < 1e-6:
            return self._get(k)
        if k + 1 >= len(self.ok) or not self.ok[k + 1]:
            return None
        return (1 - w) * self._get(k) + w * self._get(k + 1)


def build(cfg: Config, cube, start=None, end=None, progress=print) -> dict:
    """Writes the truth of all stored days (or of a period) on the cube grid."""
    store = TruthStore(cfg.data.truth, cfg.truth.product)
    days = [d for d in store.days() if (start is None or d >= utc(start).date()) and (end is None or d <= utc(end).date())]
    ds = cube.dataset("2km")
    x, y = ds.x.values, ds.y.values
    lon, lat = cube.geos().scan_to_lonlat(*np.meshgrid(x, y))
    clear = ClearSky(lon, lat)
    step = PRODUCTS[cfg.truth.product]["step"]
    obs = observation_minutes(cfg, float(y.mean()))
    t0 = cube.config.t0.replace(hour=0, minute=0, second=0, microsecond=0)
    days = [d for d in days if d >= t0.date()]
    if not days:
        raise ValueError(f"no truth files for this cube in {store.dir}: run `fcisun fetch-truth` first")
    root = zarr.open_group(str(Truth.path_of(cfg)), mode="a")
    h, w = lon.shape
    if "kc" not in root:
        root.create_array("kc", shape=(0, h, w), chunks=(1, h, w), dtype="uint16", fill_value=65535, compressors=zarr.codecs.ZstdCodec(level=3))
        root.create_array("ok", shape=(0,), chunks=(8192,), dtype="uint8", fill_value=0)
        root.attrs.update({"t0": t0.isoformat(), "step_minutes": step, "observation_minutes": obs, "product": cfg.truth.product})
    elif root.attrs["t0"] != t0.isoformat() or abs(root.attrs["observation_minutes"] - obs) > 1e-6 or root["kc"].shape[1:] != (h, w):
        raise ValueError(f"{Truth.path_of(cfg)} was built with other settings: delete it and run `fcisun labels` again")
    need = (days[-1] - t0.date()).days * (1440 // step) + 1440 // step
    if root["kc"].shape[0] < need:
        root["kc"].resize((need, h, w))
        root["ok"].resize((need,))
    ok = root["ok"][:]
    n = 0
    rg = key = None
    land = store.land()
    dark = known = 0
    for d in days:
        z = store.load(d)
        k1 = (z["lat"].tobytes(), z["lon"].tobytes())
        if k1 != key:
            rg, key = Regrid(z["lat"], z["lon"], lat, lon), k1
        for m, g in z["slots"].items():
            k = (d - t0.date()).days * (1440 // step) + m // step
            if ok[k]:
                continue
            t = datetime(d.year, d.month, d.day, tzinfo=timezone.utc) + timedelta(minutes=m + obs)
            up = cos_sza(lon, lat, t) > 0.05
            if not up.any():
                continue
            cs = clear(t)
            v = rg(np.where(land, g, np.nan))
            inside = up & (cs > 100) & np.isfinite(v)
            known += int(inside.sum())
            dark += int((v[inside] == 0).sum())
            with np.errstate(divide="ignore", invalid="ignore"):
                kc = np.where(up & (cs > 5) & np.isfinite(v), v / cs, np.nan)   # 0 over land = a very thick cloud
            kc = np.clip(kc, 0, KC_MAX)
            root["kc"][k] = np.where(np.isfinite(kc), np.round(kc * Truth.SCALE), 65535).astype("uint16")
            ok[k] = 1
            n += 1
        if progress:
            progress(f"  truth {d}: {len(z['slots'])} times")
    root["ok"][:] = ok
    return {"days": len(days), "new_times": n, "observation_minutes": round(obs, 1),
            "very_dark_percent": round(100 * dark / max(known, 1), 1), "path": str(Truth.path_of(cfg))}


# ------------------------------------------------------------------------------------- choosing days
SURVEY_HOURS = (8, 10, 12)


def survey(store: TruthStore, bbox) -> "object":
    """One line per stored day: mean kc, spread in space and change in time, from the 08, 10, 12 UTC files."""
    import pandas as pd

    rows = []
    land = store.land()
    for d in store.days():
        z = store.load(d)
        ks = []
        for hh in SURVEY_HOURS:
            if hh * 60 not in z["slots"]:
                continue
            lo, la = np.meshgrid(z["lon"], z["lat"])
            t = datetime(d.year, d.month, d.day, hh, tzinfo=timezone.utc) + timedelta(minutes=10)
            cs = _survey_clear(lo, la)(t)
            g = z["slots"][hh * 60]
            ks.append(np.where(land & (g >= 0) & (cs > 50), g / np.maximum(cs, 1), np.nan))
        if len(ks) < 2:
            continue
        k = np.stack(ks)
        cloudy = float(np.nanmean(np.where(np.isfinite(k), k < 0.8, np.nan)))
        rows.append({"day": d.isoformat(), "mean_kc": round(float(np.nanmean(k)), 3), "cloudy_fraction": round(cloudy, 3),
                     "change": round(float(np.nanmean(np.abs(np.diff(k, axis=0)))), 3),
                     "type": "clear" if cloudy < 0.1 else ("overcast" if cloudy > 0.7 else "broken")})
    return pd.DataFrame(rows)


_SC: dict = {}


def _survey_clear(lo, la):
    key = (lo.shape, float(lo[0, 0]), float(la[0, 0]))
    if key not in _SC:
        _SC[key] = ClearSky(lo, la)
    return _SC[key]


def pick_days(df, n: int, shares=(("broken", 0.6), ("overcast", 0.2), ("clear", 0.2)), seed: int = 0) -> list[str]:
    """A mixed list of days: mostly broken clouds (the hard and useful case), spread over the months."""
    rng = np.random.default_rng(seed)
    out = []
    for kind, share in shares:
        d = df[df.type == kind]
        by_month: dict = {}
        for x in d.day:
            by_month.setdefault(x[:7], []).append(x)
        for v in by_month.values():
            rng.shuffle(v)
        want = min(len(d), int(round(share * n)))
        while want > 0:
            for v in by_month.values():
                if v and want > 0:
                    out.append(v.pop())
                    want -= 1
    rest = [x for x in df.day if x not in out]
    rng.shuffle(rest)
    out += rest[:max(0, n - len(out))]
    return sorted(out)
