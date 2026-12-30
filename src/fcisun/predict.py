"""Forecasts for new scans, and their check against the truth afterwards.

Every forecast is stored in ``work/predictions.zarr`` when it is made. ``verify`` scores it later, when the
truth has arrived. This is the best evidence there is: the forecast existed before the sun did what it did.
"""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import zarr

from .config import Config
from .evaluate import Calibration, summarise
from .metrics import Acc
from .predictors import load_predictors
from .scenes import Scenes, load_scenes

LAYERS = ("mean", "q10", "q50", "q90")


class Store:
    """kc in steps of 0.005 (uint8), one entry per FCI slot: (slot, lead, layer, y, x)."""

    def __init__(self, path, shape=None, leads=None, t0=None):
        self.root = zarr.open_group(str(path), mode="a")
        if "kc" not in self.root:
            if shape is None:
                raise FileNotFoundError(f"no forecasts in {path}")
            h, w = shape
            self.root.create_array("kc", shape=(0, len(leads), 4, h, w), chunks=(1, len(leads), 4, h, w), dtype="uint8", fill_value=255,
                                   compressors=zarr.codecs.ZstdCodec(level=3), attributes={"scale_factor": 0.005, "_FillValue": 255, "layers": list(LAYERS)})
            self.root.create_array("issued", shape=(0,), chunks=(8192,), dtype="int64", fill_value=0)
            self.root.attrs.update({"leads": list(leads), "t0": t0.isoformat()})
        if leads is not None and list(self.root.attrs["leads"]) != list(leads):
            raise ValueError(f"{path} holds forecasts for other lead times: move it away first")

    def put(self, i, f):
        a = self.root["kc"]
        if a.shape[0] <= i:
            a.resize((i + 1, *a.shape[1:]))
            self.root["issued"].resize((i + 1,))
        v = np.stack([f[q] for q in LAYERS], 1)
        a[i] = np.where(np.isfinite(v), np.round(np.clip(v, 0, 1.25) / 0.005), 255).astype("uint8")
        self.root["issued"][i] = int(datetime.now(timezone.utc).timestamp())

    def get(self, i) -> dict:
        a = self.root["kc"][i]
        v = np.where(a == 255, np.nan, a * 0.005).astype("float32")
        return {q: v[:, n] for n, q in enumerate(LAYERS)}

    def slots(self):
        return [int(i) for i in np.flatnonzero(self.root["issued"][:] > 0)]


def pick_model(preds: dict, calib: Calibration, name: str = "auto") -> str:
    """auto = the model that was best on validation (U-Net or LightGBM)."""
    if name == "auto":
        name = calib.best()
    if name not in preds:
        raise ValueError(f"no model {name!r} in this run; there are: {', '.join(preds)}")
    return name


def forecast(sc: Scenes, preds, calib, i: int, model: str) -> dict:
    """kc maps of one scan, plus ``ghi``: the same in W/m2 (NaN where the sun is too low)."""
    f = calib(model, preds[model](sc, i))
    T = sc.issue(i)
    now_ok = sc.sun_up(T)
    ghi = {}
    for q in LAYERS:
        g = []
        for k, lead in enumerate(sc.cfg.target.leads):
            t = T + timedelta(minutes=lead)
            g.append(np.where(now_ok & sc.sun_up(t), f[q][k] * sc.clear(t), np.nan))
        ghi[q] = np.stack(g).astype("float32")
    return {**f, "ghi": ghi}


def predict(cfg: Config, cube, run_dir, times=None, model="auto", png=True, cog=False, progress=print) -> list[dict]:
    """times: FCI slot times (UTC); None = the newest complete scan with daylight."""
    run = Path(run_dir)
    sc = load_scenes(cfg, cube, run)
    preds = load_predictors(cfg, run)
    calib = Calibration.load(run / "calibration.json")
    model = pick_model(preds, calib, model)
    if times is None:
        av = [i for i in np.flatnonzero(sc.avail)[-400:][::-1] if sc.ready(int(i)) and sc.sun_up(sc.issue(int(i))).mean() > 0.5]
        if not av:
            raise ValueError("no complete daytime scan in the cube")
        slots = [int(av[0])]
    else:
        slots = [sc.slot(t) for t in times]
    st = Store(cfg.work / "predictions.zarr", (sc.h, sc.w), cfg.target.leads, sc.t0)
    out = []
    d = cfg.work / "forecasts"
    d.mkdir(parents=True, exist_ok=True)
    for i in slots:
        rec = {"scan": f"{sc.time(i):%Y-%m-%dT%H:%MZ}", "slot": i, "model": model}
        if i < 0 or not sc.ready(i):
            out.append({**rec, "status": "scans missing in the cube"})
        elif sc.sun_up(sc.issue(i)).mean() <= 0.5:
            out.append({**rec, "status": "sun too low"})
        else:
            f = forecast(sc, preds, calib, i, model)
            st.put(i, f)
            rec["status"] = "ok"
            if png:
                rec["png"] = str(_png(sc, i, f, d))
            if cog:
                rec["tif"] = str(_cog(sc, i, f, d))
            out.append(rec)
        if progress:
            progress(f"  {out[-1]['scan']}: {out[-1]['status']}" + (f" -> {out[-1]['png']}" if "png" in out[-1] else ""))
    return out


def _png(sc, i, f, d):
    from .report import _plt

    plt = _plt()
    T, leads = sc.issue(i), sc.cfg.target.leads
    n = len(leads)
    fig, axs = plt.subplots(1, n, figsize=(3.4 * n, 3.4 * sc.h / sc.w + 1), constrained_layout=True, squeeze=False)
    top = max(300.0, float(np.nanmax(sc.clear(T))))
    for k, ax in enumerate(axs[0]):
        im = ax.imshow(f["ghi"]["mean"][k], cmap="inferno", vmin=0, vmax=top)
        ax.set_facecolor("#d9d9d9")
        ax.set(title=f"+{leads[k]} min ({T + timedelta(minutes=leads[k]):%H:%M})", xticks=[], yticks=[])
        ax.grid(False)
    fig.colorbar(im, ax=axs, shrink=0.8, label="W/m²")
    fig.suptitle(f"solar radiation forecast issued {T:%Y-%m-%d %H:%M} UTC")
    p = d / f"ghi_{T:%Y%m%d_%H%M}.png"
    fig.savefig(p, dpi=95)
    plt.close(fig)
    return p


def _cog(sc, i, f, d):
    """One GeoTIFF per forecast (W/m2, mean), one band per lead time, in the satellite projection."""
    import rasterio
    from rasterio.crs import CRS
    from rasterio.transform import from_origin

    x, y = sc.ir.x.values * sc.geos.h, sc.ir.y.values * sc.geos.h
    dx, dy = x[1] - x[0], y[0] - y[1]
    p = d / f"ghi_{sc.issue(i):%Y%m%d_%H%M}.tif"
    a = f["ghi"]["mean"]
    with rasterio.open(p, "w", driver="COG", width=len(x), height=len(y), count=len(a), dtype="float32", crs=CRS.from_proj4(sc.geos.proj4),
                       transform=from_origin(x[0] - dx / 2, y[0] + dy / 2, dx, dy), nodata=np.nan, compress="deflate") as o:
        o.write(a)
        o.descriptions = tuple(f"GHI +{m} min (W/m2)" for m in sc.cfg.target.leads)
    return p


def verify(cfg: Config, cube, run_dir, progress=print) -> dict:
    """Scores the stored forecasts whose truth is in, next to persistence and cloud motion on the same scenes."""
    run = Path(run_dir)
    sc = load_scenes(cfg, cube, run, need_truth=True)
    calib = Calibration.load(run / "calibration.json")
    preds = {m: p for m, p in load_predictors(cfg, run, unet=False).items() if m != "lightgbm"}
    st = Store(cfg.work / "predictions.zarr")
    L = len(cfg.target.leads)
    accs = {m: Acc(L) for m in ("forecast", *preds)}
    n = 0
    for i in st.slots():
        ys = [sc.target(i, k) for k in range(L)]
        if all(y is None for y in ys) or not sc.ready(i):
            continue
        n += 1
        f = {"forecast": st.get(i), **{m: calib(m, p(sc, i)) for m, p in preds.items()}}
        exposed = sc.exposed(i)
        for k, y in enumerate(ys):
            if y is not None:
                cs = sc.clear(sc.issue(i) + timedelta(minutes=cfg.target.leads[k]))
                for m, p in f.items():
                    accs[m].add(f"{sc.issue(i):%Y-%m-%d}", k, {q: v[k] for q, v in p.items()}, y, cs, exposed)
    if not n or not accs["forecast"].days:
        return {"verified": 0, "note": "no stored forecast has its truth yet"}
    r = summarise(cfg, accs, {m: 0.3 for m in accs})
    r["verified"] = n
    (cfg.work / "verification.json").write_text(json.dumps(r, indent=1, default=float))
    if progress:
        k = cfg.target.leads.index(cfg.eval.ramp_lead)
        progress(f"verified {n} forecasts on {r['days']} days. RMSE at +{cfg.target.leads[k]} min (W/m2): "
                 + ", ".join(f"{m} {r['scores']['all'][m]['rmse'][k]:.0f}" for m in accs))
    return r


def station(cfg: Config, cube, run_dir, csv, lon: float, lat: float, split="test", model="auto", progress=print) -> dict:
    """Compares forecasts and the satellite truth with a ground pyranometer (CSV: time in UTC, ghi in W/m2)."""
    import pandas as pd

    s = pd.read_csv(csv)
    if not {"time", "ghi"} <= set(s.columns):
        raise ValueError("the station file needs the columns time (UTC) and ghi (W/m2)")
    s = pd.Series(s["ghi"].astype(float).values, index=pd.to_datetime(s["time"], utc=True)).sort_index()
    run = Path(run_dir)
    sc = load_scenes(cfg, cube, run)
    preds = load_predictors(cfg, run)
    calib = Calibration.load(run / "calibration.json")
    model = pick_model(preds, calib, model)
    r, c = pixel(sc, lon, lat)
    rows = []
    for i in sc.forecast_slots(split, cfg.eval.stride_minutes, need_truth=False):
        T = sc.issue(i)
        fs = {m: calib(m, preds[m](sc, i)) for m in {"persistence", "cmv", model}}
        for k, lead in enumerate(cfg.target.leads):
            t = T + timedelta(minutes=lead)
            w = s[t - timedelta(minutes=7.5):t + timedelta(minutes=7.5)]          # a 15-min mean: a pixel is an area, a sensor is a point
            if not len(w) or not sc.sun_up(t)[r, c]:
                continue
            cs = float(sc.clear(t)[r, c])
            sat = sc.target(i, k) if sc.truth is not None else None
            rows.append({"time": t, "lead": lead, "station": w.mean(), "satellite": float(sat[r, c]) * cs if sat is not None else np.nan,
                         **{m: float(f["mean"][k, r, c]) * cs for m, f in fs.items()}})
    if not rows:
        raise ValueError("no forecast time overlaps the station data")
    df = pd.DataFrame(rows)
    out = {}
    for lead, g in df.groupby("lead"):
        out[int(lead)] = {m: round(float(np.sqrt(np.nanmean((g[m] - g.station) ** 2))), 1) for m in g.columns[3:]} | {"n": len(g)}
    df.to_csv(run / "station.csv", index=False)
    if progress:
        progress("RMSE against the station (W/m2):\n" + pd.DataFrame(out).T.to_string())
    return out


def pixel(sc: Scenes, lon, lat) -> tuple[int, int]:
    x, y = sc.geos.lonlat_to_scan(float(lon), float(lat))
    xs, ys = sc.ir.x.values, sc.ir.y.values
    c, r = (float(x) - xs[0]) / (xs[1] - xs[0]), (float(y) - ys[0]) / (ys[1] - ys[0])
    if not (np.isfinite(c) and np.isfinite(r) and -0.5 <= c <= len(xs) - 0.5 and -0.5 <= r <= len(ys) - 0.5):
        raise ValueError(f"({lon}, {lat}) is outside the area of the cube")
    return int(np.clip(round(r), 0, len(ys) - 1)), int(np.clip(round(c), 0, len(xs) - 1))
