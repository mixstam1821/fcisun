"""The live service: a forecast for every new scan, a map, plant power, ramp alerts, verification.

Files in ``work/web`` (served by ``fcisun serve``): ``index.html`` (the viewer), ``latest.json`` and one
picture per lead time. Alerts never stop the service: a failed message is only logged.
"""

from __future__ import annotations

import csv
import json
import logging
import os
import signal
import time
import urllib.parse
import urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np

from .config import Config
from .evaluate import Calibration
from .predict import Store, forecast, pick_model, pixel, verify
from .predictors import load_predictors
from .pv import power_mw
from .scenes import CYCLE, load_scenes

log = logging.getLogger("fcisun.ops")


def now_utc():
    return datetime.now(timezone.utc)


def _write(path: Path, text: str):
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text)
    tmp.replace(path)


class Notifier:
    def __init__(self, cfg: Config):
        self.s, self.file = cfg.sites, cfg.work / "alerts.log"

    def send(self, channels, text: str, payload: dict) -> dict:
        done = {}
        for ch in channels:
            try:
                fn = {"log": self._log, "webhook": self._webhook, "telegram": self._telegram}.get(ch)
                if fn is None:
                    raise ValueError("unknown channel (use log, webhook, telegram)")
                fn(text, payload)
                done[ch] = "ok"
            except Exception as e:  # noqa: BLE001
                done[ch] = f"failed: {type(e).__name__}"          # never the address: it can hold a secret token
                log.warning("alert via %s failed: %s", ch, type(e).__name__)
        return done

    def _log(self, text, payload):
        self.file.parent.mkdir(parents=True, exist_ok=True)
        with open(self.file, "a") as f:
            f.write(json.dumps({"logged": now_utc().isoformat(timespec="seconds"), "text": text, **payload}) + "\n")

    def _webhook(self, text, payload):
        if not self.s.webhook_url:
            raise ValueError("sites.webhook_url not set")
        r = urllib.request.Request(self.s.webhook_url, json.dumps({"text": text, **payload}).encode(), {"Content-Type": "application/json"})
        urllib.request.urlopen(r, timeout=10).close()

    def _telegram(self, text, payload):
        if not (self.s.telegram_token and self.s.telegram_chat_id):
            raise ValueError("telegram token or chat id not set")
        data = urllib.parse.urlencode({"chat_id": self.s.telegram_chat_id, "text": text}).encode()
        urllib.request.urlopen(f"https://api.telegram.org/bot{self.s.telegram_token}/sendMessage", data, timeout=10).close()


def plants(sc, i, f) -> list[dict]:
    """Radiation and power of every configured plant, now and at each lead time."""
    out = []
    T = sc.issue(i)
    for s in sc.cfg.sites.plants:
        try:
            r, c = pixel(sc, s["lon"], s["lat"])
        except ValueError as e:
            log.warning("%s: %s", s.get("name"), e)
            continue
        ghi_now = float(sc.kc_now(i)[r, c] * sc.clear(T)[r, c])
        row = {"name": s["name"], "lon": s["lon"], "lat": s["lat"], "capacity_mw": s["capacity_mw"], "ghi_now": round(ghi_now),
               "mw_now": round(float(power_mw(ghi_now, T, s)[0]), 2), "forecast": []}
        for k, lead in enumerate(sc.cfg.target.leads):
            t = T + timedelta(minutes=lead)
            g = [float(f["ghi"][q][k, r, c]) for q in ("q10", "mean", "q90")]
            if not np.isfinite(g).all():
                g = [0.0, 0.0, 0.0]
            g[1] = float(np.clip(g[1], g[0], g[2]))
            mw = power_mw(g, t, s)
            clear_mw = float(power_mw(float(sc.clear(t)[r, c]), t, s)[0])
            row["forecast"].append({"lead": lead, "time": t.isoformat(), "ghi": [round(v) for v in g], "mw": [round(float(v), 2) for v in mw], "clear_mw": round(clear_mw, 2)})
        out.append(row)
    return out


def alerts(cfg: Config, rows: list[dict], T: datetime, notifier: Notifier) -> list[dict]:
    """One message when a plant enters the risk of a fast fall, one when the risk is over.

    Risk: the low forecast (P10) of the next hour is more than ``alert_drop`` below what the plant would make if
    the present clouds stayed. So the normal fall in the evening never gives an alert."""
    p = cfg.work / "alerts_state.json"
    state = json.loads(p.read_text()) if p.exists() else {}
    sites = {s["name"]: s for s in cfg.sites.plants}
    events = []
    for r in rows:
        near = [x for x in r["forecast"] if x["lead"] <= 60 and x["clear_mw"] > 0.05 * r["capacity_mw"]]
        # a plant that is already under thick clouds has little left to lose: no alert
        if not near or r["mw_now"] < 0.1 * r["capacity_mw"] or r["mw_now"] < 0.4 * r.get("clear_now", 0):
            risk, worst = False, None
        else:
            share = r["mw_now"] / max(r["clear_now"], 1e-6) if "clear_now" in r else 1.0
            fall = [(1 - x["mw"][0] / max(share * x["clear_mw"], 1e-6), x) for x in near]
            f, worst = max(fall, key=lambda a: a[0])
            risk = f >= cfg.sites.alert_drop
        r["state"] = "risk" if risk else "ok"
        if (state.get(r["name"], "ok") == "risk") != risk:
            if risk:
                text = (f"{r['name']}: power may fall fast. Now about {r['mw_now']:.1f} MW; at {worst['time'][11:16]} UTC "
                        f"{worst['mw'][1]:.1f} MW expected, {worst['mw'][0]:.1f} MW in the bad case (P10).")
            else:
                text = f"{r['name']}: the risk of a fast fall is over."
            events.append({"site": r["name"], "state": r["state"], "text": text,
                           "delivered": notifier.send(sites[r["name"]].get("notify", ["log"]), text, {"site": r["name"], "state": r["state"], "issued": T.isoformat()})})
        state[r["name"]] = r["state"]
    p.parent.mkdir(parents=True, exist_ok=True)
    _write(p, json.dumps(state))
    return events


class Web:
    def __init__(self, sc):
        self.dir = sc.cfg.web_path
        (self.dir / "maps").mkdir(parents=True, exist_ok=True)
        from .web_assets import INDEX_HTML

        (self.dir / "index.html").write_text(INDEX_HTML)
        res = sc.cfg.ops.web_resolution
        ok = np.isfinite(sc.lon)
        w, e, s, n = sc.lon[ok].min(), sc.lon[ok].max(), sc.lat[ok].min(), sc.lat[ok].max()
        lons = np.arange(w + res / 2, e, res)
        # equal steps in the map's own projection (Web Mercator), so that the picture fits the map exactly
        merc = lambda a: np.log(np.tan(np.pi / 4 + np.radians(a) / 2))  # noqa: E731
        step = np.radians(res)
        ys = np.arange(merc(n) - step / 2, merc(s), -step)
        lats = np.degrees(2 * np.arctan(np.exp(ys)) - np.pi / 2)
        lo, la = np.meshgrid(lons, lats)
        x, y = sc.geos.lonlat_to_scan(lo, la)
        xs, yy = sc.ir.x.values, sc.ir.y.values
        c, r = np.round((x - xs[0]) / (xs[1] - xs[0])), np.round((y - yy[0]) / (yy[1] - yy[0]))
        self.ok = np.isfinite(c) & np.isfinite(r) & (c >= 0) & (r >= 0) & (c < len(xs)) & (r < len(yy))
        self.r, self.c = np.where(self.ok, r, 0).astype(int), np.where(self.ok, c, 0).astype(int)
        south = float(np.degrees(2 * np.arctan(np.exp(ys[-1] - step / 2)) - np.pi / 2))
        self.bounds = [[south, float(w)], [float(n), float(lons[-1] + res / 2)]]
        # values for a click on the map: 0.05 degrees, as sharp as the truth
        self.step = 0.05
        self.w0, self.n0 = float(w), float(n)
        glo, gla = np.meshgrid(np.arange(w + 0.025, e, 0.05), np.arange(n - 0.025, s, -0.05))
        gx, gy = sc.geos.lonlat_to_scan(glo, gla)
        gc, gr = np.round((gx - xs[0]) / (xs[1] - xs[0])), np.round((gy - yy[0]) / (yy[1] - yy[0]))
        self.gok = np.isfinite(gc) & np.isfinite(gr) & (gc >= 0) & (gr >= 0) & (gc < len(xs)) & (gr < len(yy))
        self.gr, self.gc = np.where(self.gok, gr, 0).astype(int), np.where(self.gok, gc, 0).astype(int)

    def values(self, layers, name):
        """Radiation in steps of 5 W/m2, one byte each (255 = none): time, then P10 / mean / P90 / clear sky, rows, columns."""
        a = np.stack([np.where(self.gok, x[self.gr, self.gc], np.nan) for x in layers])
        b = np.where(np.isfinite(a), np.clip(np.round(np.nan_to_num(a) / 5), 0, 254), 255).astype("uint8")
        f = self.dir / "maps" / name
        tmp = f.with_suffix(".tmp")
        tmp.write_bytes(b.tobytes())
        tmp.replace(f)
        return {"file": f"maps/{name}", "west": self.w0, "north": self.n0, "step": self.step, "rows": b.shape[1], "cols": b.shape[2]}

    def picture(self, a, name, vmax=1000.0, cmap="inferno"):
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        q = np.where(self.ok, a[self.r, self.c], np.nan)
        rgba = plt.get_cmap(cmap)(np.clip(np.nan_to_num(q) / vmax, 0, 1))
        rgba[..., 3] = np.where(np.isfinite(q), 0.72, 0)
        plt.imsave(self.dir / "maps" / name, rgba)
        return f"maps/{name}"


def publish(cfg: Config, cube, run_dir, slot: int, model="auto", notifier=None, progress=print) -> dict:
    """Forecast one scan and write everything: store, map, plants, alerts, latency log."""
    run = Path(run_dir)
    sc = load_scenes(cfg, cube, run)
    preds = load_predictors(cfg, run)
    calib = Calibration.load(run / "calibration.json")
    model = pick_model(preds, calib, model)
    if not sc.ready(slot):
        return {"status": "scans missing in the cube"}
    if sc.sun_up(sc.issue(slot)).mean() <= 0.5:
        return {"status": "sun too low"}
    f = forecast(sc, preds, calib, slot, model)
    Store(cfg.work / "predictions.zarr", (sc.h, sc.w), cfg.target.leads, sc.t0).put(slot, f)
    T, issued = sc.issue(slot), now_utc()
    rows = plants(sc, slot, f)
    for r in rows:
        s = next(x for x in cfg.sites.plants if x["name"] == r["name"])
        rr, cc = pixel(sc, s["lon"], s["lat"])
        r["clear_now"] = round(float(power_mw(float(sc.clear(T)[rr, cc]), T, s)[0]), 2)
    ev = alerts(cfg, rows, T, notifier or Notifier(cfg))
    web = Web(sc)
    tag = f"{T:%Y%m%d%H%M}"
    now_map = np.where(sc.sun_up(T), sc.kc_now(slot) * sc.clear(T), np.nan)
    frames = [{"lead": 0, "time": T.isoformat(), "png": web.picture(now_map, f"{tag}_000.png")}]
    frames += [{"lead": m, "time": (T + timedelta(minutes=m)).isoformat(), "png": web.picture(f["ghi"]["mean"][k], f"{tag}_{m:03d}.png")}
               for k, m in enumerate(cfg.target.leads)]
    clear_now = np.where(sc.sun_up(T), sc.clear(T), np.nan)
    layers = [now_map, now_map, now_map, clear_now]
    for k, m in enumerate(cfg.target.leads):
        lo, hi = f["ghi"]["q10"][k], f["ghi"]["q90"][k]
        layers += [lo, np.clip(f["ghi"]["mean"][k], lo, hi), hi, np.where(np.isfinite(lo), sc.clear(T + timedelta(minutes=m)), np.nan)]
    grid = web.values(layers, f"{tag}.bin")
    latency = round((issued - T).total_seconds() / 60, 1)
    _write(web.dir / "latest.json", json.dumps({"issued_from": T.isoformat(), "issued": issued.isoformat(timespec="seconds"), "model": model, "bounds": web.bounds,
                                                "frames": frames, "grid": grid, "plants": rows, "stale_minutes": cfg.ops.stale_minutes, "latency_min": latency}, indent=1))
    keep = {Path(x["png"]).name for x in frames} | {Path(grid["file"]).name}
    for old in (web.dir / "maps").iterdir():
        if old.name not in keep and time.time() - old.stat().st_mtime > 900:
            old.unlink(missing_ok=True)
    lp = cfg.work / "ops_log.csv"
    new = not lp.exists()
    with open(lp, "a", newline="") as fh:
        w = csv.writer(fh)
        if new:
            w.writerow(["scan_end", "issued", "latency_min", "model", "alerts"])
        w.writerow([T.isoformat(), issued.isoformat(timespec="seconds"), latency, model, len(ev)])
    if progress:
        progress(f"  forecast from {T:%Y-%m-%d %H:%M} UTC ({model}), {len(rows)} plants, {len(ev)} alerts")
    return {"status": "ok", "issued_from": T.isoformat(), "model": model, "plants": rows, "alerts": ev, "latency_min": latency}


def live(cfg: Config, run_dir, once=False, model="auto", progress=print, max_loops=None) -> dict:
    """Runs until Ctrl-C. A problem (server down, missing file) is reported and tried again in the next round."""
    from fcicube.cube import Cube

    from .truth import TruthStore, build, fetch

    stop = {"flag": False}
    for sig in (signal.SIGTERM, signal.SIGINT):
        try:
            signal.signal(sig, lambda *_: stop.update(flag=True))
        except ValueError:                  # not in the main thread (tests)
            pass
    last_verify, loops, status = 0.0, 0, {}
    from .web_assets import INDEX_HTML

    cfg.web_path.mkdir(parents=True, exist_ok=True)
    (cfg.web_path / "index.html").write_text(INDEX_HTML)            # the page opens at once, also at night
    dark = None                                                    # the newest scan without enough sun: not tried again
    scoring = cfg.ops.truth_source == "lsasaf" and bool(os.environ.get("LSASAF_USER") and os.environ.get("LSASAF_PASSWORD"))
    if progress and cfg.ops.truth_source == "lsasaf" and not scoring:
        progress("  live scoring is off (optional): set LSASAF_USER and LSASAF_PASSWORD to switch it on")
    while not stop["flag"]:
        loops += 1
        tick, errors, info = time.time(), [], "waiting for a new scan"
        try:
            cube = Cube.open(cfg.data.cube, cfg.data.storage_options or None)
            av = np.flatnonzero(cube.available())
            if av.size:
                slot = int(av[-1])
                T = cube.config.t0 + (slot + 1) * CYCLE
                age = (now_utc() - T).total_seconds() / 60
                sp = cfg.work / "predictions.zarr"
                done = sp.exists() and slot in Store(sp).slots()
                if cfg.ops.max_age_minutes and age > cfg.ops.max_age_minutes:
                    info = f"newest scan is {age:.0f} min old: no forecast"
                elif slot == dark:
                    info = "night: no forecast"
                elif not done:
                    r = publish(cfg, cube, run_dir, slot, model, progress=progress)
                    info = r["status"]
                    if info == "sun too low":
                        dark = slot
                        if progress:
                            progress(f"  {T:%Y-%m-%d %H:%M} UTC: sun too low, no forecast")
            if time.time() - last_verify >= cfg.ops.verify_every_minutes * 60 or once:
                last_verify = time.time()
                if scoring and (cfg.work / "predictions.zarr").exists():
                    today = now_utc().date()
                    b = cube.config.bbox
                    fetch(TruthStore(cfg.data.truth, cfg.truth.product), [today - timedelta(days=1), today], b, progress=None)
                    build(cfg, cube, start=today - timedelta(days=1), progress=None)
                    verify(cfg, cube, run_dir, progress=progress)
        except Exception as e:  # noqa: BLE001
            errors.append(str(e))
            log.exception("live round failed")
        status = {"checked": now_utc().isoformat(timespec="seconds"), "info": info, "errors": errors}
        cfg.work.mkdir(parents=True, exist_ok=True)
        _write(cfg.work / "live_status.json", json.dumps(status, indent=1))
        if progress and errors:
            progress(f"  {now_utc():%H:%M} problem: {errors[-1]}")
        if once or (max_loops and loops >= max_loops):
            break
        while not stop["flag"] and time.time() - tick < cfg.ops.interval_seconds:
            time.sleep(0.5)
    return status


def serve(folder: Path, port: int, host: str):
    from functools import partial
    from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer

    class H(SimpleHTTPRequestHandler):
        def end_headers(self):
            self.send_header("Cache-Control", "no-cache")
            super().end_headers()

        def log_message(self, *a):
            pass

    print(f"map: http://localhost:{port}/index.html  (Ctrl-C stops)")
    ThreadingHTTPServer((host, port), partial(H, directory=str(folder))).serve_forever()
