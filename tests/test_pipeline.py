import json
import zipfile
from datetime import date, timedelta

import numpy as np
import pytest
from conftest import make_cfg

from fcisun.sun import scan_minutes
from fcisun.truth import Truth


def noon_slot(sc, day=8, hour=10):
    return sc.slot(sc.t0 + timedelta(days=day, hours=hour))


# ------------------------------------------------------------------ time: the rules that prevent leakage
def test_target_is_the_future_and_interpolated(world):
    sc, tr = world["sc"], world["sc"].truth
    i = noon_slot(sc)
    t = sc.issue(i) + timedelta(minutes=60)
    k = int(np.floor(((t - tr.t0).total_seconds() / 60 - tr.obs) / tr.step))
    first = tr.t0 + timedelta(minutes=k * tr.step + tr.obs)
    assert sc.issue(i) == sc.time(i) + timedelta(minutes=10)
    assert first <= t < first + timedelta(minutes=tr.step)
    # even for the shortest lead, no truth from before the image was taken
    t15 = sc.issue(i) + timedelta(minutes=15) - timedelta(minutes=tr.step)
    assert t15 >= sc.seen(i)
    a, b = tr._get(k), tr._get(k + 1)
    w = (t - first).total_seconds() / 60 / tr.step
    y = sc.target(i, 1)
    ok = np.isfinite(y)
    assert np.allclose(y[ok], ((1 - w) * a + w * b)[ok], atol=1e-5)


def test_inputs_do_not_change_with_later_scans(world, tmp_path):
    """Destroy every scan after T in a copy of the cube: the inputs must stay bit for bit the same."""
    import shutil

    from fcicube.cube import Cube

    from fcisun.scenes import load_scenes

    sc = world["sc"]
    i = noon_slot(sc)
    x = sc.inputs(i)
    shutil.copytree(world["cfg"].data.cube, tmp_path / "c.zarr")
    c = Cube.open(str(tmp_path / "c.zarr"), mode="r+")
    for ch in ("ir_105", "wv_63"):
        a = c.root["2km"][ch]
        a[i + 1:i + 4] = 100
    c.root["1km"]["vis_06"][i + 1:i + 4] = 4000
    cfg = world["cfg"].copy()
    s2 = load_scenes(cfg, Cube.open(str(tmp_path / "c.zarr")), world["run"])
    assert np.array_equal(x, s2.inputs(i))
    assert not np.array_equal(sc.scan(i + 1), s2.scan(i + 1))


def test_missing_truth_is_unknown(world):
    sc, tr = world["sc"], world["sc"].truth
    i = noon_slot(sc)
    t = sc.issue(i) + timedelta(minutes=60)
    k = int(np.floor(((t - tr.t0).total_seconds() / 60 - tr.obs) / tr.step))
    old = tr.ok[k]
    tr.ok[k] = 0
    try:
        assert sc.target(i, 1) is None
    finally:
        tr.ok[k] = old
    assert np.isnan(sc.target(i, 1)).any()          # the sea of the synthetic world


def test_zero_on_land_is_a_thick_cloud_and_zero_on_sea_is_unknown(world, tmp_path):
    from fcisun.truth import TruthStore, build

    src = TruthStore(world["cfg"].data.truth, "msg")
    d = date(2026, 6, 9)
    z = src.load(d)
    land = src.land()
    assert 0.1 < land.mean() < 0.9
    st = TruthStore(tmp_path / "t", "msg")
    st.add(d, z["lat"], z["lon"], {m: np.where(land, np.nan_to_num(g), 0.0) for m, g in z["slots"].items() if m != 600})     # the sea is written as 0
    st.add(d, z["lat"], z["lon"], {600: np.zeros_like(z["slots"][600])})                                                      # 10:00: black everywhere
    assert np.array_equal(st.land(), land)
    cfg = world["cfg"].copy()
    cfg.data.truth, cfg.data.work = str(tmp_path / "t"), str(tmp_path / "w")
    r = build(cfg, world["cube"], progress=None)
    assert r["very_dark_percent"] > 0
    tr = Truth(Truth.path_of(cfg))
    k = 8 * 96 + 40
    a, ref = tr._get(k), world["sc"].truth._get(k + 1)
    assert np.isfinite(a).sum() > 1000 and np.nanmax(a) == 0
    assert np.isnan(a[np.isnan(ref)]).mean() > 0.95


def test_check_finds_a_wrong_time(world, tmp_path):
    from fcisun.checks import check
    from fcisun.truth import build

    r = check(world["cfg"], world["cube"], out=tmp_path / "c.png", progress=None)
    assert r["ok"] and abs(r["best_minutes"]) <= 5
    right = scan_minutes(world["sc"].y_mean, 12.5)
    cfg = world["cfg"].copy()
    cfg.data.work = str(tmp_path / "work")
    cfg.truth.observation_minutes = right + 15
    build(cfg, world["cube"], progress=None)
    r = check(cfg, world["cube"], out=tmp_path / "c2.png", progress=None)
    assert not r["ok"] and 10 <= r["best_minutes"] <= 20
    assert abs((cfg.truth.observation_minutes - r["best_minutes"]) - right) <= 5          # the advice it prints


# ------------------------------------------------------------------ methods
def test_advection_moves_clouds_the_right_way(world):
    from fcisun.scenes import Scenes

    sc = Scenes(world["cfg"], world["cube"])
    yy, xx = np.mgrid[0:sc.h, 0:sc.w]
    blob = lambda c, r: 1 - 0.8 * np.exp(-((xx - c) ** 2 + (yy - r) ** 2) / 50.0)  # noqa: E731
    v = 3 / 10                                       # 3 px east per 10 min, 1 px south
    i = noon_slot(sc)
    base = sc.seen(i)
    sc.kc_now = lambda j: blob(25 + v * (sc.seen(j) - base).total_seconds() / 60, 30 + v / 3 * (sc.seen(j) - base).total_seconds() / 60).astype("float32")
    f = sc.advect(i)[1]                              # +60 min
    r, c = np.unravel_index(np.argmin(f), f.shape)
    m = 60 + (sc.issue(i) - base).total_seconds() / 60
    assert abs(c - (25 + v * m)) <= 4 and abs(r - (30 + v / 3 * m)) <= 3


def test_untrained_network_equals_cloud_motion_and_quantiles_are_ordered():
    import torch

    from fcisun.model import UNet, loss_fn

    m = UNet(12, 3, base=8, depth=2).eval()
    x = torch.rand(2, 12, 30, 41)
    o = m.full(x)
    assert o.shape == (2, 3, 4, 30, 41) and torch.allclose(o[:, :, 0], x[:, -3:], atol=1e-5)
    assert (o[:, :, 1] < o[:, :, 2]).all() and (o[:, :, 2] < o[:, :, 3]).all()
    y = x[:, -3:].clone()
    y[:, 0] = float("nan")
    loss = loss_fn(o, y)
    assert torch.isfinite(loss) and torch.isfinite(loss_fn(o, torch.full_like(y, float("nan"))))


def test_kc_now_and_order_of_methods(world):
    b = json.loads((world["run"] / "baselines.json").read_text())
    assert b["kc_now_val_corr"] > 0.85
    from fcisun.evaluate import evaluate

    r = evaluate(world["cfg"], world["cube"], world["run"], "test", progress=None)
    s = r["scores"]["exposed"]
    assert s["cmv"]["rmse"][1] < s["persistence"]["rmse"][1]            # the clouds of this world move
    assert set(r["models"]) == {"persistence", "cmv", "lightgbm", "unet"}
    assert (world["run"] / "eval_test" / "report.md").exists()


def test_calibration_covers_validation(world):
    from fcisun.evaluate import evaluate

    r = evaluate(world["cfg"], world["cube"], world["run"], "val", progress=None)
    for m in r["models"]:
        assert all(0.7 < c < 0.9 for c in r["scores"]["all"][m]["coverage"]), m


def test_auto_takes_the_best_model_on_validation():
    from fcisun.evaluate import Calibration
    from fcisun.predict import pick_model

    d = {"unet": {"val_rmse_kc": 0.2}, "lightgbm": {"val_rmse_kc": 0.1}, "cmv": {"val_rmse_kc": 0.05}}
    assert pick_model(d, Calibration(d)) == "lightgbm"
    d["unet"]["val_rmse_kc"] = 0.09
    assert pick_model(d, Calibration(d)) == "unet"
    with pytest.raises(ValueError):
        pick_model(d, Calibration(d), "nope")


def test_gonogo(world):
    from fcisun.evaluate import gonogo

    v = gonogo(world["cfg"], world["cube"], world["root"] / "gn", progress=None)
    assert v["verdict"] in ("GO", "UNSURE", "STOP") and v["lead"] == 60 and v["days"] == 2


def test_verdict_rules():
    from fcisun.config import Config
    from fcisun.evaluate import verdict

    def res(gain, lo, hi):
        g = {"rmse_pct": [0, 0, gain, 0, 0, 0], "ci": [[0, 0]] * 2 + [[lo, hi]] + [[0, 0]] * 3}
        return {"best_simple": {"exposed": ["cmv"] * 6}, "gain": {"exposed": {"lightgbm": {"cmv": g}}}, "days": 8}

    c = Config()
    assert verdict(c, res(15, 8, 20))["verdict"] == "GO"
    assert verdict(c, res(15, -2, 30))["verdict"] == "UNSURE"
    assert verdict(c, res(6, 3, 9))["verdict"] == "UNSURE"
    assert verdict(c, res(2, -3, 6))["verdict"] == "STOP"
    assert verdict(c, res(-5, -9, -1))["verdict"] == "STOP"


# ------------------------------------------------------------------ use
def test_predict_publish_verify(world):
    import rasterio.warp

    from fcisun.ops import publish
    from fcisun.predict import Store, predict, verify

    cfg, cube, run, sc = world["cfg"], world["cube"], world["run"], world["sc"]
    t = sc.time(noon_slot(sc, hour=8))
    r = predict(cfg, cube, run, [t, t + timedelta(hours=14)], cog=True, progress=None)
    assert [x["status"] for x in r][0] == "ok" and r[1]["status"] != "ok"
    with rasterio.open(r[0]["tif"]) as f:
        assert f.count == 3 and 0 < np.nanmax(f.read(1)) < 1200
        lon, lat = rasterio.warp.transform(f.crs, "EPSG:4326", *[[v] for v in f.xy(20, 30)])
    assert lon[0] == pytest.approx(sc.lon[20, 30], abs=0.01) and lat[0] == pytest.approx(sc.lat[20, 30], abs=0.01)
    g = Store(cfg.work / "predictions.zarr").get(r[0]["slot"])
    assert (g["q10"] <= g["q90"]).all()
    p = publish(cfg, cube, run, noon_slot(sc, hour=9), progress=None)
    assert p["status"] == "ok" and len(p["plants"]) == 1
    fc = p["plants"][0]["forecast"][0]
    assert 0 <= fc["mw"][0] <= fc["mw"][1] <= fc["mw"][2] <= 10
    j = json.loads((cfg.web_path / "latest.json").read_text())
    assert len(j["frames"]) == 4 and all((cfg.web_path / f["png"]).exists() for f in j["frames"])
    # the values behind a click on the map are the same as those of the plant
    g, pl = j["grid"], p["plants"][0]
    v = np.fromfile(cfg.web_path / g["file"], "uint8").reshape(len(j["frames"]), 4, g["rows"], g["cols"]).astype(float) * 5
    r, c = int((g["north"] - pl["lat"]) / g["step"]), int((pl["lon"] - g["west"]) / g["step"])
    near = v[2, :3, r - 1:r + 2, c - 1:c + 2]
    want = pl["forecast"][1]["ghi"]
    assert all(near[k].min() - 5 <= want[k] <= near[k].max() + 5 for k in range(3))
    assert (v[:, 0] <= v[:, 1]).all() and (v[:, 1] <= v[:, 2]).all()
    v = verify(cfg, cube, run, progress=None)
    assert v["verified"] == 2 and set(v["models"]) == {"forecast", "persistence", "cmv"}


def test_alert_once_and_not_in_the_evening(world, tmp_path):
    from fcisun.ops import Notifier, alerts

    cfg = world["cfg"].copy()
    cfg.data.work = str(tmp_path)
    T = world["sc"].issue(noon_slot(world["sc"]))
    n = Notifier(cfg)

    def row(now, clear_now, p10, clear):
        return {"name": "A", "capacity_mw": 10.0, "mw_now": now, "clear_now": clear_now,
                "forecast": [{"lead": 60, "time": T.isoformat(), "mw": [p10, p10 + 1, p10 + 2], "clear_mw": clear}]}

    assert alerts(cfg, [row(8, 8, 7.8, 8)], T, n) == []
    assert [e["state"] for e in alerts(cfg, [row(8, 8, 3, 8)], T, n)] == ["risk"]
    assert alerts(cfg, [row(8, 8, 3, 8)], T, n) == []                         # still at risk: no second message
    assert [e["state"] for e in alerts(cfg, [row(8, 8, 7.8, 8)], T, n)] == ["ok"]
    assert alerts(cfg, [row(4, 4, 2.0, 2.1)], T, n) == []                     # the sun goes down: not a ramp
    assert alerts(cfg, [row(1.3, 7.7, 0.2, 7.5)], T, n) == []                   # already under a storm: nothing left to lose
    assert len((tmp_path / "alerts.log").read_text().splitlines()) == 2


def test_live_once_and_errors_do_not_stop_it(world, tmp_path):
    from fcisun.ops import live

    st = live(world["cfg"], world["run"], once=True, progress=None)
    assert st["errors"] == []
    # evening: the page exists, there is no forecast, and the same dark scan is computed only once
    import fcisun.ops as ops

    night = world["cfg"].copy()
    night.data.work, night.target.min_cos_sza = str(tmp_path / "n"), 0.99
    import shutil

    (tmp_path / "n").mkdir()
    shutil.copy(world["cfg"].work / "background.npz", tmp_path / "n" / "background.npz")
    calls, real = [], ops.publish
    ops.publish = lambda *a, **k: calls.append(1) or real(*a, **k)
    night.ops.interval_seconds = 0
    try:
        st = live(night, world["run"], progress=None, max_loops=3)
    finally:
        ops.publish = real
    assert st["info"].startswith("night") and len(calls) == 1 and (night.web_path / "index.html").exists() and not (night.web_path / "latest.json").exists()
    cfg = world["cfg"].copy()
    cfg.data.cube = str(tmp_path / "missing.zarr")
    cfg.data.work = str(tmp_path / "w")
    assert live(cfg, world["run"], once=True, progress=None)["errors"]


def test_station(world, tmp_path):
    import pandas as pd

    from fcisun.predict import pixel, station

    sc = world["sc"]
    land = np.argwhere(np.isfinite(sc.target(noon_slot(sc), 1)))
    r, c = land[len(land) // 2]
    lon, lat = float(sc.lon[r, c]), float(sc.lat[r, c])
    assert pixel(sc, lon, lat) == (r, c)
    t = pd.date_range("2026-06-09T06:00Z", "2026-06-09T16:00Z", freq="1min")
    truth = [sc.truth.at(x.to_pydatetime()) for x in t]
    g = [np.nan if y is None else y[r, c] * sc.clear(x.to_pydatetime())[r, c] for x, y in zip(t, truth)]
    pd.DataFrame({"time": t, "ghi": g}).dropna().to_csv(tmp_path / "s.csv", index=False)
    o = station(world["cfg"], world["cube"], world["run"], tmp_path / "s.csv", lon, lat, "test", progress=None)
    assert o[60]["satellite"] < 25 < o[60]["persistence"]


def test_finetune_never_worse_and_other_area(world, tmp_path):
    """Transfer: the trained run is used with another work folder; fine-tuning starts from it."""
    import shutil

    from fcisun.cli import main
    from fcisun.evaluate import evaluate
    from fcisun.train import train

    cfg = world["cfg"].copy()
    cfg.data.work = str(tmp_path / "work2")
    (tmp_path / "work2").mkdir()
    shutil.copytree(Truth.path_of(world["cfg"]), Truth.path_of(cfg))
    from fcisun.scenes import Scenes, background_path, make_background

    sc = Scenes(cfg, world["cube"])
    bg, n, nd = make_background(sc, [int(i) for i in np.flatnonzero(sc.avail)])
    np.savez_compressed(background_path(cfg), background=bg)
    r = evaluate(cfg, world["cube"], world["run"], "all", out=tmp_path / "zero", progress=None)
    assert r["days"] == 9
    cfg.data.work = world["cfg"].data.work
    i = train(cfg, tmp_path / "ft", init=world["run"] / "best.pt", progress=None)
    assert i["init"] and (tmp_path / "ft" / "best.pt").exists()
    assert main(["evaluate", "-c", "nope.toml"]) == 1


# ------------------------------------------------------------------ download (a fake server)
class FakeServer:
    def __init__(self, folder):
        self.files = {p.name: p for p in folder.glob("*.nc")}
        self.calls, self.flaky = 0, True

    def get(self, url, timeout, stream):
        import requests

        self.calls += 1
        name = url.rsplit("/", 1)[1]

        class R:
            status_code = 200 if name in self.files else 404

            def __enter__(s):
                return s

            def __exit__(s, *a):
                pass

            def raise_for_status(s):
                if s.status_code >= 500:
                    raise requests.HTTPError("502 Bad Gateway")

            def iter_content(s, n):
                yield self.files[name].read_bytes()

        r = R()
        if self.flaky:                               # the first answer is an error, as on a bad day
            self.flaky = False
            r.status_code = 502
        return r


def test_fetch_retries_and_resumes(world, tmp_path, monkeypatch):
    from fcisun import truth

    monkeypatch.setattr(truth.time, "sleep", lambda s: None)
    srv = FakeServer(world["root"] / "world" / "lsasaf")
    st = truth.TruthStore(tmp_path, "msg")
    d = [date(2026, 6, 1)]
    r = truth.fetch(st, d, world["cube"].config.bbox, parallel=2, session=srv, progress=None)
    assert r["files"] > 20 and r["failed"] == 0 and r["not_on_server"] > 0
    n = srv.calls
    r2 = truth.fetch(st, d, world["cube"].config.bbox, session=srv, progress=None)
    assert r2["files"] == 0 and srv.calls - n == r2["not_on_server"]          # only asks for what is missing
    a, b = st.load(d[0])["slots"], truth.TruthStore(world["cfg"].data.truth, "msg").load(d[0])["slots"]
    assert a.keys() == b.keys() and np.allclose(a[600], b[600], equal_nan=True)


def test_wrong_password_stops_at_once(tmp_path):
    from fcisun.truth import download

    class S:
        def get(self, *a, **k):
            class R:
                status_code = 401
                __enter__ = lambda s: s  # noqa: E731
                __exit__ = lambda s, *a: None  # noqa: E731
            return R()

    with pytest.raises(PermissionError):
        download(S(), "u", tmp_path / "x")


def test_cli_and_pack(world, tmp_path, capsys, monkeypatch):
    from fcisun.cli import main

    monkeypatch.chdir(tmp_path)
    assert main(["init-config"]) == 0 and main(["init-config"]) == 1
    cfg = world["cfg"].to_dict()
    lines = []
    for sec, v in cfg.items():
        lines.append(f"[{sec}]")
        lines += [f"{k} = {json.dumps(x)}" for k, x in v.items() if not isinstance(x, dict) and k != "plants"]
    (tmp_path / "e.toml").write_text("\n".join(lines))
    assert main(["status", "-c", "e.toml"]) == 0 and "[x] U-Net" in capsys.readouterr().out
    assert main(["pack", "model", "-c", "e.toml", "--out", "m.zip"]) == 0
    assert "work/runs/main/best.pt" in zipfile.ZipFile("m.zip").namelist() and "work/background.npz" in zipfile.ZipFile("m.zip").namelist()
    assert main(["pack", "patches", "-c", "e.toml", "--out", "p.zip"]) == 0
    assert "work/patches/stats.json" in zipfile.ZipFile("p.zip").namelist()
    assert main(["predict", "-c", "e.toml", "--time", "2026-06-09T09:00Z", "--no-png", "--model", "lightgbm"]) == 0
    assert make_cfg(tmp_path).target.leads == [15, 60, 120]
