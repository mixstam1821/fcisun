from datetime import date, datetime, timedelta, timezone

import numpy as np
import pytest

from fcisun.config import TEMPLATE, Config
from fcisun.metrics import NB, Acc, best_ramp_threshold, bootstrap, ramp_scores, scores
from fcisun.pv import power_mw
from fcisun.sun import ClearSky, cos_sza, scan_minutes
from fcisun.truth import Regrid, TruthStore, daylight_slots, file_time, pick_days, read_flux


def test_template_is_valid():
    import tomllib

    c = Config.from_dict(tomllib.loads(TEMPLATE))
    assert c.target.leads[0] == 15 and c.split_of(datetime(2026, 9, 20, 10, tzinfo=timezone.utc)) == "test"
    assert "telegram_token" not in str(c.saved())


@pytest.mark.parametrize("bad", [
    {"target": {"leads": [10, 60]}}, {"target": {"leads": [60, 30]}}, {"features": {"lags": [10, 20]}}, {"features": {"flow_lag": 20}},
    {"split": {"train": [["2026-06-01", "2026-06-10"]], "test": [["2026-06-11", "2026-06-12"]]}}, {"nope": {}}, {"model": {"nope": 1}}])
def test_bad_config(bad):
    with pytest.raises(ValueError):
        Config.from_dict(bad)


def test_clear_sky_matches_pvlib():
    import pandas as pd
    import pvlib

    for lon, lat in ((23.72, 37.97), (10.0, 51.0)):
        cs = ClearSky(np.array([[lon]]), np.array([[lat]]))
        loc = pvlib.location.Location(lat, lon, altitude=float(cs.altitude[0, 0]))
        for t in (datetime(2026, 6, 21, 9, tzinfo=timezone.utc), datetime(2026, 12, 20, 10, tzinfo=timezone.utc)):
            ref = float(loc.get_clearsky(pd.DatetimeIndex([t]))["ghi"].iloc[0])
            assert float(cs(t)[0, 0]) == pytest.approx(ref, rel=0.05)
        assert float(cs(datetime(2026, 6, 21, 23, tzinfo=timezone.utc))[0, 0]) == 0


def test_altitude_map_sea_is_zero():
    """In pvlib's map the code 255 means sea, not 6690 m."""
    lo, la = np.meshgrid(np.linspace(19, 30, 120), np.linspace(34, 42, 90))
    a = ClearSky(lo, la).altitude
    assert 1200 < a.max() < 3000 and a.min() == 0 and (a == 0).mean() > 0.3


def test_scan_time():
    assert scan_minutes(0.0, 10) == pytest.approx(5)
    assert 7.5 < scan_minutes(0.105, 10) < 9          # Greece: late in a south-to-north scan


def test_truth_file_roundtrip(tmp_path):
    from fcisun.synthetic import _write_truth

    lat, lon = np.arange(42, 34, -0.05), np.arange(19, 30, 0.05)
    g = np.full((len(lat), len(lon)), 500.0)
    g[lat > 41] = np.nan
    f = tmp_path / "NETCDF4_LSASAF_MSG_MDSSFTD_MSG-Disk_202606011015.nc"
    _write_truth(f, datetime(2026, 6, 1), lat, lon, g)
    assert file_time(f.name) == datetime(2026, 6, 1, 10, 15, tzinfo=timezone.utc)
    assert file_time("LSA-SAF_MTG_MTDSSFTD_MTG-FD_202612240010.nc").minute == 10
    r = read_flux(f, (20, 36, 24, 41.5))
    assert r["lat"][0] > r["lat"][-1] and np.nanmax(np.abs(r["ghi"] - 500)) < 0.1 and np.isnan(r["ghi"][0]).all()
    st = TruthStore(tmp_path / "t", "msg")
    st.add(date(2026, 6, 1), r["lat"], r["lon"], {615: r["ghi"]})
    st.add(date(2026, 6, 1), r["lat"], r["lon"], {630: r["ghi"] / 2})
    z = st.load(date(2026, 6, 1))
    assert sorted(z["slots"]) == [615, 630] and np.nanmax(z["slots"][630]) == 250 and np.isnan(z["slots"][615][0]).all()
    with pytest.raises(ValueError):
        st.add(date(2026, 6, 1), r["lat"][:-1], r["lon"], {645: r["ghi"][:-1]})


def test_unknown_format_gives_a_clear_error(tmp_path):
    import xarray as xr

    f = tmp_path / "x_202612240010.nc"
    xr.Dataset({"DSSF_TOT": (("y", "x"), np.zeros((4, 4)))}).to_netcdf(f, engine="h5netcdf")
    with pytest.raises(ValueError, match="inspect-truth"):
        read_flux(f, (20, 36, 24, 41))


def test_regrid_position_and_gaps():
    lat, lon = np.arange(42, 34, -0.05), np.arange(19, 30, 0.05)
    LO, LA = np.meshgrid(lon, lat)
    plat, plon = np.array([[38.013, 41.9]]), np.array([[23.337, 50.0]])
    rg = Regrid(lat, lon, plat, plon)
    assert rg(LO)[0, 0] == pytest.approx(23.337, abs=1e-4) and rg(LA)[0, 0] == pytest.approx(38.013, abs=1e-4)
    assert np.isnan(rg(LO)[0, 1])
    assert np.isnan(rg(np.full_like(LO, np.nan))[0, 0])


def test_daylight_slots_and_pick():
    s = daylight_slots(date(2026, 6, 21), "msg", (19, 34, 30, 42))
    assert s[0].hour <= 4 and s[-1].hour >= 16 and all(t.minute % 15 == 0 for t in s) and len(s) < 70
    import pandas as pd

    df = pd.DataFrame({"day": [f"2026-0{m}-{d:02d}" for m in (4, 5, 6) for d in range(1, 21)], "type": ["broken", "clear", "overcast", "broken"] * 15})
    p = pick_days(df, 20)
    assert len(p) == len(set(p)) == 20 and len({x[:7] for x in p}) == 3


def test_metrics_by_hand():
    a = Acc(1)
    y = np.array([[0.5, np.nan, 1.0]])
    f = {"mean": np.array([[0.6, 0.0, 0.8]]), "q10": np.array([[0.4, 0, 0.7]]), "q50": np.array([[0.5, 0, 0.9]]), "q90": np.array([[0.7, 0, 0.95]])}
    a.add("d", 0, f, y, np.full((1, 3), 1000.0), np.array([[True, True, False]]))
    s = scores(a.days["d"])
    assert s["n"].tolist() == [[2, 1]]
    assert s["rmse"][0, 0] == pytest.approx(np.sqrt((100**2 + 200**2) / 2)) and s["rmse"][0, 1] == pytest.approx(100)
    assert s["mae"][0, 0] == pytest.approx(50) and s["bias"][0, 0] == pytest.approx(-50) and s["coverage"][0].tolist() == [0.5, 1.0]


def test_ramp_threshold_and_bootstrap():
    r = np.zeros((2, NB))
    r[0, 150:160] = 10                      # events: predicted fall 0.5 .. 0.6
    r[1, 100:110] = 1000
    t = best_ramp_threshold(r)
    assert 0.08 < t <= 0.51 and float(ramp_scores(r, t)["csi"]) == 1.0
    a = Acc(1)
    for d in range(5):
        a.add(f"d{d}", 0, {k: np.full((2, 2), 0.5 + d / 20) for k in ("mean", "q10", "q50", "q90")}, np.full((2, 2), 0.5), np.full((2, 2), 1000.0), np.ones((2, 2), bool))
    b = bootstrap({"m": a}, 200)["m"]["rmse"][:, 0, 0]
    assert b.min() >= 0 and b.max() <= 200.01 and b.std() > 5


def test_pv_power():
    s = {"lat": 38, "lon": 23.7, "capacity_mw": 10, "tilt": 25, "azimuth": 180}
    noon = datetime(2026, 6, 21, 10, 30, tzinfo=timezone.utc)
    p = power_mw([0, 200, 900], noon, s)
    assert p[0] == 0 and 0 < p[1] < p[2] <= 10 and p[2] > 6
    assert power_mw([900], noon - timedelta(hours=11), s)[0] == 0


def test_cos_sza_noon():
    assert cos_sza(0.0, 23.44, datetime(2026, 6, 21, 12, 2, tzinfo=timezone.utc)) == pytest.approx(1, abs=1e-3)
