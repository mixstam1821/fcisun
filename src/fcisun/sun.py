"""Sun position, clear-sky radiation, and the time at which a satellite really saw the area.

The model does not predict W/m2 directly. It predicts the **clear-sky index**

    kc = radiation at the ground / radiation under a cloud-free sky

so that it learns the clouds and not the daily path of the sun. The clear-sky radiation comes from the
Ineichen-Perez model with the monthly Linke turbidity and altitude maps that ship with pvlib. Any error
of this model mostly cancels, because we divide by it for the target and multiply by it again at the end.
"""

from __future__ import annotations

from datetime import datetime, timedelta
from functools import lru_cache
from pathlib import Path

import numpy as np

KC_MAX = 1.25
DISC = 0.155617776          # half the angle of the full disc (rad), FCI and SEVIRI almost the same


def cos_sza(lon, lat, t: datetime):
    """cos(solar zenith angle), NOAA formulas (error about 0.1 degree)."""
    doy = t.timetuple().tm_yday
    hour = t.hour + t.minute / 60 + t.second / 3600
    g = 2 * np.pi / 365 * (doy - 1 + (hour - 12) / 24)
    decl = (0.006918 - 0.399912 * np.cos(g) + 0.070257 * np.sin(g) - 0.006758 * np.cos(2 * g) + 0.000907 * np.sin(2 * g)
            - 0.002697 * np.cos(3 * g) + 0.00148 * np.sin(3 * g))
    eqt = 229.18 * (0.000075 + 0.001868 * np.cos(g) - 0.032077 * np.sin(g) - 0.014615 * np.cos(2 * g) - 0.040849 * np.sin(2 * g))
    ha = np.radians((hour * 60 + eqt + 4 * np.asarray(lon)) / 4 - 180)
    la = np.radians(lat)
    return np.sin(la) * np.sin(decl) + np.cos(la) * np.cos(decl) * np.cos(ha)


@lru_cache(maxsize=1)
def _maps():
    import h5py
    import pvlib

    d = Path(pvlib.__file__).parent / "data"
    with h5py.File(d / "Altitude.h5") as f:
        alt = f["Altitude"][:].astype("float32") * 28.0 - 450.0      # pvlib's packing
        alt[alt > 6600] = 0.0                                        # code 255 = no data: the sea
    with h5py.File(d / "LinkeTurbidities.h5") as f:
        tl = f["LinkeTurbidity"][:]
    return alt, tl


class ClearSky:
    """Clear-sky global horizontal radiation (W/m2) on a grid of lon/lat points."""

    def __init__(self, lon, lat):
        self.lon, self.lat = np.asarray(lon, float), np.asarray(lat, float)
        from scipy.ndimage import map_coordinates

        lo, la = np.nan_to_num(self.lon), np.nan_to_num(self.lat)
        alt, tl = _maps()
        # position in the global maps (first cell centre at 90 N - half a cell, 180 W + half a cell); smooth
        # interpolation, because the maps are coarser than the pixels and their steps would show in kc
        at = [(90 - la) * alt.shape[0] / 180 - 0.5, (lo + 180) * alt.shape[1] / 360 - 0.5]
        r0, c0 = max(int(at[0].min()) - 2, 0), max(int(at[1].min()) - 2, 0)
        box = (slice(r0, int(at[0].max()) + 3), slice(c0, int(at[1].max()) + 3))
        pos = [at[0] - r0, at[1] - c0]
        get = lambda a: map_coordinates(a[box].astype("float64"), pos, order=1, mode="nearest")  # noqa: E731
        self.altitude = np.maximum(get(alt), 0.0)
        self.turbidity = np.stack([get(tl[..., m]) / 20.0 for m in range(12)], -1)   # (..., 12 months)
        self._cache: dict = {}

    def linke(self, t: datetime):
        """Turbidity between the two nearest mid-months."""
        x = (t.month - 1) + (t.day - 15) / 30.0
        m0 = int(np.floor(x))
        w = x - m0
        return (1 - w) * self.turbidity[..., m0 % 12] + w * self.turbidity[..., (m0 + 1) % 12]

    def __call__(self, t: datetime) -> np.ndarray:
        if t in self._cache:
            return self._cache[t]
        from pvlib.atmosphere import alt2pres, get_absolute_airmass, get_relative_airmass
        from pvlib.clearsky import ineichen

        z = np.degrees(np.arccos(np.clip(cos_sza(self.lon, self.lat, t), -1, 1)))
        am = get_absolute_airmass(get_relative_airmass(np.minimum(z, 89.9)), alt2pres(self.altitude))
        doy = t.timetuple().tm_yday
        extra = 1361.0 * (1 + 0.033 * np.cos(2 * np.pi * doy / 365))
        with np.errstate(divide="ignore", invalid="ignore"):
            ghi = np.asarray(ineichen(z, am, self.linke(t), self.altitude, extra)["ghi"], dtype="float32")
        ghi = np.where(np.isfinite(ghi) & np.isfinite(self.lon), np.maximum(ghi, 0), 0).astype("float32")
        if len(self._cache) > 64:
            self._cache.pop(next(iter(self._cache)))
        self._cache[t] = ghi
        return ghi


def scan_minutes(y_mean: float, duration: float) -> float:
    """Minutes after the start of a full-disc scan at which the area is seen. Both imagers scan from
    south to north; ``y_mean`` is the mean north-south scan angle of the area (rad)."""
    return float(np.clip((y_mean + DISC) / (2 * DISC), 0, 1)) * duration


def fci_obs(slot_time: datetime, y_mean: float) -> datetime:
    return slot_time + timedelta(minutes=scan_minutes(y_mean, 10.0))
