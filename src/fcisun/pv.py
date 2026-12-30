"""From radiation to the power of a PV plant (a simple, transparent estimate).

Radiation on a flat surface -> split into direct and diffuse (Erbs) -> radiation on the tilted panels
(Hay-Davies) -> cell temperature (+0.03 C per W/m2) -> DC power, times a performance ratio, limited to the
capacity. Real plants have shading, trackers, dirt and curtailment: fit ``performance_ratio`` to your own data.
"""

from __future__ import annotations

from datetime import datetime

import numpy as np


def power_mw(ghi, t: datetime, site: dict) -> np.ndarray:
    """MW for one or several radiation values (W/m2) at time t."""
    import pandas as pd
    import pvlib

    ghi = np.atleast_1d(np.asarray(ghi, float))
    pos = pvlib.solarposition.get_solarposition(pd.DatetimeIndex([t]), float(site["lat"]), float(site["lon"]))
    z, az = float(pos["apparent_zenith"].iloc[0]), float(pos["azimuth"].iloc[0])
    if z >= 88:
        return np.zeros_like(ghi)
    doy = t.timetuple().tm_yday
    d = pvlib.irradiance.erbs(ghi, z, doy)
    tilt, sa = float(site.get("tilt", 25)), float(site.get("azimuth", 180))
    poa = pvlib.irradiance.get_total_irradiance(tilt, sa, z, az, d["dni"], ghi, d["dhi"], dni_extra=pvlib.irradiance.get_extra_radiation(doy),
                                                model="haydavies")["poa_global"]
    poa = np.nan_to_num(np.asarray(poa, float))
    cell = float(site.get("temp_air", 20)) + 0.03 * poa
    cap = float(site["capacity_mw"])
    return np.clip(cap * poa / 1000 * (1 - 0.0037 * (cell - 25)) * float(site.get("performance_ratio", 0.85)), 0, cap)
