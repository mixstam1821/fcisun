"""Experiment configuration (one TOML file per experiment).

Everything that decides what the model sees and what it must predict is here. It is saved in every
checkpoint, so you can always trace how a model was trained. All times are UTC.
"""

from __future__ import annotations

import copy
import os
import re
import tomllib
from dataclasses import asdict, dataclass, field
from datetime import date, datetime, timedelta, timezone
from pathlib import Path


@dataclass
class DataCfg:
    cube: str = "data/greece.zarr"      # fcicube cube (FCI L1c)
    truth: str = "data/truth"           # LSA SAF solar flux, one small file per day (fcisun fetch-truth)
    work: str = "work"                  # labels, patches, runs, forecasts
    storage_options: dict = field(default_factory=dict)


@dataclass
class TruthCfg:
    product: str = "msg"                # "msg" = MDSSFTD (2004-now, 15 min), "mtg" = MTDSSFTD (from 2026-12-16, 10 min)
    observation_minutes: float = -1.0   # minutes from the file time to the moment the area was scanned (-1: from the scan geometry)


@dataclass
class TargetCfg:
    leads: list = field(default_factory=lambda: [15, 30, 60, 90, 120, 180])   # minutes after T (T = end of the FCI scan)
    min_cos_sza: float = 0.15           # use a pixel only when the sun is higher than this, at T and at T + lead (0.15 = 8.6 deg)


@dataclass
class FeatureCfg:
    bt: list = field(default_factory=lambda: ["wv_63", "ir_87", "ir_105", "ir_123"])  # brightness temperatures (K)
    solar: list = field(default_factory=lambda: ["vis_06", "nir_16"])                 # reflectance / cos(sza), 1 km -> 2 km
    lags: list = field(default_factory=lambda: [0, 10, 30, 60])                       # scans used, minutes before T
    flow_lag: int = 30                  # cloud motion is measured between the scans T - flow_lag and T


@dataclass
class SplitCfg:
    train: list = field(default_factory=list)    # [[first_day, last_day], ...] inclusive, UTC days
    val: list = field(default_factory=list)
    test: list = field(default_factory=list)
    buffer_days: int = 1                         # empty days between periods of different splits


@dataclass
class SampleCfg:
    patch: int = 128
    stride_minutes: int = 20
    per_scene: int = 4                  # training patches per scene
    clear_keep: float = 0.15            # chance to keep a patch with almost no cloud (they are easy and very common)
    max_patches: int = 20000
    seed: int = 0


@dataclass
class ModelCfg:
    base: int = 32
    depth: int = 4
    dropout: float = 0.1


@dataclass
class TrainCfg:
    epochs: int = 30
    batch: int = 16
    lr: float = 1e-3
    weight_decay: float = 1e-4
    warmup_epochs: int = 1
    patience: int = 6
    augment: bool = True
    workers: int = 2
    seed: int = 42
    device: str = "auto"                # auto | cuda | mps | cpu


@dataclass
class EvalCfg:
    stride_minutes: int = 20
    bootstrap: int = 1000               # resamples of whole days, for 95 % intervals
    margin_px: int = 8
    exposed_radius_px: int = 20         # "cloud-exposed" pixel: a cloud within this distance at T
    exposed_kc: float = 0.8             # ... where cloud means estimated kc below this
    ramp_drop: float = 0.3              # a "ramp" = kc falls by at least this much ...
    ramp_lead: int = 60                 # ... in this many minutes
    gonogo_gain: float = 10.0           # LightGBM must cut the RMSE by this % against the best simple baseline


@dataclass
class OpsCfg:
    interval_seconds: int = 60
    max_age_minutes: float = 60.0       # never forecast from older scans (0: no limit)
    stale_minutes: float = 25.0
    verify_every_minutes: int = 60
    truth_source: str = "lsasaf"        # "lsasaf" (download) or "" (no live verification)
    web_dir: str = ""                   # default: <work>/web
    web_resolution: float = 0.02        # degrees


@dataclass
class SitesCfg:
    plants: list = field(default_factory=list)  # [{name, lon, lat, capacity_mw, tilt, azimuth, notify, ...}]
    alert_drop: float = 0.3             # alert when the plant may lose this fraction of its current power within the hour
    webhook_url: str = ""
    telegram_token: str = ""
    telegram_chat_id: str = ""


@dataclass
class Config:
    data: DataCfg = field(default_factory=DataCfg)
    truth: TruthCfg = field(default_factory=TruthCfg)
    target: TargetCfg = field(default_factory=TargetCfg)
    features: FeatureCfg = field(default_factory=FeatureCfg)
    split: SplitCfg = field(default_factory=SplitCfg)
    sample: SampleCfg = field(default_factory=SampleCfg)
    model: ModelCfg = field(default_factory=ModelCfg)
    train: TrainCfg = field(default_factory=TrainCfg)
    eval: EvalCfg = field(default_factory=EvalCfg)
    ops: OpsCfg = field(default_factory=OpsCfg)
    sites: SitesCfg = field(default_factory=SitesCfg)

    @property
    def work(self) -> Path:
        return Path(self.data.work)

    @property
    def web_path(self) -> Path:
        return Path(self.ops.web_dir) if self.ops.web_dir else self.work / "web"

    @property
    def patches_path(self) -> Path:
        return self.work / "patches"

    def to_dict(self) -> dict:
        return asdict(self)

    def saved(self) -> dict:
        """The configuration without the alert secrets: this is what goes into checkpoints."""
        d = asdict(self)
        d.pop("sites")
        d["data"].pop("storage_options")
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "Config":
        c = cls()
        for sec, val in (d or {}).items():
            if not hasattr(c, sec) or not isinstance(val, dict):
                raise ValueError(f"unknown config section [{sec}]")
            obj = getattr(c, sec)
            for k, v in val.items():
                if not hasattr(obj, k):
                    raise ValueError(f"unknown config key [{sec}] {k}")
                setattr(obj, k, v)
        c.validate()
        return c

    @classmethod
    def load(cls, path: str | Path) -> "Config":
        text = re.sub(r"\$\{(\w+)\}", lambda m: os.environ.get(m.group(1), ""), Path(path).read_text())
        return cls.from_dict(tomllib.loads(text))

    def copy(self) -> "Config":
        return copy.deepcopy(self)

    def validate(self) -> None:
        t, f = self.target, self.features
        if self.truth.product not in ("msg", "mtg"):
            raise ValueError('truth.product must be "msg" or "mtg"')
        if not t.leads or sorted(set(t.leads)) != list(t.leads) or min(t.leads) < 15:
            raise ValueError("target.leads must be increasing and start at 15 minutes or more")
        if self.eval.ramp_lead not in t.leads:
            raise ValueError("eval.ramp_lead must be one of target.leads")
        if f.lags[:1] != [0] or any(x % 10 for x in f.lags) or sorted(set(f.lags)) != list(f.lags):
            raise ValueError("features.lags must start at 0 and increase in steps of 10 minutes")
        if f.flow_lag not in f.lags or f.flow_lag == 0:
            raise ValueError("features.flow_lag must be one of features.lags (not 0)")
        for c in ("ir_105", "ir_123"):
            if c not in f.bt:
                raise ValueError(f"features.bt needs {c}")
        if "vis_06" not in f.solar:
            raise ValueError("features.solar needs vis_06 (it shows how thick the clouds are)")
        if self.sample.patch % (2 ** self.model.depth):
            raise ValueError(f"sample.patch must be a multiple of {2 ** self.model.depth}")
        per = {s: parse_periods(getattr(self.split, s)) for s in ("train", "val", "test")}
        names = [s for s in per if per[s]]
        for i, a in enumerate(names):
            for b in names[i + 1:]:
                for p in per[a]:
                    for q in per[b]:
                        gap = max((q[0] - p[1]).days, (p[0] - q[1]).days) - 1
                        if gap < self.split.buffer_days:
                            raise ValueError(f"split periods {a} {p[0]}..{p[1]} and {b} {q[0]}..{q[1]} are closer than "
                                             f"buffer_days = {self.split.buffer_days}: neighbouring days share weather, which leaks information")

    def split_of(self, t: datetime) -> str | None:
        for s in ("train", "val", "test"):
            for a, b in parse_periods(getattr(self.split, s)):
                if a <= t.date() <= b:
                    return s
        return None


def parse_periods(periods) -> list[tuple[date, date]]:
    out = []
    for p in periods or []:
        a, b = (p, p) if isinstance(p, str) else p
        a, b = date.fromisoformat(str(a)), date.fromisoformat(str(b))
        if b < a:
            raise ValueError(f"period {p}: end before start")
        out.append((a, b))
    return out


def utc(t) -> datetime:
    if isinstance(t, datetime):
        return t if t.tzinfo else t.replace(tzinfo=timezone.utc)
    s = str(t).strip()
    if s.startswith("now"):
        m = re.fullmatch(r"now(?:-(\d+)([mhd]))?", s)
        if not m:
            raise ValueError(f"bad time {t!r}")
        now = datetime.now(timezone.utc)
        if m.group(1):
            now -= timedelta(**{{"m": "minutes", "h": "hours", "d": "days"}[m.group(2)]: int(m.group(1))})
        return now
    d = datetime.fromisoformat(s.replace("Z", "+00:00"))
    return d if d.tzinfo else d.replace(tzinfo=timezone.utc)


TEMPLATE = '''# fcisun experiment: solar radiation for the next 0-3 hours from MTG FCI.
# Paths may use ${ENV_VARS}. All times are UTC.

[data]
cube = "data/greece.zarr"        # your fcicube cube (the fcibolt cube works as it is)
truth = "data/truth"             # written by: fcisun fetch-truth
work = "work"                    # labels, patches, runs, reports

[truth]
product = "msg"                  # "msg": LSA SAF MDSSFTD, 15 min, 2004-now
                                 # "mtg": LSA SAF MTDSSFTD, 10 min, only from 2026-12-16
observation_minutes = -1         # -1: computed from the scan geometry (fcisun check tells you if it is wrong)

[target]
leads = [15, 30, 60, 90, 120, 180]   # minutes after the end of the FCI scan
min_cos_sza = 0.15                   # sun at least 8.6 degrees above the horizon

[features]
bt = ["wv_63", "ir_87", "ir_105", "ir_123"]
solar = ["vis_06", "nir_16"]
lags = [0, 10, 30, 60]           # scans at T, T-10, T-30, T-60 min
flow_lag = 30                    # cloud motion between T-30 and T

[split]                          # whole days, with a gap between different splits
train = [["2026-04-01", "2026-07-25"], ["2026-08-05", "2026-08-31"], ["2026-10-18", "2026-12-14"]]
val   = [["2026-07-28", "2026-08-02"], ["2026-09-03", "2026-09-12"]]
test  = [["2026-09-15", "2026-10-15"]]
buffer_days = 1

[sample]
patch = 128
stride_minutes = 20
per_scene = 4
clear_keep = 0.15                # keep only some cloud-free patches
max_patches = 20000
seed = 0

[model]
base = 32
depth = 4
dropout = 0.1

[train]
epochs = 30
batch = 16
lr = 0.001
weight_decay = 0.0001
warmup_epochs = 1
patience = 6
augment = true
workers = 2
seed = 42
device = "auto"

[eval]
stride_minutes = 20
bootstrap = 1000
margin_px = 8
exposed_radius_px = 20           # scores are also given for pixels with a cloud within 20 px at T
exposed_kc = 0.8
ramp_drop = 0.3                  # ramp: radiation falls by 30 % of clear sky or more ...
ramp_lead = 60                   # ... within 60 minutes
gonogo_gain = 10                 # the go/no-go test needs a 10 % smaller error

[ops]
interval_seconds = 60
max_age_minutes = 60
stale_minutes = 25
verify_every_minutes = 60
truth_source = "lsasaf"          # "" switches live verification off

[sites]
alert_drop = 0.3                 # alert when a plant may lose 30 % of its present power within the hour
webhook_url = "${ALERT_WEBHOOK_URL}"
telegram_token = "${TELEGRAM_BOT_TOKEN}"
telegram_chat_id = "${TELEGRAM_CHAT_ID}"

# Your PV plants (optional): remove the # and change the values. Copy the block for more plants.
# [[sites.plants]]                 # your own values
# name = "My plant"
# lon = 21.79
# lat = 40.30
# capacity_mw = 10.0
# tilt = 25                        # degrees from horizontal
# azimuth = 180                    # 180 = south
# temp_air = 20                    # typical air temperature (C)
# performance_ratio = 0.85
# notify = ["log"]                 # log | webhook | telegram
'''
