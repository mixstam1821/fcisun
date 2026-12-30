from datetime import date, timedelta

import pytest

START, DAYS = "2026-06-01", 9


def make_cfg(root, **over):
    from fcisun.config import Config

    dd = lambda k: (date.fromisoformat(START) + timedelta(days=k)).isoformat()  # noqa: E731
    d = {"data": {"cube": str(root / "world" / "cube.zarr"), "truth": str(root / "truth"), "work": str(root / "work")},
         "target": {"leads": [15, 60, 120]},
         "split": {"train": [[dd(0), dd(3)]], "val": [[dd(5), dd(6)]], "test": [[dd(8), dd(8)]]},
         "sample": {"patch": 32, "per_scene": 2, "stride_minutes": 30},
         "model": {"base": 8, "depth": 2},
         "train": {"epochs": 1, "batch": 8, "workers": 0, "device": "cpu"},
         "eval": {"stride_minutes": 60, "bootstrap": 50, "margin_px": 4},
         "ops": {"truth_source": "", "max_age_minutes": 0},
         "sites": {"plants": [{"name": "A", "lon": 22.5, "lat": 38.5, "capacity_mw": 10.0}]}}
    for k, v in over.items():
        d.setdefault(k, {}).update(v)
    return Config.from_dict(d)


@pytest.fixture(scope="session")
def world(tmp_path_factory):
    """A small synthetic world with labels, baselines, a tiny U-Net and a calibration."""
    from fcicube.cube import Cube

    from fcisun import truth
    from fcisun.dataset import build
    from fcisun.evaluate import calibrate
    from fcisun.predictors import fit_baselines
    from fcisun.scenes import load_scenes
    from fcisun.synthetic import make_world
    from fcisun.train import train

    root = tmp_path_factory.mktemp("w")
    make_world(root / "world", START, DAYS, bbox=(21.5, 37.8, 23.5, 39.4), hours=(6, 13), seed=4, progress=None)
    cfg = make_cfg(root)
    cube = Cube.open(cfg.data.cube)
    truth.ingest(truth.TruthStore(cfg.data.truth, "msg"), [root / "world" / "lsasaf"], cube.config.bbox)
    truth.build(cfg, cube, progress=None)
    run = cfg.work / "runs" / "main"
    fit_baselines(cfg, cube, run, truth.Truth(truth.Truth.path_of(cfg)), progress=None)
    sc = load_scenes(cfg, cube, run, need_truth=True)
    build(cfg, sc, progress=None)
    train(cfg, run, progress=None)
    calibrate(cfg, cube, run, progress=None)
    return {"root": root, "cfg": cfg, "cube": cube, "run": run, "sc": sc}
