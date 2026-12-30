"""fcisun command line. Most commands need ``-c experiment.toml`` (``fcisun init-config`` writes one)."""

from __future__ import annotations

import argparse
import json
import logging
import shutil
import sys
import zipfile
from datetime import date, timedelta
from pathlib import Path

from . import __version__
from .config import TEMPLATE, Config, parse_periods, utc


def _cfg(a) -> Config:
    if not a.config:
        raise ValueError("-c experiment.toml is required (fcisun init-config writes one)")
    return Config.load(a.config)


def _cube(cfg):
    from fcicube.cube import Cube

    if "://" not in cfg.data.cube and not Path(cfg.data.cube).exists():
        raise ValueError(f"no cube at {cfg.data.cube}: check [data] cube and the folder you are in")
    return Cube.open(cfg.data.cube, cfg.data.storage_options or None)


def _run(cfg, a) -> Path:
    return Path(a.run) if getattr(a, "run", None) else cfg.work / "runs" / "main"


def _days(a, cfg) -> list[date]:
    """From --days FILE, or --start/--end, or the days that are in the cube."""
    if a.days:
        return [date.fromisoformat(x.strip()) for x in Path(a.days).read_text().split() if x.strip()]
    if a.start:
        d0, d1 = utc(a.start).date(), utc(a.end or a.start).date()
        if d1 < d0:
            raise ValueError("--end is before --start")
        return [d0 + timedelta(days=k) for k in range((d1 - d0).days + 1)]
    import numpy as np

    cube = _cube(cfg)
    ds = sorted({(cube.config.t0 + int(i) * timedelta(minutes=10)).date() for i in np.flatnonzero(cube.available())})
    if not ds:
        raise ValueError("the cube is empty: give --days or --start/--end")
    print(f"{len(ds)} days are in the cube: {ds[0]} .. {ds[-1]}")
    return ds


def cmd_init_config(a):
    p = Path(a.out)
    if p.exists() and not a.force:
        raise ValueError(f"{p} exists (use --force to replace it)")
    p.write_text(TEMPLATE)
    print(f"wrote {p}")


def cmd_fetch_truth(a):
    from .truth import TruthStore, fetch

    cfg = _cfg(a)
    print(fetch(TruthStore(cfg.data.truth, cfg.truth.product), _days(a, cfg), _cube(cfg).config.bbox, a.parallel))


def cmd_ingest_truth(a):
    from .truth import TruthStore, ingest

    cfg = _cfg(a)
    print(ingest(TruthStore(cfg.data.truth, cfg.truth.product), a.paths, _cube(cfg).config.bbox))


def cmd_inspect_truth(a):
    import xarray as xr

    with xr.open_dataset(a.file, engine="h5netcdf") as ds:
        print(ds)
        for v in ds.data_vars:
            print(f"\n{v}: {dict(ds[v].attrs)}  packing: { {k: x for k, x in ds[v].encoding.items() if k in ('scale_factor', 'add_offset', '_FillValue', 'dtype')} }")


def cmd_survey(a):
    from .truth import SURVEY_HOURS, TruthStore, fetch, pick_days, survey

    cfg = _cfg(a)
    if cfg.truth.product != "msg":
        raise ValueError('survey uses the long MSG record: set [truth] product = "msg"')
    bbox = _cube(cfg).config.bbox
    st = TruthStore(cfg.data.truth, "msg")
    fetch(st, _days(a, cfg), bbox, a.parallel, only={h * 60 for h in SURVEY_HOURS})
    df = survey(st, bbox)
    if df.empty:
        raise ValueError("no survey data were downloaded")
    df.to_csv(a.table, index=False)
    print(df.type.value_counts().to_string())
    p = pick_days(df, a.pick)
    Path(a.out).write_text("\n".join(p) + "\n")
    print(f"wrote {a.table} (all days) and {a.out} ({len(p)} mixed days for scripts/fetch_fci_days.sh)")


def cmd_labels(a):
    from .truth import build

    cfg = _cfg(a)
    print(build(cfg, _cube(cfg), a.start, a.end))


def cmd_check(a):
    from .checks import check

    cfg = _cfg(a)
    check(cfg, _cube(cfg), a.out)


def cmd_gonogo(a):
    from .evaluate import gonogo

    cfg = _cfg(a)
    gonogo(cfg, _cube(cfg), _run(cfg, a))
    print(f"details: {_run(cfg, a) / 'gonogo' / 'report.md'}")


def cmd_baselines(a):
    from .predictors import fit_baselines
    from .truth import Truth

    cfg = _cfg(a)
    fit_baselines(cfg, _cube(cfg), _run(cfg, a), Truth(Truth.path_of(cfg)))


def cmd_background(a):
    import numpy as np

    from .scenes import Scenes, background_path, make_background

    cfg = _cfg(a)
    sc = Scenes(cfg, _cube(cfg))
    slots = [int(i) for i in np.flatnonzero(sc.avail)]
    if a.start:
        slots = [i for i in slots if utc(a.start) <= sc.time(i) <= utc(a.end or "now")]
    bg, n, nd = make_background(sc, slots)
    cfg.work.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(background_path(cfg), background=bg)
    print(f"wrote {background_path(cfg)} from {n} scans on {nd} days" + ("" if nd >= 12 else ": use at least 12 days, so that every pixel is cloud-free sometimes"))


def cmd_dataset(a):
    from .dataset import build
    from .scenes import load_scenes

    cfg = _cfg(a)
    build(cfg, load_scenes(cfg, _cube(cfg), _run(cfg, a), need_truth=True))


def cmd_train(a):
    from .train import train

    cfg = _cfg(a)
    if a.epochs:
        cfg.train.epochs = a.epochs
    if a.device:
        cfg.train.device = a.device
    if a.lr:
        cfg.train.lr = a.lr
    train(cfg, _run(cfg, a), a.init)


def cmd_calibrate(a):
    from .evaluate import calibrate

    cfg = _cfg(a)
    calibrate(cfg, _cube(cfg), _run(cfg, a))


def cmd_evaluate(a):
    from .evaluate import evaluate

    cfg = _cfg(a)
    evaluate(cfg, _cube(cfg), _run(cfg, a), a.split, a.out)
    print((Path(a.out) if a.out else _run(cfg, a) / f"eval_{a.split}").joinpath("report.md").read_text().split("## Figures")[0])


def cmd_station(a):
    from .predict import station

    cfg = _cfg(a)
    station(cfg, _cube(cfg), _run(cfg, a), a.csv, a.lon, a.lat, a.split, a.model)


def cmd_predict(a):
    from .predict import predict

    cfg = _cfg(a)
    times = None
    if a.time != "latest":
        t, e = utc(a.time), utc(a.end or a.time)
        times = [t + k * timedelta(minutes=10) for k in range(int((e - t) / timedelta(minutes=10)) + 1)]
    predict(cfg, _cube(cfg), _run(cfg, a), times, a.model, not a.no_png, a.cog)


def cmd_verify(a):
    from .predict import verify

    cfg = _cfg(a)
    r = verify(cfg, _cube(cfg), _run(cfg, a))
    if not r["verified"]:
        print(r["note"])


def cmd_publish(a):
    from .ops import publish

    cfg = _cfg(a)
    cube = _cube(cfg)
    r = publish(cfg, cube, _run(cfg, a), int(round((utc(a.time) - cube.config.t0) / timedelta(minutes=10))), a.model)
    print(json.dumps(r, indent=1))


def cmd_live(a):
    from .ops import live

    cfg = _cfg(a)
    print(json.dumps(live(cfg, _run(cfg, a), a.once, a.model)))


def cmd_serve(a):
    from .ops import serve

    cfg = _cfg(a)
    cfg.web_path.mkdir(parents=True, exist_ok=True)
    serve(cfg.web_path, a.port, a.host)


def cmd_pack(a):
    """patches.zip: what the GPU machine needs. model.zip: what the live service needs."""
    cfg = _cfg(a)
    run = _run(cfg, a)
    out = Path(a.out or f"fcisun-{a.what}.zip")
    if a.what == "patches":
        files = [(p, Path("work/patches") / p.relative_to(cfg.patches_path)) for p in sorted(cfg.patches_path.rglob("*")) if p.is_file()]
        if not files:
            raise ValueError("no patches: run `fcisun dataset` first")
        files.append((Path(a.config), Path("experiment.toml")))
    else:
        names = ["best.pt", "kc_now.txt", "lightgbm.txt", "calibration.json", "run.json", "baselines.json"]
        files = [(run / n, Path("work/runs/main") / n) for n in names if (run / n).exists()] + [(cfg.work / "background.npz", Path("work/background.npz"))]
        for need in ("kc_now.txt", "lightgbm.txt", "calibration.json"):
            if not (run / need).exists():
                raise ValueError(f"{run / need} missing")
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED if a.what == "model" else zipfile.ZIP_STORED, allowZip64=True) as z:
        for src, dst in files:
            z.write(src, dst.as_posix())
    print(f"wrote {out} ({out.stat().st_size / 1e6:.0f} MB, {len(files)} files)")


def cmd_demo(a):
    from .demo import run_demo

    if a.fresh and Path(a.out).exists():
        if not (Path(a.out) / "demo.toml").exists():
            raise ValueError(f"{a.out} is not a demo folder: not deleting it")
        shutil.rmtree(a.out)
    run_demo(a.out, a.days, a.epochs, a.base)


def cmd_status(a):
    """What is done and what is next."""
    import numpy as np

    from .truth import Truth, TruthStore

    cfg = _cfg(a)
    run = _run(cfg, a)
    cube = _cube(cfg) if Path(cfg.data.cube).exists() or "://" in cfg.data.cube else None
    days = sorted({(cube.config.t0 + int(i) * timedelta(minutes=10)).date() for i in np.flatnonzero(cube.available())}) if cube else []
    td = set(TruthStore(cfg.data.truth, cfg.truth.product).days())
    print(f"FCI days in the cube: {len(days)}, with truth: {len(set(days) & td)}")
    for s in ("train", "val", "test"):
        per = parse_periods(getattr(cfg.split, s))
        n = sum(any(x <= d <= y for x, y in per) for d in days)
        print(f"  {s:5s} {n} days")
    steps = [("truth downloaded", TruthStore(cfg.data.truth, cfg.truth.product).dir, "fetch-truth"), ("truth on the grid", Truth.path_of(cfg), "labels"), ("go/no-go test", run / "gonogo" / "verdict.json", "gonogo"),
             ("patches", cfg.patches_path / "stats.json", "dataset"), ("U-Net", run / "best.pt", "train"),
             ("test report", run / "eval_test" / "report.md", "calibrate, then evaluate --split test")]
    todo = None
    for name, p, cmd in steps:
        done = p.exists()
        print(f"  [{'x' if done else ' '}] {name}" + (f"  ({json.loads(p.read_text())['verdict']})" if done and name.startswith("go") else ""))
        if not done and todo is None:
            todo = cmd
    print(f"next: fcisun {todo}" if todo else "all steps done: fcisun predict / live")


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="fcisun", description="Solar radiation for the next 0-3 hours from MTG FCI images.")
    p.add_argument("--version", action="version", version=f"fcisun {__version__}")
    p.add_argument("-v", "--verbose", action="store_true")
    sub = p.add_subparsers(dest="cmd", required=True)

    def add(name, fn, help, run=False, days=False):
        s = sub.add_parser(name, help=help)
        s.add_argument("-c", "--config", help="experiment TOML")
        if run:
            s.add_argument("--run", help="run folder (default: work/runs/main)")
        if days:
            s.add_argument("--days", help="file with one day per line")
            s.add_argument("--start")
            s.add_argument("--end")
            s.add_argument("--parallel", type=int, default=4)
        s.set_defaults(fn=fn)
        return s

    s = sub.add_parser("init-config", help="write a commented experiment.toml")
    s.add_argument("out", nargs="?", default="experiment.toml")
    s.add_argument("--force", action="store_true")
    s.set_defaults(fn=cmd_init_config)
    add("status", cmd_status, "what is done, what is next", run=True)
    add("fetch-truth", cmd_fetch_truth, "download the solar flux (default: for the days in the cube)", days=True)
    s = add("ingest-truth", cmd_ingest_truth, "use LSA SAF files that you already have")
    s.add_argument("paths", nargs="+")
    s = sub.add_parser("inspect-truth", help="show what is inside one LSA SAF file")
    s.add_argument("file")
    s.set_defaults(fn=cmd_inspect_truth)
    s = add("survey", cmd_survey, "look at 3 truth files per day and pick a good mix of days", days=True)
    s.add_argument("--pick", type=int, default=60)
    s.add_argument("--out", default="days.txt")
    s.add_argument("--table", default="survey.csv")
    s = add("labels", cmd_labels, "truth -> clear-sky index on the cube grid")
    s.add_argument("--start")
    s.add_argument("--end")
    s = add("check", cmd_check, "is the truth at the right place and time? (do this before training)")
    s.add_argument("--out")
    add("gonogo", cmd_gonogo, "the cheap test: is machine learning worth it here? (no GPU)", run=True)
    add("baselines", cmd_baselines, "ground reflectance, kc_now and LightGBM (part of gonogo)", run=True)
    s = add("background", cmd_background, "ground reflectance of a new area (transfer)")
    s.add_argument("--start")
    s.add_argument("--end")
    add("dataset", cmd_dataset, "patches for the U-Net", run=True)
    s = add("train", cmd_train, "train the U-Net", run=True)
    s.add_argument("--epochs", type=int)
    s.add_argument("--device")
    s.add_argument("--lr", type=float)
    s.add_argument("--init", help="start from this best.pt (fine-tuning)")
    add("calibrate", cmd_calibrate, "uncertainty bands and ramp threshold, on validation", run=True)
    s = add("evaluate", cmd_evaluate, "score all models on full scenes", run=True)
    s.add_argument("--split", default="test", choices=["test", "val", "train", "all"])
    s.add_argument("--out", help="folder for the report")
    models = ["auto", "unet", "lightgbm", "cmv", "persistence"]
    s = add("station", cmd_station, "compare with a ground pyranometer (CSV: time,ghi)", run=True)
    s.add_argument("csv")
    s.add_argument("--lon", type=float, required=True)
    s.add_argument("--lat", type=float, required=True)
    s.add_argument("--split", default="test", choices=["test", "val", "train"])
    s.add_argument("--model", default="auto", choices=models)
    s = add("predict", cmd_predict, "forecast maps (PNG, Zarr, GeoTIFF)", run=True)
    s.add_argument("--time", default="latest", help="start time of the FCI scan, or latest")
    s.add_argument("--end")
    s.add_argument("--cog", action="store_true")
    s.add_argument("--no-png", action="store_true")
    s.add_argument("--model", default="auto", choices=models)
    add("verify", cmd_verify, "score the stored forecasts once their truth is in", run=True)
    s = add("publish", cmd_publish, "forecast one scan and update the map", run=True)
    s.add_argument("--time", required=True)
    s.add_argument("--model", default="auto", choices=models)
    s = add("live", cmd_live, "the service: a forecast for every new scan", run=True)
    s.add_argument("--once", action="store_true")
    s.add_argument("--model", default="auto", choices=models)
    s = add("serve", cmd_serve, "show the map in the browser")
    s.add_argument("--port", type=int, default=8080)
    s.add_argument("--host", default="127.0.0.1")
    s = add("pack", cmd_pack, "zip the patches (for Kaggle) or the trained model (for a release)", run=True)
    s.add_argument("what", choices=["patches", "model"])
    s.add_argument("--out")
    s = sub.add_parser("demo", help="the whole chain on synthetic data")
    s.add_argument("out", nargs="?", default="demo")
    s.add_argument("--days", type=int, default=30)
    s.add_argument("--epochs", type=int, default=15)
    s.add_argument("--base", type=int, default=16)
    s.add_argument("--fresh", action="store_true", help="delete an old demo in this folder first")
    s.set_defaults(fn=cmd_demo)
    a = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO if a.verbose else logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    try:
        a.fn(a)
    except (ValueError, KeyError, FileNotFoundError, RuntimeError, PermissionError) as e:
        print(f"error: {e.args[0] if isinstance(e, KeyError) and e.args else e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
