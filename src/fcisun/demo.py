"""``fcisun demo``: every step of the real work on a synthetic world, on a laptop CPU, without any account."""

from __future__ import annotations

import time
from datetime import date, timedelta
from pathlib import Path

TOML = '''# fcisun demo (synthetic data)
[data]
cube = "{r}/world/cube.zarr"
truth = "{r}/truth"
work = "{r}/work"

[split]
train = [["{a0}", "{a1}"]]
val = [["{b0}", "{b1}"]]
test = [["{c0}", "{c1}"]]

[sample]
patch = 64
stride_minutes = 20
per_scene = 4

[model]
base = {base}
depth = 3

[train]
epochs = {epochs}
batch = 16
lr = 0.002
patience = 5
workers = 0

[eval]
stride_minutes = 30
bootstrap = 500

[ops]
max_age_minutes = 0
truth_source = ""

[[sites.plants]]
name = "Demo plant"
lon = 22.9
lat = 38.6
capacity_mw = 10.0
'''


def run_demo(out="demo", days=30, epochs=15, base=16, start="2026-06-01", progress=print):
    from fcicube.cube import Cube

    from . import truth as T
    from .checks import check
    from .config import Config
    from .dataset import build as build_dataset
    from .evaluate import calibrate, evaluate, gonogo
    from .ops import publish
    from .predict import predict, verify
    from .scenes import load_scenes
    from .synthetic import make_world
    from .train import train

    if days < 14:
        raise ValueError("use at least 14 days")
    root = Path(out).resolve()
    root.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    step = lambda s: progress(f"\n== {s}  [{time.time() - t0:.0f}s]")  # noqa: E731
    dd = lambda k: (date.fromisoformat(start) + timedelta(days=k)).isoformat()  # noqa: E731
    nt, nv = max(3, days // 5), max(3, days // 5)
    n = days - nt - nv - 2
    (root / "demo.toml").write_text(TOML.format(r=root.as_posix(), base=base, epochs=epochs, a0=dd(0), a1=dd(n - 1), b0=dd(n + 1), b1=dd(n + nv),
                                               c0=dd(n + nv + 2), c1=dd(days - 1)))
    cfg = Config.load(root / "demo.toml")
    run = cfg.work / "runs" / "main"
    step(f"1/9 synthetic world, {days} days")
    if not (root / "world" / "done").exists():
        make_world(root / "world", start, days, progress=progress)
        (root / "world" / "done").touch()
    cube = Cube.open(cfg.data.cube)
    step("2/9 truth files -> daily files        (real: fcisun fetch-truth)")
    progress(str(T.ingest(T.TruthStore(cfg.data.truth, "msg"), [root / "world" / "lsasaf"], cube.config.bbox)))
    step("3/9 truth on the cube grid            (fcisun labels)")
    progress(str(T.build(cfg, cube, progress=None)))
    step("4/9 place and time check              (fcisun check)")
    check(cfg, cube, progress=progress)
    step("5/9 GO / NO-GO                        (fcisun gonogo)")
    gonogo(cfg, cube, run, progress)
    step("6/9 patches and U-Net                 (fcisun dataset, train)")
    build_dataset(cfg, load_scenes(cfg, cube, run, need_truth=True), progress)
    train(cfg, run, progress=progress)
    step("7/9 calibration on validation         (fcisun calibrate)")
    calibrate(cfg, cube, run, progress=progress)
    step("8/9 TEST                              (fcisun evaluate --split test)")
    evaluate(cfg, cube, run, "test", progress=progress)
    progress((run / "eval_test" / "report.md").read_text().split("## Figures")[0])
    step("9/9 forecast, map, verification       (fcisun predict, publish, verify)")
    d = cube.config.t0 + timedelta(days=days - 1)
    predict(cfg, cube, run, [d + timedelta(hours=h) for h in (8, 9, 10)], progress=progress)
    publish(cfg, cube, run, int((d + timedelta(hours=11) - cube.config.t0) / timedelta(minutes=10)), progress=progress)
    verify(cfg, cube, run, progress=progress)
    progress(f"\ndone in {time.time() - t0:.0f}s\nreport: {run / 'eval_test' / 'report.md'}\nmap:    fcisun serve -c {root / 'demo.toml'}")
    return run
