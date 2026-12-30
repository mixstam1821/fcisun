# Live service

The service needs `work/runs/main/` (`best.pt`, `kc_now.txt`, `lightgbm.txt`, `calibration.json`) and `work/background.npz`.
`fcisun pack model -c experiment.toml` puts them into `fcisun-model.zip`.

## On your computer

```bash
mkdir -p live && cp examples/live.toml live/experiment.toml      # edit [[sites.plants]]
unzip fcisun-model.zip -d live
export EUMETSAT_CONSUMER_KEY=... EUMETSAT_CONSUMER_SECRET=... LSASAF_USER=... LSASAF_PASSWORD=...
PORT=9800 scripts/run_live.sh
```

The live cube must have the **same area** as the training cube, because `background.npz` belongs to it. If you trained on another area, change `--bbox` in
`scripts/run_live.sh`.

Every new scan gives a forecast, new map files, the power of each plant, and alerts. Every hour the older forecasts are scored (`work/verification.json`).

**Verification:** `examples/live.toml` uses the new MTG truth (10 min). Run `fcisun inspect-truth` on one file first. If fcisun cannot read it, set
`product = "msg"`. A problem with the truth never stops the forecasts: it is shown and written to `work/live_status.json`.

## Plants and alerts

```toml
[[sites.plants]]
name = "My plant"
lon = 21.79
lat = 40.30
capacity_mw = 10.0
tilt = 25
azimuth = 180
temp_air = 20
performance_ratio = 0.85
notify = ["log", "telegram"]
```

An alert is sent when the low forecast (P10) for the next hour is at least 30 % (`alert_drop`) below the power that the plant would have if the clouds stayed as
they are. So the evening gives no alert. A second message comes when the risk is over. Telegram and webhook addresses come from environment variables.

The power is a simple estimate. Compare it with your meter on clear days and change `performance_ratio`. It knows nothing about curtailment, shading or trackers.

## Docker

```bash
git clone https://github.com/mixstam1821/fcicube
git clone https://github.com/mixstam1821/fcisun
cd fcisun/deploy
cp .env.example .env                       # keys
mkdir -p data work && unzip /path/to/fcisun-model.zip && ls work/runs/main
docker compose up -d --build
docker compose logs -f live
```

The map is on <http://localhost:8080/index.html>. It is open only on this computer. To show it to others, put a web server with a password in front of it.
The containers run as user 1000, which must be able to write to `data` and `work`.

## Files

| file | content |
|---|---|
| `work/predictions.zarr` | every forecast, as it was made |
| `work/web/latest.json` | newest forecast: map files, plants |
| `work/ops_log.csv` | delay of every forecast |
| `work/alerts.log` | all alerts |
| `work/verification.json` | scores of the live forecasts |
| `work/live_status.json` | last check and errors |

The cube grows all the time. Delete `data/live.zarr` from time to time; the script makes a new one.
