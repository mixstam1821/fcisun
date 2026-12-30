# Live service

The service needs `work/runs/main/` (`best.pt`, `kc_now.txt`, `lightgbm.txt`, `calibration.json`) and `work/background.npz`.
`fcisun pack model -c experiment.toml` puts them into `fcisun-model.zip`.

## On your computer

```bash
scripts/setup.sh                     # once: installs everything, downloads the published model into live/
PORT=9799 scripts/run_live.sh        # every time
```

The first start asks for your EUMETSAT keys and stores them in `~/.eumetsat_keys` (readable only by you).

**Your own model instead of the published one:**

```bash
fcisun pack model -c experiment.toml          # in your training folder
unzip -o fcisun-model.zip -d /path/to/fcisun/live
```

The live cube must have the **same area** as the training cube, because `background.npz` belongs to it. For another area change `--bbox` in `scripts/run_live.sh`.

**Any place:** click on the map. The page shows the radiation now and for the next 3 hours at that point, with its band, and remembers up to 5 places in
your browser. **PV plants in MW, with alerts:** add them to `live/experiment.toml` (see below).

Every new daytime scan gives a forecast, new map files, the power of each plant, and alerts. There are no forecasts at night.

**Live scores (optional):** set `LSASAF_USER` and `LSASAF_PASSWORD` before you start. Every hour the older forecasts are compared with the LSA SAF
solar flux (`work/verification.json`). The first time this downloads the files of two days, up to about 500 MB. A problem with the truth never stops the forecasts: it is
shown and written to `work/live_status.json`.

## Publish a model

1. `fcisun pack model -c experiment.toml` makes `fcisun-model.zip`.
2. GitHub: **Releases > Draft a new release**, tag `model-v1`, attach `fcisun-model.zip`, **Publish**.

`scripts/setup.sh` downloads exactly this file.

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
they are. So the evening gives no alert, and neither does a plant that is already under
thick clouds (below 40 % of its clear-sky power). A second message comes when the risk is over. Telegram and webhook addresses come from environment variables.

The power is a simple estimate. Compare it with your meter on clear days and change `performance_ratio`. It knows nothing about curtailment, shading or trackers.

## Docker

```bash
git clone https://github.com/mixstam1821/fcicube
git clone https://github.com/mixstam1821/fcisun
cd fcisun/deploy
cp .env.example .env                       # keys
mkdir -p data work
curl -LO https://github.com/mixstam1821/fcisun/releases/download/model-v1/fcisun-model.zip
unzip fcisun-model.zip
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

The cube grows all the time. Delete `live/data/live.zarr` from time to time; the script makes a new one.
