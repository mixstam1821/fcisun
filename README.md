<img src="docs/fcisun.svg">

**Solar radiation for the next 3 hours from Meteosat Third Generation images, with uncertainty, power forecasts for PV plants, and verification against real solar data.**

For every 2 km pixel over your area, fcisun forecasts the solar radiation at the ground (W/m²) 15, 30, 60, 90, 120 and 180 minutes ahead,
from what MTG's imager (FCI) saw in the last hour. It shows the result on a live map, turns it into megawatts for your PV plants, and warns before a fast fall.

```
FCI scans T-60 ... T (fcicube)
      │
      ├─▶ kc_now: how much light passes the clouds now    (LightGBM)
      ├─▶ cloud motion: move these clouds forward          (optical flow)
      ▼
   LightGBM / U-Net: correct what simple motion gets wrong ─▶ mean, P10, P50, P90 ─▶ live map, MW, alerts
      │
      ▼  15 to 180 minutes later
   LSA SAF solar flux (the truth) ─▶ verify: RMSE, bias, ramps vs persistence and cloud motion
```

![live map](docs/img/fcisun1.png)

*A real U-Net forecast on the live map: issued 2026-06-12 11:10 UTC, 3 hours ahead, with a storm over northern and central Greece. An example, not a score: this day is in the training period.*

## Results on real MTG data

Test period: 8 days from 2026-09-16 to 2026-10-11, 239 full scenes over Greece. The models were trained on 63 other days. Uncertainty bands, thresholds and the choice of the model
come from separate validation days. The test was run once.

RMSE in W/m² (smaller is better), for pixels with a cloud nearby at forecast time:

| model | +15 min | +30 min | +60 min | +90 min | +120 min | +180 min |
|---|---|---|---|---|---|---|
| persistence | 81 | 104 | 134 | 155 | 173 | 199 |
| cloud motion | 73 | 94 | 125 | 148 | 168 | 199 |
| LightGBM | 69 | 85 | 106 | **122** | **133** | **148** |
| U-Net | **63** | **80** | **104** | 123 | 136 | 150 |

Smaller error in percent, with 95 % intervals from resampling whole days:

| | +15 min | +60 min | +180 min |
|---|---|---|---|
| U-Net against cloud motion | 14 [11, 16] | 17 [15, 18] | 25 [21, 30] |
| LightGBM against cloud motion | 6 [4, 7] | 15 [13, 16] | 26 [22, 29] |
| U-Net against LightGBM | 9 [5, 11] | 3 [0, 4] | -1 [-5, 2] |

What this says:

- **Machine learning clearly beats cloud motion** at every lead time.
- **The U-Net is better than LightGBM only in the first hour.** After that they are equal, and LightGBM needs no GPU.
- **The bands hold.** The truth is inside the P10-P90 band in 79 to 81 % of the cases (target 80 %).
- **Fast falls stay hard.** Radiation falling by 30 % of clear sky or more within the hour: the U-Net catches 42 %, and 61 % of its warnings are false (cloud motion: 50 % and 71 %).
- **The U-Net was too dark on the test days,** by 9 to 26 W/m² on average over all pixels. LightGBM was within 2 W/m².

![scores by lead time](docs/real_results/test/scores.png)

![error day by day](docs/real_results/test/daily.png)

Full report: [docs/real_results/test/report.md](docs/real_results/test/report.md).

**Is the truth in the right place, at the right time?** Yes. Left: FCI. Middle: the independent solar data, made from the older SEVIRI imager. The storm is dark in one where it is
bright in the other. Right: the match is best at a shift of exactly 0 minutes (correlation -0.95).

![FCI image, solar truth and time check](docs/img/real_check.png)

**Limitations.** The test covers 8 days of one autumn in one region: it says nothing about winter, snow, fog or other countries. The truth is a satellite product with about 5 km
detail, over land only, and it is 0 under very thick clouds, where a little light remains in reality. Forecasts over the sea are not checked. Nothing has been compared with ground sensors yet.

## Run the live map

No training needed. You need Linux, Python 3.11+, git, several GB of free disk per day of running, and free
[EUMETSAT API keys](https://api.eumetsat.int/api-key/). The area is Greece (19-30 E, 34-42 N).

```bash
git clone https://github.com/mixstam1821/fcisun
cd fcisun
scripts/setup.sh                 # once: installs everything and downloads the model
PORT=9799 scripts/run_live.sh    # every time
```

Open http://localhost:9799/index.html. It updates about every 10 minutes **in daylight** until you press Ctrl-C. **Click anywhere on the map** to see the next 3 hours at that point.
PV plants (power in MW, alerts) are set in `live/experiment.toml`. Research use only.

### With Docker

You need Docker with Compose, git and free EUMETSAT API keys. fcicube must be cloned next to fcisun.

```bash
git clone https://github.com/mixstam1821/fcicube
git clone https://github.com/mixstam1821/fcisun
cd fcisun/deploy
cp .env.example .env          # add your EUMETSAT key and secret
mkdir -p data work
curl -LO https://github.com/mixstam1821/fcisun/releases/download/model-v1/fcisun-model.zip
unzip fcisun-model.zip        # puts the model in work/
docker compose up -d --build
```

Open http://localhost:8080/index.html. The first forecast can take several minutes, and there are none at night.

```bash
docker compose logs -f live   # follow the forecasts
docker compose down           # stop everything
```

The containers run as user 1000 and must be able to write to `data` and `work`. Plants and alerts are set in `deploy/config/experiment.toml`.

## Who is it for?

| | |
|---|---|
| PV plant and battery owners | will a cloud cut the power in the next hour, and how sure is that? |
| grid and energy people | where in the country will solar power fall, and when? |
| researchers | an open, complete baseline for solar nowcasting with MTG |

## Is this new?

The idea is not: satellite solar nowcasting is known to work, and commercial services sell it. The National Observatory of Athens has run cloud-motion forecasts on the older SEVIRI imager
(SENSE / NextSENSE2) and in 2026 published a [ConvLSTM-UNet for cloud thickness](https://egusphere.copernicus.org/preprints/2026/egusphere-2026-5862/), also on SEVIRI.

What fcisun adds:

- **Native MTG.** It is trained on FCI, with scans every 10 minutes.
- **Uncertainty.** Every forecast has a P10-P90 band, checked for how often it holds.
- **Open and complete.** Data download, truth, training, baselines, evaluation, live map and verification are in one place, and tested.
- **A go/no-go test.** One command tells you if machine learning beats simple cloud motion on *your* data, before you spend time on a GPU.

## Why you can trust (or distrust) the numbers

| trap | what fcisun does |
|---|---|
| the future leaks into the input | T is the end of the scan; a test destroys all later scans and checks that the input does not change |
| the same weather in training and test | whole days, with empty days between the splits |
| easy sunny pixels hide everything | separate scores for pixels with a cloud nearby at forecast time |
| "better than persistence" (easy) | must also beat cloud motion and LightGBM |
| baselines that nobody could run live | all methods start from the same image; none sees the truth |
| tuned on the test set | bands, thresholds and early stopping use validation only |
| lucky days | 95 % intervals from resampling whole days |
| truth shifted by 10 minutes | `fcisun check` looks for the best shift in time and space |
| missing truth counted as "dark" | missing stays unknown |
| training on PV production | not used: curtailment lowers it under a clear sky |

More: [docs/VALIDATION.md](docs/VALIDATION.md).

## Quick start (no account, any laptop)

```bash
scripts/setup.sh && source .venv/bin/activate
fcisun demo quick --days 14 --epochs 2 --base 8     # about 5 minutes on 2 CPU cores
fcisun serve -c quick/demo.toml                     # map: http://localhost:8080
fcisun demo demo                                    # the full demo: about 20 minutes
```

The demo writes a synthetic satellite cube and synthetic truth files in the format of the real ones, then runs every real step. Its clouds move, change shape and form over mountains at noon.
Its scores ([docs/demo_report.md](docs/demo_report.md)) only show that the pipeline works.

## Train on your own data

Follow **[docs/GUIDE.md](docs/GUIDE.md)**: it has a check after every step. You need EUMETSAT keys and a free
[LSA SAF data service account](https://mokey.lsasvcs.ipma.pt/signup).

1. `fcisun fetch-truth`: solar flux for the days in your [fcicube](https://github.com/mixstam1821/fcicube) cube;
2. `fcisun labels` and `fcisun check`: right place, right time?
3. `fcisun gonogo`: **GO / UNSURE / STOP**, no GPU needed;
4. `fcisun dataset`, `train` (GPU; [free on Kaggle](docs/KAGGLE.md)), `calibrate`, `evaluate --split val`;
5. `fcisun evaluate --split test`: once, at the end;
6. `fcisun predict` / `fcisun live` and `fcisun verify`: forecasts on new data, scored once the truth arrives.

`fcisun status` always shows what is done and what is next. Another country: [docs/TRANSFER.md](docs/TRANSFER.md).

## In production

`fcisun live` runs the service. For every new daytime scan it:

- forecasts, and updates the map (`fcisun serve`: Leaflet map, time slider, a forecast for any point you click, plant charts, warning when the forecast is old);
- computes the power of your plants with P10 and P90;
- sends an alert when a plant may lose 30 % or more within the hour, and another one when the risk is over (log, webhook or Telegram);
- logs the delay, and can score past forecasts against LSA SAF every hour.

See [docs/OPERATIONS.md](docs/OPERATIONS.md).

## Commands

| command | what it does |
|---|---|
| `init-config` | write a commented experiment.toml |
| `status` | what is done, what is next |
| `survey` | rank days as clear, broken or overcast, and pick a good mix |
| `fetch-truth` / `ingest-truth` | solar flux from LSA SAF / from files you already have |
| `inspect-truth` | show what is inside one LSA SAF file |
| `labels` | truth → clear-sky index on the cube grid |
| `check` | is the truth at the right place and time? |
| `gonogo` | does machine learning beat simple methods here? |
| `baselines` | ground reflectance, `kc_now` and LightGBM (part of `gonogo`) |
| `background` | cloud-free ground of a new area |
| `dataset` | training patches for the U-Net |
| `train` | the U-Net, from zero or from another model (`--init`) |
| `calibrate` | uncertainty bands and ramp threshold, on validation |
| `evaluate` | full-scene scores, intervals, figures |
| `station` | compare with a ground sensor |
| `predict` | forecast maps (PNG, Zarr, GeoTIFF) |
| `verify` | score stored forecasts once their truth is in |
| `publish` | forecast one scan and update the map |
| `live` | the service loop |
| `serve` | the map over HTTP |
| `pack` | zip the patches (Kaggle) or the model (release) |
| `demo` | everything above on a synthetic world |

## Model

fcisun does not predict W/m² directly. It predicts the **clear-sky index**: radiation divided by the radiation under a cloud-free sky. So it learns the clouds, not the daily path of the sun.

- **Input:** four thermal channels and two solar channels from the scans T, T-10, T-30 and T-60 min, the brightness of the cloud-free ground, the sun height, the present clear-sky index, and the cloud-motion forecast.
- **LightGBM** corrects the cloud-motion forecast pixel by pixel. **The U-Net** (residual, 4 levels, about 10 M parameters) does it with the whole picture. It starts exactly at the cloud-motion forecast and learns only corrections.
- `--model auto` uses the one with the smaller error on validation (here the U-Net).
- **PV power:** direct and diffuse split (Erbs), tilted panels (Hay-Davies), cell temperature and a performance ratio, with [pvlib](https://github.com/pvlib/pvlib-python). It knows nothing about curtailment or shading.

Latitude and longitude are not inputs, so the model cannot memorise a place.

## The family

- [fcirgb](https://github.com/mixstam1821/fcirgb): fast FCI RGB composites (Rust + Python);
- [fcicube](https://github.com/mixstam1821/fcicube): FCI → cloud-optimised Zarr datacubes. fcisun reads its cubes;
- [fcibolt](https://github.com/mixstam1821/fcibolt): lightning for the next hour;
- **fcisun**: solar radiation for the next 3 hours.

## References

- Papachristopoulou et al. (2024), *Atmos. Meas. Tech.* 17, 1851: SENSE / NextSENSE2, cloud motion on SEVIRI, up to 3 h.
- Carrer et al. (2019), *Remote Sensing* 11, 2532: the LSA SAF solar flux that is used here as truth.
- [Open Climate Fix](https://github.com/openclimatefix): open PV forecasting, mostly for the UK.

Data © EUMETSAT / LSA SAF. MIT licence © Michael Stamatis.
