# fcisun

**Solar radiation at the ground for the next 0 to 3 hours, from Meteosat Third Generation images.**

For every 2 km pixel, fcisun forecasts the radiation (W/m²) 15, 30, 60, 90, 120 and 180 minutes ahead, with an
uncertainty band. For a PV plant it turns this into power (MW) and warns before a fast fall.

```
FCI scans T-60 ... T (fcicube)
      │
      ├─▶ kc_now: how much light passes the clouds now   (LightGBM)
      ├─▶ cloud motion: move these clouds forward         (optical flow)
      ▼
   U-Net: correct what simple motion gets wrong ─▶ mean, P10, P50, P90 per lead time ─▶ map, MW, alerts
      │
      ▼  15 to 180 minutes later
   LSA SAF solar flux (the truth) ─▶ scores against persistence, cloud motion and LightGBM
```

**Status:** the code is complete and tested on synthetic data. There are **no results on real data yet**. The first real
step is a cheap go/no-go test (no GPU) that tells you if machine learning beats simple cloud motion on your days.

## Try it now (no account, no download)

```bash
git clone https://github.com/mixstam1821/fcisun && cd fcisun
scripts/setup.sh
source .venv/bin/activate
fcisun demo demo --days 14 --epochs 2 --base 8        # about 5 minutes on 2 CPU cores
fcisun serve -c demo/demo.toml                        # map: http://localhost:8080
```

## Real data in short

The full guide with a check after every step is **[docs/GUIDE.md](docs/GUIDE.md)**.

```bash
fcisun init-config                                    # set [data] cube to your fcicube cube
fcisun fetch-truth -c experiment.toml                 # solar flux for the days in the cube
fcisun labels      -c experiment.toml
fcisun check       -c experiment.toml                 # right place, right time?
fcisun gonogo      -c experiment.toml                 # GO / UNSURE / STOP
fcisun dataset     -c experiment.toml
fcisun train       -c experiment.toml                 # GPU; free on Kaggle, see docs/KAGGLE.md
fcisun calibrate   -c experiment.toml
fcisun evaluate    -c experiment.toml --split test    # once, at the end
```

`fcisun status -c experiment.toml` always tells you what is done and what is next.

## Why you can trust (or distrust) the numbers

| trap | what fcisun does |
|---|---|
| the future leaks into the input | T is the end of the scan; a test destroys all later scans and checks that the input does not change |
| the same weather in training and test | whole days, with empty days between the splits |
| easy sunny pixels hide everything | separate scores for pixels with a cloud nearby at forecast time |
| "better than persistence" (easy) | must also beat cloud motion and LightGBM |
| baselines that nobody could run live | all methods start from the same image; none sees the truth |
| lucky days | 95 % intervals from resampling whole days |
| truth shifted by 10 minutes | `fcisun check` looks for the best shift in time and space |
| missing truth counted as "dark" | missing stays unknown |
| training on PV production | not used: curtailment lowers it under a clear sky |

More: [docs/VALIDATION.md](docs/VALIDATION.md).

## Limits

- The truth comes from a satellite and is about 5 km sharp. The map has 2 km pixels, but do not expect 2 km detail. Compare with a
  ground sensor before you trust absolute values (`fcisun station`).
- No forecast at night, and none in the first and last hour of the day.
- After about 3 hours a weather model is better. fcisun does not use one.
- Fog, snow and Saharan dust are hard for this method.
- Research use only.

## Documents

| | |
|---|---|
| [GUIDE](docs/GUIDE.md) | from zero to a tested model, step by step |
| [DATA](docs/DATA.md) | which data, which days, how much |
| [KAGGLE](docs/KAGGLE.md) | train on a free GPU |
| [TRANSFER](docs/TRANSFER.md) | use a Greek model in Germany |
| [VALIDATION](docs/VALIDATION.md) | how the scores are made and how to read them |
| [OPERATIONS](docs/OPERATIONS.md) | live service, map, alerts, Docker |
| [Demo report](docs/demo_report.md) | output of the synthetic demo |

## Related work

- Papachristopoulou et al. (2024), *Atmos. Meas. Tech.* 17, 1851: SENSE / NextSENSE2, cloud motion on SEVIRI, up to 3 h.
- Carrer et al. (2019), *Remote Sensing* 11, 2532: the LSA SAF solar flux that is used here as truth.
- [Open Climate Fix](https://github.com/openclimatefix): open PV forecasting, mostly for the UK.
- [fcicube](https://github.com/mixstam1821/fcicube) (the data cube) and [fcibolt](https://github.com/mixstam1821/fcibolt) (lightning).

Data © EUMETSAT / LSA SAF. Code: MIT © Michael Stamatis.
