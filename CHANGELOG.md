# Changelog

## 0.1.2 (2026-12)

- One-command live map: `scripts/setup.sh` downloads the published model, `scripts/run_live.sh` does the rest.
- The map page opens at once, also at night; dark scans are not computed again and again.
- New README.

## 0.1.1 (2026-12)

- Fix: radiation of exactly 0 under very thick clouds was read as "no data". The darkest clouds were missing in training and scores.

## 0.1.0 (2026-12)

First version. Tested on synthetic data; no results on real data yet.

- Truth from LSA SAF (MSG since 2004; the new MTG product is prepared but its format is not checked).
- Clear-sky index, present clouds from the image, cloud motion, LightGBM and U-Net with P10 / P50 / P90.
- `check` (place and time of the truth), `gonogo` (is machine learning worth it?), full evaluation with day-block intervals.
- `--model auto`: the model with the smallest error on validation.
- Live service, map, PV power, ramp alerts, verification, Docker, Kaggle notebook, transfer to other countries.
