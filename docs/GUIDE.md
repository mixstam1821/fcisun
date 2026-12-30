# Step-by-step guide

Run every command in the folder that holds `experiment.toml`. All times are UTC. Every step ends with a **check**: do not go
on before it is right. `fcisun status -c experiment.toml` shows where you are.

| step | needs | time |
|---|---|---|
| 0-1 install, accounts | | 30 min |
| 2-3 FCI days | EUMETSAT key | hours to days (download). **Skip it if you have an fcibolt cube** |
| 4-5 truth, check | LSA SAF account | about 1-2 min per day of data, depends on the server |
| 6 go/no-go | CPU | minutes to an hour |
| 7-8 patches, U-Net | GPU | under an hour on Kaggle for about 40 days |
| 9-10 calibrate, test | CPU | up to an hour or two |

## 0. Install

```bash
scripts/setup.sh
source .venv/bin/activate
pytest -q                                             # about 4 min, offline
fcisun demo demo --days 14 --epochs 2 --base 8        # about 5 min
```

**Check:** all tests pass, and `demo/work/runs/main/eval_test/report.md` exists.

## 1. Accounts and configuration

- **FCI images:** EUMETSAT key and secret from <https://api.eumetsat.int/api-key/>.
- **Truth:** a free LSA SAF account from <https://lsa-saf.eumetsat.int>. It is a different account.

```bash
export EUMETSAT_CONSUMER_KEY=...  EUMETSAT_CONSUMER_SECRET=...
export LSASAF_USER=...            LSASAF_PASSWORD=...
fcisun init-config experiment.toml
```

Put these lines in a file that you never commit. In `experiment.toml` set `[data] cube`.

## 2. The cube

**You have an fcibolt cube:** use it as it is. It already has every channel that fcisun needs (`wv_63, ir_87, ir_105, ir_123,
vis_06, nir_16`). Set `[data] cube` to its path and go to step 4. fcisun only reads it.

**No cube yet:**

```bash
fcicube init -s data/greece.zarr --bbox=19,34,30,42 --start 2026-04-01T00:00Z \
    --channels wv_63,ir_87,ir_105,ir_123,vis_06,nir_16
```

**Tip, before you download many new days:** the satellite files are strips over the full width of the Earth. A cube from Spain to
Turkey (`--bbox=-10,34,45,42`) needs 6 of 40 strips per scan, Greece alone needs 5. So for about 20 % more download you get
about 4 times more pixels and much more different weather. There is a second reason: clouds
that reach Greece in 3 hours are still over Italy or the Ionian Sea now, and a small cube cannot see them. The area of a cube is fixed when it is
made, so decide this first.

## 3. Choose and download days

Your days decide how good the model can be. For solar you need mostly **broken clouds**, some overcast days and some clear days.
An archive of thunderstorm days alone is not enough: storms are only one kind of cloud.

```bash
fcisun survey -c experiment.toml --start 2026-04-01 --end 2026-12-14 --pick 60 --out days.txt   # 3 small files per day
scripts/fetch_fci_days.sh days.txt data/greece.zarr 3 17                                        # daytime only
```

`survey.csv` lists every day as clear, broken or overcast. If you already have days, look up their type there and only add what is
missing. Download one day first and look at its size with `fcicube info`.

**Check:** `fcisun status` shows days in train, val **and** test. Good: 25+ / 8+ / 8+ days.

## 4. The truth

```bash
fcisun fetch-truth -c experiment.toml        # for all days in the cube; daytime files only
fcisun labels      -c experiment.toml
```

fcisun keeps your area only and deletes the big files. If the server is slow or gives errors 500/502, just run it again: it asks only
for what is missing.

## 5. The most important check

```bash
fcisun check -c experiment.toml
```

Open `work/check.png`. Bright clouds in the left picture must be dark places in the middle picture, at the same position. The
curve on the right must have its lowest point near 0 minutes.

| result | what to do |
|---|---|
| all `ok` | go on |
| best time shift is not near 0 | set the `observation_minutes` that it prints, delete `work/truth_msg.zarr`, run `labels` and `check` again |
| best map shift is large | stop. Something is wrong with the area or the format: look at one file with `fcisun inspect-truth FILE` |
| correlation weaker than -0.5 | too few cloudy scans, a lot of snow, or a wrong time |

High clouds look shifted by several km, because the satellite sees them from the side. A shift of 2 pixels is normal.

## 6. GO or NO-GO

```bash
fcisun gonogo -c experiment.toml
```

This trains the simple methods and compares them on the **validation** days, 60 minutes ahead, on pixels with a cloud nearby.
The test days are not touched.

| verdict | meaning |
|---|---|
| **GO** | LightGBM has at least 10 % less error than the best simple method, and the interval is above 0 |
| **UNSURE** | a small gain, or too few days. The text says which one |
| **STOP** | no proven gain. Do step 5 again. If the truth is right, do not invest more time |

The limit of 10 % is a rule of thumb (`[eval] gonogo_gain`), not a law. Set it **before** you look at the result.

**Check:** read `work/runs/main/gonogo/report.md`. `kc_now` should have a correlation above about 0.9 with the truth. If it is much
lower, the present is already wrong and no forecast can be good.

## 7. Patches

```bash
fcisun dataset -c experiment.toml
```

Each patch is about 1 MB. With little disk space, lower `[sample] per_scene` or `max_patches`.

## 8. Train

With a GPU: `fcisun train -c experiment.toml --device cuda`. Without one: **[KAGGLE.md](KAGGLE.md)**.

**Check:** the column `vs cmv` in the output is the gain against cloud motion. It should rise above 0 in the first epochs. The training
loss should not keep falling while the validation loss rises for long; early stopping keeps the best epoch.

## 9. Calibrate and decide on validation

```bash
fcisun calibrate -c experiment.toml
fcisun evaluate  -c experiment.toml --split val
```

`calibrate` also prints which model had the smaller error on validation. `predict`, `live` and `station` use this one (`--model auto`). With few
days this can be LightGBM and not the U-Net. That is a real result, not a failure: more days help the U-Net more than more epochs.

Try other settings here, as often as you like. Each variant gets its own folder: copy `work/runs/main` to `work/runs/b48`, change
`[model] base`, and use `--run work/runs/b48`.

## 10. The test: once

```bash
fcisun evaluate -c experiment.toml --split test
```

Read `work/runs/main/eval_test/report.md`. [VALIDATION.md](VALIDATION.md) explains every number. If the result is bad, do not tune on it. Write it
down, get a new idea, check the idea on validation, and test it on **new** days.

## 11. Compare with a ground sensor

The satellite truth has its own errors. One pyranometer tells you more than any other step:

```bash
fcisun station -c experiment.toml thessaloniki.csv --lon 22.96 --lat 40.63
```

The CSV has the columns `time` (UTC) and `ghi` (W/m²). The table shows the error of the forecasts **and** of the satellite truth: the
second one is the floor that no forecast trained on this truth can beat by much.

## 12. Use it

```bash
fcisun predict -c experiment.toml --time 2026-10-05T09:00Z --cog      # picture + GeoTIFF
fcisun predict -c experiment.toml                                     # newest daytime scan
fcisun verify  -c experiment.toml                                     # score the stored forecasts
```

Live map, plants and alerts: [OPERATIONS.md](OPERATIONS.md). Another country: [TRANSFER.md](TRANSFER.md).

## Problems

| message | reason |
|---|---|
| `0 training and ... scenes` | the days of the cube are not inside `[split]`, or they have no truth |
| `some of the scans T-60..T are missing` | download from one hour before the first forecast |
| `LSA SAF refused the login` | wrong user or password; it is not your EUMETSAT login |
| `The product format is different` | run `fcisun inspect-truth FILE`; this can happen with the new MTG product |
| `was built with other settings` | delete `work/truth_*.zarr` and run `labels` again |
| out of GPU memory | `[train] batch = 8` |
| the computer runs out of memory in `gonogo` | raise `[eval] stride_minutes` to 30 and close other programs |
