# A model from Greece, used in Germany

**Short answer: yes, it will run, and it may be useful. But expect it to be worse than in Greece until you give it some German days.**

The physics of light in clouds is the same. What the model sees is not:

| | Greece | Germany | effect |
|---|---|---|---|
| angle of the satellite (from the vertical) | about 51° | about 59° | clouds look longer, their sides are visible, tall clouds shift more |
| size of a pixel | 2.4 x 3.1 km | 2.2 x 4.2 km | less detail from south to north |
| sun in winter | low | very low, short days | few usable hours, long shadows |
| typical clouds | broken clouds, storms, much clear sky | fronts, low stratus, fog for hours | fog that breaks up does not *move*: Greece shows it rarely |
| ground | dry soil, sea | fields, forest, **snow** | snow is bright like a cloud: the model may see clouds that are not there |

What helps in fcisun:

- It predicts the clear-sky index, not W/m². Sun height, turbidity and altitude are computed for each place.
- The brightness of the cloud-free ground is an input and is computed again for the new area.
- Latitude and longitude are **not** inputs, so the model cannot memorise "Greece".
- Cloud motion is computed from the images and works anywhere. The network only corrects it.

## 1. Test it without training

You need a German cube and its truth. The LSA SAF product covers Germany too. About 12 days with different weather are a good start.

```bash
mkdir germany && cd germany
cp ../examples/germany.toml experiment.toml
fcicube init -s data/germany.zarr --bbox=5.5,47,15.5,55.5 --start 2026-04-01T00:00Z --channels wv_63,ir_87,ir_105,ir_123,vis_06,nir_16
../scripts/fetch_fci_days.sh days.txt data/germany.zarr 3 19
fcisun background  -c experiment.toml          # cloud-free ground of Germany
fcisun fetch-truth -c experiment.toml
fcisun labels      -c experiment.toml
fcisun check       -c experiment.toml
fcisun evaluate    -c experiment.toml --run ../work/runs/main --split all --out report_from_greece
```

`[target]` and `[features]` must be the same as in Greece. Look in the report at three things:

| question | where |
|---|---|
| does the U-Net still beat cloud motion? | "U-Net against cloud motion", interval above 0 |
| are the bands still right? | "truth inside P10-P90" near 80 % |
| is there a constant error? | bias |

If the U-Net is **worse than cloud motion** in Germany, do not use it there: run `--model cmv`, or go to step 2.

## 2. Fine-tune with a few German days

This needs much less data than training from zero. Take 10-20 German days for training, 5 for validation and 5 for the test, and set `[split]`.

```bash
mkdir -p work/runs && cp -r ../work/runs/main work/runs/ft
fcisun dataset   -c experiment.toml --run work/runs/ft
fcisun train     -c experiment.toml --run work/runs/ft --init ../work/runs/main/best.pt --lr 0.0002 --epochs 10
fcisun calibrate -c experiment.toml --run work/runs/ft
fcisun evaluate  -c experiment.toml --run work/runs/ft --split test
```

The Greek model is the first candidate, so on the validation days the result can only stay equal or get better.
Even without new training, run `calibrate` on German days: it repairs the bands.

**Keep a fair comparison:** also train a model on the German days alone. If it is as good, the Greek start did not help.

## 3. The better plan: train on both

One model that has seen both kinds of weather is better than a transfer. Greece and Germany in one cube (`--bbox=5,34,30,55.5`) need 8 of 40 strips per
scan, Greece alone 5. If you know now that you want Europe, make this cube before you download more days.
