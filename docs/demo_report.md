# The synthetic demo

Made with `fcisun demo demo` (30 days, 15 epochs, 19 minutes on 2 CPU cores). **The weather is invented.** These numbers prove that the
code, the timing and the evaluation work together. They say nothing about the skill on real data.

Two things to learn from it:

- Both learned models beat cloud motion, and the gain grows with the lead time, because clouds that form over the mountains do not move.
- **LightGBM is slightly better than the U-Net here** (16 training days only). So `--model auto` uses LightGBM. The go/no-go test on the
  validation days said UNSURE (+7.7 %, interval +2.9 to +11.9), which was a fair answer.

![scores](img/demo_scores.png)

![one case](img/demo_case.png)

120 full scenes on 6 days. Truth: LSA SAF MSG solar flux, about 5 km resolution. Bands and thresholds come from the validation period.

## Pixels with a cloud nearby at forecast time (the numbers that matter)

RMSE in W/m² (smaller is better)

| model | +15 min | +30 min | +60 min | +90 min | +120 min | +180 min |
|---|---|---|---|---|---|---|
| persistence | 74 | 118 | 168 | 197 | 214 | 229 |
| cloud motion | 48 | 75 | 116 | 148 | 173 | 208 |
| LightGBM | 43 | 67 | 100 | 124 | 142 | 164 |
| U-Net | 46 | 69 | 102 | 129 | 147 | 168 |

- U-Net against cloud motion: +15 min +5 % [+3, +9], +30 min +8 % [+5, +13], +60 min +12 % [+9, +17], +90 min +13 % [+9, +17], +120 min +15 % [+12, +19], +180 min +19 % [+18, +22]
- U-Net against persistence: +15 min +39 % [+30, +43], +30 min +41 % [+34, +45], +60 min +39 % [+32, +42], +90 min +34 % [+28, +39], +120 min +31 % [+24, +36], +180 min +27 % [+22, +31]
- U-Net against LightGBM: +15 min -5 % [-7, -3], +30 min -4 % [-5, -1], +60 min -2 % [-4, +1], +90 min -4 % [-6, -1], +120 min -4 % [-5, -2], +180 min -2 % [-5, -0]
- LightGBM against cloud motion: +15 min +10 % [+8, +12], +30 min +11 % [+9, +14], +60 min +14 % [+12, +17], +90 min +16 % [+14, +18], +120 min +18 % [+16, +20], +180 min +21 % [+19, +23]
- LightGBM against persistence: +15 min +42 % [+33, +46], +30 min +43 % [+36, +47], +60 min +40 % [+33, +44], +90 min +37 % [+29, +41], +120 min +34 % [+27, +38], +180 min +28 % [+23, +33]

## All pixels

RMSE in W/m² (smaller is better)

| model | +15 min | +30 min | +60 min | +90 min | +120 min | +180 min |
|---|---|---|---|---|---|---|
| persistence | 73 | 115 | 165 | 196 | 216 | 236 |
| cloud motion | 48 | 74 | 115 | 149 | 176 | 216 |
| LightGBM | 44 | 66 | 100 | 126 | 145 | 169 |
| U-Net | 46 | 69 | 102 | 130 | 150 | 173 |

- U-Net against cloud motion: +15 min +5 % [+3, +7], +30 min +7 % [+5, +12], +60 min +11 % [+9, +15], +90 min +12 % [+9, +17], +120 min +15 % [+12, +19], +180 min +20 % [+18, +23]
- U-Net against persistence: +15 min +37 % [+27, +43], +30 min +40 % [+32, +44], +60 min +38 % [+30, +42], +90 min +33 % [+26, +38], +120 min +31 % [+23, +36], +180 min +27 % [+22, +31]
- U-Net against LightGBM: +15 min -5 % [-6, -3], +30 min -3 % [-5, -1], +60 min -2 % [-4, +1], +90 min -4 % [-6, -1], +120 min -3 % [-5, -1], +180 min -3 % [-5, -0]
- LightGBM against cloud motion: +15 min +9 % [+8, +10], +30 min +10 % [+9, +12], +60 min +13 % [+11, +15], +90 min +16 % [+14, +18], +120 min +18 % [+16, +20], +180 min +22 % [+20, +24]
- LightGBM against persistence: +15 min +40 % [+29, +46], +30 min +42 % [+32, +47], +60 min +39 % [+30, +44], +90 min +36 % [+26, +41], +120 min +33 % [+26, +38], +180 min +28 % [+24, +32]

Percent = smaller RMSE; brackets = 95 % intervals from resampling whole days. An interval that contains 0 means: not proven.

## Uncertainty (all pixels)

| model | +15 min | +30 min | +60 min | +90 min | +120 min | +180 min |
|---|---|---|---|---|---|---|
| persistence: truth inside P10-P90 (target 80 %) | 78 % | 80 % | 81 % | 82 % | 82 % | 82 % |
| cloud motion: truth inside P10-P90 (target 80 %) | 56 % | 62 % | 66 % | 69 % | 72 % | 78 % |
| LightGBM: truth inside P10-P90 (target 80 %) | 64 % | 66 % | 70 % | 74 % | 76 % | 80 % |
| U-Net: truth inside P10-P90 (target 80 %) | 70 % | 69 % | 71 % | 74 % | 76 % | 78 % |
| persistence: mean width-and-hit score (pinball, W/m²) | 13.2 | 21.1 | 29.9 | 34.7 | 37.5 | 39.3 |
| cloud motion: mean width-and-hit score (pinball, W/m²) | 8.6 | 13.9 | 22.2 | 28.4 | 32.6 | 37.3 |
| LightGBM: mean width-and-hit score (pinball, W/m²) | 7.8 | 12.5 | 19.6 | 25.1 | 29.4 | 35.0 |
| U-Net: mean width-and-hit score (pinball, W/m²) | 8.4 | 13.3 | 20.8 | 27.0 | 31.4 | 36.9 |
| persistence: bias (W/m²) | +9.3 | +13.7 | +24.4 | +37.1 | +51.1 | +79.3 |
| cloud motion: bias (W/m²) | +8.9 | +13.3 | +23.8 | +36.2 | +50.1 | +78.7 |
| LightGBM: bias (W/m²) | +4.3 | +7.6 | +12.0 | +17.5 | +22.0 | +33.8 |
| U-Net: bias (W/m²) | +6.0 | +7.8 | +14.2 | +21.5 | +28.8 | +42.9 |

## Ramps: radiation falls by 30% of clear sky or more within 60 min

| model | caught (POD) | false alarms (FAR) | CSI | 95 % interval of CSI |
|---|---|---|---|---|
| persistence | 0.00 | 0.00 | 0.000 | [0.000, 0.000] |
| cloud motion | 0.46 | 0.27 | 0.395 | [0.268, 0.465] |
| LightGBM | 0.49 | 0.28 | 0.411 | [0.284, 0.480] |
| U-Net | 0.50 | 0.28 | 0.417 | [0.321, 0.476] |

Persistence never predicts a change, so it catches no ramp.

