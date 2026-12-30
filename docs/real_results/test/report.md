# fcisun: scores on the test period

239 full scenes on 8 days. Truth: LSA SAF MSG solar flux, about 5 km resolution. Bands and thresholds come from the validation period.

## Pixels with a cloud nearby at forecast time (the numbers that matter)

RMSE in W/m² (smaller is better)

| model | +15 min | +30 min | +60 min | +90 min | +120 min | +180 min |
|---|---|---|---|---|---|---|
| persistence | 81 | 104 | 134 | 155 | 173 | 199 |
| cloud motion | 73 | 94 | 125 | 148 | 168 | 199 |
| LightGBM | 69 | 85 | 106 | 122 | 133 | 148 |
| U-Net | 63 | 80 | 104 | 123 | 136 | 150 |

- U-Net against cloud motion: +15 min +14 % [+11, +16], +30 min +14 % [+11, +16], +60 min +17 % [+15, +18], +90 min +17 % [+15, +19], +120 min +19 % [+16, +22], +180 min +25 % [+21, +30]
- U-Net against persistence: +15 min +22 % [+18, +24], +30 min +23 % [+18, +25], +60 min +22 % [+18, +25], +90 min +21 % [+16, +24], +120 min +21 % [+16, +24], +180 min +24 % [+20, +28]
- U-Net against LightGBM: +15 min +9 % [+5, +11], +30 min +5 % [+2, +7], +60 min +3 % [+0, +4], +90 min -1 % [-3, +1], +120 min -2 % [-5, +0], +180 min -1 % [-5, +2]
- LightGBM against cloud motion: +15 min +6 % [+4, +7], +30 min +10 % [+8, +11], +60 min +15 % [+13, +16], +90 min +18 % [+16, +20], +120 min +20 % [+18, +23], +180 min +26 % [+22, +29]
- LightGBM against persistence: +15 min +14 % [+12, +16], +30 min +19 % [+15, +21], +60 min +20 % [+16, +23], +90 min +22 % [+17, +25], +120 min +23 % [+18, +27], +180 min +25 % [+19, +29]

## All pixels

RMSE in W/m² (smaller is better)

| model | +15 min | +30 min | +60 min | +90 min | +120 min | +180 min |
|---|---|---|---|---|---|---|
| persistence | 71 | 91 | 116 | 134 | 149 | 172 |
| cloud motion | 65 | 82 | 108 | 128 | 145 | 172 |
| LightGBM | 62 | 74 | 92 | 105 | 115 | 128 |
| U-Net | 56 | 71 | 90 | 106 | 118 | 130 |

- U-Net against cloud motion: +15 min +13 % [+10, +15], +30 min +14 % [+10, +16], +60 min +17 % [+14, +18], +90 min +17 % [+15, +19], +120 min +19 % [+16, +22], +180 min +25 % [+22, +29]
- U-Net against persistence: +15 min +21 % [+16, +24], +30 min +22 % [+16, +25], +60 min +22 % [+17, +25], +90 min +21 % [+16, +24], +120 min +21 % [+16, +24], +180 min +24 % [+20, +28]
- U-Net against LightGBM: +15 min +8 % [+5, +11], +30 min +4 % [+1, +6], +60 min +2 % [-0, +4], +90 min -1 % [-3, +1], +120 min -3 % [-5, -0], +180 min -1 % [-4, +2]
- LightGBM against cloud motion: +15 min +6 % [+4, +7], +30 min +10 % [+8, +11], +60 min +15 % [+13, +16], +90 min +18 % [+16, +20], +120 min +21 % [+18, +24], +180 min +26 % [+23, +29]
- LightGBM against persistence: +15 min +14 % [+11, +16], +30 min +18 % [+14, +20], +60 min +20 % [+16, +23], +90 min +22 % [+17, +25], +120 min +23 % [+18, +26], +180 min +25 % [+20, +29]

Percent = smaller RMSE; brackets = 95 % intervals from resampling whole days. An interval that contains 0 means: not proven.

## Uncertainty (all pixels)

| model | +15 min | +30 min | +60 min | +90 min | +120 min | +180 min |
|---|---|---|---|---|---|---|
| persistence: truth inside P10-P90 (target 80 %) | 79 % | 80 % | 81 % | 81 % | 81 % | 81 % |
| cloud motion: truth inside P10-P90 (target 80 %) | 79 % | 80 % | 80 % | 80 % | 80 % | 80 % |
| LightGBM: truth inside P10-P90 (target 80 %) | 78 % | 78 % | 79 % | 79 % | 80 % | 80 % |
| U-Net: truth inside P10-P90 (target 80 %) | 81 % | 80 % | 79 % | 79 % | 79 % | 80 % |
| persistence: mean width-and-hit score (pinball, W/m²) | 15.4 | 19.0 | 23.7 | 27.1 | 29.6 | 32.9 |
| cloud motion: mean width-and-hit score (pinball, W/m²) | 14.4 | 17.6 | 22.6 | 26.3 | 29.1 | 33.4 |
| LightGBM: mean width-and-hit score (pinball, W/m²) | 13.7 | 16.2 | 20.0 | 22.7 | 24.7 | 27.8 |
| U-Net: mean width-and-hit score (pinball, W/m²) | 12.5 | 15.2 | 19.1 | 22.4 | 24.8 | 27.5 |
| persistence: bias (W/m²) | +1.8 | +3.6 | +7.2 | +11.1 | +14.6 | +20.0 |
| cloud motion: bias (W/m²) | +1.9 | +3.6 | +7.1 | +10.6 | +13.7 | +18.5 |
| LightGBM: bias (W/m²) | -0.9 | -0.0 | +0.5 | -0.2 | +1.6 | +1.8 |
| U-Net: bias (W/m²) | -8.8 | -14.5 | -16.8 | -22.7 | -26.1 | -20.9 |

## Ramps: radiation falls by 30% of clear sky or more within 60 min

| model | caught (POD) | false alarms (FAR) | CSI | 95 % interval of CSI |
|---|---|---|---|---|
| persistence | 0.00 | 0.00 | 0.000 | [0.000, 0.000] |
| cloud motion | 0.50 | 0.71 | 0.222 | [0.189, 0.246] |
| LightGBM | 0.50 | 0.66 | 0.253 | [0.223, 0.275] |
| U-Net | 0.42 | 0.61 | 0.256 | [0.224, 0.277] |

Persistence never predicts a change, so it catches no ramp.

## Figures

![scores.png](scores.png)

![daily.png](daily.png)

![case_20260922_1100.png](case_20260922_1100.png)

![case_20260922_1120.png](case_20260922_1120.png)

![case_20261001_1100.png](case_20261001_1100.png)
