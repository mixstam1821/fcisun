# How the scores are made, and how to read them

## The rules

1. **Time.** T is the end of the FCI scan. All inputs end at or before T. The target is the truth at T + lead. A test destroys the later scans and checks that the input stays the same.
2. **Split.** Whole days, with at least one empty day between two splits.
3. **Three jobs, three sets.** Training days fit the models. Validation days stop the training, set the bands and the ramp threshold, and answer the go/no-go question. Test days are used once.
4. **Same start for all.** Persistence, cloud motion, LightGBM and U-Net all start from `kc_now`, which is estimated from the image. Nobody gets the truth of "now" as input.
5. **Full scenes** in W/m², not selected patches.
6. **Days are the sample.** Two neighbouring pixels are nearly the same measurement. So the 95 % intervals come from drawing whole days again and again. With 8 days they are wide, and that is honest.

## The models

| name | idea |
|---|---|
| persistence | clouds stand still |
| cloud motion | clouds move on as in the last 30 min |
| LightGBM | corrects cloud motion pixel by pixel |
| U-Net | corrects cloud motion with the whole picture |

## The numbers

| number | meaning | good |
|---|---|---|
| RMSE | typical error in W/m²; big errors count more | smaller |
| "+12 % [+5, +18]" | 12 % smaller RMSE than the other model, interval 5 to 18 | interval above 0 |
| cloud-exposed | only pixels with a cloud within about 50 km at T | **compare models here** |
| bias | mean error | near 0 |
| truth inside P10-P90 | how often the band holds | near 80 % |
| pinball | sharp **and** right bands | smaller |
| ramp POD | share of real fast falls that were predicted | higher |
| ramp FAR | share of ramp warnings that were wrong | lower |

"Cloud-exposed" is decided from the image at T, never from what happened later. Otherwise the score would be selected by the result.

## What is normal

- The error grows with the lead time. The U-Net should win most after 60 minutes. At 15 minutes cloud motion is hard to beat.
- Maps of the mean get smoother with time. This is not a bug: when the place of a cloud is uncertain, the best mean is a soft one. For risk, use P10.
- New clouds over mountains are the hardest case.

## What is not proven by a good test

- That it works in another year, or in winter if winter was not in the test.
- That it is right at a ground sensor: use `fcisun station`.
- That it works in another country: see [TRANSFER.md](TRANSFER.md).
