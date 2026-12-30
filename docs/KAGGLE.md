# Train on a free Kaggle GPU

Only the training runs on Kaggle. Patches, calibration and evaluation stay on your computer.

1. Push the repository to GitHub first (the notebook installs fcisun from there).
2. On your computer, after `fcisun dataset`:
   ```bash
   fcisun pack patches -c experiment.toml          # fcisun-patches.zip
   ```
   About 1 MB per patch. For 4000 patches expect about 4-5 GB. The free storage and the free GPU hours have limits: look at your Kaggle account page.
3. Kaggle: **Create > New Dataset**, upload the zip, keep it **private** (the satellite data are not yours to publish).
4. **Create > New Notebook > File > Import Notebook**, choose `notebooks/kaggle_train.ipynb`.
5. Right side: **Add Input** (your dataset), **Accelerator: GPU T4 x2**, **Internet: on**.
6. Run all cells. For a long run use **Save Version > Save & Run All**: it goes on when you close the browser.
7. Download `best.pt`, `run.json`, `history.csv` from the output into `work/runs/main/`. This folder already holds `kc_now.txt` and `lightgbm.txt`.
8. On your computer:
   ```bash
   fcisun calibrate -c experiment.toml
   fcisun evaluate  -c experiment.toml --split val
   ```

**Important:** `best.pt` belongs to the `kc_now.txt` and the patches it was trained with. If you run `gonogo` or `baselines` again with other days, make new
patches and train again.
