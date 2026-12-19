# ReAnalysis-VMS-Deposit
## Retained-data positive-only MPM (current version)

The retained evidence subset contains 25 processed till-geochemistry rasters (17
elements plus 4 PCA and 4 factor-analysis surfaces) and 11 raw geophysical rasters.
The current pipeline:

1. Extracts these 36 evidence layers at the 45 positive VMS deposits.
2. Assigns positive deposits to five spatial folds for held-out diagnostics.
3. Fits a standardized positive-evidence similarity model.
4. Produces chunked 100 m prospectivity-map candidates without using drillholes or
   other pseudo-negative labels.

Run it with:

```bash
python pipeline/run_mpm.py
```

Outputs include `outputs/mpm_positive_similarity.tif`,
`outputs/mpm_positive_spatial_cv.csv`, and
`data/processed/training_dataset/mpm_positive_training_data.csv`.
The saved model is `models/mpm_positive_similarity.joblib`.

This is intentionally a positive-evidence similarity model, not a calibrated
supervised mineral prospectivity model. It does not imply that areas are barren,
and it must not be interpreted as such without supplied, documented negative
labels. Genuine negative-label handling should be added only when the required
negative evidence is available.
