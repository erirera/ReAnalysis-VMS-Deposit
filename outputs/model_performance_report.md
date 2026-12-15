# VMS Prospectivity Model Performance Report (Leak-Free Nested Spatial CV)

> **Historical artifact:** The metrics below were generated with the former Voronoi fold design. Re-run the full training workflow to regenerate them with the current balanced, 5 km-buffered spatial folds.

**Study area:** Bathurst Mining Camp, New Brunswick, Canada (`EPSG:2953`)  
**Coverage Rule:** Option B (`>= 80%` valid sanitized continuous features; excludes `uint8`-clipped `mag_rmi_bmc_combined1`)  
**Validation:** 5-fold Voronoi outer × 4-fold inner Nested Spatial Block CV (fold-internal median imputation & moderate SMOTE `0.35`)  

## 1. Option B Primary Model Performance (45 VMS Deposits, 476 Declustered GeoNB Negatives (>= 1,000 m))

| Model | Fold ROC-AUC (mean ± SD) | OOF ROC-AUC | Fold PR-AUC / AP (mean ± SD) | Calibrated Bal. Acc | OOF SR-AUC | Top 10% Capture | Top 20% Capture |
|---|---:|---:|---:|---:|---:|---:|---:|
| Random Forest | 0.5333 ± 0.1896 | 0.5781 | 0.1665 ± 0.1310 | 0.5430 ± 0.0858 | 0.5714 | 24.4% | 33.3% |
| XGBoost | 0.5611 ± 0.1484 | 0.5201 | 0.1969 ± 0.1361 | 0.5714 ± 0.1072 | 0.5184 | 22.2% | 26.7% |
| RF+XGB Consensus | 0.5492 ± 0.1808 | 0.5437 | 0.1648 ± 0.1097 | 0.5327 ± 0.0770 | 0.5400 | 22.2% | 31.1% |

## 2. Option B vs. Option A Sensitivity Baselines

| Configuration | Model | Pos / Total | Features | Fold ROC-AUC | Fold PR-AUC | OOF SR-AUC |
|---|---|---:|---:|---:|---:|---:|
| Option B (>=80% valid, 42 feat) | Random Forest | 45 / 521 | 42 | 0.5333 ± 0.1896 | 0.1665 ± 0.1310 | 0.5714 |
| Option B (>=80% valid, 42 feat) | XGBoost | 45 / 521 | 42 | 0.5611 ± 0.1484 | 0.1969 ± 0.1361 | 0.5184 |
| Option B (>=80% valid, 42 feat) | RF+XGB Consensus | 45 / 521 | 42 | 0.5492 ± 0.1808 | 0.1648 ± 0.1097 | 0.5400 |
| Option A-ZeroPadFree (34 feat, 0% NaN) | Random Forest | 45 / 521 | 34 | 0.4672 ± 0.1280 | 0.1080 ± 0.0708 | 0.4970 |
| Option A-ZeroPadFree (34 feat, 0% NaN) | XGBoost | 45 / 521 | 34 | 0.4851 ± 0.0429 | 0.1038 ± 0.0504 | 0.5253 |
| Option A-ZeroPadFree (34 feat, 0% NaN) | RF+XGB Consensus | 45 / 521 | 34 | 0.4668 ± 0.1020 | 0.1034 ± 0.0605 | 0.4870 |
| Option A-Strict Complete-Case (42 feat, 0 imp) | Random Forest | 33 / 267 | 42 | 0.4879 ± 0.1209 | 0.2098 ± 0.1666 | 0.5195 |
| Option A-Strict Complete-Case (42 feat, 0 imp) | XGBoost | 33 / 267 | 42 | 0.5509 ± 0.1235 | 0.2298 ± 0.1711 | 0.5461 |
| Option A-Strict Complete-Case (42 feat, 0 imp) | RF+XGB Consensus | 33 / 267 | 42 | 0.5095 ± 0.1332 | 0.2232 ± 0.1798 | 0.5300 |

## 3. Final Selected Hyperparameters
- **Random Forest:** `{'n_estimators': 185, 'max_depth': 13, 'min_samples_leaf': 10, 'max_features': 'sqrt'}`
- **XGBoost:** `{'n_estimators': 256, 'max_depth': 3, 'learning_rate': 0.11548399147694773, 'subsample': 0.8598573444998068, 'colsample_bytree': 0.5721193142279084, 'min_child_weight': 1, 'reg_alpha': 0.0006663188955878184, 'reg_lambda': 0.019815637572811923, 'scale_pos_weight': 3.4324023172440388}`

## 4. Negative-Label Uncertainty Sensitivity

Feature-space dissimilarity uses average cosine distance from each eligible negative to the positive-deposit feature cloud. For every outer fold, scoring uses only training-fold positives; top/bottom quartile scenarios are equal-sized and retain the primary spatial folds.

| Configuration | Model | Pos / Total | Fold ROC-AUC | Fold PR-AUC | OOF SR-AUC |
|---|---|---:|---:|---:|---:|
| Option B (>=80% valid, 42 feat) | Random Forest | 45 / 521 | 0.5333 ± 0.1896 | 0.1665 ± 0.1310 | 0.5714 |
| Option B (>=80% valid, 42 feat) | XGBoost | 45 / 521 | 0.5611 ± 0.1484 | 0.1969 ± 0.1361 | 0.5184 |
| Option B (>=80% valid, 42 feat) | RF+XGB Consensus | 45 / 521 | 0.5492 ± 0.1808 | 0.1648 ± 0.1097 | 0.5400 |
| Dissimilarity top quartile | Random Forest | 45 / 204 | 0.8752 ± 0.1152 | 0.7400 ± 0.2386 | 0.8029 |
| Dissimilarity top quartile | XGBoost | 45 / 204 | 0.9180 ± 0.0889 | 0.8028 ± 0.2073 | 0.8186 |
| Dissimilarity top quartile | RF+XGB Consensus | 45 / 204 | 0.9180 ± 0.0888 | 0.8017 ± 0.2091 | 0.8182 |
| Dissimilarity bottom quartile | Random Forest | 45 / 157 | 0.8498 ± 0.1757 | 0.7388 ± 0.2796 | 0.6773 |
| Dissimilarity bottom quartile | XGBoost | 45 / 157 | 0.8392 ± 0.1750 | 0.7308 ± 0.2714 | 0.6582 |
| Dissimilarity bottom quartile | RF+XGB Consensus | 45 / 157 | 0.8527 ± 0.1722 | 0.7440 ± 0.2600 | 0.6742 |
| Random equal-size sample | Random Forest | 45 / 167 | 0.4836 ± 0.0448 | 0.3341 ± 0.1449 | 0.5379 |
| Random equal-size sample | XGBoost | 45 / 167 | 0.5036 ± 0.0912 | 0.3584 ± 0.1315 | 0.5272 |
| Random equal-size sample | RF+XGB Consensus | 45 / 167 | 0.5001 ± 0.0695 | 0.3345 ± 0.1473 | 0.5381 |

### Negative-Label Representativity by Spatial Fold

| Fold | Dissimilarity Stratum | Negatives | Mean Dissimilarity | Median Dissimilarity |
|---:|---:|---:|---:|---:|
| 0 | 0 | 1 | 0.159 | 0.159 |
| 0 | 1 | 3 | 0.216 | 0.216 |
| 0 | 2 | 29 | 0.251 | 0.251 |
| 0 | 3 | 49 | 0.398 | 0.389 |
| 1 | 0 | 39 | 0.171 | 0.171 |
| 1 | 1 | 40 | 0.201 | 0.202 |
| 1 | 2 | 11 | 0.237 | 0.235 |
| 1 | 3 | 4 | 0.524 | 0.531 |
| 2 | 0 | 18 | 0.173 | 0.173 |
| 2 | 1 | 24 | 0.200 | 0.200 |
| 2 | 2 | 7 | 0.235 | 0.228 |
| 2 | 3 | 4 | 0.554 | 0.515 |
| 3 | 0 | 1 | 0.179 | 0.179 |
| 3 | 1 | 10 | 0.214 | 0.217 |
| 3 | 2 | 54 | 0.254 | 0.259 |
| 3 | 3 | 28 | 0.355 | 0.302 |
| 4 | 0 | 38 | 0.171 | 0.171 |
| 4 | 1 | 20 | 0.191 | 0.188 |
| 4 | 2 | 26 | 0.254 | 0.256 |
| 4 | 3 | 70 | 0.407 | 0.378 |
