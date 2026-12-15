# VMS Prospectivity Model Performance Report (Leak-Free Nested Spatial CV)

**Study area:** Bathurst Mining Camp, New Brunswick, Canada (`EPSG:2953`)  
**Coverage Rule:** Option B (`>= 80%` valid sanitized continuous features; excludes `uint8`-clipped `mag_rmi_bmc_combined1`)  
**Validation:** 5-fold balanced geographic outer × 4-fold balanced geographic inner Nested Spatial Block CV with a 5 km buffer (fold-internal median imputation & moderate SMOTE `0.35`)

## 1. Option B Primary Model Performance (45 VMS Deposits, 476 Declustered GeoNB Negatives (>= 1,000 m))

| Model | Fold ROC-AUC (mean ± SD) | OOF ROC-AUC | Fold PR-AUC / AP (mean ± SD) | Calibrated Bal. Acc | OOF SR-AUC | Top 10% Capture | Top 20% Capture |
|---|---:|---:|---:|---:|---:|---:|---:|
| Random Forest | 0.4592 ± 0.0942 | 0.4548 | 0.1496 ± 0.1051 | 0.5351 ± 0.0675 | 0.4587 | 17.8% | 17.8% |
| XGBoost | 0.5050 ± 0.0487 | 0.4954 | 0.1252 ± 0.0415 | 0.5120 ± 0.0451 | 0.4958 | 8.9% | 20.0% |
| RF+XGB Consensus | 0.4685 ± 0.0724 | 0.4607 | 0.1128 ± 0.0333 | 0.5220 ± 0.0598 | 0.4641 | 13.3% | 20.0% |

## 2. Option B vs. Option A Sensitivity Baselines

| Configuration | Model | Pos / Total | Features | Fold ROC-AUC | Fold PR-AUC | OOF SR-AUC |
|---|---|---:|---:|---:|---:|---:|
| Option B (>=80% valid, 42 feat) | Random Forest | 45 / 521 | 42 | 0.4592 ± 0.0942 | 0.1496 ± 0.1051 | 0.4587 |
| Option B (>=80% valid, 42 feat) | XGBoost | 45 / 521 | 42 | 0.5050 ± 0.0487 | 0.1252 ± 0.0415 | 0.4958 |
| Option B (>=80% valid, 42 feat) | RF+XGB Consensus | 45 / 521 | 42 | 0.4685 ± 0.0724 | 0.1128 ± 0.0333 | 0.4641 |
| Option A-ZeroPadFree (34 feat, 0% NaN) | Random Forest | 45 / 521 | 34 | 0.4605 ± 0.0883 | 0.1124 ± 0.0347 | 0.4867 |
| Option A-ZeroPadFree (34 feat, 0% NaN) | XGBoost | 45 / 521 | 34 | 0.4776 ± 0.1104 | 0.1138 ± 0.0416 | 0.4905 |
| Option A-ZeroPadFree (34 feat, 0% NaN) | RF+XGB Consensus | 45 / 521 | 34 | 0.4655 ± 0.0997 | 0.1089 ± 0.0417 | 0.4789 |
| Option A-Strict Complete-Case (42 feat, 0 imp) | Random Forest | 33 / 267 | 42 | 0.5650 ± 0.1289 | 0.2580 ± 0.1145 | 0.5399 |
| Option A-Strict Complete-Case (42 feat, 0 imp) | XGBoost | 33 / 267 | 42 | 0.5862 ± 0.0729 | 0.2867 ± 0.1178 | 0.5849 |
| Option A-Strict Complete-Case (42 feat, 0 imp) | RF+XGB Consensus | 33 / 267 | 42 | 0.5810 ± 0.0972 | 0.2919 ± 0.1319 | 0.5677 |

## 3. Final Selected Hyperparameters
- **Random Forest:** `{'n_estimators': 209, 'max_depth': 18, 'min_samples_leaf': 11, 'max_features': 0.3}`
- **XGBoost:** `{'n_estimators': 416, 'max_depth': 3, 'learning_rate': 0.03445275138296277, 'subsample': 0.9847133248937566, 'colsample_bytree': 0.7089388926177855, 'min_child_weight': 1, 'reg_alpha': 0.00022561481767126274, 'reg_lambda': 0.8892288946833711, 'scale_pos_weight': 1.4757078955421454}`

## 4. Negative-Label Uncertainty Sensitivity

Feature-space dissimilarity uses average cosine distance from each eligible negative to the positive-deposit feature cloud. For every outer fold, scoring uses only training-fold positives; top/bottom quartile scenarios are equal-sized and retain the primary spatial folds.

| Configuration | Model | Pos / Total | Fold ROC-AUC | Fold PR-AUC | OOF SR-AUC |
|---|---|---:|---:|---:|---:|
| Option B (>=80% valid, 42 feat) | Random Forest | 45 / 521 | 0.4592 ± 0.0942 | 0.1496 ± 0.1051 | 0.4587 |
| Option B (>=80% valid, 42 feat) | XGBoost | 45 / 521 | 0.5050 ± 0.0487 | 0.1252 ± 0.0415 | 0.4958 |
| Option B (>=80% valid, 42 feat) | RF+XGB Consensus | 45 / 521 | 0.4685 ± 0.0724 | 0.1128 ± 0.0333 | 0.4641 |
| Dissimilarity top quartile | Random Forest | 45 / 173 | 0.8503 ± 0.1360 | 0.7639 ± 0.2414 | 0.7543 |
| Dissimilarity top quartile | XGBoost | 45 / 173 | 0.8175 ± 0.1735 | 0.7377 ± 0.2390 | 0.7365 |
| Dissimilarity top quartile | RF+XGB Consensus | 45 / 173 | 0.8631 ± 0.1427 | 0.7787 ± 0.2264 | 0.7543 |
| Dissimilarity bottom quartile | Random Forest | 45 / 162 | 0.7046 ± 0.0946 | 0.6492 ± 0.2997 | 0.6947 |
| Dissimilarity bottom quartile | XGBoost | 45 / 162 | 0.6828 ± 0.1305 | 0.6251 ± 0.3276 | 0.6672 |
| Dissimilarity bottom quartile | RF+XGB Consensus | 45 / 162 | 0.6993 ± 0.1162 | 0.6365 ± 0.3170 | 0.6798 |
| Random equal-size sample | Random Forest | 45 / 168 | 0.4610 ± 0.0769 | 0.3687 ± 0.1039 | 0.4950 |
| Random equal-size sample | XGBoost | 45 / 168 | 0.4236 ± 0.1499 | 0.3415 ± 0.1044 | 0.4555 |
| Random equal-size sample | RF+XGB Consensus | 45 / 168 | 0.4245 ± 0.1215 | 0.3566 ± 0.1079 | 0.4648 |

### Negative-Label Representativity by Spatial Fold

| Fold | Dissimilarity Stratum | Negatives | Mean Dissimilarity | Median Dissimilarity |
|---:|---:|---:|---:|---:|
| 0 | 1 | 1 | 0.210 | 0.210 |
| 0 | 2 | 40 | 0.252 | 0.253 |
| 0 | 3 | 55 | 0.392 | 0.378 |
| 1 | 0 | 6 | 0.173 | 0.179 |
| 1 | 1 | 20 | 0.206 | 0.208 |
| 1 | 2 | 46 | 0.253 | 0.258 |
| 1 | 3 | 23 | 0.355 | 0.303 |
| 2 | 0 | 42 | 0.169 | 0.169 |
| 2 | 1 | 36 | 0.204 | 0.203 |
| 2 | 2 | 13 | 0.237 | 0.235 |
| 2 | 3 | 4 | 0.650 | 0.590 |
| 3 | 0 | 22 | 0.172 | 0.172 |
| 3 | 1 | 22 | 0.196 | 0.194 |
| 3 | 2 | 16 | 0.250 | 0.253 |
| 3 | 3 | 35 | 0.383 | 0.355 |
| 4 | 0 | 27 | 0.173 | 0.174 |
| 4 | 1 | 18 | 0.192 | 0.191 |
| 4 | 2 | 12 | 0.257 | 0.260 |
| 4 | 3 | 38 | 0.436 | 0.408 |
