# VMS Prospectivity Model Performance Report (Leak-Free Nested Spatial CV)

**Study area:** Bathurst Mining Camp, New Brunswick, Canada (`EPSG:2953`)  
**Coverage Rule:** Option B (`>= 80%` valid sanitized continuous features; excludes `uint8`-clipped `mag_rmi_bmc_combined1`)  
**Validation:** 5-fold Voronoi outer × 4-fold inner Nested Spatial Block CV (fold-internal median imputation & moderate SMOTE `0.35`)  

## 1. Option B Primary Model Performance (45 VMS Deposits, 476 Declustered GeoNB Negatives (>= 1,000 m))

| Model | Fold ROC-AUC (mean ± SD) | OOF ROC-AUC | Fold PR-AUC / AP (mean ± SD) | Calibrated Bal. Acc | OOF SR-AUC | Top 10% Capture | Top 20% Capture |
|---|---:|---:|---:|---:|---:|---:|---:|
| Random Forest | 0.5184 ± 0.2041 | 0.5539 | 0.1653 ± 0.1312 | 0.5327 ± 0.0770 | 0.5493 | 22.2% | 31.1% |
| XGBoost | 0.5632 ± 0.1186 | 0.5446 | 0.1706 ± 0.1094 | 0.5259 ± 0.0574 | 0.5407 | 24.4% | 28.9% |
| RF+XGB Consensus | 0.5435 ± 0.1802 | 0.5417 | 0.1598 ± 0.0987 | 0.5165 ± 0.0449 | 0.5381 | 24.4% | 31.1% |

## 2. Option B vs. Option A Sensitivity Baselines

| Configuration | Model | Pos / Total | Features | Fold ROC-AUC | Fold PR-AUC | OOF SR-AUC |
|---|---|---:|---:|---:|---:|---:|
| Option B (>=80% valid, 42 feat) | Random Forest | 45 / 521 | 42 | 0.5184 ± 0.2041 | 0.1653 ± 0.1312 | 0.5493 |
| Option B (>=80% valid, 42 feat) | XGBoost | 45 / 521 | 42 | 0.5632 ± 0.1186 | 0.1706 ± 0.1094 | 0.5407 |
| Option B (>=80% valid, 42 feat) | RF+XGB Consensus | 45 / 521 | 42 | 0.5435 ± 0.1802 | 0.1598 ± 0.0987 | 0.5381 |
| Option A-ZeroPadFree (34 feat, 0% NaN) | Random Forest | 45 / 521 | 34 | 0.4561 ± 0.1202 | 0.1037 ± 0.0687 | 0.4886 |
| Option A-ZeroPadFree (34 feat, 0% NaN) | XGBoost | 45 / 521 | 34 | 0.4854 ± 0.1104 | 0.1143 ± 0.0542 | 0.5471 |
| Option A-ZeroPadFree (34 feat, 0% NaN) | RF+XGB Consensus | 45 / 521 | 34 | 0.4522 ± 0.1245 | 0.1023 ± 0.0624 | 0.4864 |
| Option A-Strict Complete-Case (42 feat, 0 imp) | Random Forest | 33 / 267 | 42 | 0.5041 ± 0.1626 | 0.2234 ± 0.1820 | 0.5280 |
| Option A-Strict Complete-Case (42 feat, 0 imp) | XGBoost | 33 / 267 | 42 | 0.5862 ± 0.1526 | 0.2110 ± 0.1118 | 0.5339 |
| Option A-Strict Complete-Case (42 feat, 0 imp) | RF+XGB Consensus | 33 / 267 | 42 | 0.5404 ± 0.1596 | 0.2019 ± 0.1317 | 0.5338 |

## 3. Final Selected Hyperparameters
- **Random Forest:** `{'n_estimators': 154, 'max_depth': 15, 'min_samples_leaf': 5, 'max_features': 'sqrt'}`
- **XGBoost:** `{'n_estimators': 357, 'max_depth': 3, 'learning_rate': 0.0264716586677232, 'subsample': 0.9426072039030149, 'colsample_bytree': 0.8689576775531159, 'min_child_weight': 2, 'reg_alpha': 0.0344104644003437, 'reg_lambda': 0.7318510516727158, 'scale_pos_weight': 1.4232920540115297}`
