# Bathurst Mining Camp VMS MPM — Pipeline Run Summary

`python pipeline/run_mpm.py` completed end-to-end across all 10 pipeline steps (`2014.8 s` total, exit code `0`).

---

## 1. Study Area Mask, Labels & Dataset Assembly

* **Option B active footprint (`>= 80%` valid sanitized features, 42 layers)**: `461,226` cells (**`4,612.3 km²`**) in `data/processed/bmc_valid_mask_100m.tif` (vs. `163,126` cells / `1,631.3 km²` for Option A `100%` complete coverage).
* **Labels**: **45** known VMS positives (`data/processed/labels/vms_positive_labels.gpkg`) and **476** clean GeoNB drillhole negatives (`data/processed/labels/barren_negative_labels.gpkg`) passing `>= 1,500 m` VMS guard, `>= 1,000 m` `Cu/Zn/Pb/Ag/Au` occurrence guard, Option B `>= 80%` coverage, and `>= 1,000 m` spatial declustering (`1 : 10.6`).
* **5-Fold Voronoi Spatial CV Blocks**: Fold 0 (`5/87`), Fold 1 (`18/112`), Fold 2 (`5/58`), Fold 3 (`3/96`), Fold 4 (`14/168`).

---

## 2. Leak-Free Nested Spatial CV & Option A Sensitivity Results

From [`outputs/model_performance_report.md`](outputs/model_performance_report.md) and [`models/sensitivity_optionA_vs_optionB.csv`](models/sensitivity_optionA_vs_optionB.csv):

| Configuration | Model | Pos / Total | Features | Fold ROC-AUC | OOF ROC-AUC | Fold PR-AUC (AP) | OOF SR-AUC |
|---|---|---:|---:|---:|---:|---:|---:|
| **Option B (`>= 80%`, primary)** | Random Forest | 45 / 521 | 42 | `0.5184 ± 0.2041` | `0.5539` | `0.1653 ± 0.1312` | `0.5493` |
| **Option B (`>= 80%`, primary)** | XGBoost | 45 / 521 | 42 | **`0.5632 ± 0.1186`** | `0.5446` | **`0.1706 ± 0.1094`** | `0.5407` |
| **Option B (`>= 80%`, primary)** | RF+XGB Consensus | 45 / 521 | 42 | `0.5435 ± 0.1802` | `0.5417` | `0.1598 ± 0.0987` | `0.5381` |
| **Option A-ZeroPadFree** (`0%` NaN/pad) | Random Forest | 45 / 521 | 34 | `0.4561 ± 0.1202` | `0.4875` | `0.1037 ± 0.0687` | `0.4886` |
| **Option A-ZeroPadFree** (`0%` NaN/pad) | XGBoost | 45 / 521 | 34 | `0.4854 ± 0.1104` | `0.5516` | `0.1143 ± 0.0542` | `0.5471` |
| **Option A-Strict** (complete cases, `0` imp) | Random Forest | 33 / 267 | 42 | `0.5041 ± 0.1626` | `0.5320` | `0.2234 ± 0.1820` | `0.5280` |
| **Option A-Strict** (complete cases, `0` imp) | XGBoost | 33 / 267 | 42 | **`0.5862 ± 0.1526`** | `0.5387` | `0.2110 ± 0.1118` | `0.5339` |

**Interpretation:**
* **Option B tracks Option A-Strict closely** (`0.5632` vs `0.5862` XGB Fold ROC-AUC), confirming results are not inflated by missingness or border padding.
* **Dropping all radiometric & `gra_ggr_hgm_bmc` layers (Option A-ZeroPadFree)** degrades Fold ROC-AUC (`0.456–0.485`) and PR-AUC (`0.104–0.114`), showing radiometric and gravity gradient layers add real predictive signal.
* Removing pre-CV SMOTE leakage and survey-edge pseudo-absences exposes how challenging spatial generalization is when separating 45 VMS deposits from **drilled non-deposit exploration targets** (`476` GeoNB holes) without bedrock lithology/contact layers (`0.086` base prevalence vs. `0.171` XGB PR-AUC).

---

## 3. Top Probability-Space SHAP Drivers

From [`outputs/shap/shap_report_rf.txt`](outputs/shap/shap_report_rf.txt) and [`outputs/shap/shap_report_xgb.txt`](outputs/shap/shap_report_xgb.txt):
* **Random Forest (Top 5)**: `geochem_bi_ppm_idw` (`0.0249`), `geochem_pca_pc2_idw` (`0.0195`), `gra_ggr_as_bmc` (`0.0193`), `mag_rmi_thg_bmc` (`0.0147`), `geochem_ni_ppm_idw` (`0.0144`).
* **XGBoost (Top 5)**: `geochem_bi_ppm_idw` (`0.0269`), `geochem_mo_ppm_idw` (`0.0236`), `rad_th_k_bmc` (`0.0227`), `gra_ggr_as_bmc` (`0.0219`), `mag_rmi_thg_bmc` (`0.0204`).

---

## 4. Camp-Wide Prospectivity, Target Extraction & Independent GeoNB Validation

* **Prediction-Area (P-A) Curves** ([`outputs/validation/camp_pa_summary.csv`](outputs/validation/camp_pa_summary.csv), [`outputs/validation/prediction_area_curve.png`](outputs/validation/prediction_area_curve.png)):
  * **Known VMS deposits (`n = 45`, in-sample)**: SR-AUC = `0.9629` (RF), `0.9692` (XGB), `0.9703` (Consensus) — `71.1%` / `80.0%` / `82.2%` captured in top 5% area.
  * **Independent GeoNB VMS-commodity occurrences (`n = 629`, `>= 500 m` from training deposits)**: SR-AUC = `0.6119` (RF), **`0.6269` (XGB)**, `0.6245` (Consensus) — capturing `~17.6%` in top 10% and `~30.6%` in top 20% (**~1.5×–1.8× enrichment over random**).
* **Top-5% Target Polygons (`>= 0.04 km²`, tagged with sensor coverage)** in [`outputs/validation/target_validation_summary.csv`](outputs/validation/target_validation_summary.csv):
  * **RF+XGB Consensus** (`269` targets, `226.29 km²`, cutoff `0.486`): `64` Confirmed/Brownfield, `102` Occurrence-Backed Extension, `91` Under-Explored Greenfield, `12` Drilled/Tested Anomaly (notably `TGT_002` with 7 independent VMS occurrences and `TGT_006` with 2 occurrences and 0 drillholes within 1 km).
  * **Random Forest** (`183` targets, `228.52 km²`, cutoff `0.512`): `45` Confirmed, `62` Occurrence-Backed, `68` Greenfield, `8` Drilled.
  * **XGBoost** (`364` targets, `223.83 km²`, cutoff `0.493`): `83` Confirmed, `141` Occurrence-Backed, `120` Greenfield, `20` Drilled.

---

## Key Output Artifacts

* **Models**: `models/rf_best_model.joblib`, `models/xgb_best_model.joblib`, [`models/oof_predictions.csv`](models/oof_predictions.csv), [`models/nested_cv_summary.csv`](models/nested_cv_summary.csv)
* **Maps & Rasters**: [`outputs/rf_prospectivity_map.png`](outputs/rf_prospectivity_map.png), [`outputs/xgb_prospectivity_map.png`](outputs/xgb_prospectivity_map.png), [`outputs/consensus_prospectivity_map.png`](outputs/consensus_prospectivity_map.png), [`outputs/rf_uncertainty_map.png`](outputs/rf_uncertainty_map.png), [`outputs/sensor_coverage_map.png`](outputs/sensor_coverage_map.png)
* **Evaluation & SHAP**: [`outputs/evaluation_curves.png`](outputs/evaluation_curves.png), [`outputs/spatial_cv_folds_map.png`](outputs/spatial_cv_folds_map.png), [`outputs/shap/shap_summary_rf.png`](outputs/shap/shap_summary_rf.png), [`outputs/shap/shap_summary_xgb.png`](outputs/shap/shap_summary_xgb.png)
* **Targets & Validation**: `outputs/validation/validated_targets.gpkg`, [`outputs/validation/target_validation_summary.csv`](outputs/validation/target_validation_summary.csv)

I’ll trace where the positive-to-negative sampling ratio and declustering spacing are defined, then explain the governing rule from the implementation or documentation.

Search for `decluster|decluster|positive.?negative|positive.*negative|negatives|positives...`

Find files matching `**/*.{md,r,py,qmd,ipynb,R,txt,yml,yaml,json,csv}`

Requested chat rename
Completed with input: {
  "title": "Spatial declustering principle",
  "automatic": true
}

Read , lines 1 to 115
Completed with input: {
  "path": "C:\\Users\\delef\\.gemini\\antigravity\\bathurst VMS\\ReAnalysis-VMS-Deposit\\pipeline\\02_labels\\build_labels.py",
  "view_range": [
    1,
    115
  ]
}

Read , lines 45 to 65
Completed with input: {
  "path": "C:\\Users\\delef\\.gemini\\antigravity\\bathurst VMS\\ReAnalysis-VMS-Deposit\\pipeline\\config.py",
  "view_range": [
    45,
    65
  ]
}

Read , lines 35 to 72
Completed with input: {
  "path": "C:\\Users\\delef\\.gemini\\antigravity\\bathurst VMS\\ReAnalysis-VMS-Deposit\\README.md",
  "view_range": [
    35,
    72
  ]
}

Read , lines 145 to 220
Completed with input: {
  "path": "C:\\Users\\delef\\.gemini\\antigravity\\bathurst VMS\\ReAnalysis-VMS-Deposit\\pipeline\\03_training\\train_models.py",
  "view_range": [
    145,
    220
  ]
}

The guiding principle is **spatial representativeness rather than a predetermined class ratio**.

- Negative drillholes are filtered to retain only points at least **1 km apart** using greedy spatial declustering (`build_labels.py`).
- This reduces oversampling of densely drilled property grids and minimizes spatial autocorrelation.
- The resulting **476 negatives for 45 positives** gives a **1:10.6 ratio**; the ratio is a consequence of the 1 km spacing, not the target.
- The 1 km spacing was chosen as a practical balance: it preserves substantial camp-wide background coverage while providing “very clean spatial independence” and matches the 1 km mineral-occurrence guard scale (`README.md`).
- The configured value is explicitly **1,000 m**, with no negative-count cap (`config.py`).

Thus, the principle is: **maximize independent, geographically representative barren samples while retaining enough negatives; do not artificially subsample to a fixed ratio.**

I’ll check the negative-selection algorithm and the resulting distances from known deposits to distinguish “spatially separated” from “maximally dissimilar.”

Search for `distance\(|VMS_GUARD|OCCURRENCE_GUARD|kept|decluster`

Find files matching `data/**/*.gpkg`

Read , lines 54 to 112
Completed with input: {
  "path": "C:\\Users\\delef\\.gemini\\antigravity\\bathurst VMS\\ReAnalysis-VMS-Deposit\\pipeline\\02_labels\\build_labels.py",
  "view_range": [
    54,
    112
  ]
}

Ran terminal command: python -c "import geopandas as gpd, numpy as np; p=gpd.read_file(r'data\processed\labels\vms_positive_labels.gpkg'); n=gpd.read_file(r'data\processed\labels\barren_negative_labels.gpkg'); d=np.array([q.distance(p.geometry).min() for q in n.geometry]); print('n=',len(n)); print('distance_to_nearest_deposit_m min/median/mean/max=',*(round(x,1) for x in (d.min(),np.median(d),d.mean(),d.max()))); print('quantiles=',dict(zip([25,50,75,90,95,99],np.round(np.percentile(d,[25,50,75,90,95,99]),1))))"

No. The negatives were **not selected to maximize dissimilarity from deposits**.

They were selected by:

1. Enforcing a minimum **1,500 m distance from known VMS deposits**.
2. Enforcing a minimum **1,000 m distance from VMS-related occurrences**.
3. Applying randomized, greedy **1 km declustering among negatives**.

The selected labels therefore satisfy distance guards, but they are not farthest-point samples. The actual distances to the nearest known deposit range from **1.52 km to 21.47 km**, with a median of **4.72 km**. The minimum is only slightly above the 1.5 km guard, confirming that maximum separation was not optimized.

The relevant logic is in `build_labels.py`. “Dissimilar” here means **spatially independent and sufficiently distant**, not maximally distant or feature-space dissimilar.

You could use **Mahalanobis distance to the positive-deposit feature cloud** as an additional negative-selection criterion:

\[
d_i=\min_{j\in\text{deposits}}
\sqrt{(x_i-x_j)^T\Sigma^{-1}(x_i-x_j)}
\]

For each eligible drillhole, select those with the largest \(d_i\), after applying the existing spatial guards and 1 km declustering.

Important implementation considerations:

- With only **45 positives and 42 features**, the covariance matrix is singular; use a **shrinkage covariance** estimator or PCA-reduced feature space.
- Prefer the **nearest-deposit Mahalanobis distance**, rather than distance to a single centroid, because deposits may form several geological clusters.
- Use a **fold-internal positive set** when selecting labels for cross-validation; otherwise the selection can leak information across folds.
- Handle missing features consistently. Since the current pipeline uses fold-internal median imputation, selection should either use a separate robust imputation scheme or a feature subset with complete coverage.
- Selecting only the farthest candidates would create **easy negatives**, potentially inflating validation performance and excluding representative barren geology.
- A better design is to retain spatial coverage and sample across Mahalanobis-distance strata, emphasizing—but not exclusively selecting—distant negatives. This provides both **hard negatives** near the positive feature distribution and **background negatives** farther away.

For the current objective, I would use Mahalanobis distance as a **diagnostic or stratification variable**, not as the sole label-selection rule. The existing 1 km spatial declustering remains the primary safeguard against clustering bias.

Yes, it can add value, but mainly as a **diagnostic of negative-label representativity**, not as a replacement for spatial declustering.

### Diagnostic use

Compute a robust Mahalanobis distance for each eligible negative relative to the positive feature distribution:

\[
d_i=\sqrt{(x_i-\mu_+)^\top \Sigma_+^{-1}(x_i-\mu_+)}
\]

Because there are 45 positives and 42 features, use:

- Ledoit–Wolf shrinkage covariance, or
- PCA-reduced features with a covariance estimated on positive samples.

Then examine:

- Distribution of negative distances.
- Percentage of negatives near the positive feature cloud.
- Whether selected negatives cover the full feature-space range.
- Whether spatial folds have comparable distance distributions.
- Whether model errors or false positives concentrate in low-distance negatives.

This would reveal whether the negatives are mostly “easy” background samples or whether they include geologically ambiguous, deposit-like samples.

### Stratification use

Divide the 476 negatives into, for example, four Mahalanobis-distance strata:

| Stratum | Meaning |
|---|---|
| Lowest 25% | Hard negatives: most deposit-like |
| 25–50% | Moderately similar |
| 50–75% | Moderately dissimilar |
| Highest 25% | Strong background negatives |

Preserve all four strata in:

- Spatial CV folds.
- Training and validation samples.
- Reported model-performance summaries.

This ensures that evaluation includes both difficult and clearly barren cases without deliberately selecting only the farthest negatives.

### Does it add value?

It adds value if the goal is to answer:

- Are the negatives representative of the entire non-deposit feature space?
- Are spatially distant negatives also feature-space distant?
- Does model performance depend heavily on easy versus hard negatives?
- Are some spatial folds disproportionately composed of deposit-like negatives?

It adds little value if used only to rank or select negatives. A maximum-distance rule would preferentially choose feature-space outliers, which may create artificially easy classification and distort the prospectivity model’s estimated background distribution.

Therefore, I would use Mahalanobis distance as a **post-selection diagnostic and stratification variable**, while retaining the existing spatial guards and 1 km declustering as the primary label-selection principles.
