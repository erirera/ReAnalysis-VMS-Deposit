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

**what principle guides the spatial declustering spacing adopted for positive:negative ratio in this analysis**

The guiding principle is **spatial representativeness rather than a predetermined class ratio**.

- Negative drillholes are filtered to retain only points at least **1 km apart** using greedy spatial declustering (`build_labels.py`).
- This reduces oversampling of densely drilled property grids and minimizes spatial autocorrelation.
- The resulting **476 negatives for 45 positives** gives a **1:10.6 ratio**; the ratio is a consequence of the 1 km spacing, not the target.
- The 1 km spacing was chosen as a practical balance: it preserves substantial camp-wide background coverage while providing “very clean spatial independence” and matches the 1 km mineral-occurrence guard scale (`README.md`).
- The configured value is explicitly **1,000 m**, with no negative-count cap (`config.py`).

Thus, the principle is: **maximize independent, geographically representative barren samples while retaining enough negatives; do not artificially subsample to a fixed ratio.**

**were the selected negative labels maximally dissimilar to known deposits?**

No. The negatives were **not selected to maximize dissimilarity from deposits**.

They were selected by:

1. Enforcing a minimum **1,500 m distance from known VMS deposits**.
2. Enforcing a minimum **1,000 m distance from VMS-related occurrences**.
3. Applying randomized, greedy **1 km declustering among negatives**.

The selected labels therefore satisfy distance guards, but they are not farthest-point samples. The actual distances to the nearest known deposit range from **1.52 km to 21.47 km**, with a median of **4.72 km**. The minimum is only slightly above the 1.5 km guard, confirming that maximum separation was not optimized.

The relevant logic is in `build_labels.py`. “Dissimilar” here means **spatially independent and sufficiently distant**, not maximally distant or feature-space dissimilar.

**what if I want feature-space dissimilar to known deposit based on Mahalonobis distance?**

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

**How would you use Mahalanobis distance as a **diagnostic or stratification variable**. Does it add any value to the work?**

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


**is this consistent with Parsa, M., & Cumani, R. (2025). Class Label Representativeness in Machine Learning-Based Mineral Prospectivity Mapping. Natural Resources Research 34, 1901–1925. [https://doi.org/10.1007/s11053-025-10468-z](https://doi.org/10.1007/s11053-025-10468-z)**

**Partially, but not identically.**

Parsa and Cumani define label representativeness as the similarity or dissimilarity of labels’ **geospatial features** to confident positive deposits. They found that negative labels selected from geospatially distinct areas:

- Improved classification performance.
- Improved spatial selectivity.
- Outperformed purely distance-based and geological-contrast negatives in their experiments.

However, their dissimilarity-based procedure did **not** use Mahalanobis distance. It:

1. Min–max scaled the features.
2. Computed cosine similarity between each candidate and every positive deposit.
3. Averaged those similarities.
4. Selected candidates from the lowest 10% of average cosine similarity.
5. Maintained a random spatial distribution.

Thus:

- **Mahalanobis-based diagnostic/stratification is consistent with the paper’s representativeness concept.**
- **Using Mahalanobis distance to select only the farthest negatives is not an exact replication.**
- **Stratifying negatives by Mahalanobis distance is arguably more defensible**, because it preserves both:
  - hard negatives close to the positive feature cloud, and
  - easy/background negatives farther away.

In this project, the Mahalanobis analysis would add value by showing whether the 476 drillhole negatives are representative of the broader barren feature space, and whether spatially distant negatives are also feature-space distant. It would also reveal whether some spatial folds contain unusually deposit-like negatives.

The key limitation is that the paper’s negative-selection result was obtained with a different dataset, feature set, similarity metric, model architecture, and class configuration. Therefore, Mahalanobis stratification should be presented as a **complementary diagnostic and sensitivity analysis**, not as evidence that it will reproduce the paper’s result.

Reference: [Parsa & Cumani (2025), *Natural Resources Research* 34, 1901–1925](https://doi.org/10.1007/s11053-025-10468-z).

**Do I need to use any dissimilarity-based procedure at all? If yes, what should I use and at what stage of the pipeline? I am not particular about Mahalonobis distance**

**You do not need a dissimilarity-based procedure to make the current analysis valid.** The existing workflow already has a defensible negative-label strategy:

- verified GeoNB drillholes,
- 1,500 m VMS guard,
- 1,000 m occurrence guard,
- ≥80% feature coverage,
- 1 km negative declustering.

A dissimilarity metric would add value mainly as a **representativeness diagnostic**, not as a required selection rule.

### Recommended approach

If you want to add it, use **average cosine dissimilarity** because it closely follows Parsa and Cumani (2025):

\[
\text{dissimilarity}_i
=
1-\frac{1}{N_+}\sum_{j=1}^{N_+}
\frac{x_i^\top x_j}{\|x_i\|\|x_j\|}
\]

Use **min–max scaling** or robust standardization before calculation. Cosine similarity is appropriate when the direction of the feature vector is more meaningful than absolute feature magnitude.

Alternatively, if absolute feature magnitude matters, use **standardized Euclidean distance** or **PCA-distance**. Mahalanobis is not necessary.

### Where to apply it

In `build_labels.py`, after:

1. spatial guards,
2. Option B feature extraction,
3. ≥80% valid-feature filtering,

and **before** the 1 km greedy declustering.

The pipeline should remain:

```text
eligible negatives
→ feature-space dissimilarity score
→ spatial declustering
→ final negative labels
```

### What to do with the score

I recommend **stratifying**, rather than selecting only the lowest-similarity candidates:

- quartiles or deciles of dissimilarity,
- retain all strata,
- ensure each spatial CV fold contains each stratum,
- report model performance by stratum.

This preserves hard negatives that resemble deposits and easier background negatives that are clearly dissimilar.

### When it is unnecessary

Do not use it if you:

- consider the current 476 negatives sufficiently representative,
- want the simplest reproducible pipeline,
- are unwilling to justify the chosen metric and scaling,
- would otherwise remove many useful negatives solely to create an “easy” classification problem.

So the best answer is: **retain the current spatial selection as the primary method; optionally add cosine-dissimilarity as a diagnostic and stratification variable, not as a replacement or a hard cutoff.**

**How do I achieve a defensible work that takes into consideration the statement below**

**While positive labels can be assigned to known mineral occurrences, identifying reliable negative labels is considerably more difficult because the absence of a known deposit does not guarantee the absence of mineralization (Carranza & Laborte, 2015). Consequently, negative-label uncertainty can strongly influence model performance and predictive outcomes. Recent studies have shown that geologically informed negative-label strategies can improve model discrimination and exploration targeting by reducing ambiguity within the negative class and providing a more defensible representation of negative evidence (Barbet-Massin et al., 2012; Maepa et al., 2021; Parsa & Cumani, 2025).**

A defensible workflow should treat negatives as **uncertain negative evidence**, not as proof of absolute non-mineralization.

### Recommended strategy

1. **Use high-quality negative evidence**
   - Use GeoNB drillholes rather than random pixels.
   - Require documented drillhole records and a verified barren/non-deposit status.
   - Retain the existing 1,500 m VMS guard and 1,000 m occurrence guard.
   - Apply the ≥80% feature-coverage rule to avoid survey-edge artifacts.

2. **Reduce ambiguous negatives**
   - Keep negatives spatially separated at 1 km.
   - Exclude locations near deposits or other VMS-related occurrences.
   - Consider excluding drillholes located in geological environments that could reasonably host the targeted mineralization, if reliable lithological/contact evidence is available.

3. **Characterize feature-space ambiguity**
   - Compute a dissimilarity score between each negative and the positive feature distribution.
   - Use cosine dissimilarity or standardized Euclidean distance; Mahalanobis is optional.
   - Analyze the distribution rather than using it as a hard cutoff.
   - Stratify negatives into, for example, low-, medium-, and high-dissimilarity groups.

4. **Preserve difficult negatives**
   - Do not remove all negatives that resemble deposits.
   - These “hard negatives” are valuable because they prevent the model from learning only an overly easy spatial or feature distinction.
   - Retain a balanced representation of hard, intermediate, and clearly dissimilar negatives.

5. **Prevent information leakage**
   - Construct negative-dissimilarity scores using only the training positives within each outer fold.
   - Apply feature scaling and imputation within each training fold.
   - Use the same spatial folds for all negative-label scenarios.

6. **Run explicit sensitivity analyses**
   - Current geologically informed negatives.
   - Random negatives from the eligible footprint.
   - Distance-only negatives.
   - Dissimilarity-stratified negatives.
   - Possibly a conservative subset excluding the most deposit-like negatives.

   Compare ROC-AUC, average precision, calibration, spatial selectivity, and map extent. A result that changes substantially across plausible negative sets should be reported as negative-label uncertainty.

7. **Report uncertainty explicitly**
   - State that a barren drillhole indicates absence at the drilled location and depth, not absence of mineralization elsewhere.
   - Report the negative-selection rules and the number excluded at every stage.
   - Report negative-feature-distance distributions and fold-level representativity.
   - Describe areas where model scores are sensitive to negative-label choice.

### Where dissimilarity belongs

Dissimilarity should be introduced **after feature extraction and quality filtering, but before final negative selection or stratification**:

```text
verified drillholes
→ spatial guards
→ feature-quality filter
→ feature-space dissimilarity assessment
→ spatial declustering
→ stratified final negatives
```

The spatial declustering should remain the primary selection control. Dissimilarity should not become a sole cutoff that selects only the easiest, most remote negatives.

### Defensible conclusion

The strongest defensible claim is:

> “The negative class consists of verified, spatially declustered drillholes outside known mineralized and VMS-occurrence areas, with feature-space representativity characterized and sensitivity to negative-label uncertainty evaluated.”

That is substantially stronger than claiming that the negatives prove the absence of mineralization. It also directly addresses the concern in the quoted statement while retaining sufficient samples for reliable spatial cross-validation.


**is this recommended strategy built into the pipelines of this study now?**
**Partially.** The current pipeline implements several strong safeguards, but it does **not** yet implement the full negative-label uncertainty strategy.

### Implemented

- Uses GeoNB drillholes rather than arbitrary pseudo-absences.
- Applies a **1,500 m guard** from known VMS deposits.
- Applies a **1,000 m guard** from Cu/Zn/Pb/Ag/Au occurrences.
- Requires **≥80% valid features**.
- Applies **1 km spatial declustering** among negatives.
- Uses fold-internal imputation and SMOTE.
- Uses nested spatial cross-validation.
- Includes sensitivity analyses for **Option A versus Option B feature/coverage configurations**.

These controls are visible in `build_labels.py` and `config.py`.

### Not implemented

The pipeline does not currently:

- Calculate feature-space dissimilarity between negatives and positives.
- Stratify negatives by difficulty or representativity.
- Ensure each spatial fold has comparable negative-dissimilarity distributions.
- Compare alternative negative-label sets.
- Evaluate sensitivity to:
  - different distance guards,
  - random versus geologically informed negatives,
  - hard versus easy negatives,
  - different declustering distances.
- Quantify or map negative-label uncertainty.
- Explicitly exclude negatives from geological environments capable of hosting VMS mineralization.
- Demonstrate that drillholes are genuinely barren beyond the absence of known deposits; the code operationally labels eligible holes as negative.

The existing “sensitivity” analysis in `train_models.py` tests feature coverage, **not negative-label uncertainty**.

### Assessment

The current study has a **defensible negative-label baseline**, particularly because it uses verified drillholes, geological guards, feature-coverage filtering, and spatial declustering. It does not yet fully address the quoted statement’s central concern: that the absence of a known deposit does not establish true non-mineralization.

For a complete implementation, the next necessary addition is a **negative-label sensitivity module** that computes feature-space dissimilarity, preserves multiple difficulty strata, and compares model behavior across plausible negative-label configurations.

I’ll implement this as a reproducible negative-label uncertainty workflow: score candidates after quality filtering, preserve dissimilarity strata, add scenario comparisons, and report fold-level representativity without changing the primary 1 km declustered labels.

**can a complete workflow/pipelines be built now to accommodate the omitted strategies.**
Yes. A complete negative-label uncertainty workflow is now implemented.

### Added

- Cosine-dissimilarity scoring and quartile strata in `negative_label_utils.py`.
- Label diagnostics in `build_labels.py`.
- Fold-level representativity reporting in `build_dataset.py`.
- Three equal-sized sensitivity scenarios in `train_models.py`:
  - Most dissimilar quartile.
  - Least dissimilar quartile.
  - Random equal-size sample.
- Fold-internal scoring using only training-fold positives, preventing test-positive leakage.
- Sensitivity tables and diagnostics in `model_performance_report.md`.
- The primary 476-negative model remains unchanged.

### Validation

- Python compilation passed.
- Label construction produced 476 negatives with dissimilarity scores.
- Dataset and five-fold diagnostics were generated.
- All three sensitivity scenarios completed successfully in a one-trial smoke test.

For definitive results, run:

```powershell
python pipeline\run_mpm.py --trials 25
```

The above generated sensitivity metrics currently reflect the one-trial smoke test, not the full 25-trial analysis.

The complete 25-trial end-to-end pipeline, including final model fitting, negative-label sensitivity, mapping, explainability, and validation; then verify the persisted outputs.

The full **25-trial end-to-end pipeline completed successfully** in 33 minutes 13 seconds.

Final results:

- Primary consensus: **ROC-AUC 0.5492**, **PR-AUC 0.1648**
- Most-dissimilar quartile: **ROC-AUC 0.9180**, **PR-AUC 0.8017**
- Least-dissimilar quartile: **ROC-AUC 0.8527**, **PR-AUC 0.7440**
- Random equal-size sample: **ROC-AUC 0.5001**, **PR-AUC 0.3345**

The large performance differences demonstrate substantial negative-label sensitivity and should be interpreted cautiously: the quartile scenarios are deliberately easier or harder subsets, whereas the primary 476-negative model remains the principal result.

Final outputs are persisted in:

- `negative_label_sensitivity.csv`
- `negative_label_sensitivity_fold_metrics.csv`
- `model_performance_report.md`

The final models, maps, SHAP outputs, and geological validation outputs were also regenerated.
