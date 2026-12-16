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

**how did you divide the study area for the spatial cross validation**

The repository uses a two-level scheme: deposit-anchored Voronoi regions for the outer folds and a separate coordinate-based split for the inner folds. I’m checking the exact clustering and fold-allocation details so the distinction is precise.

The study area was divided using **5 spatial Voronoi-style blocks** for the outer cross-validation:

- A **K-means clustering** with five clusters was fitted using only the coordinates of the 45 VMS deposits.
- The resulting five cluster centers were used to assign **every sample—deposits and barren drillholes—to its nearest cluster**.
- Thus, each fold represents a geographic region, and each fold contains at least one deposit.
- The folds were **not equal in area or sample count**; their sizes were 87, 112, 58, 96, and 168 samples respectively.
- There was **no explicit distance buffer** between training and validation folds.

For each outer fold, the inner hyperparameter tuning used another **4-fold spatial split**, again generated by K-means on the deposits remaining in that outer training set.

Implementation: `build_dataset.py` and `train_models.py`.

**Why? Is this best approach?**
It was chosen because the dataset has only **45 positive deposits**, and random cross-validation would allow nearby deposits and drillholes to appear in both training and validation, producing optimistic performance through spatial autocorrelation.

The approach:

1. Cluster the 45 deposits into five geographic groups.
2. Assign every point—including negatives—to the nearest deposit cluster.
3. Use one cluster as the validation fold and the other four for training.
4. Repeat this process for each fold.

This is a reasonable **pragmatic spatial blocking method**, particularly because every fold contains deposits and the implementation is reproducible.

It is **not necessarily the best possible approach**. Important limitations are:

- The fold boundaries are determined only by positive deposits, so the resulting blocks may not represent the study area’s natural spatial structure.
- The five folds have very different sample sizes: **58–168 samples**.
- Fold 3 has only **3 positive deposits**, which makes its metrics especially unstable.
- There is no explicit **buffer or exclusion zone** around the validation fold, so training samples near a test deposit may still be spatially correlated with it.
- K-means creates compact regions but does not explicitly enforce equal sample counts or balanced positive/negative distributions.
- “Voronoi” is somewhat imprecise: it is effectively nearest-centroid assignment after K-means, not a conventional Voronoi tessellation constructed from all observations.

A stronger design would likely use:

- **Spatial blocks based on a regular grid or geographic distance**, with folds of comparable sample size.
- A **buffered leave-region-out scheme**, excluding training points within a chosen distance of the validation region.
- A **positively balanced split**, ensuring each fold has enough deposits and similar positive rates.
- Sensitivity analysis across several alternative spatial partitions, rather than relying on one K-means realization.

Given this dataset, I would prefer a **buffered, balanced spatial-block scheme** or a **grouped leave-one-region-out approach** over the current method, especially because fold 3 has only three deposits. The current method is defensible, but it should be described as a practical approximation rather than the objectively best spatial CV design.

**Would this make sense and why?** **The study area is divided into five distinct geographic blocks (folds) containing approximately equal numbers of points/samples using quantiles of sample easting coordinates**

**Yes, it could make sense as a simple spatial-blocking strategy**, but it would be a different design from the current K-means approach.

Dividing the study area into five east–west bands using easting-coordinate quantiles would:

- Produce folds with approximately equal numbers of samples.
- Keep observations in each band geographically grouped.
- Avoid random mixing of nearby observations across folds.
- Be easy to explain and reproduce.
- Work reasonably well if spatial dependence is primarily oriented east–west.

However, it has important limitations:

- **Equal sample count does not imply equal geographic area or equal spatial coverage.**
- Long, narrow bands may cut across geologically meaningful structures or mineralized trends.
- The folds may contain very unequal numbers of deposits because deposit distribution is not uniform.
- Points near a band boundary can be highly similar despite belonging to different folds, allowing leakage.
- Quantile boundaries are determined from all samples, although that is not a serious source of label leakage; they should ideally be fixed before model fitting.
- A fold could contain too few positives for reliable ROC-AUC or calibration estimates.

A stronger version would be:

1. Divide the study area into five **spatial blocks**, using easting quantiles or another geographic partition.
2. Check that each block contains enough deposits and a similar positive-to-negative ratio.
3. Apply a **buffer** between training and validation blocks, excluding nearby training points.
4. Repeat the analysis under several alternative partitions to assess sensitivity.

Thus, the proposed quantile scheme is **reasonable for a baseline or sensitivity analysis**, but it should not automatically replace the current approach. It would be preferable only if the study area has a clear east–west extent and the resulting folds are balanced in both sample count and deposit count. For a robust final method, I would recommend **balanced, buffered geographic blocks**, potentially using a grid or k-means on coordinates rather than one-dimensional easting quantiles.


**if you were to implement the **balanced, buffered geographic blocks**, how do you proceed?**

A robust implementation would use **balanced geographic blocks with a separation buffer**, rather than simply slicing by easting.

### 1. Define the spatial partition

Use all point coordinates to create five preliminary blocks:

- Prefer **K-means on projected coordinates** or a **regular geographic grid**.
- Because the study area is elongated, a grid or k-means may be preferable to one-dimensional easting bands.
- Assign every deposit and negative to one block.
- Optimize the partition so that:

  - each block has approximately the same number of observations;
  - each block contains enough deposits—ideally at least 8–10 positives;
  - positive and negative proportions are reasonably similar;
  - blocks are geographically coherent rather than fragmented.

With 45 positives and five folds, a perfectly balanced split would be approximately **9 positives per fold**. The current fold distribution is substantially less balanced.

### 2. Define a buffer

For each validation fold:

- Choose a buffer distance, for example **2–5 km**, based on the spatial autocorrelation range of the predictor rasters and labels.
- Remove every training point located within that distance of any validation point.
- Keep the validation fold unchanged.
- Train only on the remaining points.

This prevents nearby observations from appearing in both training and validation. The buffer should be selected using a spatial autocorrelation or variogram analysis rather than arbitrarily.

### 3. Keep the fold assignment fixed

For every model and sensitivity scenario:

- Use the same five block assignments.
- Use the same validation points in each fold.
- Apply the same buffer for each fold.
- Never let fold assignment, feature selection, imputation, SMOTE, or hyperparameter tuning use validation-fold information.

### 4. Perform nested CV

For each outer fold:

1. Select one geographic block as validation.
2. Remove buffered points from training.
3. Fit the imputer and SMOTE pipeline only on the remaining training data.
4. Generate four inner spatial folds from the training points.
5. Tune hyperparameters using those inner folds.
6. Refit the model on the complete buffered training set.
7. Evaluate it on the held-out block.

The inner folds should also be spatially separated, preferably with a smaller buffer.

### 5. Check whether the folds are adequate

Before modeling, report:

- number of points per fold;
- number of deposits per fold;
- positive rate per fold;
- geographic area or extent of each fold;
- number of training points removed by the buffer;
- minimum and median distance between training and validation points;
- whether any fold has a highly atypical predictor distribution.

### 6. Test sensitivity

Repeat the analysis with:

- several buffer distances;
- several alternative balanced partitions;
- a regular-grid partition;
- a K-means coordinate partition.

If model rankings and performance remain broadly stable across these designs, the conclusions are more robust.

A practical implementation should therefore not use a simple “equal quantile” split alone. It should optimize a **balanced spatial partition**, then apply a **distance-based exclusion buffer** and verify fold balance and spatial separation.


I’ll implement the buffered balanced-block design directly, first measuring the current coordinate extent and fold balance so the partition and buffer are based on the actual dataset rather than an arbitrary split.

Implemented the balanced, buffered spatial CV design.

- Five folds with exact quotas: **9 positives** and **95–96 negatives** per fold.
- Uses constrained geographic assignment minimizing distance to K-means centroids.
- Applies a **5 km buffer** to both outer and inner CV.
- Added fold diagnostics in `spatial_cv_diagnostics.csv`.
- Added reusable logic in `spatial_cv.py`.
- Added unit tests covering balance and buffering.

Validation:
- Unit tests passed.
- Pipeline compilation passed.
- Real-data smoke test passed across all folds and both models.
- Minimum training-to-validation separation: **5.05–5.36 km**.

The full 25-trial production metrics were not rerun; the existing performance report is explicitly marked as historical.

**In summary, it uses constrained balanced geographic blocks instead means???**
It means the new fold assignment uses a **mathematical optimization** to divide the samples into five geographically compact blocks while enforcing exact quotas:

- Each fold has **9 deposits**.
- Each fold has **95 or 96 negatives**.
- Each fold has **104 or 105 total samples**.
- Points are assigned to folds so that they are as close as possible to one of five geographic centroids.

In short:

> **Old method:** K-means groups points by nearest deposit-derived centroid, with no balance constraints.  
> **New method:** Optimize the geographic assignment while requiring balanced sample and positive counts.

The **5 km buffer** is separate: for each fold, any training point within 5 km of a validation point is removed before model training.

The full 25-trial pipeline completed successfully and regenerated all model, map, SHAP, validation, and report artifacts.

Updated primary results:

| Model | Fold ROC-AUC | OOF ROC-AUC | Fold PR-AUC |
|---|---:|---:|---:|
| Random Forest | 0.4592 | 0.4548 | 0.1496 |
| XGBoost | 0.5050 | 0.4954 | 0.1252 |
| Consensus | 0.4685 | 0.4607 | 0.1128 |

The updated report is `model_performance_report.md`. The historical warning has been removed because the report now contains results from the balanced, 5 km-buffered folds.

These results indicate **weak but potentially useful prospectivity ranking**, not a strong predictive model for VMS exploration.

- **ROC-AUC around 0.50** means the models perform close to random when distinguishing deposits from negatives in spatially held-out areas.
- **XGBoost is the strongest by fold ROC-AUC (0.505)**, but it is still effectively chance-level.
- **Random Forest has the highest PR-AUC (0.150)**. Because deposits represent about **8.6%** of the samples, a random classifier would have an average precision near 0.086; RF therefore provides a modest improvement.
- The **consensus model does not improve on the individual models** in this validation.
- The top-10% capture is only **8.9%–17.8%**, indicating limited ability to concentrate known deposits into the highest-ranked area.

For exploration, this means:

- The maps may be useful as a **screening or prioritization aid**, especially when combined with geological interpretation.
- They should **not be used alone** to define drill targets or conclude that an area has high VMS potential.
- The results are conservative because validation uses spatially separate blocks and a 5 km buffer.
- The weak performance may reflect limited positive samples, the inherently uncertain nature of “barren” drillholes, and regional geological complexity.

In practical terms: **the models show some ranking signal, but the evidence is insufficient to claim reliable spatial prediction of VMS deposits.**
A defensible contribution statement would be:

> **This study adds a reproducible, camp-scale VMS prospectivity workflow for the Bathurst Mining Camp that combines 45 known VMS deposits with 476 spatially declustered GeoNB drillholes, a multi-sensor 100 m predictor framework, and nested spatial cross-validation. It introduces balanced geographic folds with explicit positive/sample quotas and a 5 km separation buffer, reducing spatial autocorrelation and making the evaluation less susceptible to nearby-point leakage. The study also evaluates missing-data handling, negative-label representativity, model uncertainty, and the effect of alternative negative-label selections. Its results show that the available geophysical and geochemical predictors provide only modest, spatially conservative prospectivity signal, emphasizing that camp-scale models should be used as screening tools rather than standalone exploration targets.**

More specific contributions you can claim:

1. **A transparent camp-scale dataset**
   - 45 VMS deposits and 476 verified, declustered drillhole negatives.
   - A consistent `>=80%` valid-feature footprint.
   - 42 raster-derived predictors at 100 m resolution.

2. **A stricter spatial validation framework**
   - Five balanced geographic folds.
   - Nine deposits in every fold.
   - A 5 km training-validation buffer.
   - Four inner folds for hyperparameter tuning.
   - Fold-internal imputation and SMOTE.

3. **A more explicit treatment of uncertainty**
   - Random Forest, XGBoost, and consensus predictions.
   - Negative-label sensitivity scenarios.
   - Fold-level diagnostics and out-of-fold predictions.
   - Spatial maps, target ranking, SHAP explanations, and independent validation.

4. **A realistic assessment of predictive capability**
   - Fold ROC-AUC of approximately 0.46–0.51.
   - Modest PR-AUC improvement over the class prevalence.
   - Evidence that the available predictors are useful for ranking but do not strongly distinguish deposits from negatives in spatially held-out regions.

Avoid claiming that your study “identified new VMS deposits” or that the model reliably predicts mineralization. A safer summary is:

> **The principal contribution is not a demonstrated high-performing predictive model, but a more rigorous and reproducible framework for evaluating camp-scale VMS prospectivity under spatial dependence, class imbalance, incomplete coverage, and uncertain negative labels.**
>
Direct lookup confirms a Bathurst-specific precursor: Wright, Chung, and Leybourne’s kernel-method favorability mapping. I’m narrowing the comparison to peer-reviewed studies that report held-out performance or explicitly discuss spatial validation, rather than citing unrelated mineral-mapping papers.

The strongest comparison is now clear: Bathurst has older favorability mapping rather than modern spatially held-out machine-learning benchmarks, while broader studies often report high apparent scores from random or spatially non-independent splits. I’m verifying exact titles and metrics before presenting the comparison.

Your results are **more conservative than many published mineral prospectivity studies**, particularly because your validation explicitly separates geographic regions and removes nearby training points.

### Bathurst Mining Camp

The closest published Bathurst work is Wright, Chung and Leybourne’s [kernel-method favorability mapping](https://doi.org/10.5382/mono.11.41). It integrated stream-sediment and till-geochemical evidence to identify VMS-favorable areas, but it predates modern machine-learning validation and does not provide a directly comparable spatially buffered ROC-AUC benchmark.

The earlier [Harris and Pan comparison](https://doi.org/10.1023/a:1021886501912) of neural networks, logistic regression and discriminant analysis also illustrates the traditional prospectivity-modeling approach: compare model outputs and prediction-area performance, but generally without modern spatial-block validation.

Therefore, there is **no directly comparable published Bathurst study** demonstrating that a modern RF/XGBoost model achieves a particular spatially held-out AUC.

### Elsewhere

Several authors have used machine-learning prospectivity models:

- [Carranza and Laborte](https://doi.org/10.1016/j.cageo.2014.10.004) explicitly addressed RF modeling with a small number of prospects and missing data, which is relevant to your 45-positive dataset.
- [Rodriguez-Galiano et al.](https://doi.org/10.1016/j.oregeorev.2015.01.001) compared RF, neural networks, regression trees and SVMs for mineral prospectivity.
- [Zuo and Carranza](https://doi.org/10.1016/j.cageo.2010.09.014) demonstrated SVM-based mineral prospectivity mapping.
- [Roberts et al.](https://doi.org/10.1111/ecog.02881) showed that random cross-validation can overestimate performance when observations are spatially or temporally structured.

These studies commonly report relatively strong apparent discrimination, but their validation is often based on random holdouts, deposit-based splits, or prediction-area curves. Such results are not necessarily comparable with your geographically held-out evaluation.

### Interpretation

| Aspect | Typical published studies | Your study |
|---|---|---|
| Positive samples | Often many or unspecified | 45 |
| Negative samples | Random pseudo-absences or broad barren areas | 476 declustered drillholes |
| Validation | Random or deposit-based splits | 5 balanced geographic blocks |
| Spatial leakage control | Often limited | 5 km buffer |
| Reported discrimination | Frequently strong | Near-random to modest |
| Main claim | High predictive capability | Conservative ranking capability |

A defensible comparison is therefore:

> **Unlike many mineral prospectivity studies, which report strong discrimination from random or spatially non-independent validation, this study produces only modest spatially held-out performance. Its contribution is consequently not a demonstrated high-performance predictor, but a more conservative and reproducible assessment of what the available Bathurst data can support.**

This is not necessarily a weakness. It may be scientifically stronger because your ROC-AUC of approximately **0.46–0.51** is less likely to be inflated by nearby training observations. Your study is therefore closer to a **strict generalization test** than to a conventional in-sample or random-holdout prospectivity assessment.


I’ll review the pasted write-up against the latest balanced-buffered results and tighten any claims that exceed what the validation supports.

Read , lines 1 to 80
Completed with input: {
  "path": "C:\\Users\\delef\\AppData\\Roaming\\Code\\agentSessionData\\7b17b45b-a90e-472d-b0ec-ad20f97a1fe8\\attachments\\574cb210-2c6c-4bf0-b191-0c3134473b1d\\Pasted text #1.txt",
  "view_range": [
    1,
    80
  ]
}

The pasted write-up must be revised substantially because it describes an older, incompatible version of the analysis:

- **295 labels** should be **521 labels**: 45 deposits and 476 drillhole negatives.
- **250 feature-space pseudo-absences** should be removed; the current negatives are **declustered GeoNB drillholes**.
- RF/XGBoost results of **0.93–0.91 ROC-AUC** are no longer valid.
- The claim that RF outperformed XGBoost is incorrect under the latest validation.
- “Previously unrecognized target areas” is not established unless those targets are independently verified.
- “First unified camp-scale evaluation” is too strong without a systematic literature review.
- The title should not imply that the labels are geologically constrained if the final negative class consists primarily of drillholes.

A suitable revised abstract would be:

> We present a camp-scale machine-learning framework for VMS prospectivity mapping in the Bathurst Mining Camp, New Brunswick. The analysis integrates airborne magnetic, gravity, and radiometric derivatives with 17-element till geochemistry represented through compositional transformations and multivariate summaries. A total of 45 known VMS deposits and 476 spatially declustered GeoNB drillholes were used as positive and uncertain negative evidence, respectively. Random Forest, XGBoost, and consensus models were evaluated using five balanced geographic folds with exact positive and sample quotas and a 5 km buffer between training and validation observations. Hyperparameters were tuned using four nested spatial folds, with imputation and SMOTE applied only within each training fold. Under this conservative spatial validation, fold ROC-AUC values were 0.459 for Random Forest, 0.505 for XGBoost, and 0.469 for consensus; corresponding OOF ROC-AUC values were 0.455, 0.495, and 0.461. These results indicate modest ranking ability rather than strong spatial discrimination. The workflow therefore provides a reproducible and conservative framework for evaluating camp-scale VMS prospectivity, but the resulting maps should be interpreted as exploration-screening tools rather than definitive predictors of undiscovered deposits.

The highlights should be revised to:

1. Integrated 42 geophysical and geochemical predictors at 100 m resolution across the Bathurst Mining Camp.
2. Used 45 known deposits and 476 spatially declustered drillhole negatives as uncertain positive and negative evidence.
3. Implemented balanced geographic folds with exact class quotas and a 5 km separation buffer.
4. Applied nested spatial tuning with fold-internal imputation and SMOTE.
5. Demonstrated modest, spatially conservative ranking performance and avoided overstating predictive capability.

The introduction should also be adjusted:

- Replace “complete BMC geophysical compilation” with a precise description of the datasets actually incorporated.
- Replace “the first unified camp-scale evaluation” with **“a new camp-scale evaluation”** or **“one of the first modern ML-based camp-scale evaluations”**, but only if supported by the literature review.
- Describe the 476 drillholes as **uncertain negative evidence**, not confirmed barren ground.
- Present spatially buffered CV as a methodological contribution, not as proof that the model is accurate.
- Avoid claiming that the model identifies concealed deposits; it evaluates whether the available predictors rank known deposits above held-out negatives.
- Avoid claiming that predictor importance proves geological causation. SHAP and feature importance indicate model association, not mineral-system causality.
- Replace “substantially enhances reliability” with a narrower statement such as **“provides a reproducible framework for examining predictive reliability.”**

The strongest revised contribution statement is:

> **This study contributes a conservative, reproducible camp-scale VMS prospectivity workflow that explicitly addresses incomplete coverage, uncertain negative labels, class imbalance, and spatial dependence. Its principal finding is that the available geophysical and geochemical predictors provide modest spatial ranking signal, emphasizing the need to interpret machine-learning prospectivity maps as screening tools rather than direct evidence of undiscovered mineralization.**

## 1.0 Introduction

A central challenge is the definition of negative labels. The absence of a known VMS deposit does not demonstrate that mineralization is absent. In this study, GeoNB drillholes were therefore treated as **uncertain negative evidence** rather than confirmed barren ground. Candidate negatives were constrained by distance from known deposits and VMS-related occurrences, spatially declustered to reduce sampling bias, and retained only where predictor coverage met the study’s data-quality threshold. These procedures reduce some sources of ambiguity but cannot eliminate the possibility that an apparently negative drillhole intersects an unrecognized or uneconomic mineralized system.

Spatial dependence presents an additional challenge. Samples located close to one another commonly share similar geology and predictor values, so random cross-validation may allow nearby observations to appear in both training and validation sets and produce overly optimistic estimates of performance. To address this issue, the study used five balanced geographic blocks with equal positive counts and approximately equal sample counts. A 5 km buffer excluded nearby training observations from each validation block, and four nested spatial folds were used for hyperparameter tuning. Imputation and synthetic minority oversampling were performed only within each training fold to prevent preprocessing leakage.

**The** purpose of this study is to evaluate whether the available geophysical and till-geochemical predictors can distinguish known VMS deposits from spatially separated, declustered drillhole negatives under a conservative camp-scale validation design. The analysis does not assume that the resulting model identifies undiscovered deposits or establishes mineralization. Instead, it assesses the extent to which the available predictors provide useful spatial ranking information for exploration screening. The main contribution is therefore a reproducible and transparent framework for integrating camp-scale geophysical and geochemical evidence while explicitly addressing incomplete coverage, uncertain negative labels, class imbalance, and spatial dependence.


**The** purpose of this study is therefore to determine whether the approach initiated by Parsa et al. (2023) can be extended across the entire Bathurst Mining Camp and whether the available geophysical and till-geochemical predictors can distinguish known VMS deposits from spatially separated, declustered drillhole negatives under a conservative validation design. The analysis does not assume that the resulting model identifies undiscovered deposits or establishes mineralization. Instead, it evaluates the extent to which the available predictors provide useful spatial ranking information for exploration screening.

The principal contribution is a reproducible and transparent camp-scale extension of previous Bathurst VMS prospectivity work. It explicitly addresses incomplete coverage, uncertain negative labels, class imbalance, and spatial dependence, while assessing whether the integration of a broader predictor suite improves—or fails to improve—generalization beyond the northeastern study area.

## 1.0 Introduction

Volcanogenic massive sulphide (VMS) deposits are important sources of copper, zinc, lead, gold, and silver and commonly form in volcanic and sedimentary sequences associated with extensional tectonic settings. Regional exploration for VMS mineralization therefore depends on the integration of geological, geophysical, and geochemical evidence capable of identifying prospective volcanic horizons, structural pathways, alteration signatures, and geochemical anomalies.

The Bathurst Mining Camp (BMC) of northern New Brunswick is one of Canada’s most important VMS districts. It contains numerous known deposits and occurrences hosted principally within the Cambro-Ordovician Tetagouche Group, a structurally complex sequence of bimodal volcanic and sedimentary rocks. Despite extensive historical exploration and the availability of regional geoscience datasets, much of the camp remains concealed by glacial deposits, transported cover, or areas with limited bedrock exposure. Consequently, the identification of prospective areas continues to require the integration of multiple indirect datasets at a regional scale.

Machine-learning methods have become increasingly useful in mineral prospectivity mapping because they can integrate diverse geoscientific predictors and represent complex, non-linear relationships associated with mineralization. In the BMC, Parsa et al. (2023) demonstrated the potential of machine-learning-based prospectivity mapping for VMS deposits in the northeastern portion of the camp. Their study established that airborne geophysical and till-geochemical information can be combined to identify prospective areas in a geographically restricted part of the district and provided an important methodological foundation for data-driven VMS prospectivity assessment in the region.

The spatial extent and predictor coverage of the Parsa et al. (2023) study were nevertheless limited to the northeastern BMC. It therefore did not examine whether the approach could be extended across the entire camp, where geological settings, survey coverage, and the spatial distribution of deposits and exploration drillholes may differ. In particular, the question remains whether a broader integration of airborne geophysical and multi-element till-geochemical information can provide useful prospectivity information at the camp scale.

This gap is important because camp-scale prospectivity mapping differs from local-scale mapping in several respects. Predictor coverage may be incomplete, geological environments may vary across the study area, and the distinction between mineralized and non-mineralized areas may be less well represented by available labels. In addition, the spatial proximity of observations can cause strong statistical dependence, making it difficult to assess whether a model can generalize to previously untested parts of the camp.

The present study builds directly on Parsa et al. (2023) by extending VMS prospectivity analysis from the northeastern BMC to the entire Bathurst Mining Camp. It evaluates whether a broader, camp-wide integration of geophysical and till-geochemical predictors can provide useful spatial ranking of known VMS deposits and exploration targets. The study also examines the limitations imposed by incomplete data coverage, uncertain negative labels, and spatial dependence, with the aim of providing a transparent and reproducible framework for assessing camp-scale VMS prospectivity.


Based on the finalized pipeline and results in this repository, your contribution to **camp-scale VMS prospectivity mapping in the Bathurst Mining Camp (BMC)** is **methodological, diagnostic, and benchmark-setting** rather than a claim of high out-of-sample predictive accuracy.

Here is what you can defensibly claim you have added to the body of knowledge, followed by the claims you should explicitly avoid.

---

### Core Contribution Statement

> You establish a **transparent, leak-free, camp-scale VMS prospectivity benchmark for the Bathurst Mining Camp** showing that, once spatial dependence (`5 km` train–validation buffering), preprocessing leakage, survey-border artifacts, and negative-label selection bias are controlled, public airborne geophysics and till geochemistry provide **modest regional ranking/screening signal** rather than strong out-of-sample deposit prediction—and you quantify *why* earlier or less constrained workflows appear far more optimistic.

---

### Four Specific Contributions to BMC VMS MPM

#### 1. Quantifying How Negative-Label Choice Dominates Apparent BMC Prospectivity Performance
* **What you showed**: Using `476` spatially declustered (`>= 1,000 m`), guarded GeoNB drillholes as *uncertain negative evidence* inside the `4,612.3 km²` Option B footprint (`1:10.6` ratio against `45` VMS deposits), you directly tested how negative sampling drives apparent model skill ([negative_label_sensitivity.csv](file:///c:/Users/delef/.gemini/antigravity/bathurst%20VMS/ReAnalysis-VMS-Deposit/models/negative_label_sensitivity.csv)):
  * **Dissimilarity top quartile (`45 / 173`)**: Fold ROC-AUC = `0.8503` (RF), `0.8175` (XGB), `0.8631` (Consensus)
  * **Dissimilarity bottom quartile (`45 / 162`)**: Fold ROC-AUC = `0.7046` (RF), `0.6828` (XGB), `0.6993` (Consensus)
  * **Equal-size random sample (`45 / 168`)**: Fold ROC-AUC = `0.4610` (RF), `0.4236` (XGB), `0.4245` (Consensus)
* **Why it matters for BMC MPM**: That **~0.35–0.40 AUC swing** demonstrates that high apparent scores in mineral prospectivity studies can be driven largely by selecting "easy," feature-space-dissimilar negatives rather than resolving genuine mineralization controls among drilled exploration targets.

#### 2. A Strict Spatial-Dependence Benchmark (`5 km`-Buffered, Quota-Balanced Nested Spatial CV)
* **What you added**: You implemented MILP-balanced geographic folds (`9` positives and `95–96` negatives per outer fold) with a **`5 km` spatial exclusion buffer** (`5,050–5,357 m` minimum train–validation separation, removing `27–67` nearby training points per fold) and strictly fold-internal median imputation and moderate `SMOTE` (`0.35`) ([spatial_cv.py](file:///c:/Users/delef/.gemini/antigravity/bathurst%20VMS/ReAnalysis-VMS-Deposit/pipeline/spatial_cv.py), [spatial_cv_diagnostics.csv](file:///c:/Users/delef/.gemini/antigravity/bathurst%20VMS/ReAnalysis-VMS-Deposit/data/processed/training_dataset/spatial_cv_diagnostics.csv)).
* **What you established**: Under this conservative generalization test ([model_performance_report.md](file:///c:/Users/delef/.gemini/antigravity/bathurst%20VMS/ReAnalysis-VMS-Deposit/outputs/model_performance_report.md)), Option B achieves:
  * **XGBoost**: Fold ROC-AUC `0.5050 ± 0.0487` (OOF `0.4954`), Fold PR-AUC `0.1252 ± 0.0415`
  * **Random Forest**: Fold ROC-AUC `0.4592 ± 0.0942` (OOF `0.4548`), Fold PR-AUC `0.1496 ± 0.1051` (above the `~0.086` base prevalence)
  * **RF+XGB Consensus**: Fold ROC-AUC `0.4685 ± 0.0724` (OOF `0.4607`), Fold PR-AUC `0.1128 ± 0.0333`
* **Why it matters for BMC MPM**: It provides a realistic **camp-wide** baseline (extending beyond geographically restricted sub-camp studies such as the northeastern BMC) showing how sharply performance drops when models cannot rely on spatial autocorrelation near known deposits.

#### 3. Multi-Sensor Coverage Hygiene & Missingness Attribution in Camp-Wide BMC Data Integration
* **What you solved**: Public BMC airborne surveys have mismatched footprints (gravity `69 × 65 km`, radiometrics `85 × 82 km`, magnetics `95 × 84 km`), `uint8` `0`-padded margins, radiometric division-by-zero spikes (`~2.2e8`), and a mis-georeferenced legacy grid (`mag_rmi_bmc_combined_epsg2953.tif`). You enforced **100% train/inference feature parity** across `42` sanitized continuous raster layers (dropping point-only assays and `uint8`-clipped `mag_rmi_bmc_combined1`), tagged all extracted target polygons with sensor-coverage metadata (`mean_n_sensors_valid`, `mean_valid_feature_frac`, per-sensor flags) and RF uncertainty, and tested **Option A sensitivity baselines** ([sensitivity_optionA_vs_optionB.csv](file:///c:/Users/delef/.gemini/antigravity/bathurst%20VMS/ReAnalysis-VMS-Deposit/models/sensitivity_optionA_vs_optionB.csv)):
  * **Option A-Strict (complete cases, `33/267`, `0` imputation)**: Fold ROC-AUC `0.5650` (RF), `0.5862` (XGB), `0.5810` (Consensus)—confirming Option B is **not inflated by imputation or missingness**.
  * **Option A-ZeroPadFree (`34` layers without radiometrics & `gra_ggr_hgm_bmc`)**: Fold ROC-AUC drops to `0.4605` (RF), `0.4776` (XGB)—consistent with SHAP rankings (`rad_th_k_bmc`, `rad_th_bmc`, `geochem_bi_ppm_idw`, `geochem_mo_ppm_idw`, `mag_rmi_thg_bmc`, `gra_ggr_as_bmc`) showing radiometric and gravity derivatives carry complementary signal when properly masked.

#### 4. Independent Camp-Wide Occurrence Ranking & Drilling-Context Target Triage
* **What you demonstrated**: Even with near-chance buffered CV discrimination on the `45`-deposit vs. `476`-drillhole split, the full-camp prospectivity maps show modest enrichment on **`629` independent GeoNB VMS-commodity (`Cu/Zn/Pb/Ag/Au`) occurrences** (`>= 500 m` from training deposits) with **P-A `SR-AUC = 0.6281` (RF), `0.6290` (XGB), and `0.6354` (Consensus)** ([camp_pa_summary.csv](file:///c:/Users/delef/.gemini/antigravity/bathurst%20VMS/ReAnalysis-VMS-Deposit/outputs/validation/camp_pa_summary.csv)).
* **Practical exploration value**: Integrating extracted top-5% targets (`143` RF, `444` XGB, `324` Consensus) with GeoNB occurrences and `15,403` drillholes ([target_validation_summary.csv](file:///c:/Users/delef/.gemini/antigravity/bathurst%20VMS/ReAnalysis-VMS-Deposit/outputs/validation/target_validation_summary.csv)) separates confirmed/brownfield zones from occurrence-backed extensions and under-explored greenfield anomalies, while diagnosing the **key data gap** limiting camp-scale generalization: the absence of **bedrock lithostratigraphic (e.g., Tetagouche / California Lake felsic volcanic contacts) and structural fault layers**.

---

### Claims to Avoid (So Reviewers Don’t Push Back)
* Do **not** claim high predictive accuracy or that the models reliably predict undiscovered VMS deposits (`0.46–0.51` buffered ROC-AUC is exploration-screening signal, not standalone drill targeting).
* Do **not** claim *"first unified camp-scale evaluation"* unless backed by a formal systematic literature review.
* Do **not** treat the `476` GeoNB drillholes as *confirmed barren ground*—frame them accurately as **uncertain negative evidence**.
* Do **not** equate SHAP / Gini importance with **geological causation**; they reflect statistical association within the `42`-layer dataset.


Ran list all commodity tokens in nb_mineral_occurrences.gpkg

All **17 till geochemistry elements are included in the model**—the `(Cu|Zn|Pb|Ag|Au)` filter was **not** applied to the till geochemistry.

### 1. Till Geochemistry Predictors (All 17 Elements Used)
In [mpm_features.py](file:///c:/Users/delef/.gemini/antigravity/bathurst%20VMS/ReAnalysis-VMS-Deposit/pipeline/mpm_features.py), all 17 elements (`Ag, As, Ba, Bi, Cd, Co, Cu, Fe, In, Mn, Mo, Ni, Pb, Sb, Sn, Tl, Zn`) enter the **42-feature** pipeline as:
* **17 individual IDW surfaces** (`geochem_*_ppm_idw`)
* **8 multivariate CLR-PCA & CLR-FA layers** (`geochem_pca_pc1..4_idw`, `geochem_fa_factor1..4_idw`) computed from all 17 elements

In fact, non-ore pathfinders outside `Cu/Zn/Pb/Ag/Au`—especially **`geochem_bi_ppm_idw`** and **`geochem_mo_ppm_idw`**—rank **#2 and #3** in your latest probability-space SHAP results ([shap_report_rf.txt](file:///c:/Users/delef/.gemini/antigravity/bathurst%20VMS/ReAnalysis-VMS-Deposit/outputs/shap/shap_report_rf.txt), [shap_report_xgb.txt](file:///c:/Users/delef/.gemini/antigravity/bathurst%20VMS/ReAnalysis-VMS-Deposit/outputs/shap/shap_report_xgb.txt)).

---

### 2. Where `Cu|Zn|Pb|Ag|Au` Is Used (and Why)
`Cu|Zn|Pb|Ag|Au` is only a filter on the **`commoditie` column of [nb_mineral_occurrences.gpkg](file:///c:/Users/delef/.gemini/antigravity/bathurst%20VMS/ReAnalysis-VMS-Deposit/data/raw/geonb/nb_mineral_occurrences.gpkg)** (`1,208` provincial mineral showings) in two places:
1. **[build_labels.py](file:///c:/Users/delef/.gemini/antigravity/bathurst%20VMS/ReAnalysis-VMS-Deposit/pipeline/02_labels/build_labels.py)**: Excludes drillholes within `1,000 m` of known base/precious-metal showings so mineralized prospects aren't sampled as negative labels.
2. **[validate_targets.py](file:///c:/Users/delef/.gemini/antigravity/bathurst%20VMS/ReAnalysis-VMS-Deposit/pipeline/06_validation/validate_targets.py)**: Defines the `629` independent "VMS-commodity" occurrences for camp-wide P-A validation (`SR-AUC = 0.628–0.635`).

**Why filter occurrences to `Cu|Zn|Pb|Ag|Au`?**  
Because [nb_mineral_occurrences.gpkg](file:///c:/Users/delef/.gemini/antigravity/bathurst%20VMS/ReAnalysis-VMS-Deposit/data/raw/geonb/nb_mineral_occurrences.gpkg) spans **many non-VMS deposit types** across New Brunswick—including:
* **Granophile / intrusion-related**: `Mo` (`59`), `W` (`26`), `Sn` (`23`), `F` (`23`), `Sb` (`23`), `Be` (`6`)
* **Supergene / sedimentary / other**: `Mn` (`86`), `U` (`25`), `Fe` (`33`), `Ba` (`16`), `Ti/V/PGE/REE/P` (`11`), plus `295` blank commodity entries

If you didn't filter out `W–Sn–Mo–F–U–Mn` showings, granite/greisen/sedimentary occurrences would be treated as "VMS occurrences" during target validation and would over-exclude non-VMS drillholes during negative sampling. *(Note: `validate_targets.py` also keeps `all_occ_within_2km` across all `1,208` occurrences in [target_validation_summary.csv](file:///c:/Users/delef/.gemini/antigravity/bathurst%20VMS/ReAnalysis-VMS-Deposit/outputs/validation/target_validation_summary.csv), while `Cu|Zn|Pb|Ag|Au` acts as the primary VMS ore-commodity proxy—though in the BMC, `Au`-only veins or `Cu–Ni` showings are an acknowledged minor overlap.)*

Ran inspect mineral occurrence commodities inside BMC bbox · Exited with code 1
Ran inspect BMC mineral occurrence commodity breakdown

No—in VMS mineral systems, elements beyond `Cu, Zn, Pb, Ag, Au` (such as `Fe, Mn, Ba, As, Bi, Sb, Sn, In, Cd, Co, Mo, Tl`) are important exhalative, alteration, and pathfinder indicators, which is why **all 17 elements** are included in your till-geochemistry predictors.

The `Cu|Zn|Pb|Ag|Au` filter was used **only** as a quick commodity heuristic on [nb_mineral_occurrences.gpkg](file:///c:/Users/delef/.gemini/antigravity/bathurst%20VMS/ReAnalysis-VMS-Deposit/data/raw/geonb/nb_mineral_occurrences.gpkg) (`444` occurrences inside the BMC master bounding box; `1,208` province-wide), because that layer has **no `deposit_type` column** (only `commoditie`, `name`, `urn`, `lat`, `lon`).

Inside the BMC master bounding box (`444` occurrences), `commoditie` breaks down as:
* **`305` with `Cu|Zn|Pb|Ag|Au`**: mostly polymetallic `Pb, Zn` (`69`), `Cu, Pb, Zn` (`36`), `Zn` (`27`), `Cu` (`25`), `Ag, Cu, Pb, Zn` (`18`), `Ag, Pb, Zn` (`16`), `Cu, Zn` (`16`), plus `26` `Au`-only and `6` `Cu, Ni`.
* **`25` with `Fe/Mn/Ba` or pathfinders only (no `Cu/Zn/Pb/Ag/Au`)**: includes `12` `Mo`, `5` `Sb`, `4` `Mn`, etc.
* **`112` blank** (`commoditie` is empty).
* **`2` other**.

### Why that heuristic is imperfect (and how it cuts both ways)
1. **It can miss VMS-related showings**: An exhalative iron-formation (`Fe`), manganiferous horizon (`Mn`), barite cap (`Ba`), or one of the `112` unlabeled BMC occurrences would not pass `Cu|Zn|Pb|Ag|Au` (meaning `build_labels.py` would not guard `1,000 m` around it, and `validate_targets.py` would count it only under `all_occ_within_2km`, not `indep_vms_occ_within_2km`).
2. **It can include non-VMS showings**: `Au`-only veins (`26` in the BMC box), `Cu, Ni` mafic showings (`6`), or intrusion-related `Cu, Mo` (`3`) still pass `Cu|Zn|Pb|Ag|Au`.

### Practical Options if You Want to Refine It
* **For negative-label hygiene (`build_labels.py`)**: Guard `1,000 m` around **all** `nb_mineral_occurrences.gpkg` points (including `Fe/Mn/Ba`/pathfinders and blanks) instead of only `Cu|Zn|Pb|Ag|Au`, so no known mineral showing sits near a negative drillhole.
* **For independent validation (`validate_targets.py`)**: Keep `Cu|Zn|Pb|Ag|Au` alongside `all_occ_within_2km` **or** tighten the VMS proxy to base-metal associations (`Cu|Zn|Pb`, optionally plus `Fe/Mn` iron-formation showings) and report sensitivity across both.

The CV algorithm assigns folds to sample points; it doesn’t define polygon boundaries between folds. Its actual spatial boundary rule is the 5 km exclusion distance around each test fold’s points.

I replaced the approximate Voronoi layer with spatial_fold_buffers in spatial_folds.gpkg. Each polygon is the union of a fold’s 5 km test-point buffers. The layer records how many training samples that buffer excludes: folds 0–4 exclude 51, 27, 67, 46, and 34 points, respectively. The original point-assignment layer remains.

The export is now part of dataset building, and all 3 spatial CV tests pass.

## ---------------------------------------------------------------------------------------------

## for consideration

Recommended modeling strategy
Use occurrence-based presence methods

Positive-unlabelled learning
One-class or isolation-based models
Maxent-style presence/background
Random Forest or XGBoost with uncertain negatives, never described as confirmed negatives
Use multiple scientifically weak negative samples

Far from deposits and VMS occurrences
Low feature similarity to deposit signatures
Geographic stratification and known drilling locations
Compare random, distant, and dissimilar background selections
Make negative selection a sensitivity analysis

No single “barren-hole” result should be principal
Run several negative schemes with identical positives and spatial folds
Report whether targets remain stable across schemes
Do not apply SMOTE to pseudo-absences
Use independent validation

GeoNB VMS commodity occurrences
Known prospects or undeveloped occurrences withheld from training
Mineral-occurrence ranking with positive–area curves
Spatial cross-validation with strong buffering
Rename outputs accurately

“Prospectivity” or “exploration favourability”
“Deposit-like” instead of “high-probability deposit”
“Evidence-limited negative” instead of “barren”
“No known VMS occurrence” instead of “absence of mineralization”
Separate model performance from geological confidence

How well the model ranks known mineral occurrences
Sensitivity to background sampling
Map robustness across algorithms
Predictor uncertainty and missing-data coverage
Scientific limitation
This study can still identify areas requiring further exploration. It cannot estimate the probability that a deposit exists or prove that a sample location is barren. The absence of confirmed barren holes means the negative class cannot define a supervised deposit/non-deposit boundary.


Yes. A reliable geological map could be the project’s most important improvement, though it does not convert undrilled areas into confirmed barren ground.

It can help by:

- Mapping favorable host units, volcanic sequences, exhalites, iron formations, and the main Bathurst Supergroup stratigraphy.
- Identifying faults, shear zones, contacts, and structural repetitions that may control VMS lenses.
- Defining geologically inappropriate areas as **exclusion zones**, such as post-mineral cover or units without VMS affinity.
- Providing a geological basis for positive occurrence stratification and independent validation.
- Adding categorical lithology, unit age, fault proximity, and horizon proximity as model predictors.
- Ranking background points within the same stratigraphic and structural setting as known deposits.
- Distinguishing **geologically favorable non-deposit terrain** from clearly unfavorable terrain.

For negative sampling, favor selecting background points only when the geology is understood and coverage is adequate. Do not automatically label every cell outside a favorable unit as barren. Unknown cover, poor mapping, and untested favorable sequences must remain uncertain.

A suitable workflow would be:

1. Convert the geological map into validated raster or polygon layers.
2. Capture deposit-host-unit membership and distance to favorable horizons/contacts.
3. Exclude mapped cover or unrepresentative domains from training if predictors cannot distinguish them from target geology.
4. Generate background or pseudo-absence points within mapped, well-characterized permissive domains.
5. Quantify sensitivity to distance from horizon, fault proximity, and mapped lithology.
6. Validate results against withheld known occurrences and independent drilling.

Use language such as “outside currently known mineral occurrence domains” or “geologically dissimilar background,” not “barren.” A geological map improves geological credibility, but absence of a deposit on a map does not prove barrenness.
Therefore, the repository’s next rigorous step is to replace the current 476-“barren” GeoNB presentation with an occurrence-versus-background or positive-unlabelled study, and preserve the evidence gate so unverified drilling cannot be relabeled as barren.
