# ReAnalysis-VMS-Deposit (Bathurst Mining Camp)

Workspace for Mineral Prospectivity Mapping (MPM) in the **Bathurst Mining Camp (BMC), New Brunswick, Canada** (`EPSG:2953`).

Scenario 1 uses reviewed drillhole negatives and is the primary label-strategy
baseline throughout. Its integrated nested-tuned assessment under the primary
spatial folds and its full-data fits are the primary models. Scenario 1 under
easting folds uses the same label strategy but a different evaluation
partition; fixed-model Scenario 1 uses that strategy with untuned settings.
Removal sensitivity starts from the reviewed labels and removes a subset.
Exploratory Scenarios 2 and 3 replace the reviewed negatives with
dissimilarity-based proxy negatives; Scenario 4 combines reviewed drillholes
and Mahalanobis-selected cells.

## Canonical 100 m Grid & Raster Sanitization

All `11` aligned raw geophysical layers (`data/processed/aligned_100m/`) and `8` derived layers (`outputs/geophysics_derivatives/`) share the exact grid of `data/raw/geonb/study_boundary.gpkg` (`389,333` pixels = `3,893.33 km²`):

- **CRS**: `EPSG:2953` (`NAD83(CSRS) / New Brunswick Stereographic`)
- **Shape / Resolution**: `640` rows × `786` cols at `100.0 m`
- **Bounds**: `[2483775.0, 7563912.5, 2562375.0, 7627912.5]`
- **NoData**: `-9999.0`
- **Radiometrics handling**: Negative and zero values are preserved (background-subtracted/residual grids; ~52% of valid pixels are negative). Division-by-zero ratio spikes in `rad_thk_bmc`, `rad_uk_bmc`, and `rad_uth_bmc` are winsorized to `[p0.5, p99.5]` inside the study boundary.
- **Gravity & Magnetic derivatives**: Computed on `aligned_100m/` without dropping `0.0` crossings (`calculate_gravity_derivatives.py`, `calculate_magnetic_derivatives.py`).

## Standardized Vector Layers (`data/raw/geonb/`, `data/raw/labels/`)

| File | Layer | Features | Notes |
|---|---|---:|---|
| `study_boundary.gpkg` | `study_irregular_boundary` | 1 | `3,893.33 km²` (`389,333` px at 100 m) |
| `geologic_map.gpkg` | `Irregular_geologic_map` | 137 | Standardized from `geologic map.gpkg`; `3,841.61 km²` dissolved (use nearest-polygon fallback for `51.72 km²` contact slivers) |
| `geologic_contacts.gpkg` | `geologic_contacts` | 400 | `FEATURE = 'GGGBD'` |
| `Faults.gpkg` | `fault_lines` *(default)* | 535 | Full fault network (`1,492.0 km`); secondary layer `Faults` (465 features) is a strict subset |
| `study_till_geochemistry.gpkg` | `irregular_study_till_geochemistry` | 1,981 | 17 elements; contains detection-limit zeros and missing values (`mn`, `in`, `tl`, `bi`) |
| `study_mineral_occurrence.gpkg` | `mineral_occurrence_irregular_boundary` | 274 | Standardized from `study_mineral ccurrence.gpkg` |
| `vms_deposit_label.gpkg` | `vms_deposits_label` | 45 | Known VMS deposits |
| `no_VMS_labels.gpkg` | `irregular_no_VMS_labels` | 83 | GeoNB drillholes (`83` unique `rept_no`, `>= 1,065.5 m` from VMS deposits) |

## Preprocessing Commands

```bash
python pipeline/01_preprocessing/align_and_sanitize_rasters.py
python pipeline/02_geophysics/calculate_gravity_derivatives.py
python pipeline/02_geophysics/calculate_magnetic_derivatives.py
```

## Bounded till interpolation comparison

`python pipeline/03_geochemistry/benchmark_bounded_interpolation.py` compares
isotropic IDW parameterizations with 75- and 90-degree anisotropic IDW for
five core elements using station and spatial-block cross-validation. It uses
the production 5 km Euclidean neighbourhood limit, estimates zero replacement
from each training split, and reports coverage and errors at held-out station
locations. The anisotropic alternatives select up to 12 neighbours using
anisotropic distance among stations within 5 km in Euclidean distance. These
are point-location interpolation diagnostics, not validation of the raster
sampling or downstream prospectivity models; the station spatial blocks are
not the labelled-location model folds. Results use full-survey station
coordinates to construct the spatial blocks. Missing predictions are excluded
from error metrics and retained in the station-level output.

## Label coverage diagnostics

Negative labels are based on review of drill logs and reported mineralization
interpreted as non-VMS. They are proxy negative evidence, not proof that the
surrounding area or untested intervals lack VMS mineralization.

After building the training dataset, run:

```bash
python pipeline/04_training/characterize_labels.py
```

The outputs in `outputs/label_diagnostics/` compare label locations with
study-area geological raster classes and individual predictor distributions,
and report fold counts and distances from negative locations to known VMS
locations. Geological classes at points are sampled from the 100 m raster;
these may differ from polygon-based label metadata at contacts. Distributions
describe only mapped or observed values and do not establish class-label
representativeness, prove a drillhole is barren, or measure label confidence.
The analysis uses full-study geochemical rasters and is descriptive, not a
leakage-free validation or feature-selection procedure.

`python pipeline/04_training/describe_geochemistry_folds.py` adds
geochemical feature distributions and missingness by fold, class, and
training/validation split. The 5th-95th percentile reference is calculated
from each fold's training locations, without imputing missing values. Nearest
till distance describes the nearest station for any element at the sampled
raster cell, not necessarily a station with a particular element measured.
The analysis is descriptive and uses full-survey geochemical surfaces.

## Exploratory negative-label sensitivity

Candidate spatial arrangements can be inspected with
`python pipeline/04_training/compare_spatial_arrangements.py`. The existing
class-independent five-fold assignment is compared with class-constrained
four- and five-fold candidates. Candidates preserve 5 km connected components
and minimize weighted distances to fixed coordinate-only K-means anchors,
subject to minimum class counts. Multiple anchor initializations are compared
by their within-fold squared spatial distances, not model performance. This
encourages compactness but does not guarantee contiguous geographic blocks.
Diagnostics and a point map are saved
to `outputs/spatial_fold_comparison/`; they do not replace the training folds.
The candidates use labels to enforce class counts and must not be chosen based
on model scores. Pre-existing model and geochemistry results use the original
folds and must be regenerated if a different arrangement is adopted.

The coordinate-based existing five-fold arrangement is the primary study
split. The class-constrained five-fold candidate is a sensitivity scenario.
After generating the assignments above, run
`python pipeline/04_training/spatial_fold_sensitivity.py` for an exploratory
comparison using the same fixed Random Forest and XGBoost models, all 51
predictors and full-survey geochemistry. Fold-specific median imputation is
fitted only on training locations. Results are saved to
`outputs/spatial_fold_sensitivity/`; these are untuned preliminary results,
not independent final validation. The alternative uses class labels when
constructing folds. Its validation locations and class proportions differ from
the primary folds, so comparisons are not paired fold-to-fold and changes
cannot be attributed solely to class balance.

## Alternative negative-label strategies

The analyses compare four training-negative strategies:

- **Scenario 1:** reviewed drillhole negatives (the primary baseline).
- **Scenario 2:** cosine-dissimilar proxy cells replace reviewed negatives.
- **Scenario 3:** complete-case Mahalanobis-distant proxy cells replace
  reviewed negatives.
- **Scenario 4:** reviewed negatives plus an equal number of
  Mahalanobis-selected proxy cells.

Scenarios 2 and 3 match the number of reviewed training negatives in each
split; Scenario 4 doubles it. Generated cells are proxy labels, not confirmed
barren locations. The fixed-model and nested-tuned experiments below evaluate
these strategies separately.

## Negative-label removal sensitivity

Run `python pipeline/04_training/negative_label_sensitivity.py` to compare
fixed Random Forest and XGBoost baselines with repeated random removal of 10%
and 20% of training negatives. Each spatial fold retains its original
validation labels; median imputation is fitted on the remaining training data.
Paired fold metrics and mean-over-fold repeat summaries are written to
`outputs/negative_label_sensitivity/`. Removal rates are hypothetical and do
not estimate misclassification rates or individual drillhole confidence.
These are exploratory, untuned models using full-survey geochemical surfaces
and globally fitted geochemical PCA/FA, not the withheld-region validation or
final model comparison. Small validation folds make metrics unstable; repeat
ranges describe random removals, not confidence intervals.

Run `python pipeline/04_training/negative_label_sensitivity.py --core11`
to repeat the same fixed-model experiment with 45 predictors (11 core
elements and eight derived PCA/FA variables plus 26 other predictors). It
uses the original folds, 10% and 20% removal rates, ten repeats, seeds and
training-only imputation and writes separately to
`outputs/negative_label_sensitivity_core11/`, including the feature list.
Models are fixed, not retuned after each removal, and differ from the
nested-tuned models used in the predictor-group comparison and final maps.

## Fixed-model negative-label sensitivity experiments

### Scenario 2: dissimilarity-based proxy negatives

Run `python pipeline/04_training/compare_negative_strategies.py` for an
exploratory comparison of Scenario 1's reviewed drillholes with Scenario 2's
grid-sampled proxy negatives. Following the dissimilarity procedure of
[Parsa and Cumani (2025)](https://doi.org/10.1007/s11053-025-10468-z),
each eligible cell is scored by its mean cosine similarity to the training
deposits after min–max scaling. Uniform random samples are drawn without
replacement from the lowest 10% of similarities, including threshold ties.
This adapts the method to the 45 core predictors and 100 m Bathurst grid;
it is not a replication of their MVT study.

The existing five folds and fixed RF/XGBoost models are retained. For each
fold, all labelled cells and cells within 5 km of a held-out label are
ineligible. Selection medians and min–max scaling are fitted on the remaining
study-grid cells; only training deposits are used to calculate similarity.
Training-negative counts match Scenario 1 in each fold (58–70), and ten
random selections are tested. Both scenarios are evaluated against the
same held-out deposits and reviewed drillholes. Fold-specific model
imputation is fitted separately on each model's training samples.

Outputs are written separately to `outputs/negative_strategy_scenario2_core11/`:
selected cells and missingness diagnostics, paired fold and repeat metrics,
held-out capture at the top 10%, 20% and 30% of each fold's full-grid scores,
and two exploratory full-data score rasters. The latter use all 45 deposits
and one reproducible selection of 83 pseudo-negatives; they use fixed models,
not the nested-tuned Scenario 1 final models. Scores are relative, not
calibrated probabilities. Ties are included in area cutoffs.

The mean five-fold ROC-AUC changed from 0.567 to 0.530 for RF and from 0.563
to 0.548 for XGBoost. Mean average precision changed from 0.441 to 0.473 and
from 0.434 to 0.460, respectively. Across the ten random selections, 2,356
of 3,320 selected training-cell instances had at least one missing predictor;
median imputation can therefore materially affect dissimilarity and selection.
Repeat ranges measure sampling variability, not confidence intervals.
Results are exploratory, use previously inspected and sometimes small folds,
and retain full-survey geochemical interpolation and globally fitted
transformations. Grid-selected pseudo-negatives do not establish absence of
VMS, and neither scenario has independent external validation.

### Scenario 3: Mahalanobis-based proxy negatives

Run `python pipeline/04_training/compare_negative_strategies.py --scenario 3`
to compare Scenario 1 with complete-case Mahalanobis selection. For each
fold, eligible complete-case grid cells standardize the 45 predictors.
The centre and Ledoit–Wolf shrinkage covariance are fitted on complete
training deposits only; 25–41 deposits are available across folds. Sample
randomly without replacement from the highest 10% of distances, including
ties, using the same sample counts, seeds, spatial buffers, fixed models and
held-out labels as the Scenario 2 comparison. All training deposits are used
to fit each model, including those omitted from distance estimation; model
median imputation is fitted on that model's training data.

Outputs are separate in `outputs/negative_strategy_scenario3_core11/` and
include selections, fold and repeat metrics, capture at 10%, 20% and 30%
whole-grid cutoffs, and exploratory full-data RF/XGBoost score rasters.
The full-data fit uses all 45 deposits and one sample of 83 pseudo-negatives;
it uses 43 complete deposits to estimate distance. The rasters are relative
scores, not calibrated probabilities or independent validation.

No selected pseudo-negative has missing predictors. However, complete-case
filtering excludes 112,538 of 389,333 study cells (28.9%), with uneven
geological coverage: for example, 98.6% of Tetagouche cells are complete,
versus 14.9% of Sheephouse Brook cells. The
`full_geological_coverage.csv` output reports coverage and selected cells
by rasterized geological unit. Excluded cells can still receive model scores
using model-training medians. Mean five-fold ROC-AUC changed from 0.567 to
0.555 for RF and from 0.563 to 0.565 for XGBoost; average precision changed
from 0.441 to 0.457 and from 0.434 to 0.461, respectively. Repeat ranges
describe sampling variability, not confidence intervals. Small inspected
folds, full-survey geochemistry and proxy-negative uncertainty still limit
interpretation. Scenario 2 and 3 also differ in missingness treatment, so
their differences cannot be attributed solely to the distance metric.

### Scenario 4: reviewed and Mahalanobis-based proxy negatives

Run `python pipeline/04_training/compare_negative_strategies.py --scenario 4`
to combine Scenario 1's reviewed training drillholes with the complete-case
Mahalanobis selections from Scenario 3. Each fold includes all 58–70 reviewed
training negatives plus an equal number of generated negatives. The generated
cells, selection seeds, spatial buffers and held-out labels match Scenario 3;
labelled cells are excluded from the generated sample. The full-data models
use 45 deposits, 83 reviewed negatives and 83 generated negatives.

The fixed model settings are unchanged; RF balanced class weights and XGBoost
positive-class weights are recalculated for each combined training set.
Median imputation is fitted on each model's training data. Generated
negatives are complete cases, but reviewed drillholes can still require
imputation. Full-data maps are exploratory relative scores, not calibrated
probabilities or independent validation. Outputs are saved separately in
`outputs/negative_strategy_scenario4_core11/`, including per-source training
counts, selected generated cells and geological coverage.

Mean five-fold ROC-AUC is 0.590 for RF and 0.542 for XGBoost, compared with
Scenario 1's 0.567 and 0.563. Mean average precision is 0.482 and 0.429,
compared with 0.441 and 0.434. At the nominal top-20% whole-grid cutoff,
mean held-out deposit capture is 48.0% and 42.9%, compared with 40.0% and
33.3%. These use fold-specific maps and are averaged over ten generated
selections. Results are exploratory: Scenario 4 doubles the training-negative
count relative to Scenarios 1 and 3, so changes cannot be attributed solely
to label composition. The complete-case geographic bias, small inspected
folds, proxy-negative uncertainty and full-survey geochemical transformations
also remain limitations.

### Easting-quantile fold sensitivity for Scenarios 1–4

Run each of the following to repeat the fixed-model scenario comparisons
with five sample-easting quantile bands:

```
python pipeline/04_training/compare_negative_strategies.py --scenario 2 --fold-scheme easting-quantile
python pipeline/04_training/compare_negative_strategies.py --scenario 3 --fold-scheme easting-quantile
python pipeline/04_training/compare_negative_strategies.py --scenario 4 --fold-scheme easting-quantile
```

Each command includes the same Scenario 1 reviewed-negative baseline.
Quantile boundaries are fitted to the 128 labelled locations; ties at a
boundary belong to the lower band. All four other bands' labelled samples
train the model. Unlike the primary folds, these bands do not preserve 5 km
clusters or guarantee any minimum distance between training and validation
labels. For generated negatives, the held-out band, all labelled cells and
the existing 5 km buffer around held-out labels are excluded; candidate
regions therefore also differ from the original-fold experiment. The same
fixed models, ten selections and fold-map capture procedure are used.

Results and fold diagnostics are saved separately under
`outputs/negative_strategy_scenario{2,3,4}_easting_quantile_core11/`.
Export the shared geographic validation bands as polygons with:

```
python pipeline/04_training/export_easting_fold_polygons.py
```

The resulting `outputs/easting_quantile_folds.gpkg` has five features in
`easting_quantile_folds`, numbered 0–4 from west to east and clipped to the
study boundary. Attributes include the easting bounds and validation-label
counts. Adjacent polygons share their boundary lines; for a point exactly on
an internal boundary, use the saved fold assignments or the easting rule
(ties belong to the lower band), rather than polygon intersection alone.
The exporter checks the saved Scenario 3 assignments and boundaries against
the current labelled dataset and will not overwrite an existing GeoPackage.
Full-data fits remain independent of fold assignment and do not replace the
primary tuned final maps. Comparisons are exploratory: the folds have
different validation samples and class proportions, and training and
validation locations may be close across an easting boundary.

| Negative strategy | RF ROC-AUC | XGBoost ROC-AUC | RF capture at 20% | XGBoost capture at 20% |
|---|---:|---:|---:|---:|
| 1: reviewed drillholes | 0.735 | 0.704 | 62.2% | 60.0% |
| 2: cosine | 0.619 | 0.606 | 60.9% | 55.8% |
| 3: Mahalanobis | 0.671 | 0.659 | 70.7% | 64.7% |
| 4: reviewed + Mahalanobis | 0.712 | 0.678 | 68.9% | 61.1% |

ROC-AUC is the unweighted mean across folds, averaged across ten selections
for Scenarios 2–4. Capture pools held-out deposits across five separate
fold-specific maps at each map's nominal top 20%, then averages the ten
selection repeats; cutoff ties are included. The closest training and
validation labels are about 428 m apart, so stronger spatial dependence is
possible than with the original 5 km-separated labels. In Scenario 2, 2,231
of 3,320 selected training-cell instances (67.2%) have missing predictors.
The complete-case generated samples in Scenarios 3 and 4 have none, but
still exclude cells with incomplete predictors. Differences from the
original-fold results cannot be attributed to fold geometry alone because
held-out labels, training-to-validation separation and generated-candidate
regions all change.

### Older fixed-model sensitivity maps for Scenarios 1 and 3

These are separate from the nested-tuned maps in the **Nested-tuned models
and prospectivity maps** section below. They are retained for the original
fixed-model sensitivity comparison, not as the scenario-specific
nested-tuned outputs.

Run `python pipeline/04_training/build_negative_strategy_maps.py` to generate
separate fixed-model Random Forest and XGBoost maps for both scenarios in
`outputs/scenario1_scenario3_fixed_maps_core11/`. Each map is supplied as
a georeferenced GeoTIFF and a PNG. The output also records the 83 generated
Scenario 3 cells, selection diagnostics, model provenance and map summaries.

Scenario 1 uses all 45 deposits and 83 reviewed drillholes; Scenario 3 uses
all 45 deposits and one reproducible sample of 83 complete-case
Mahalanobis-selected cells (seed 42). Both use the same fixed model settings
as the easting-quantile sensitivity table, rather than the tuned settings of
the primary final maps. The Scenario 3 full-data scores reproduce those
already saved by the scenario comparison. The easting-quantile folds are
used for evaluation, not to assign pixels in these full-data maps. The
maps are relative, uncalibrated scores; their training deposits are not
independent validation, and raw scores are not necessarily comparable
across models. Previously generated maps are not replaced.

For scenario-specific SHAP explanations and shared RF–XGBoost zones, run:

```
python pipeline/04_training/explain_final_models_shap.py --scenario 1
python pipeline/04_training/explain_final_models_shap.py --scenario 3
python pipeline/04_training/identify_shared_targets.py --scenario 1
python pipeline/04_training/identify_shared_targets.py --scenario 3
```

Outputs are saved in separate `scenario{1,3}_shap/` and
`scenario{1,3}_shared_targets/` directories under the fixed-map directory.
The SHAP analysis refits each fixed model and verifies every study-cell score
against its saved map. It explains the scenario's own training locations,
using those same locations as the interventional background: 45 deposits and
83 reviewed negatives for Scenario 1, or 45 deposits and the 83 saved
generated-negative cells for Scenario 3. Shared zones intersect each model's
full-study top 10%, 20% and 30%, with ties included and four-neighbour
connectivity; they have no area or distance filter. These are exploratory
full-data explanations and screens, not fold-specific explanations,
independent validation, calibrated probabilities or confirmed deposits.
Existing scenario output directories are not overwritten.

### Fixed-model SHAP for Scenarios 2 and 4

The fixed-model SHAP analysis also covers the existing full-data Scenario 2
and 4 maps:

```
python pipeline/04_training/explain_final_models_shap.py --scenario 2
python pipeline/04_training/explain_final_models_shap.py --scenario 4
```

The [Scenario 2](outputs/negative_strategy_scenario2_easting_quantile_core11/scenario2_shap/)
and [Scenario 4](outputs/negative_strategy_scenario4_easting_quantile_core11/scenario4_shap/)
directories contain feature rankings, point contributions, plots and metadata.
Each fit is reconstructed from the saved full-data selection and checked
against every saved map cell. Scenario 2 uses 45 deposits and 83 generated
negatives; Scenario 4 uses 45 deposits, 83 reviewed negatives and 83 generated
negatives. Each model's imputed training locations provide the explanation
sample and background. These fixed-model explanations are separate from the
nested-tuned SHAP results below; neither provides independent validation.

## Nested-tuned models and prospectivity maps

`python pipeline/04_training/nested_spatial_tuning.py` tunes four fixed
parameter combinations per model using mean inner-fold ROC-AUC. For both
primary and class-constrained outer arrangements, four coordinate-only inner
folds are formed from the outer training locations, keeping 5 km clusters
intact. Median imputation and class weights are fitted separately for each
inner training split; selected models are refitted on each outer training set.
All 51 predictors and full-survey geochemical surfaces are used. Geochemical
interpolation and PCA/FA were fitted to the full survey, not separately inside
inner folds; this evaluates a full-survey-available scenario, not the strict
withheld-region scenario. The outer folds have already been explored, some
inner validation folds have only one or three positives, and the 45:83 sample
ratio is not regional prevalence. Report fold-wise variability and avoid
presenting these estimates as an untouched independent test. Results and
inner-fold membership are saved to `outputs/nested_spatial_tuning/`.

The primary nested-tuned workflow above is unchanged. To additionally tune
the Scenario 1 and Scenario 3 negative strategies, run
`python pipeline/04_training/nested_negative_scenario_tuning.py`. Each
scenario uses the same five primary outer spatial folds and four inner
coordinate-only folds. Scenario 1 trains on the reviewed negatives retained
in each training split. Scenario 3 creates a fresh matched-size sample of
complete-case, high-Mahalanobis-distance grid negatives inside each training
split; its covariance is fit only to training deposits, and candidate cells
are excluded if labelled or within 5 km of either the inner or outer
validation locations. Both scenarios are evaluated against the same held-out
deposit and reviewed-drillhole labels. After outer-fold evaluation, each
scenario is tuned on all labels and refit to create separate full-data RF and
XGBoost score rasters and model files.

Outputs are saved under `outputs/nested_negative_scenarios_core11/`, including
outer-fold metrics and predictions, inner-tuning records, selected Scenario 3
negative-cell coordinates, inner-fold memberships, final tuning metrics, and
scenario-specific final models. The Scenario 3 final map uses one reproducible
sample of 83 generated negatives. These analyses reuse previously explored
folds and full-survey geochemistry; outer-fold metrics are exploratory, not
untouched external validation. Scores are relative and uncalibrated, and
generated negatives do not establish that a cell is truly unmineralized.

To make the corresponding geographic easting-band Scenario 1 and Scenario 3
fits, run:

```
python pipeline/04_training/nested_negative_scenario_tuning.py --fold-scheme easting-quantile
```

This uses the five existing west-to-east quantile bands as outer validation
folds. Scenario 3 candidate cells exclude the full held-out band, all labelled
cells, and cells within 5 km of held-out labels. The inner tuning folds remain
coordinate-derived spatial folds within each outer training set. Outputs are
separate under `outputs/nested_negative_scenarios_easting_core11/`.

The three-case comparison uses the existing primary core11 final models plus
these easting-tuned Scenario 1 and Scenario 3 full-data refits. Generate
top-10-feature TreeSHAP explanations and a common nested-metric summary with:

```
python pipeline/04_training/explain_nested_model_comparison.py
```

This writes `nested_tuning_comparison.csv` and per-case SHAP plots, ranked
feature tables, and point contributions under `outputs/nested_model_comparison/`.
Top features are ranked by mean absolute SHAP on each model's own training
locations. These are fitted-model explanations, not causal effects or
independent validation. The prospectivity maps are the primary maps under
`outputs/preliminary_prospectivity_maps_core11/` and the two easting-scenario
maps under `outputs/nested_negative_scenarios_easting_core11/final_models/`.

Export the per-model target GeoPackages for each case with:

```
python pipeline/04_training/export_model_targets.py --model-dir outputs/preliminary_prospectivity_maps_core11 --output-dir outputs/nested_model_comparison/primary/target_layers
python pipeline/04_training/export_model_targets.py --model-dir outputs/nested_negative_scenarios_easting_core11/final_models/scenario1 --output-dir outputs/nested_model_comparison/scenario1_easting/target_layers
python pipeline/04_training/export_model_targets.py --model-dir outputs/nested_negative_scenarios_easting_core11/final_models/scenario3 --output-dir outputs/nested_model_comparison/scenario3_easting/target_layers
```

Each case gets separate `RF_targets.gpkg` and `XGBoost_targets.gpkg` files
with top-10%, top-20%, and top-30% layers, using the existing full-study
quantile and four-neighbour zone rules. These target layers are exploratory
screens, not confirmed discoveries or independent validation.

To calculate comparable held-out deposit capture for the primary and both
nested easting cases, run:

```
python pipeline/04_training/assess_nested_scenario_capture.py
```

The assessment rebuilds each outer-fold model, verifies its held-out
predictions against the saved fold results, and checks that primary capture
reproduces the existing assessment. It reports pooled capture at whole-grid
top-10%, top-20% and top-30% cutoffs plus fold ranges in
`outputs/nested_model_comparison/success_rates/`. The easting-fold estimates
do not enforce a 5 km separation between reviewed training and validation
labels and are not directly comparable to the primary spatial-fold estimates.

For nested tuning of the remaining negative strategies without overwriting the
existing Scenario 1/3 results, run:

```
python pipeline\04_training\nested_negative_scenario_tuning.py --fold-scheme spatial --scenarios scenario2 scenario4 --output-dir outputs\nested_scenarios_2_4_spatial_core11
python pipeline\04_training\nested_negative_scenario_tuning.py --fold-scheme easting-quantile --scenarios scenario2 scenario4 --output-dir outputs\nested_scenarios_2_4_easting_core11
python pipeline\04_training\explain_nested_model_comparison.py --additional-cases
python pipeline\04_training\assess_nested_scenario_capture.py --all-scenarios
```

Scenario 2 selects the lowest cosine-similarity decile using training
deposits; its candidate-cell preprocessing permits missing values. Scenario
4 retains reviewed training negatives and adds a matched number of
complete-case Mahalanobis-selected cells, using the same seeds and selection
rules as Scenario 3. Generated cells exclude labelled locations and
validation buffers; easting runs also exclude the held-out band. Each split
uses one reproducible generated-negative selection, not an average over the
ten selections of the earlier fixed-model sensitivity analysis.

The full-data maps are in each new run's `final_models` directory; SHAP
outputs and the all-scenario fold-metric table are under
`outputs\nested_model_comparison`. Export `RF_targets.gpkg` and
`XGBoost_targets.gpkg` for each scenario and fold scheme using the exporter
above with the corresponding model and output directories. Final-model
tuning uses the same labelled locations to define inner folds regardless of
outer evaluation scheme; the fitted training sample follows each strategy.
The outer-fold assessments, not the final maps, distinguish the geographic
holdouts. Results describe the inspected folds and one
generated sample per split, not independent evidence of strategy superiority.

## Nested predictor groups and permutation importance

`python pipeline/04_training/nested_predictor_groups.py` applies the same
limited inner-fold ROC-AUC search to the five predictor groups using the
primary spatial folds. It saves inner tuning, outer-fold metrics, predictions,
and feature membership to `outputs/nested_predictor_groups/`. The same
full-survey, small-fold, and previously inspected-fold limitations apply.
Outer-fold comparisons are exploratory and must not be used as an untouched
test after selecting predictors or model variants.

Run `python pipeline/04_training/nested_predictor_groups.py --core11 --permutation-importance`
to repeat all five predictor-group comparisons with the 11 core elements and
their eight CLR-PCA/FA predictors (excluding the six sparse elements).
Results are saved separately in `outputs/nested_predictor_groups_core11/`.
`python pipeline/04_training/nested_scenario_predictor_groups.py --workers 2`
extends the core-feature comparison to all four negative-label strategies
under both primary spatial and easting folds. It reuses the saved Scenario 1
spatial predictor-group results and integrated scenario results; integrated
outer predictions for the other cases are reconstructed and checked
against the saved predictions. The other predictor groups are retuned for
each split, strategy, fold scheme and classifier. The script requires the
four existing nested-scenario output directories and writes results to the
new `outputs/nested_predictor_groups_all_scenarios_core11/` directory; it
refuses to overwrite that directory.

For Scenarios 2–4, the existing split-specific generated negatives, selected
using all 45 predictors, are held fixed across predictor groups. Reduced
models therefore still depend on omitted predictors through negative
selection; this is a comparison of classifier inputs conditional on that
selection, not a fully isolated predictor-ablation experiment. Scenario 1
uses reviewed negatives. Results remain exploratory rather than independent
validation.

For each primary-spatial Scenario 1 integrated model, each feature is
permuted ten times within each held-out outer fold; the ROC-AUC decrease is reported per repeat and averaged
by fold and across folds. A negative decrease means permutation improved
that fold's score. This measures marginal model reliance, not a causal effect
or independent evidence of geological importance. Correlated raw and
PCA/FA predictors can share or mask importance, and permutation can create
unrealistic feature combinations. Folds have already been inspected, some
contain only three positives, and full-survey geochemical transformations
remain shared across folds; the results are exploratory, not independent
validation.

## Interpolation sensitivity

`python pipeline/04_training/compare_interpolation_models.py` compares the
existing isotropic IDW with an experimental 75-degree, 2:1 anisotropic IDW
at labelled raster-cell centres. It keeps the 5 km core and 3.5 km sparse
Euclidean radius, selects up to 12 neighbours using anisotropic distance, and
reuses the same full-survey CLR/PCA/FA fitting procedure. Geochemistry-only
and integrated models are separately tuned using the same spatial folds and
limited inner search. Outputs in `outputs/interpolation_model_sensitivity/`
are point-level sensitivity results, not alternative camp-wide rasters.
The 75-degree direction is a test assumption, not validated ice-flow evidence.
Both methods use the full survey and globally fitted geochemical transforms,
not strict withheld-region geochemistry. Fold results have already been
inspected and are not an independent final test.

## Exploratory predictor-group comparison

Run `python pipeline/04_training/compare_predictor_groups.py` to compare
geophysics, geochemistry, geology/structure, geophysics plus geochemistry,
and all three groups, using the same fixed models and spatial folds as the
negative-label sensitivity baseline. The output includes feature membership,
fold metrics, mean-over-fold summaries and validation scores. These comparisons
use full-survey geochemical surfaces and globally fitted geochemical PCA/FA;
they are exploratory and do not replace nested, fold-specific validation.
Because the folds have already been inspected, their scores should not be
treated as an independent final test after choosing models or predictor groups.

## Withheld-region geochemistry sensitivity

`python pipeline/04_training/withheld_region_geochemistry.py` compares the
full-survey baseline with a stricter scenario. Each till station is assigned
to the fold of its nearest labelled location, defining nearest-label regions.
For each fold, all stations assigned to its validation region are withheld
from zero replacement, interpolation, scaling, PCA and factor analysis.
Geochemical predictors for both training and validation points are rebuilt at
their raster-cell centres using the remaining stations and the existing 5 km
core and 3.5 km sparse distance limits. Fold-specific median imputation is
then fitted on the model-training locations. Coverage, station assignment,
rebuilt values and paired model results are saved in
`outputs/withheld_region_geochemistry/`.

This sensitivity scenario assumes station availability outside the held-out
region and uses the labelled locations to define regions. It is not a
geological boundary or an independent external test. Many validation
geochemical values can be missing and imputed; report coverage when comparing
scores. The full-survey and withheld scenarios represent different data
availability assumptions, not a pure comparison of interpolation accuracy.

Run `python pipeline/04_training/withheld_region_geochemistry.py --core11`
to repeat this experiment with 45 predictors, excluding the six sparse
elements. Results, fold-specific core features and coverage are written
separately to `outputs/withheld_region_geochemistry_core11/`. As in the
original experiment, both scenarios use fixed, untuned models and original
folds; they are not the nested-tuned models used for the final maps.
The withheld experiment removes validation-region stations from interpolation
and geochemical transformations but uses all label coordinates to define
nearest-label regions. Report missingness and fold variability; the regions
are not independent external validation, and this experiment does not
isolate interpolation error from changes in station availability.

## Preliminary prospectivity maps

Run `python pipeline/04_training/build_preliminary_maps.py` to fit separate
integrated Random Forest and XGBoost models on all labelled locations and
produce preliminary 100 m score rasters and a map overview in
`outputs/preliminary_prospectivity_maps/`. The same 51 predictors, isotropic
full-survey geochemistry, class weighting and median imputation used in the
exploratory models are retained. The final hyperparameters are selected by
mean ROC-AUC over four coordinate-based, 5 km cluster-preserving folds on the
full labelled dataset; fold assignments and tuning results are saved. These
are tuning folds, not a new independent test. The two models are not averaged.

Run `python pipeline/04_training/build_preliminary_maps.py --geochemistry core11`
for a separate set of maps using 45 predictors: 11 core-element rasters,
eight CLR-PCA/FA predictors derived from those core elements, and 26
geophysical, geological and structural predictors. The six sparse-element
rasters are excluded. Results are saved separately in
`outputs/preliminary_prospectivity_maps_core11/`, preserving the 17-element
maps. This option also reports nested results using the existing primary five
spatial folds, with the same limited tuning and class weighting as the
17-element integrated comparison. Those folds have already been inspected;
the comparison does not provide an independent test.

The core-only choice aligns the individual elements with the composition
used to derive PCA/FA and avoids reliance on sparse-element imputation.
In the current full-survey rasters, 57.4% of study cells lack at least one
of the six sparse-element predictors, whereas all 19 selected core-derived
predictors are present at every study cell. This is coverage after
interpolation, not a claim that every cell was sampled or that sparse
elements are uninformative. The sparse elements use a shorter 3.5 km support
radius than the 5 km core elements, which contributes to the difference.

Scores are relative model outputs, **not calibrated probabilities of a VMS
deposit**. Known deposits shown on the map were used to train the models;
the negative drillholes are proxy negatives. The study's spatial folds have
already been inspected, full-survey geochemistry and global CLR/PCA/FA are
used, and there is no independent external validation. The accompanying
`missing_geochemistry_count.tif` records how many selected geochemical
predictors were imputed at each cell (25 for all elements, 19 for core-only);
high missingness reduces information
available to the models and does not itself quantify prediction uncertainty.

Run `python pipeline/04_training/assess_success_rates.py` after producing the
core-only maps to compare apparent deposit capture with spatially held-out
capture, ROC-AUC, average precision and classification metrics at the top
10%, 20% and 30% of model-ranked study cells. The apparent curves reuse all
training labels and are not validation. For each held-out fold, the existing
nested-tuned model is refitted on the other folds, scores the whole study
grid, and defines its own full-grid area thresholds; known deposits and
proxy negatives in the held-out fold are evaluated against those thresholds.
Counts are summed across disjoint held-out folds and area percentages are
averaged across five different maps, not measured on a single combined map.
Threshold ties are included. Precision describes only the labelled sample,
not regional positive predictive value. Full-survey geochemical transforms,
small and previously inspected folds, and absence of external validation
remain limitations. Results are saved in `outputs/core11_success_assessment/`.

## Shared preliminary target screen

After generating the core-only maps, run
`python pipeline/04_training/identify_shared_targets.py` to screen the top
10%, 20%, and 30% of cells separately within each model. Score quantiles are
computed across the study area and ties at the cutoff are included, so the
actual selected fraction may be slightly larger than requested. Agreement
rasters, a map, and four-neighbour connected shared-zone polygons are written
to `outputs/core11_shared_target_screen/`. No zones are excluded by size or
distance to a known deposit. Each zone reports the number of known training
deposits in its cells and its minimum distance to a known deposit; these are
descriptive, not independent validation. Model agreement is not a calibrated
probability, a confirmed deposit, or a substitute for geological review.

Run `python pipeline/04_training/review_shared_targets.py` to characterize
every shared zone using the existing geology and structural rasters. It
saves full reviewed zone tables and polygons for all three thresholds, a
geological-unit composition table, and a separate top-10% shortlist using
the user-selected minimum area of 0.1 km² and minimum distance of 1 km from
known VMS locations. The shortlist is ordered by area for presentation,
not by proven prospectivity. Distances to faults and contacts summarize
raster-cell distances; geological coverage and unit proportions are based
on the mapped cell-centre raster. Outputs are saved under
`outputs/core11_geological_review/`.

The top-10% screen is mathematically nested inside the 20% and 30% screens;
parent-zone links describe expansion and merging, not independent
persistence. Geology and structure were model inputs, so their agreement
with targets is contextual rather than independent validation.

Run `python pipeline/04_training/compare_shortlist_thresholds.py` to compare
the user-selected minimum zone areas of 0.5, 1.0 and 2.0 km² against minimum
distances to known VMS locations of 0.5, 2.0 and 5.0 km. All nine scenarios
use the same top-10% shared zones and inclusive thresholds. The saved summary
includes empty scenarios, while the GIS layer keeps every zone with one
selection flag per scenario. These results in
`outputs/core11_shortlist_threshold_sensitivity/` describe sensitivity to
screening rules, not model validation or a ranking of deposit probabilities.

Run `python pipeline/04_training/review_selected_zones.py` to compile the
30 unique zones in the seven user-selected nonempty threshold scenarios.
For each zone, the outputs include geological context, scenario membership,
and all occurrence and till points intersecting the zone; where none
intersect, equally nearest records are included instead. Occurrence records
are cross-checked against training-label names, 100 m raster cells and
nearest-label distances. An unmatched record is not proof of independence
or of VMS mineralization. Till counts describe direct station locations,
not zone-wide interpolation support; complete-core counts include reported
zeros, which are censored observations. Results are saved in
`outputs/core11_selected_zone_review/`.

## Final-model SHAP explanations

With the `shap` package available, run
`python pipeline/04_training/explain_final_models_shap.py` after building the
core-only final maps. For each saved model it uses interventional TreeSHAP
on the positive-class model score, with all 128 imputed training locations
as both background and explained locations. Outputs in
`outputs/core11_final_model_shap/` include feature summaries, point-level
contributions, beeswarm plots, baselines and additivity checks.

These are explanations of fitted full-data models at their training
locations, not spatially held-out or independent validation. The labelled
sample and background are not representative samples of the study grid.
Scores are uncalibrated; correlated predictors and the choice of background
affect SHAP values, which are not causal effects.

## Individual model target layers

Run `python pipeline/04_training/export_model_targets.py` after producing the
core-only final maps to create `RF_targets.gpkg` and `XGBoost_targets.gpkg`
in `outputs/core11_model_targets/`. Each contains `top_10`, `top_20`, and
`top_30` polygon layers for QGIS. These are separate per-model screens using
whole-study score quantiles, including ties and both model-only and shared
cells. Four-neighbour zones are not filtered by area or distance. Layer
attributes include area, both model scores and distances to known deposits;
`zone_id` is unique within each layer only. The layers are nested and use
all-label training models; they are exploratory, not confirmed discoveries or
independent validation. The exporter refuses to overwrite existing files.

For the fixed-model Scenario 1 and Scenario 3 maps, run:

```
python pipeline/04_training/export_model_targets.py --scenario 1
python pipeline/04_training/export_model_targets.py --scenario 3
```

The same per-model top-10%, top-20% and top-30% rules are used. Each
scenario gets its own `RF_targets.gpkg`, `XGBoost_targets.gpkg`,
`summary.csv` and `metadata.json` under
`outputs/scenario1_scenario3_fixed_maps_core11/scenario1_targets/` or
`outputs/scenario1_scenario3_fixed_maps_core11/scenario3_targets/`.
These use the corresponding fixed-model full-data maps, not the primary
tuned maps or individual easting-fold maps. They are exploratory screens;
training deposits and high scores are not independent validation or proof
of mineralization. Existing target files are not overwritten.

See [LICENSE](LICENSE) for licensing details.
