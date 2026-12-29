# Bathurst VMS: objective-by-objective results

## Scope and interpretation

This is a consolidated, exploratory account of the core-feature analyses.
The data comprise 45 known VMS deposits and 83 drillholes interpreted as
proxy negatives. The integrated models use 45 predictors: 18 geophysical,
8 geological/structural, 11 core-element and 8 core-derived CLR-PCA/FA
variables. The core elements are Ag, As, Ba, Co, Cu, Fe, Mo, Ni, Pb, Sb and
Zn. Six sparse elements are excluded.

The study inventory includes 1,981 till stations with 17 available
elements and 11 supplied gravity, magnetic and radiometric layers. Seven
additional gravity and magnetic derivatives bring the geophysical
predictor count to 18. Electromagnetic data were excluded because of
concern that conductive Carboniferous sedimentary rocks may obscure
underlying responses; their contribution was not evaluated. The 274
occurrence records were reserved for contextual review, not model training
or independent validation.

The six sparser elements (Bi, Cd, In, Mn, Sn and Tl) were omitted from the
principal core-feature models because of coverage and interpolation
support, not because they were shown to be geologically uninformative.
Core-element grids were interpolated in log10 space. For PCA/FA, 1,724
complete station compositions were CLR-transformed using natural logs and
standardized before fitting. At each complete grid cell, the interpolated
log10 values were back-transformed, CLR-transformed across the 11 elements
and standardized using the station-fitted means and standard deviations;
the fitted PCA/FA models then produced four component and four factor
scores. This primary preprocessing used the full available survey.
[Preprocessing summary](geochem_features/geochem_preprocessing_summary.csv);
[PCA coefficients and factor loadings](geochem_features/geochem_core11_clr_loadings.csv).
PC1 contrasts positive As, Cu, Sb and Zn coefficients with negative Ni,
Ba, Fe and Ag coefficients. FA3 has a strong positive As loading and a
negative Ni loading. These describe fitted multielement patterns, not
element–component correlations or established geological causes.

The primary spatial assessment uses five coordinate-based, 5 km
cluster-preserving folds. Their positive/negative counts are 3/14, 3/13,
7/13, 18/18 and 14/25. Inner tuning considers four parameter combinations
per model with four inner folds. The folds have already been inspected and
are not an untouched independent test. Full-survey interpolation and
globally fitted geochemical transformations are shared across folds except
in the separate withheld-region experiment. Folds with few deposits produce
unstable metrics.

The editable [fold visualization](spatial_fold_visualization/spatial_validation_folds.gpkg)
contains the actual labelled-point assignments. Its illustrative polygons
assign each 100 m study cell to its nearest labelled point's fold; these
boundaries were not used to construct the validation folds or train the
models.

Final maps are fitted to all 128 labels. Their scores are relative scores,
not calibrated probabilities, and proxy negatives do not prove absence of
VMS mineralization outside tested intervals.

## Objective 1: Evaluate combined geophysical and till-geochemical indicators

### Predictor-group comparison

Mean and range are across five outer folds of the nested-tuned models. The
geology group also includes structural predictors. The integrated group
combines all three groups.

| Predictors | RF ROC-AUC mean (fold range) | XGBoost ROC-AUC mean (fold range) |
|---|---:|---:|
| Geophysics | 0.580 (0.275–0.786) | 0.574 (0.341–0.714) |
| Geochemistry | 0.509 (0.176–0.769) | 0.493 (0.088–0.769) |
| Geophysics + geochemistry | 0.541 (0.165–0.769) | 0.557 (0.187–0.694) |
| Geology/structure | 0.727 (0.469–0.949) | 0.675 (0.444–1.000) |
| Integrated | 0.573 (0.110–0.744) | 0.595 (0.143–0.810) |

These results do **not** show a consistent improvement from adding
geochemistry to geophysics. Geology/structure has the highest mean in this
comparison, but ranges overlap substantially and model/group selection on
these examined folds is exploratory. The results do not prove that any
predictor group is uninformative or establish performance at new deposits.
[Full group results](nested_predictor_groups_core11/summary.csv).

### Integrated model fold results

| Fold | Deposits / proxy negatives | RF ROC-AUC | RF average precision | XGBoost ROC-AUC | XGBoost average precision |
|---:|---:|---:|---:|---:|---:|
| 0 | 3 / 14 | 0.690 | 0.362 | 0.810 | 0.656 |
| 1 | 3 / 13 | 0.744 | 0.554 | 0.692 | 0.333 |
| 2 | 7 / 13 | 0.110 | 0.241 | 0.143 | 0.246 |
| 3 | 18 / 18 | 0.719 | 0.720 | 0.691 | 0.720 |
| 4 | 14 / 25 | 0.603 | 0.448 | 0.640 | 0.517 |
| Mean | — | 0.573 | 0.465 | 0.595 | 0.494 |

The fold range in average precision is 0.241–0.720 for RF and 0.246–0.720
for XGBoost. Average precision is sensitive to the positive fraction, which
varies by fold; it is not a regional discovery rate.
[Fold metrics](core11_success_assessment/auc_by_fold.csv).

### Capture at ranked-area cutoffs

Each held-out fold's separately tuned model scores the entire study grid; its
cutoff is defined from that map. Confusion counts are pooled across the five
disjoint held-out folds. Thus the reported area is approximately the nominal
fraction on each of five maps, not an area measured on one combined map.
Ties are included.

| Model | Top area | Deposits captured / 45 | Proxy negatives excluded / 83 | Label-sample precision |
|---|---:|---:|---:|---:|
| RF | 10% | 9 (20.0%) | 69 (83.1%) | 39.1% |
| RF | 20% | 18 (40.0%) | 58 (69.9%) | 41.9% |
| RF | 30% | 24 (53.3%) | 47 (56.6%) | 40.0% |
| XGBoost | 10% | 5 (11.1%) | 73 (88.0%) | 33.3% |
| XGBoost | 20% | 14 (31.1%) | 55 (66.3%) | 33.3% |
| XGBoost | 30% | 21 (46.7%) | 50 (60.2%) | 38.9% |

Label-sample precision is captured deposits divided by all selected labels;
the sampled class ratio is not regional prevalence. Both final all-label
models capture 45/45 training deposits in their top 10% of mapped cells.
That is apparent resubstitution performance, **not** held-out validation or
an expected discovery rate.
[Classification table](core11_success_assessment/classification_at_area_cutoffs.csv);
[capture curves](core11_success_assessment/capture_curves.png).

### Withheld-region geochemistry sensitivity

In a separate fixed, untuned integrated-model experiment, mean fold
ROC-AUC changed from 0.567 (range 0.110–0.769) to 0.606 (0.286–0.857)
for RF and from 0.563 (0.143–0.738) to 0.545 (0.286–0.714) for XGBoost
when validation-region till stations were withheld. In that scenario,
98/128 validation locations had no geochemical predictors and required
imputation. This compares different station-availability scenarios, not
interpolation error alone; the nearest-label regions are not an independent
external test.
[Results](withheld_region_geochemistry_core11/summary.csv);
[coverage](withheld_region_geochemistry_core11/fold_coverage.csv).

## Objective 2: Identify variables contributing to predictions

### Held-out permutation importance

Permutation importance is the mean decrease in held-out fold ROC-AUC after
permuting one feature ten times per fold. Fold ranges are the minimum and
maximum of the five fold-mean decreases. A negative decrease means that
permutation improved that fold's score.

| Rank | RF feature | Mean ROC-AUC decrease | XGBoost feature | Mean ROC-AUC decrease |
|---:|---|---:|---|---:|
| 1 | `mag_fvd` | 0.0547 | `gra_txz_bmc` | 0.0646 |
| 2 | `gra_txz_bmc` | 0.0402 | `geochem_pca_pc1` | 0.0565 |
| 3 | `geochem_pca_pc1` | 0.0199 | `fault_density_2km` | 0.0545 |
| 4 | `fault_density_2km` | 0.0176 | `gra_rtz_bmc` | 0.0496 |
| 5 | `dist_faults_m` | 0.0169 | `mag_rmi_bmc` | 0.0352 |
| 6 | `gra_rtz_bmc` | 0.0159 | `geochem_mo_ppm_log10_idw` | 0.0309 |
| 7 | `geochem_pb_ppm_log10_idw` | 0.0158 | `mag_fvd` | 0.0288 |
| 8 | `rad_u_bmc` | 0.0141 | `geochem_fa_factor3` | 0.0281 |
| 9 | `mag_thg` | 0.0133 | `rad_u_bmc` | 0.0246 |
| 10 | `geochem_ag_ppm_log10_idw` | 0.0115 | `geochem_ag_ppm_log10_idw` | 0.0225 |

`gra_txz_bmc` and `geochem_pca_pc1` show positive mean importance in all
five folds for both models. `mag_fvd` has the largest RF mean decrease.
Fold-mean decreases ranged from −0.010 to 0.140 for RF `mag_fvd` and from
0.001 to 0.146 for XGBoost `gra_txz_bmc`.
These are measures of marginal model reliance, not causal effects or proof
of independent geological importance. Correlated features can share or mask
importance; permutations can also create unrealistic combinations.
[Full importance table](nested_predictor_groups_core11/permutation_importance_summary.csv).

### Final-model SHAP

Interventional TreeSHAP was calculated for the positive-class model score
at all 128 training locations, using those same imputed locations as the
background. Mean absolute SHAP measures the magnitude of contributions
relative to that background, not their direction.

| Rank | RF feature | Mean absolute SHAP | XGBoost feature | Mean absolute SHAP |
|---:|---|---:|---|---:|
| 1 | `mag_fvd` | 0.0392 | `geochem_pca_pc1` | 0.0532 |
| 2 | `geochem_ni_ppm_log10_idw` | 0.0369 | `geochem_ni_ppm_log10_idw` | 0.0513 |
| 3 | `gra_txz_bmc` | 0.0358 | `geochem_fa_factor3` | 0.0486 |
| 4 | `geochem_pca_pc1` | 0.0255 | `fault_density_2km` | 0.0452 |
| 5 | `geochem_mo_ppm_log10_idw` | 0.0242 | `gra_rtz_bmc` | 0.0409 |
| 6 | `geochem_fa_factor2` | 0.0228 | `mag_rmi_bmc` | 0.0380 |
| 7 | `mag_tdr_radians` | 0.0211 | `geochem_zn_ppm_log10_idw` | 0.0362 |
| 8 | `mag_rmi_bmc` | 0.0178 | `mag_tdr_radians` | 0.0353 |
| 9 | `geochem_pca_pc4` | 0.0158 | `gra_txz_bmc` | 0.0353 |
| 10 | `mag_thg` | 0.0139 | `geochem_mo_ppm_log10_idw` | 0.0306 |

These are explanations of the final models on the labelled training
sample, not held-out importance, study-grid-wide importance or causal
effects. Rankings use unrounded values, so rounded values may appear tied.
For example, nickel ranked second by SHAP for both final models, but was not
in either top 10 held-out permutation ranking; its mean RF permutation
importance was −0.0283. These methods use different models and samples and
measure different quantities; the discrepancy alone does not establish
why nickel was influential or its reliability for exploration.
[Full SHAP summary](core11_final_model_shap/feature_importance.csv).

## Objective 3: Characterize proxy-negative distribution and removal sensitivity

The revised objective concerns distribution and sensitivity, **not** a
comparison of alternative negative-label generation strategies. Rasterized
geology at the 83 proxy-negative locations is dominated by Tetagouche Group
(42; 50.6%), California Lake Group (14; 16.9%) and Miramichi Group
(9; 10.8%). At the 45 positive locations, Tetagouche and California Lake
account for 24 (53.3%) and 12 (26.7%), respectively. Raster classes at
contacts may differ from polygon-based label metadata.

The median distance from a proxy-negative location to the nearest known
deposit is 3.61 km (range 1.07–17.92 km); 22/83 are within 2 km and
50/83 are within 5 km. These distances are descriptive, not label confidence
or evidence that surrounding ground is barren.
[Geological distribution](label_diagnostics/geological_coverage.csv);
[distances](label_diagnostics/negative_distance_to_known_vms.csv).

The following fixed, untuned-model experiment removes negatives only from
training data, leaving validation labels unchanged. At each nonzero removal
level, ten random repetitions were run. Each number is the mean of the five
fold ROC-AUCs, averaged over repetitions; the range is across those
repeat-level five-fold means, **not** a fold range or confidence interval.

| Model | Negatives removed | Mean ROC-AUC | Repeat range | Mean change from baseline |
|---|---:|---:|---:|---:|
| RF | 0% | 0.567 | 0.567–0.567 | 0.000 |
| RF | 10% | 0.596 | 0.574–0.628 | +0.029 |
| RF | 20% | 0.590 | 0.541–0.615 | +0.024 |
| XGBoost | 0% | 0.563 | 0.563–0.563 | 0.000 |
| XGBoost | 10% | 0.556 | 0.478–0.632 | −0.007 |
| XGBoost | 20% | 0.540 | 0.459–0.582 | −0.023 |

The responses differ by model and random removal; this does not establish
which labels are wrong or estimate a label-error rate. These fixed models
were not retuned after removal and are not the nested-tuned final-map models.
[Sensitivity summary](negative_label_sensitivity_core11/summary.csv);
[fold and repeat results](negative_label_sensitivity_core11/fold_metrics.csv).

## Objective 4: Develop a practical camp-scale target-prioritization framework

Both final models were fitted to all labels and scored the 3,893.33 km²
study grid. Shared areas are the intersection of each model's top-ranked
cells at the same nominal cutoff. They are nested screens, not independent
replications. Counts of training deposits in these cells are apparent, not
held-out capture.

| Each model's cutoff | Shared area (km²) | Study area shared | Connected zones | Training deposits in shared cells |
|---|---:|---:|---:|---:|
| Top 10% | 257.14 | 6.60% | 1,282 | 45 |
| Top 20% | 552.53 | 14.19% | 2,106 | 45 |
| Top 30% | 880.32 | 22.61% | 2,808 | 45 |

Zones use four-neighbour cell connectivity and are unfiltered in this table.
The area/distance scenarios below filter only the top-10% shared zones using
inclusive minimum thresholds. Higher-threshold zones expand or merge at
broader cutoffs; this is not independent persistence.
[Shared-screen summary](core11_shared_target_screen/summary.csv).

### Shortlist sensitivity to minimum area and distance

| Minimum area (km²) | Minimum distance to known deposit (km) | Zones | Combined area (km²) | Host-dominated zones |
|---:|---:|---:|---:|---:|
| 0.5 | 0.5 | 30 | 49.18 | 21 |
| 0.5 | 2 | 21 | 39.50 | 12 |
| 0.5 | 5 | 6 | 4.53 | 2 |
| 1 | 0.5 | 15 | 38.53 | 11 |
| 1 | 2 | 11 | 32.58 | 7 |
| 1 | 5 | 0 | 0.00 | 0 |
| 2 | 0.5 | 10 | 31.75 | 7 |
| 2 | 2 | 9 | 29.53 | 6 |
| 2 | 5 | 0 | 0.00 | 0 |

Host-dominated refers to the mapped VMS-host proportion used in the existing
scenario summary. These filters express exploration preferences, not model
validation or deposit probabilities.
[Scenario table](core11_shortlist_threshold_sensitivity/scenario_summary.csv).

### Thirty unique zones in the seven nonempty scenarios

Zones are sorted by area, **not** by demonstrated prospectivity. Distances
are the recorded minimum distances to known VMS locations. Occurrence and
till counts are point records intersecting the zone; zero does not mean
that there are no nearby records. Representative coordinates and scenario
membership are available in the linked tables.

| Zone | Area (km²) | Nearest VMS (km) | Dominant mapped unit | Occurrences | Till stations |
|---:|---:|---:|---|---:|---:|
| 92 | 5.43 | 2.07 | California Lake Group | 0 | 2 |
| 118 | 4.36 | 2.88 | California Lake Group | 0 | 1 |
| 484 | 3.89 | 2.40 | Upper Silurian-Devonian | 0 | 0 |
| 338 | 3.13 | 2.57 | California Lake Group | 1 | 7 |
| 405 | 2.94 | 2.89 | Carboniferous | 0 | 1 |
| 163 | 2.67 | 3.13 | Blueschist nappe | 0 | 0 |
| 942 | 2.59 | 2.20 | Tetagouche Group | 0 | 2 |
| 1227 | 2.39 | 2.46 | Sheephouse Brook Group | 0 | 0 |
| 303 | 2.22 | 1.74 | California Lake Group | 0 | 0 |
| 218 | 2.13 | 3.57 | California Lake Group | 0 | 1 |
| 459 | 1.60 | 2.97 | Upper Silurian-Devonian | 0 | 0 |
| 587 | 1.59 | 1.56 | Tetagouche Group | 1 | 2 |
| 912 | 1.45 | 2.93 | Tetagouche Group | 0 | 1 |
| 943 | 1.08 | 1.60 | Tetagouche Group | 0 | 0 |
| 944 | 1.06 | 1.42 | Tetagouche Group | 0 | 0 |
| 797 | 0.99 | 6.48 | Tetagouche Group | 0 | 0 |
| 86 | 0.92 | 1.25 | California Lake Group | 0 | 0 |
| 1175 | 0.85 | 8.60 | Tetagouche Group | 0 | 1 |
| 127 | 0.82 | 1.27 | California Lake Group | 0 | 0 |
| 90 | 0.78 | 5.73 | Blueschist nappe | 0 | 0 |
| 114 | 0.77 | 6.02 | Blueschist nappe | 0 | 0 |
| 1061 | 0.76 | 0.57 | Tetagouche Group | 0 | 0 |
| 834 | 0.71 | 3.52 | Tetagouche Group | 0 | 0 |
| 880 | 0.70 | 1.94 | Tetagouche Group | 1 | 1 |
| 569 | 0.64 | 5.08 | Upper Silurian-Devonian | 0 | 1 |
| 1128 | 0.63 | 4.74 | Tetagouche Group | 0 | 0 |
| 1 | 0.53 | 3.16 | Silurian | 0 | 0 |
| 97 | 0.53 | 1.09 | California Lake Group | 0 | 0 |
| 210 | 0.52 | 2.83 | California Lake Group | 0 | 0 |
| 298 | 0.50 | 5.49 | Fournier Group | 0 | 0 |

Three zones intersect previously inspected occurrence records and 11
intersect till stations. The occurrence intersections provide geological
context, not independent validation or confirmation of VMS mineralization;
their deposit types and independence require further verification. Till
counts describe direct station locations, not the
zone-wide support of interpolated predictors; reported zeros can be censored.
Geology and structure were model inputs, so geological consistency is
context, not independent confirmation.
[Complete zone review](core11_selected_zone_review/selected_zones.csv);
[scenario membership](core11_selected_zone_review/scenario_membership.csv);
[occurrence records](core11_selected_zone_review/occurrence_records.csv);
[till records](core11_selected_zone_review/till_records.csv).

## Overall conclusion and next evidence

The study supports an exploratory camp-scale prioritization framework and
identifies variables and sensitivities worth geological review. It does not
yet demonstrate that geochemistry consistently improves geophysical
predictions, prove that target zones contain concealed VMS deposits, or
provide an independently validated regional success rate. The strongest next
evidence would be a genuinely independent, preferably spatially and
temporally separated validation dataset and targeted geological,
geochemical or drilling follow-up, with outcomes not used in development.
Further work could also assess fold-isolated geochemical processing and
broader spatial tuning, and improve coverage of the six sparse elements;
these internal improvements do not replace independent validation.
