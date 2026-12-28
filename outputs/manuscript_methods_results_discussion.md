# Methods, results and discussion: exploratory draft

*Draft based on the completed core-feature analyses. Data-source citations,
geological references, software citations and journal-specific formatting
remain to be added and checked before submission. Numerical summaries and
supporting files are linked in the source note at the end.*

## 2. Methods

### 2.1. Study area and spatial data

The study assessed volcanogenic massive sulphide (VMS) prospectivity across
the Bathurst Mining Camp, New Brunswick, Canada. The study boundary covered
3,893.33 km² and was represented by 389,333 grid cells at 100 m resolution
in NAD83(CSRS) / New Brunswick Stereographic coordinates (EPSG:2953).
Regional geophysical data, till geochemistry, mapped geology and structural
information were aligned to this grid. Predictor values were sampled at
the grid cells containing labelled locations.

The labelled dataset comprised 45 known VMS deposit locations and 83
drillholes interpreted as non-VMS on the basis of reviewed drill logs and
reported mineralization. The latter were treated as **proxy negatives**,
not definitive evidence that the surrounding ground or untested intervals
lacked VMS mineralization. The 45:83 sample ratio reflects the available
labelled locations rather than the prevalence of VMS deposits across the
study area.

### 2.2. Predictor preparation

The integrated model used 45 predictors: 18 geophysical variables, eight
geological or structural variables, and 19 geochemical variables. The
geophysical group included gravity, magnetic and radiometric data and
derivatives. Geological and structural predictors included mapped-unit
indicators, fault density, and distances to faults and geological contacts.

The till dataset contained 1,981 station records. Eleven core elements
(Ag, As, Ba, Co, Cu, Fe, Mo, Ni, Pb, Sb and Zn) were retained as individual
geochemical predictors. Six more sparsely represented elements (Bi, Cd, In,
Mn, Sn and Tl) were excluded from the core-feature analyses. Nonpositive
element values were replaced by half the smallest positive value for the
corresponding element. The resulting concentrations were transformed to
log10 space and interpolated to the study grid using isotropic
inverse-distance weighting with power 2, up to 12 nearest valid stations and
a maximum Euclidean search distance of 5 km.

To represent multivariate geochemical patterns, complete core-element
compositions were subjected to a centred log-ratio transformation and
standardization. Principal component analysis (PCA) and factor analysis
were fitted to the 1,724 complete core-element station compositions after
the replacement described above. Four principal components and four factors
were then projected onto the interpolated core-element grid. These eight
derived layers, together with the 11 individual-element layers, formed the
19 geochemical predictors. Interpolation and geochemical transformations
were fitted using the full available survey for the primary analyses. In
the resulting full-survey core rasters, all 19 geochemical predictors were
present at every study cell; this reflects interpolated coverage, not direct
sampling at every cell.

### 2.3. Models, spatial validation and predictor-group comparison

Random Forest (RF) and extreme gradient boosting (XGBoost) classifiers were
assessed using the same spatial folds. Five primary outer folds were
constructed from location coordinates while keeping connected clusters
within 5 km in the same fold. The numbers of deposit and proxy-negative
locations in the five validation folds were 3/14, 3/13, 7/13, 18/18 and
14/25, respectively. These folds were examined during development and were
not retained as an untouched independent test.

Within each outer training set, four coordinate-based inner folds were used
to select among four hyperparameter combinations per model by mean inner-fold
area under the receiver operating characteristic curve (ROC-AUC). RF
combinations varied minimum leaf size (2 or 4) and maximum features per split
(square root or 0.5 of the predictors). XGBoost combinations varied maximum
tree depth (2 or 3) and learning rate (0.05 or 0.1). Both models used 200
trees. Missing predictor values were median-imputed using the relevant
training split. Class imbalance was addressed using balanced RF class weights
and an XGBoost positive-class weight based on the training negative-to-
positive ratio; synthetic minority oversampling was not applied.

The nested procedure was repeated for five predictor configurations:
geophysics; geochemistry; geophysics plus geochemistry; geology/structure;
and all three groups combined. Outer-fold ROC-AUC and average precision were
calculated for each model and configuration. Means were calculated across
folds without weighting by fold size, and minimum and maximum fold values
were retained to describe variability. Average precision depends on the
class proportions in each validation fold and was not interpreted as
regional positive predictive value.

### 2.4. Feature importance and sensitivity analyses

For each integrated outer-fold model, permutation importance was calculated
on its held-out labelled locations as the decrease in ROC-AUC after
permuting each predictor ten times. Importance values were averaged over
permutations within each fold and then across folds. A negative decrease
indicates that permutation increased the fold ROC-AUC. The resulting values
describe model reliance on individual predictors under this procedure;
they do not establish causal geological relationships.

The geological distribution of proxy negatives was summarized using the
100 m geology raster and distances to known VMS locations. Sensitivity to
proxy-negative selection was assessed by randomly removing 10% or 20% of
the available training negatives within each outer fold. Ten random
repetitions were conducted at each removal rate; validation labels were
unchanged. These experiments used fixed, untuned model settings and
training-only median imputation. For each repetition, ROC-AUC was averaged
across the five folds; ranges across these repeat-level means were used to
describe sensitivity to the random removals. The removal rates were
hypothetical and were not estimates of mislabelling.

A separate geochemical-availability sensitivity analysis assigned till
stations to the fold of their nearest labelled location. For each validation
fold, stations assigned to that region were withheld when rebuilding
geochemical interpolation and the associated zero replacement, scaling,
PCA and factor-analysis transformations. Models were then evaluated at the
held-out labelled locations using fixed, untuned settings and training-only
imputation. This experiment compared a full-survey scenario with a
reduced-station-availability scenario; it did not isolate interpolation
error alone.

### 2.5. Full-data mapping, capture assessment and target screening

For the final exploratory maps, RF and XGBoost were each tuned using four
coordinate-based, cluster-preserving folds formed from all 128 labelled
locations, refitted to all labels and applied separately to the study grid.
The outputs were treated as relative model scores rather than calibrated
deposit probabilities.

Apparent capture was assessed by comparing the locations used for model
training with the highest-scoring 10%, 20% and 30% of each final map. A
separate spatially held-out capture assessment refitted each nested-tuned
outer-fold model on the other folds and scored the entire study grid. Each
fold model's cutoff was calculated from its own full-grid score
distribution. Held-out deposit and proxy-negative counts were pooled across
the five disjoint labelled folds; the reported mapped-area fraction is the
average across five distinct fold maps, not an area measured on one combined
map. Cells tied at a cutoff were included. Sensitivity, specificity and
precision were calculated relative to the labelled sample.

For target screening, the top 10%, 20% and 30% of study cells were selected
separately for each full-data model. Cells selected by both models at the
same nominal cutoff were grouped into zones using four-neighbour
connectivity. For the shared top-10% zones, minimum-area thresholds of 0.5,
1 and 2 km² were crossed with minimum distances of 0.5, 2 and 5 km from
known VMS locations. Thresholds were inclusive. Selected zones were
characterized using mapped geology and intersecting occurrence and till
station records. The screens were intended to organize geological review,
not to establish new deposits.

## 3. Results

### 3.1. Predictor-group performance

The predictor-group comparison did not show a consistent improvement from
combining geophysics and till geochemistry (Table 1). Mean fold ROC-AUC for
the combined geophysical–geochemical model was 0.541 for RF and 0.557 for
XGBoost, compared with 0.580 and 0.574, respectively, for geophysics alone.
The geology/structure configuration had the highest mean fold ROC-AUC for
both algorithms, although fold ranges were broad. Integrated models yielded
mean ROC-AUC values of 0.573 for RF and 0.595 for XGBoost.

**Table 1.** Mean outer-fold ROC-AUC and range across the five primary
spatial folds.

| Predictor group | RF | XGBoost |
|---|---:|---:|
| Geophysics | 0.580 (0.275–0.786) | 0.574 (0.341–0.714) |
| Geochemistry | 0.509 (0.176–0.769) | 0.493 (0.088–0.769) |
| Geophysics + geochemistry | 0.541 (0.165–0.769) | 0.557 (0.187–0.694) |
| Geology/structure | 0.727 (0.469–0.949) | 0.675 (0.444–1.000) |
| Integrated | 0.573 (0.110–0.744) | 0.595 (0.143–0.810) |

For the integrated models, mean fold average precision was 0.465 for RF
(range 0.241–0.720) and 0.494 for XGBoost (0.246–0.720). Both models
performed poorly in the fold containing seven deposits and 13 proxy
negatives, where ROC-AUC was 0.110 for RF and 0.143 for XGBoost. The two
folds with only three deposits also contributed to uncertainty in
fold-specific estimates.

### 3.2. Held-out and apparent capture

At the nominal top-20% area cutoff, the spatially held-out RF models
captured 18 of 45 deposits and excluded 58 of 83 proxy negatives; the
corresponding XGBoost figures were 14 deposits and 55 proxy negatives
(Table 2). RF captured more held-out deposits at each of the three
area cutoffs, whereas XGBoost had a slightly higher mean fold ROC-AUC.
These summaries describe different aspects of ranking performance and do
not establish that one model will generalize better to unexplored ground.

**Table 2.** Pooled held-out capture at fold-specific whole-grid cutoffs.
Percentages in the last column describe only selected labelled locations.

| Model | Top area | Deposits captured | Proxy negatives excluded | Label-sample precision |
|---|---:|---:|---:|---:|
| RF | 10% | 9/45 (20.0%) | 69/83 (83.1%) | 39.1% |
| RF | 20% | 18/45 (40.0%) | 58/83 (69.9%) | 41.9% |
| RF | 30% | 24/45 (53.3%) | 47/83 (56.6%) | 40.0% |
| XGBoost | 10% | 5/45 (11.1%) | 73/83 (88.0%) | 33.3% |
| XGBoost | 20% | 14/45 (31.1%) | 55/83 (66.3%) | 33.3% |
| XGBoost | 30% | 21/45 (46.7%) | 50/83 (60.2%) | 38.9% |

By contrast, both final all-label models placed all 45 training deposits
within their top 10% of mapped cells. This is apparent training-set capture
and is not comparable to an independent discovery rate.

### 3.3. Feature importance

For RF, the largest mean decrease in held-out fold ROC-AUC was associated
with the first vertical derivative of magnetics (`mag_fvd`; 0.055), followed
by the gravity-derived `gra_txz_bmc` predictor (0.040) and the first
geochemical principal component (`geochem_pca_pc1`; 0.020). For XGBoost,
the largest mean decreases were associated with `gra_txz_bmc` (0.065),
`geochem_pca_pc1` (0.057) and fault density within 2 km (0.054).
`gra_txz_bmc` and `geochem_pca_pc1` had positive fold-mean importance in
all five folds for both models. Nevertheless, importance varied by fold:
for example, the RF `mag_fvd` decrease ranged from −0.010 to 0.140, and
the XGBoost `gra_txz_bmc` decrease ranged from 0.001 to 0.146.

### 3.4. Proxy-negative distribution and removal sensitivity

At the proxy-negative locations, the rasterized geology was most commonly
Tetagouche Group (42/83; 50.6%), California Lake Group (14/83; 16.9%)
and Miramichi Group (9/83; 10.8%). At the positive locations, 24/45
(53.3%) were assigned to the Tetagouche Group and 12/45 (26.7%) to the
California Lake Group. The median distance from a proxy-negative location
to the nearest known deposit was 3.61 km, with a range of 1.07–17.92 km.

The negative-removal experiment produced model-dependent responses
(Table 3). RF mean ROC-AUC increased from 0.567 at baseline to 0.596 and
0.590 following 10% and 20% removal, respectively. The corresponding
XGBoost mean decreased from 0.563 to 0.556 and 0.540. The ranges across
random-removal repetitions overlap substantially and do not identify
incorrect labels.

**Table 3.** Fixed-model negative-removal sensitivity. Ranges are across
ten repeat-level five-fold means, not across individual folds.

| Removal | RF mean ROC-AUC (repeat range) | XGBoost mean ROC-AUC (repeat range) |
|---:|---:|---:|
| 0% | 0.567 (0.567–0.567) | 0.563 (0.563–0.563) |
| 10% | 0.596 (0.574–0.628) | 0.556 (0.478–0.632) |
| 20% | 0.590 (0.541–0.615) | 0.540 (0.459–0.582) |

### 3.5. Geochemical-availability sensitivity

Under the fixed-model full-survey scenario, integrated mean fold ROC-AUC
was 0.567 for RF and 0.563 for XGBoost. With validation-region stations
withheld, the means were 0.606 and 0.545, respectively. The corresponding
fold ranges were 0.110–0.769 and 0.286–0.857 for RF, and 0.143–0.738
and 0.286–0.714 for XGBoost. In the withheld scenario, 98 of 128 validation
locations had no geochemical predictors and required imputation. These
results therefore reflect a substantial change in data availability rather
than a controlled estimate of interpolation error.

### 3.6. Shared target zones

The intersection of the two full-data models' top-10% areas covered
257.14 km², or 6.60% of the study area, and comprised 1,282 four-neighbour
connected zones before filtering. The top-20% and top-30% intersections
covered 552.53 km² (14.19%) and 880.32 km² (22.61%), respectively.
All 45 training deposits fell within each shared area; this is an apparent
result because those deposits were used to fit both maps.

Applying the minimum-area and distance filters to the shared top-10% zones
yielded between zero and 30 zones per scenario (Table 4). The seven
nonempty scenarios contained 30 unique zones in total. Three of these
intersected mapped occurrence records, and 11 intersected one or more till
stations. The number of intersecting stations describes direct station
locations, not the complete spatial support of interpolated geochemical
features.

**Table 4.** Sensitivity of the shared top-10% shortlist to minimum zone
area and minimum distance from a known deposit.

| Minimum area (km²) | Minimum distance (km) | Number of zones | Combined area (km²) |
|---:|---:|---:|---:|
| 0.5 | 0.5 | 30 | 49.18 |
| 0.5 | 2 | 21 | 39.50 |
| 0.5 | 5 | 6 | 4.53 |
| 1 | 0.5 | 15 | 38.53 |
| 1 | 2 | 11 | 32.58 |
| 1 | 5 | 0 | 0.00 |
| 2 | 0.5 | 10 | 31.75 |
| 2 | 2 | 9 | 29.53 |
| 2 | 5 | 0 | 0.00 |

## 4. Discussion

### 4.1. Value and limitations of data integration

The results support the use of regional data integration as a framework for
organizing camp-scale exploration, but they do not demonstrate that adding
till geochemistry improved prediction over geophysics alone. Indeed, the
geophysical–geochemical configuration had a lower mean ROC-AUC than the
geophysics-only configuration for both algorithms. Potential explanations
include sampling and interpolation effects, correlated predictors, limited
label coverage, or geological differences among folds; the present analyses
do not distinguish among these possibilities.

Geology/structure had the highest mean ROC-AUC in the predictor-group
comparison. This suggests that the selected mapped geological and
structural variables were useful to these particular models under the
examined folds, but it does not establish a general geological ranking or
prove that geology-only modelling is optimal elsewhere. Broad fold ranges,
limited tuning and repeated examination of the same folds constrain
comparisons. The very low integrated scores in one fold indicate that
performance was geographically uneven under this partition.

The full-survey geochemical workflow also affects interpretation. Although
the primary validation models did not train on labels in their validation
fold, interpolation and CLR-PCA/FA used survey information from across the
study area. The primary results therefore address a full-survey-available
setting, not a fully fold-isolated test of geochemical feature
construction. Withholding regional stations changed the available
information substantially: 98/128 validation locations then lacked all
geochemical predictors. The differing RF and XGBoost responses do not
isolate interpolation uncertainty or establish that withholding stations
improves transferability.

### 4.2. Interpretation of predictor importance

The permutation analysis indicates that magnetic and gravity predictors,
the first core-geochemical principal component, and structural variables
contributed to predictions in at least some held-out folds. Positive
fold-mean importance for `gra_txz_bmc` and `geochem_pca_pc1` in both models
is a useful starting point for further geological investigation. However,
permutation importance measures model reliance rather than causation.
Correlated raw and derived variables can share or mask importance, and
permuting a single feature can produce unrealistic predictor combinations.
The first principal component is a multielement compositional summary; its
importance should not be attributed to an individual element without
examining its loadings and geological context.

### 4.3. Proxy negatives and the meaning of sensitivity

Proxy negatives provide practical contrast where verified absence labels
are unavailable, but drillhole evidence is incomplete in space and depth.
Their geological and distance distributions describe the sampled labels
and should not be read as proof that any district is barren. Differences
between the proxy-negative and deposit samples may also reflect exploration
history and sampling rather than mineralization alone.

The removal experiment shows that changing the training-negative subset can
change the results, with different average responses for RF and XGBoost.
Because removals were random and hypothetical, the experiment does not
identify erroneous drillholes, estimate an error rate, or compare
alternative negative-label generation strategies. The models were fixed
rather than retuned at each removal, so the results measure sensitivity of
this particular modelling setup rather than the best achievable performance
under each label scenario.

### 4.4. Exploratory screening versus independent validation

The final maps and shared-zone tables are useful for narrowing areas for
expert review, but agreement between models is not equivalent to
independent corroboration. Both algorithms used the same labels and largely
the same predictors, and the geology used to describe zones was also
available to the models. The top-10%, top-20% and top-30% screens are nested,
so apparent persistence across these cutoffs is not independent
replication. Likewise, an occurrence record intersecting a zone does not by
itself establish an independent VMS occurrence or confirm a concealed
deposit.

The contrast between apparent and held-out capture is important. Both
full-data maps placed all training deposits in their top 10%, while the
fold-specific held-out assessment captured 9/45 deposits for RF and 5/45
for XGBoost at the same nominal fraction. The former is a resubstitution
result; the latter is a spatial cross-validation summary based on five
different model maps and previously inspected folds. Neither is an
independently validated discovery rate. Label-sample precision is further
limited by proxy-negative uncertainty and the nonrepresentative sampled
class ratio.

The shortlist thresholds illustrate operational trade-offs rather than an
objectively optimal cutoff. Increasing minimum distance from known deposits
can direct attention farther from established sites, but it can also
exclude areas near known mineralization. Minimum area affects the number
and scale of polygons available for follow-up. Zones should therefore be
reviewed with independent geological evidence, data quality, access,
exploration history and practical constraints before being ranked for work.

### 4.5. Future validation and application

The most informative next step is a pre-specified evaluation using genuinely
independent deposit or drilling outcomes that were not used for model
development, preferably separated in space and/or time. A prospective
follow-up should document selection rules and outcomes for investigated
targets, including unsuccessful tests, and account for variable drilling
effort. Additional fold-isolated geochemical processing, label-quality
review and assessments of alternative spatial partitions would help
characterize uncertainty, but they would remain internal sensitivity
analyses unless evaluated on new independent outcomes.

The present results thus provide a reproducible exploratory workflow for
camp-scale prioritization and a basis for geological investigation. They do
not establish calibrated deposit probabilities, independently verify
concealed mineralization or demonstrate transferability to other mining
districts.

---

### Source note for authors

- [Objective-by-objective consolidated results and full 30-zone table](objective_results_core11.md)
- [Predictor-group fold summaries](nested_predictor_groups_core11/summary.csv)
- [Fold-wise integrated ROC-AUC and average precision](core11_success_assessment/auc_by_fold.csv)
- [Held-out and apparent classification metrics](core11_success_assessment/classification_at_area_cutoffs.csv)
- [Held-out permutation importance](nested_predictor_groups_core11/permutation_importance_summary.csv)
- [Negative-removal sensitivity](negative_label_sensitivity_core11/summary.csv)
- [Withheld-region results](withheld_region_geochemistry_core11/summary.csv) and
  [coverage](withheld_region_geochemistry_core11/fold_coverage.csv)
- [Shared-zone summary](core11_shared_target_screen/summary.csv),
  [shortlist scenarios](core11_shortlist_threshold_sensitivity/scenario_summary.csv)
  and [reviewed zones](core11_selected_zone_review/selected_zones.csv)
