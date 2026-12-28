# Camp-Scale Machine Learning Prospectivity Mapping of VMS Deposits in the Bathurst Mining Camp, New Brunswick: Integrating Geophysical Derivatives, Multi-Element Till Geochemistry, and Geologically Constrained Class Labels

## Abstract

Concealed volcanogenic massive sulphide (VMS) deposits in mature mining districts require prospectivity assessments that integrate heterogeneous evidence while accounting for spatial dependence and uncertain absence labels. We evaluated camp-scale VMS prospectivity across 3,893.33 km² of the Bathurst Mining Camp, New Brunswick, using 45 known deposits, 83 drillhole-based proxy negatives and 45 geological, structural, geophysical and till-geochemical predictors. The geochemical predictors comprised 11 core elements and eight multivariate variables. Random Forest (RF) and XGBoost were compared across five spatial outer folds with limited nested tuning. Predictor-group comparisons, held-out permutation importance, proxy-negative removal and geochemical station-withholding experiments were complemented by SHAP interpretation and exploratory target screening of models fitted to all labels.

Integrated-model mean outer-fold ROC-AUC was 0.573 for RF (range 0.110–0.744) and 0.595 for XGBoost (0.143–0.810). Adding geochemistry to geophysics did not improve mean ROC-AUC consistently. At fold-specific top-10%, top-20% and top-30% area cutoffs, held-out deposit capture was 20.0%, 40.0% and 53.3% for RF, versus 11.1%, 31.1% and 46.7% for XGBoost. Removing training proxy negatives changed performance in a model-dependent manner. Intersections of the final RF and XGBoost top-10%, top-20% and top-30% maps covered 257.14 km² (6.60%), 552.53 km² (14.19%) and 880.32 km² (22.61%), respectively; alternative area and distance filters retained 0–30 zones per scenario.

These results provide a reproducible framework for organizing geological follow-up, not independently verified discoveries. Small and previously inspected spatial folds, uncertain proxy negatives and full-survey geochemical preprocessing limit inference. Final-map scores are uncalibrated, and feature attribution does not demonstrate geological causation. Independent geological or drilling outcomes are required to evaluate target utility.

## 1. Introduction

Volcanogenic massive sulphide (VMS) deposits are important sources of base
metals, including copper, zinc and lead, and may contain associated
precious metals such as gold and silver (Franklin et al., 2005; Galley
et al., 2007). Several commodities relevant to VMS exploration, including
copper and zinc, appear on Canada's critical minerals list (Natural
Resources Canada, 2024). In mature mining districts, exploration must
consider mineralization that is not readily expressed at surface,
including systems concealed by geological or glacial cover. Regional
geophysical and geochemical datasets can provide complementary evidence
for prioritizing such areas, although neither is uniquely diagnostic of
VMS mineralization.

The Bathurst Mining Camp (BMC) of northern New Brunswick, Canada, is a
major VMS district with a long history of base-metal exploration and
production. Its volcanic and sedimentary successions host numerous known
massive sulphide deposits, including Brunswick No. 12, and have been
affected by substantial deformation. The presence of glacial deposits,
together with geological and structural complexity, can obscure or
complicate the surface expression of mineralization (McCutcheon and Walker,
2019). The camp also benefits from extensive geological, geophysical and
geochemical datasets assembled through decades of exploration and regional
study. Ugalde et al. (2019), for example, integrated regional geophysical
data and modelling to investigate camp-scale geological structure and its
exploration implications. These earlier efforts provide an important
foundation for further assessment rather than an absence of previous
regional integration.

Machine learning (ML) offers a framework for mineral prospectivity mapping
(MPM) in which diverse spatial predictors can be combined to identify
patterns associated with known mineralization (Carranza and Laborte,
2015). In the northeastern BMC, Parsa et al. (2023) used an ensemble
regularized-regression approach to map prospectivity for volcanic-hosted
massive sulphide deposits along the Brunswick Belt. Building on that work
and other regional studies, this study uses publicly available geoscience
data, alongside reviewed deposit and drillhole labels, to assess a broader
camp-scale area. It examines predictor-group performance and label
sensitivity and develops target screens for geological review. This is a
complementary assessment, not a direct performance comparison with Parsa
et al. (2023): the datasets, modelling and evaluation designs differ. The
availability of additional predictors does not by itself establish improved
prediction, and model performance must be evaluated rather than assumed.

Geophysical and geochemical data capture different aspects of the
exploration environment. Magnetic, gravity and radiometric measurements
and their derivatives can help delineate physical-property contrasts,
lithological boundaries and regional structures. Their responses may also
reflect geological features unrelated to mineralization, and derivatives
can be sensitive to data quality and processing. Till geochemistry can
record multielement dispersion associated with VMS systems, but observed
patterns may be influenced by source lithology, glacial transport,
sampling density and analytical limitations (McClenaghan and Peter, 2013).
Combining these datasets offers a means of examining complementary
evidence, while requiring care in the interpretation of interpolated
surfaces and correlated predictors.

Geochemical interpretation also involves the relationships among
elements. Compositional data analysis uses log-ratios to describe relative
variation among components and can help address challenges associated with
interpreting constrained multivariate data (Aitchison, 1986). Individual
elements and multivariate summaries may nevertheless represent different
features of a geochemical dataset. In this study, the available till
database includes 17 elements, whereas the principal analyses retain 11
core elements and eight multivariate predictors derived from those elements.
The six sparser elements are excluded from these core-feature models.
This distinction allows the analysis to consider individual-element and
multielement information without implying that all 17 elements contribute
to the final maps.

A further challenge is the definition of negative labels. Known VMS
deposits provide positive training examples, but the absence of a known
deposit does not demonstrate that mineralization is absent. Drillholes
interpreted as non-VMS provide useful geological evidence, yet their
tested intervals and locations cannot establish absence throughout the
surrounding ground. The distribution and selection of these proxy negatives
may therefore influence model results. Rather than claiming a comparison
of alternative negative-label generation methods, this study characterizes
the proxy-negative sample and examines sensitivity to hypothetical removal
of training negatives.

Spatial dependence is an additional concern in evaluating predictive
models. Nearby locations can share geological and geophysical
characteristics, so randomly separated training and validation samples may
give overly optimistic estimates for some spatial prediction tasks (Roberts
et al., 2017). Spatially separated validation can help examine geographic
variation in model performance, but its interpretation remains conditional
on the folds, the available data and preprocessing. In particular,
full-survey interpolation and geochemical transformations differ from a
setting in which validation-region survey data are unavailable. For
exploration, predictive metrics should also be considered alongside the
proportion of mapped area selected for follow-up. Neither a high training
capture rate nor agreement between models constitutes independent
validation.

Against this background, this study presents a camp-scale ML assessment of
VMS prospectivity across the BMC by integrating regional geophysical
derivatives, multi-element till geochemistry, mapped geology, structural
information and reviewed class labels. Specifically, the study seeks to:
(1) evaluate the contribution of combining geophysical and till-geochemical
indicators to VMS prospectivity prediction; (2) identify variables on which
model predictions rely; (3) characterize the geological distribution of
proxy-negative labels and assess model sensitivity to their removal; and
(4) develop a practical framework for prioritizing exploration targets at
the camp scale. Random Forest and XGBoost are evaluated using spatial folds,
and final models fitted to all labelled locations are used to produce
exploratory prospectivity maps and shared target screens. Feature-importance
and SHAP analyses aid interpretation of model behaviour, not the
establishment of causal relationships. The resulting framework is intended
to support geological review and further testing; independent validation
and transferability to other districts remain future work.

## 2. Methods

```mermaid
flowchart TD
    G["Geophysics<br/>Gravity, magnetic, radiometric and derivatives"]
    T["Till geochemistry<br/>17 available elements; 11 core elements selected"]
    H["Geology and structure<br/>Mapped units, contacts and faults"]
    L["Reviewed labels<br/>45 deposits and 83 proxy-negative drillholes"]

    G --> P["Prepare 45 predictors on the 100 m grid<br/>18 geophysical + 8 geological/structural + 19 geochemical"]
    T --> P
    H --> P
    P --> D["Sample predictors at 128 labelled locations"]
    L --> D

    D --> CV["Spatial assessment<br/>5 outer folds; 4 inner tuning folds<br/>RF and XGBoost; limited grid search"]
    CV --> E["Held-out results<br/>ROC-AUC, average precision and area capture<br/>Predictor-group comparison and permutation importance"]

    D --> S["Sensitivity experiments<br/>10% and 20% training-negative removal<br/>Fixed, untuned models"]
    T -. "Withhold validation-region stations<br/>and rebuild geochemical features" .-> S
    S --> SR["Removal and station-availability results<br/>Fold metrics, repeat ranges and coverage"]

    D --> FT["Final-model tuning<br/>4 spatial folds using all 128 labels"]
    E -. "Inspected results informed<br/>development choices" .-> FT
    FT --> FM["Train new RF and XGBoost models<br/>on all 128 labelled locations"]
    FM --> SH["SHAP on training locations<br/>Explains final models; not validation"]
    FM --> M["Separate full-study RF and XGBoost maps<br/>Relative, uncalibrated model scores"]
    M --> Z["Top 10%, 20% and 30% per model<br/>Shared zones and shortlist scenarios"]

    E --> I["Integrate results and limitations<br/>Interpret performance, sensitivities and exploratory targets"]
    SR --> I
    SH --> I
    Z --> I
    I --> FUT["Further studies<br/>Independent validation and geological follow-up"]
```

**Figure 1.** Overview of the camp-scale prospectivity workflow. Primary
spatial analyses use full-survey geochemical features; the station-withheld
sensitivity experiment rebuilds them using permitted stations. Dashed
feedback indicates that inspected spatial results informed development
choices. The final models were tuned separately and newly trained on all
128 labels, not copied or averaged from the outer-fold models. Previously
inspected folds and training-map targets do not constitute independent
validation. Sensitivity results inform interpretation and limitations; they
were not used to retune the final models.

Figure 1 distinguishes spatial model assessment, fixed-model sensitivity experiments and final full-data mapping. The first branch estimates performance at labels withheld from each model's training fold; the second probes dependence on proxy-negative selection and geochemical station availability; and the third tunes and fits new models using all 128 labels to produce exploratory maps. Sensitivity outputs inform interpretation but do not enter final-model fitting. These branches are complementary, not independent validations of the same targets.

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

The available till dataset contained 1,981 station records and 17 elements.
Element coverage was assessed before selecting the geochemical predictors
for the principal analyses. Eleven core elements (Ag, As, Ba, Co, Cu, Fe,
Mo, Ni, Pb, Sb and Zn) each had reported values at at least 87.1% of
stations. The remaining six elements (Bi, Cd, In, Mn, Sn and Tl) had
reported values at 39.6–79.3% of stations.

Preliminary individual-element surfaces were constructed for all 17
elements. To limit long-distance extrapolation, interpolation of the six
sparser elements was restricted to a maximum Euclidean search distance of
3.5 km, compared with 5 km for the core elements. In the resulting
full-survey rasters, 57.4% of study cells lacked at least one of the six
sparse-element predictors. This difference in coverage reflects both
station availability and the different search distances. The six elements
were excluded from the principal core-feature models to reduce reliance on
sparse-element imputation and align the individual-element predictors with
the composition used for PCA and factor analysis. Their exclusion was a
coverage and preprocessing decision, not a conclusion that they lack
geological relevance.

Nonpositive element values were replaced by half the smallest positive value
for the corresponding element. The resulting concentrations were
transformed to log10 space and interpolated using isotropic
inverse-distance weighting with power 2 and up to 12 nearest valid stations.
The principal analyses used the 11 core-element surfaces with the 5 km
search distance.

To represent multivariate geochemical patterns, complete core-element
compositions were subjected to a centred log-ratio transformation and
standardization. Principal component analysis (PCA) and factor analysis
were fitted to the 1,724 complete core-element station compositions after
the replacement described above, without imputing the six sparse elements.
Reported zeros replaced for this analysis should not be interpreted as
confirmed detections. Four principal components and four factors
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
to select among four pre-specified hyperparameter combinations per model by
mean inner-fold area under the receiver operating characteristic curve
(ROC-AUC). This was a limited grid search; Optuna was not used. RF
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

For the final full-data models, interventional TreeSHAP explanations were
also calculated for the positive-class model score at all 128 labelled
training locations. The same imputed training locations provided the
background distribution. Features were summarized by mean absolute SHAP
value; these explanations describe the fitted models on the labelled
sample and are not held-out validation or a study-grid-wide importance
assessment.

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

For the final exploratory maps, RF and XGBoost were each tuned over the same
limited grids using four coordinate-based, cluster-preserving folds formed
from all 128 labelled locations, refitted to all labels and applied
separately to the study grid.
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

### 3.1. Multivariate geochemical associations

The four principal components and four factors derived from the 11 core
elements are summarized in Table 1. PC1 has positive coefficients for As,
Cu, Sb and Zn and negative coefficients for Ni, Ba, Fe and Ag. PC2 has
positive coefficients for Fe and Ba and negative coefficients for Mo, Ni
and Ag. PC3 is most strongly associated with a positive Co coefficient,
whereas PC4 has a relatively large positive Pb coefficient and a negative
Cu coefficient.

Among the factor loadings, FA1 is characterized by a strong positive Ag
loading and a negative Mo loading; FA2 has a strong positive Mo loading and
negative Ba and Fe loadings. FA3 has a strong positive As loading and a
negative Ni loading, while FA4 has a negative Fe loading and a positive Co
loading. These patterns describe the fitted transformations and require
geological investigation before being attributed to particular processes.

**Table 1.** Principal component coefficients (PC1–PC4) and factor-analysis loadings (FA1–FA4) for the 11 standardized centred log-ratio-transformed core elements.

| Element | PC1 | PC2 | PC3 | PC4 | FA1 | FA2 | FA3 | FA4 |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|
| Ag | -0.278 | -0.339 | -0.446 | -0.185 | 0.957 | 0.285 | 0.027 | 0.000 |
| As | 0.429 | 0.120 | -0.353 | -0.055 | -0.305 | 0.024 | 0.938 | -0.018 |
| Ba | -0.286 | 0.476 | -0.057 | -0.237 | 0.107 | -0.476 | -0.202 | -0.407 |
| Co | 0.066 | -0.019 | 0.676 | -0.293 | -0.213 | -0.237 | -0.289 | 0.502 |
| Cu | 0.396 | 0.020 | 0.094 | -0.427 | -0.330 | -0.058 | 0.394 | 0.368 |
| Fe | -0.282 | 0.477 | -0.051 | -0.059 | 0.022 | -0.423 | -0.273 | -0.573 |
| Mo | 0.267 | -0.373 | -0.018 | 0.298 | -0.549 | 0.832 | -0.024 | -0.004 |
| Ni | -0.286 | -0.361 | 0.380 | 0.003 | 0.095 | -0.118 | -0.478 | 0.170 |
| Pb | -0.036 | 0.292 | 0.214 | 0.687 | -0.167 | -0.304 | -0.180 | -0.010 |
| Sb | 0.388 | 0.157 | -0.011 | 0.207 | -0.382 | -0.093 | 0.404 | 0.200 |
| Zn | 0.334 | 0.190 | 0.120 | -0.174 | -0.318 | -0.138 | 0.236 | 0.264 |

PC columns contain component coefficients, not element–component
correlations; FA columns contain factor loadings. Values are rounded to
three decimal places. Signs are relative to the chosen component or factor
orientation and do not alone establish geological or causal relationships.

### 3.2. Model performance under spatial cross-validation

The predictor-group comparison did not show a consistent improvement from
combining geophysics and till geochemistry (Table 2). Mean fold ROC-AUC for
the combined geophysical–geochemical model was 0.541 for RF and 0.557 for
XGBoost, compared with 0.580 and 0.574, respectively, for geophysics alone.
The geology/structure configuration had the highest mean fold ROC-AUC for
both algorithms, although fold ranges were broad. Integrated models yielded
mean ROC-AUC values of 0.573 for RF and 0.595 for XGBoost.

**Table 2.** Spatial cross-validation ROC-AUC by predictor group. Values are unweighted means across five outer folds, with minimum–maximum fold scores in parentheses.

| Predictor group | RF | XGBoost |
|:---|---:|---:|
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

#### 3.2.1. Held-out and apparent deposit capture

At the nominal top-20% area cutoff, the spatially held-out RF models
captured 18 of 45 deposits and excluded 58 of 83 proxy negatives; the
corresponding XGBoost figures were 14 deposits and 55 proxy negatives
(Table 3). RF captured more held-out deposits at each of the three
area cutoffs, whereas XGBoost had a slightly higher mean fold ROC-AUC.
These summaries describe different aspects of ranking performance and do
not establish that one model will generalize better to unexplored ground.

**Table 3.** Pooled held-out classification at fold-specific whole-grid cutoffs. Deposit capture and proxy-negative exclusion are based on 45 deposits and 83 proxy negatives, respectively. Precision refers only to selected labelled locations.

| Model | Top area | Deposits captured | Proxy negatives excluded | Label-sample precision |
|:---|---:|---:|---:|---:|
| RF | 10% | 9/45 (20.0%) | 69/83 (83.1%) | 39.1% |
| RF | 20% | 18/45 (40.0%) | 58/83 (69.9%) | 41.9% |
| RF | 30% | 24/45 (53.3%) | 47/83 (56.6%) | 40.0% |
| XGBoost | 10% | 5/45 (11.1%) | 73/83 (88.0%) | 33.3% |
| XGBoost | 20% | 14/45 (31.1%) | 55/83 (66.3%) | 33.3% |
| XGBoost | 30% | 21/45 (46.7%) | 50/83 (60.2%) | 38.9% |

By contrast, both final all-label models placed all 45 training deposits
within their top 10% of mapped cells. This is apparent training-set capture
and is not comparable to an independent discovery rate.

### 3.3. Model robustness and sensitivity

The following experiments use fixed, untuned models and address different
sources of sensitivity from the nested-tuned model comparison above.

#### 3.3.1. Proxy-negative distribution and removal sensitivity

At the proxy-negative locations, the rasterized geology was most commonly
Tetagouche Group (42/83; 50.6%), California Lake Group (14/83; 16.9%)
and Miramichi Group (9/83; 10.8%). At the positive locations, 24/45
(53.3%) were assigned to the Tetagouche Group and 12/45 (26.7%) to the
California Lake Group. The median distance from a proxy-negative location
to the nearest known deposit was 3.61 km, with a range of 1.07–17.92 km.

The negative-removal experiment produced model-dependent responses
(Table 4). RF mean ROC-AUC increased from 0.567 at baseline to 0.596 and
0.590 following 10% and 20% removal, respectively. The corresponding
XGBoost mean decreased from 0.563 to 0.556 and 0.540. The ranges across
random-removal repetitions overlap substantially and do not identify
incorrect labels.

**Table 4.** Fixed-model sensitivity to removal of training proxy negatives. Values are five-fold mean ROC-AUC; intervals for removal scenarios span ten repetition-level means, not individual folds.

| Removal | RF mean ROC-AUC (repeat range) | XGBoost mean ROC-AUC (repeat range) |
|---:|---:|---:|
| 0% | 0.567 (baseline) | 0.563 (baseline) |
| 10% | 0.596 (0.574–0.628) | 0.556 (0.478–0.632) |
| 20% | 0.590 (0.541–0.615) | 0.540 (0.459–0.582) |

#### 3.3.2. Geochemical coverage and station-availability sensitivity

In the full-survey study grid, 223,663 of 389,333 cells (57.4%) lacked at
least one of the six sparse-element predictors in the 17-element raster
set. All 19 retained core-derived geochemical predictors were present in
every study cell. These figures describe coverage after interpolation, not
direct sampling at every cell; the sparse elements used a shorter search
radius than the core elements. This coverage comparison is descriptive and
is not, by itself, a performance test of sparse-element imputation.

Under the fixed-model full-survey scenario, integrated mean fold ROC-AUC
was 0.567 for RF and 0.563 for XGBoost. With validation-region stations
withheld, the means were 0.606 and 0.545, respectively. The corresponding
fold ranges were 0.110–0.769 and 0.286–0.857 for RF, and 0.143–0.738
and 0.286–0.714 for XGBoost. In the withheld scenario, 98 of 128 validation
locations had no geochemical predictors and required imputation. These
results therefore reflect a substantial change in data availability rather
than a controlled estimate of interpolation error.

### 3.4. VMS prospectivity patterns across the Bathurst Mining Camp

The intersection of the two full-data models' top-10% areas covered
257.14 km², or 6.60% of the study area, and comprised 1,282 four-neighbour
connected zones before filtering. The top-20% and top-30% intersections
covered 552.53 km² (14.19%) and 880.32 km² (22.61%), respectively.
All 45 training deposits fell within each shared area; this is an apparent
result because those deposits were used to fit both maps.

Applying the minimum-area and distance filters to the shared top-10% zones
yielded between zero and 30 zones per scenario (Table 5). The seven
nonempty scenarios contained 30 unique zones in total. Three of these
intersected mapped occurrence records, and 11 intersected one or more till
stations. The number of intersecting stations describes direct station
locations, not the complete spatial support of interpolated geochemical
features.

For example, shared top-10% zone 92 covers 5.43 km² and is dominated by the
California Lake Group, whereas zone 484 covers 3.89 km² and is dominated
by Upper Silurian–Devonian mapped units. Zone 338 covers 3.13 km², is
dominated by the California Lake Group and intersects one occurrence
record and seven till stations. These are descriptive examples selected from
the scenario review, not a ranking of discovery probability or evidence that
the zones contain VMS deposits.

**Table 5.** Shared top-10% zone shortlist under alternative minimum-area and minimum-distance thresholds. Thresholds are inclusive; combined area is the sum of retained zone areas.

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

### 3.5. Key predictors of VMS prospectivity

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

In the separate final-model SHAP analysis, the largest mean absolute
contributions at the training locations were `mag_fvd` (0.0392), nickel
(0.0369) and `gra_txz_bmc` (0.0358) for RF, and `geochem_pca_pc1`
(0.0532), nickel (0.0513) and `geochem_fa_factor3` (0.0486) for XGBoost.
These rankings describe the final models on the labelled sample and should
not be interpreted as held-out predictive importance or causal effects.

## 4. Discussion

### 4.1. Relative contribution of predictor groups and spatial transferability

This study extends earlier regional integration and prospectivity investigations in the Bathurst Mining Camp (Ugalde et al., 2019; Parsa et al., 2023) by evaluating a camp-scale combination of geophysical derivatives, till-geochemical variables, mapped geology and structural information against reviewed deposit and drillhole labels. Its principal contribution is the joint examination of predictor-group performance, proxy-negative sensitivity and operational target-screening choices, rather than a new learning algorithm or a directly comparable improvement over previous studies.

The combined geophysical–geochemical configuration did not outperform geophysics alone in mean spatial-fold ROC-AUC for either algorithm (RF: 0.541 versus 0.580; XGBoost: 0.557 versus 0.574). Thus, the availability of complementary data types did not translate into a measurable gain under these folds. Potential explanations include predictor correlation, till sampling and interpolation, geological heterogeneity and the limited labelled sample; these mechanisms were not isolated experimentally. The geology/structure configuration yielded the highest mean ROC-AUC (0.727 for RF and 0.675 for XGBoost), suggesting that mapped geological context carried useful discriminating information for this particular sample. However, broad fold ranges and the previously inspected partitions preclude a robust claim of superiority.

Geographic variation was substantial: integrated ROC-AUC fell to 0.110 for RF and 0.143 for XGBoost in the fold containing seven deposits and 13 proxy negatives. Two additional folds contained only three deposits each. Such variation is consistent with the difficulty of transferring patterns across spatially structured geological settings and reinforces the importance of spatial validation (Roberts et al., 2017). Because the folds were examined during development, their metrics should be interpreted as internal assessment rather than untouched test performance.

### 4.2. Geochemical representation and model interpretation

The 11 core till elements provided sufficiently broad reported coverage for a consistent set of individual-element and multivariate predictors. The six excluded elements (Bi, Cd, In, Mn, Sn and Tl) may remain geologically informative, but their sparser measurements and shorter interpolation radius created uneven coverage. The fact that all 19 core-derived predictors were available on the full-survey grid reflects interpolation, not uniform direct sampling. Compositional transformations were used to represent relative multielement variation (Aitchison, 1986), while glacial transport, source lithology and analytical effects remain potential influences on till signatures (McClenaghan and Peter, 2013).

The full-survey geochemical workflow used stations across the study area before spatial label validation. Consequently, the primary folds assess label-held-out prediction with survey-wide geochemical information available, not a fully isolated prediction scenario in which regional stations are unknown. In the station-withholding experiment, 98 of 128 validation locations lacked all geochemical predictors and required imputation. The shift in mean ROC-AUC from 0.567 to 0.606 for RF and from 0.563 to 0.545 for XGBoost therefore combines changes in station availability, feature construction and missingness; it cannot be attributed to interpolation error alone.

Held-out permutation importance highlighted the magnetic first vertical derivative, the gravity-derived gra_txz_bmc variable and the first geochemical principal component, with differences between algorithms and folds. The PC1 coefficients contrast positive As, Cu, Sb and Zn with negative Ni, Ba, Fe and Ag in standardized centred log-ratio space. The final XGBoost SHAP analysis also emphasized a factor with strong positive As and negative Ni loadings. These associations motivate geological hypotheses but do not uniquely indicate alteration, mineralization or a particular physical-property source. Correlated predictors can redistribute permutation and SHAP importance, while the final SHAP explanations used training locations rather than an independent or grid-representative sample. Feature reliance is therefore not causal evidence.

### 4.3. Proxy-negative uncertainty and exploration implications

Drillholes interpreted as non-VMS provide a practical comparison class but cannot establish mineralization absence beyond the investigated intervals. Proxy negatives were concentrated in mapped Tetagouche Group units (42/83; 50.6%), followed by California Lake Group (14/83; 16.9%) and Miramichi Group (9/83; 10.8%). Their median distance to a known deposit was 3.61 km (range 1.07–17.92 km). These distributions may reflect exploration history as well as geology. Randomly removing 10% or 20% of training negatives increased mean ROC-AUC for fixed RF models but decreased it for fixed XGBoost models. The overlapping repetition ranges neither identify erroneous labels nor estimate a mislabelling rate. Because models were not retuned, the experiment describes sensitivity under fixed settings.

The shared top-10% final-map area occupied 257.14 km² and contained 1,282 connected zones before filtering. Screening by minimum area and distance reduced this to between zero and 30 zones, illustrating how operational choices shape the shortlist. At a minimum area of 0.5 km², increasing the distance threshold from 0.5 to 5 km reduced the shortlist from 30 to six zones; a 1 km² minimum area combined with 5 km distance retained none. Greater separation from known deposits may emphasize less-explored ground but also exclude prospective extensions. Geological setting, historical work, data quality, access and field feasibility must therefore be assessed before ranking zones.

The apparent capture of all 45 training deposits in the final models' top 10% contrasts with held-out capture of 9/45 for RF and 5/45 for XGBoost at fold-specific top-10% cutoffs. These are fundamentally different estimands: the former is training-set resubstitution, whereas the latter pools outcomes across five distinct spatially held-out maps. Neither is an independently established discovery rate. Likewise, shared predictions from algorithms trained on the same labels and predictors do not provide independent corroboration. Occurrence records intersecting shortlisted zones require verification of their type and evidential independence.

### 4.4. Limitations and priorities for further work

The principal limitations are the small and historically selected labelled sample; uncertainty in proxy-negative status; heterogeneous spatial folds; previously inspected validation partitions; full-survey interpolation and globally fitted geochemical transformations; and limited hyperparameter searches of four combinations per algorithm. Additional uncertainty arises from zero replacement, analytical detection limits, geological-map quality, raster resolution and interpolation assumptions. The 100 m grid does not resolve deposit geometry or depth. The fixed-model sensitivity experiments are not optimized alternatives to the nested-tuned comparison, and the final scores are relative rankings rather than calibrated deposit probabilities. In particular, the 45:83 label ratio is not a regional deposit prevalence estimate, so label-sample precision cannot be interpreted as camp-wide discovery probability.

**Independent evaluation.** Before examining new outcomes, the fitted models, preprocessing, target-selection thresholds and metrics should be frozen. Previously unused deposit or drilling records should be screened for duplicates, spatial overlap and prior involvement in model development. Where feasible, temporally or geographically separate evidence should be evaluated, with successful and unsuccessful investigations, selection criteria and exploration effort documented. A prospectively specified comparison sample outside high-ranked zones would help assess selection effects. Independent testing should report capture at fixed area budgets, discrimination and uncertainty, while recognizing that selectively drilled samples cannot establish regional prevalence. Transferability requires evaluation in another district. Broader tuning, potentially with Optuna, could be nested within spatial training folds but would not replace an independent test.

**Improved geochemical coverage.** Additional representative measurements of Bi, Cd, In, Mn, Sn and Tl should document analytical methods, detection limits, censored values and spatial coverage. Once coverage is adequate, their incremental contribution can be evaluated using spatially isolated preprocessing and pre-specified comparisons. Improved data availability alone does not imply higher predictive skill.

**Geological hypothesis testing.** Geochemical component and factor patterns should be evaluated against lithology, alteration, glacial transport, sampling support and exploration history. Independent mapping, geochemical sampling and drill observations could test explicit geological mechanisms. Alternative spatial partitions, label-quality review and fold-isolated feature construction would strengthen internal sensitivity analysis, but none substitutes for new outcomes. The present maps remain exploratory tools for prioritizing geological investigation, not evidence of concealed deposits or calibrated probabilities.

## Editorial verification notes (not for publication)

- Verify public availability, access conditions and citations for each
  input dataset, and document the versions and processing needed to
  reproduce the analysis.
- Citations retained from the submitted introduction, including Franklin
  et al. (2005), Galley et al. (2007), Carranza and Laborte (2015) and
  Aitchison (1986), should be checked against the existing bibliography
  and formatted for the journal.
- Introduction references to incorporate into the manuscript bibliography:
  - McCutcheon, S.R. and Walker, J.A. (2019). Great Mining Camps of Canada
    7. The Bathurst Mining Camp, New Brunswick, Part 1: Geology and
    Exploration History. *Geoscience Canada*, 46, 137–154.
    https://doi.org/10.12789/geocanj.2019.46.150
  - McClenaghan, M.B. and Peter, J.M. (2013). *Till geochemical signatures
    of volcanogenic massive sulphide deposits in glaciated terrain: a
    summary of Canadian examples*. Geological Survey of Canada, Open File
    7354. https://doi.org/10.4095/292803
  - Natural Resources Canada (2024). Government of Canada releases updated
    critical minerals list.
    https://www.canada.ca/en/natural-resources-canada/news/2024/06/government-of-canada-releases-updated-critical-minerals-list.html
  - Parsa, M., Lentz, D.R. and Walker, J.A. (2023). Predictive modelling of
    prospectivity for VHMS mineral deposits, northeastern Bathurst Mining
    Camp, NB, Canada, using an ensemble regularization technique. *Natural
    Resources Research*, 32, 19–36.
    https://doi.org/10.1007/s11053-022-10133-9
  - Roberts, D.R. et al. (2017). Cross-validation strategies for data with
    temporal, spatial, hierarchical, or phylogenetic structure. *Ecography*,
    40, 913–929. https://doi.org/10.1111/ecog.02881
  - Ugalde, H., Morris, W.A. and van Staal, C. (2019). The Bathurst Mining
    Camp, New Brunswick: data integration, geophysical modelling, and
    implications for exploration. *Canadian Journal of Earth Sciences*, 56,
    433–451. https://doi.org/10.1139/cjes-2018-0048
- [Objective-by-objective consolidated results and full 30-zone table](objective_results_core11.md)
- [Predictor-group fold summaries](nested_predictor_groups_core11/summary.csv)
- [Core-element PCA coefficients and factor loadings](geochem_features/geochem_core11_clr_loadings.csv)
- [Fold-wise integrated ROC-AUC and average precision](core11_success_assessment/auc_by_fold.csv)
- [Held-out and apparent classification metrics](core11_success_assessment/classification_at_area_cutoffs.csv)
- [Held-out permutation importance](nested_predictor_groups_core11/permutation_importance_summary.csv)
- [Final-model SHAP feature summary](core11_final_model_shap/feature_importance.csv)
- [Negative-removal sensitivity](negative_label_sensitivity_core11/summary.csv)
- [Withheld-region results](withheld_region_geochemistry_core11/summary.csv) and
  [coverage](withheld_region_geochemistry_core11/fold_coverage.csv)
- [Shared-zone summary](core11_shared_target_screen/summary.csv),
  [shortlist scenarios](core11_shortlist_threshold_sensitivity/scenario_summary.csv)
  and [reviewed zones](core11_selected_zone_review/selected_zones.csv)
