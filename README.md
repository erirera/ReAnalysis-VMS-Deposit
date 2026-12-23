# ReAnalysis-VMS-Deposit
# Bathurst Camp VMS Study

## Methodology

### Study-boundary development

Two spatial boundaries were developed for this study:

1. an irregular boundary representing the spatial extent with at least 80% valid
   evidence coverage; and
2. a rectangular bounding box representing the outer, project-scale study
   boundary.

The two boundaries serve different purposes. The irregular boundary is a derived data-coverage mask. The rectangular bounding box
is the preferred outer study boundary for clipping datasets, producing regional maps and maintaining a consistent project extent.

### Source data and common raster grid

The boundary analysis used the 36 aligned evidence rasters in
`data/processed/aligned_100m/`: 25 till-geochemistry/PCA/factor-analysis rasters
and 11 geophysical rasters. The rasters are aligned to EPSG:2953 on the project
100 m grid. The aligned grid has a nominal extent of approximately
2482075--2562375 m Easting and 7563912.5--7627912.5 m Northing.

Validity was evaluated separately for each raster and pixel:

- geochemistry rasters were treated as valid wherever the raster value was not
  nodata, including legitimate zero values;
- gravity, magnetic and radiometric rasters were treated as invalid if the value
  was nodata or zero-padding; and
- non-finite values were treated as invalid.

The distinction is necessary because zero can be a meaningful geochemical
value but is used as padding or invalid background in some geophysical rasters.
Nodata and padding rules should be revisited if source rasters are changed or
reprocessed.

### Irregular 80% coverage boundary

For every 100 m pixel, the number of valid aligned rasters was calculated.
A pixel was retained in the primary coverage mask when at least 80% of the 36
rasters were valid:

\[
\lceil 36 \times 0.80 \rceil = \lceil 28.8 \rceil = 29
\]

Thus, a pixel entered the 80% mask when at least 29 of 36 rasters were valid.
This threshold does not imply that the same 29 rasters are valid at every pixel;
the set of valid rasters can differ spatially.

The resulting mask contains 389,333 pixels, equivalent to approximately
3,893.33 km². Polygonizing the mask produced
`bathurst_all_data_80pct_irregular_boundary.gpkg`. It is intentionally irregular
because it follows the raster-derived coverage footprint.

The 80% mask retains all 45 catalogue deposits in the current positive-label
dataset. 

### Rectangular outer study boundary

The irregular coverage polygon was also summarized by its coordinate envelope.
The rectangular boundary has bounds:

- west/easting minimum: 2483775.0 m
- east/easting maximum: 2562375.0 m
- south/northing minimum: 7563912.5 m
- north/northing maximum: 7627912.5 m

The resulting EPSG:2953 rectangle is 78,600 m by 64,000 m and has an area of
approximately 5,030.4 km². It is stored as
`bathurst_all_data_80pct_bounding_box.gpkg`.

The rectangle was selected as the preferred **outer project/study boundary**
because it is easier to communicate, distribute and use consistently across
geophysics, geochemistry, geology, occurrence, drill-hole and future datasets.
It avoids presenting a survey-coverage edge as though it were a geological or
administrative camp boundary.

### Intended use of the two boundaries

The boundaries are intended to be used at different stages:

- the rectangular GPKG should be used as the outer camp-scale study extent;
- the irregular 80% polygon or corresponding 100 m mask should be used to
  identify the area having sufficient evidence coverage;
- detailed 100 m results may be shown or modeled within the coverage mask,
  while lower-coverage or uncovered parts of the rectangle are explicitly
  masked or labelled;
- all results should report which boundary was used and whether targets were
  inside the coverage mask.

Using the bounding box alone as a hard prediction boundary could imply that
all pixels have comparable evidence: approximately 1,137 km² of the rectangle
is outside the irregular 80% mask (based on the areas stated above). For that
reason, the rectangle should be treated as an outer study extent and the coverage
mask as the primary evidence-supported modeling domain unless and until a
geologically or administratively defined boundary is adopted.

### Quality control and limitations

- Boundary results depend on source-raster nodata, zero-padding and reprocessing
  choices.
- Coverage counts are not a substitute for data quality or geological
  representativeness.
- The 80% threshold is a practical, reproducible coverage rule rather than a
  statistically determined optimum.
- The rectangular boundary is a coordinate envelope of the irregular coverage
  boundary, not a geological Bathurst Camp polygon.
- If a formal or geological camp boundary becomes available, it should be
  evaluated separately and may replace or supplement the rectangular envelope.
- For spatial modeling, a coverage count or sensor-coverage raster should accompany
  outputs, and deposits or targets outside the mask should be identified rather
  than silently omitted.

## Camp-scale mineral prospectivity mapping (MPM) pipeline

This section defines the proposed Random Forest (RF) and XGBoost workflow for a
camp-scale VMS prospectivity study. It is a planning specification for the
repository, not a claim that the final outputs have been generated. The bounding
box is the outer display and clipping extent; the irregular 80% coverage area is
the preferred evidence-supported modeling domain.

### 1. Study objective

The baseline objective is to rank 100 m cells by their similarity to catalogue
VMS deposit locations using RF and XGBoost. The current catalogue is
positive-only: it contains VMS deposit locations, but it does not establish
locations as true negatives. Consequently, RF/XGBoost should initially be
trained with **catalogue positives and deliberately constructed
pseudo-background samples**, not with catalogue absence as a confirmed
geological negative.

Outputs should be described as:

- prospectivity/model scores;
- relative ranking or support for target generation; and
- model-derived relative likelihood, if calibration is demonstrated.

They should not be described as true deposit probabilities unless prevalence,
negative sampling and calibration are defensible. RF/XGBoost outputs may require
calibration and are sensitive to the prevalence-like ratio created by background
sampling.

### 2. Core data inventory

#### Targets

- `data/processed/labels/vms_positive_labels.gpkg`, layer
  `vms_deposits`: 45 positive deposit locations.
- `data/processed/training_dataset/mpm_positive_training_data.csv`: existing
  extracted positive training table.

#### Spatial domains

- `data/processed/boundaries/bathurst_all_data_80pct_bounding_box.gpkg`: outer
  rectangular camp-scale extent.
- `data/processed/boundaries/bathurst_all_data_80pct_irregular_boundary.gpkg`:
  irregular evidence-supported modeling mask.
- `data/processed/boundaries/bathurst_all_data_80pct_boundary.gpkg`: additional
  boundary representation; confirm intended use before mixing boundary files.

#### Till geochemistry

From `data/processed/aligned_100m/`:

- 17 element rasters: Ag, As, Ba, Bi, Cd, Co, Cu, Fe, In, Mn, Mo, Ni, Pb, Sb,
  Sn, Tl and Zn.
- 4 PCA rasters: PC1-PC4.
- 4 factor-analysis rasters: FA1-FA4.

Raw/intermediate point or raster sources include
`data/raw/nb_till_geochemistry.gpkg`, `data/raw/rasters/bmc_*.gpkg`, reprojected
element rasters and PCA/FA loadings. The loadings CSV is
`data/processed/geochem_pca_fa_loadings_idw.csv`.

Do not automatically use all three representations of the same information
(raw points, interpolated element rasters and PCA/FA) as independent unrelated
features. Start with one of the following controlled views:

1. 17 element rasters;
2. 4 PCA rasters;
3. 4 factor-analysis rasters; or
4. a documented element subset combined with selected derived components.

#### Geophysics

- Magnetic residual: `data/processed/aligned_100m/mag_rmi_bmc.tif`.
- Gravity components:
  `gra_rtz_bmc.tif`, `gra_txz_bmc.tif`, `gra_tyz_bmc.tif` and
  `gra_tzz_bmc.tif`.
- Radiometric rasters: K, Th, ThK, U, UK and UTh.
- Raw TIFF source equivalents are under `data/raw/rasters/`.

The repository may contain derived magnetic FVD, THG, TDR and analytical-signal
products in `outputs/geophysics_derivatives/`. Derivatives should be verified
before inclusion because of units, sign conventions, nodata treatment and
potential edge effects.

For the supplied gravity convention:

- `gra_rtz_bmc.tif` is vertical gravity acceleration;
- `gra_txz_bmc.tif` is its x derivative;
- `gra_tyz_bmc.tif` is its y derivative;
- `gra_tzz_bmc.tif` is its z derivative.

Within this convention, gravity horizontal gradient is
`sqrt(Txz^2 + Tyz^2)`. Use it with Tzz rather than deriving separate THG products
by finite-differencing each tensor raster. Tzz may be used as supplied FVD,
provided that convention is confirmed with source metadata.

#### Geology and structure

- `NB-Bedrock Geology.gpkg`
- `NR-1 Contacts.gpkg`
- `NR-1 Faults.gpkg`
- `data/processed/digitized_figure1.gpkg`
- `data/processed/Figure1_editable_geology_fault_map.gpkg`
- `data/processed/Figure1_color_polygons.gpkg`

The source and digitized Figure 1 maps should not be treated as independent
unconditional evidence without checking lineage, scale and classification
equivalence. Select one authoritative geological representation or test map
alternatives explicitly.

#### Other point datasets

- `data/raw/geonb/nb_drill_holes.gpkg`
- `data/raw/geonb/nb_mineral_occurrences.gpkg`

Drill holes may support drilling-density, coverage-bias or borehole-summary
features. Mineral occurrences may support independent validation or occurrence
context. Neither should be converted to negative labels unless the source has a
documented interpretation justifying a non-target or barren label.

### 3. Common grid and CRS

Use EPSG:2953 and the 100 m aligned-grid metadata documented in
`data/processed/aligned_100m/alignment_metadata.json`:

- nominal width: 803
- nominal height: 640
- resolution: 100 m x 100 m
- nodata: -9999
- aligned bounds: approximately 2482075 to 2562375 m East and
  7563912.5 to 7627912.5 m North.

For every run:

1. Confirm CRS and affine transforms for all rasters.
2. Snap or reproject to the common 100 m grid using a documented resampling
   method.
3. Preserve geochemistry and geophysical nodata rules separately.
4. Mask geophysical zero-padding and non-finite values.
5. Rasterize vector geology, contacts and faults to the common grid.
6. Clip rasterized products to the bounding box.
7. Use the irregular 80% mask for the primary model domain.
8. Export coverage/count rasters and report all deposits inside versus outside
   the modeling mask.

### 4. Feature engineering

#### Baseline numerical features

Possible baseline groups are:

- selected till-geochemistry element rasters;
- selected PCA/FA rasters;
- magnetic and radiometric rasters;
- gravity components or defensible derived gravity attributes;
- derivative attributes for magnetic and gravity rasters;
- rasterized geology categories;
- distance to faults;
- distance to contacts;
- fault/contact density;
- drilling-density or exploration-coverage rasters;
- mineral-occurrence density, if included for a justified purpose.

Categorical geology should be one-hot or appropriately encoded. Arbitrary
numeric codes must not be interpreted as ordered geology. Avoid using variables
with evident near-perfect collinearity unless regularization or feature selection
is tested.

#### Vector-to-raster features

For geology:

- one raster per selected geological unit or lithology class;
- or a categorical geology raster plus one-hot features in the model table.

For contacts/faults:

- Euclidean distance;
- direction/bearing attributes if scientifically justified;
- distance-banded indicators;
- kernel-density rasters at chosen search radii.

For point densities:

- count or kernel-density rasters;
- test sensitivity to cell size and search radius;
- consider exploration bias and spatial clustering.

### 5. Positive samples

Extract predictor values at the 45 locations in
`vms_positive_labels.gpkg`. Apply QA:

- verify coordinates and CRS;
- remove or resolve duplicate locations;
- buffer and/or remove overlapping catalogue points if duplicates represent one
  deposit;
- require a minimum evidence threshold;
- document positive locations outside the irregular mask.

The 45 catalogue rows in the existing positive training table should be
compared with the source GPKG and current raster coverage before reuse.

### 6. Background and negative sampling

Background locations are not confirmed negatives. This workflow should use
`background` or `pseudo-negative` terminology unless a source provides true
barren/non-target labels.

#### Recommended baseline

1. Create a 100 m candidate-grid mask inside the irregular coverage boundary.
2. Require finite/acceptable values for the selected feature set.
3. Exclude catalogue positive locations.
4. Apply a positive-exclusion buffer, for initial tests use 2 km and test
   sensitivity to 1 km and 5 km.
5. Optionally stratify by selected geology/lithology groups.
6. Sample background cells in proportion to strata or by a documented balancing
   method.
7. Start with 10 background samples per positive (450 cells).
8. Test 5:1, 10:1 and 20:1 ratios.
9. Repeat each sampling design with several seeds.

Geology should be used to avoid unrepresentative sampling only if the geological
classification is reliable. Do not use catalogue mineral occurrences or drilling
locations alone as negatives. Drill-hole density may be used as a separate
coverage-bias feature.

#### True negative consideration

Only add confirmed barren drill holes or genuinely documented non-VMS targets
as negatives if:

- the criteria are scientifically and temporally defined;
- survey completeness and representativeness are understood;
- mineralization/search models are comparable; and
- their locations are not simply a consequence of drilling policy or proximity
  to known targets.

Record this class distinction in target tables and do not silently mix pseudo-
background and true-negative observations.

### 7. Spatial validation

Random row splits are not sufficient for spatial MPM. Use one or more:

- geographic K-means folds;
- spatial-buffered folds;
- leave-one-region/camp-out folds;
- grouped folds by deposit clusters or source surveys.

The 45 positives are few; fold count should reflect cluster size and
geographic separation. A 5-fold design may be appropriate if each fold has
similar positive counts, but geographic and background imbalance should be
checked.

For each fold:

- remove spatially overlapping positive and background neighbours;
- avoid placing adjacent positive locations in opposing folds;
- report held-out positive count and background count;
- calculate rank-based metrics and positive recovery;
- retain blocked folds for the final RF/XGBoost comparison.

Possible validation measures include:

- spatial cross-validation AUC/PR-AUC;
- mean and median positive rank;
- positive recovery in prospectivity deciles;
- calibration/reliability plots;
- uncertainty across background seeds;
- sensitivity to feature sets and background ratios.

PR-AUC can be more informative than ROC-AUC under severe class imbalance, but
neither replaces geological inspection.

### 8. Random Forest configuration

Start as a baseline, not a tuned final model:

- balanced or appropriately weighted class handling;
- e.g. 500-1000 trees;
- minimum leaf size tuned on spatial validation;
- maximum features per split tuned (sqrt, log2 or a tested fraction);
- class weights or balanced subsampling if appropriate;
- fixed random seed and reproducibility metadata;
- out-of-bag or cross-validation results reported only where valid.

RF can handle non-linear relationships and mixed-scale features. Feature
importance should be accompanied by permutation importance and spatially blocked
validation because impurity importance can be biased.

### 9. XGBoost configuration

Start with conservative model settings and spatial tuning:

- logistic/binary objective for labels;
- appropriate positive/background class weighting;
- shallow trees;
- low-to-moderate learning rate;
- bounded number of estimators;
- maximum depth and subsampling tuned;
- column subsampling tuned;
- early stopping using a held-out spatial fold or repeated spatial CV;
- fixed random seed and reproducibility metadata.

Report calibration because XGBoost's raw output is not automatically a
probability. The background ratio may dominate the apparent class distribution.

### 10. Model comparison

For RF and XGBoost:

- use the same positive IDs and fold assignments;
- use the same background seed and candidate domain;
- compare sensitivity across repeated background seeds;
- compare the same feature sets;
- retain per-fold predictions;
- compare performance with uncertainties rather than one split;
- stack or ensemble only if it improves blocked spatial validation.

Do not compare one RF run against several favorable XGBoost runs. Record all
background and hyperparameter sensitivity searches.

### 11. Mapping

For each final model:

1. Extract the full feature matrix for valid bounding-box pixels.
2. Apply missing-value handling fitted on training data.
3. Predict the RF or XGBoost score.
4. Write a 100 m GeoTIFF clipped to the bounding box.
5. Mask pixels outside the irregular 80% coverage mask in the primary output or
   produce a separate coverage mask.
6. Re-export in a clearly labelled model-space result.
7. Optionally produce decile/quantile classes for communication.
8. Produce uncertainty, background-seed variability and evidence-coverage maps.

Scores from RF and XGBoost should be compared at the pixel level only after
calibration or transformation to a common ranking if appropriate.

### 12. Proposed repository structure

A camp-scale implementation could be organized as:

```text
pipeline/
  01_preprocessing/
  02_geophysics/
  03_mpm/
    prepare_features.py
    sample_background.py
    spatial_folds.py
    train_rf_xgb.py
    map_models.py
    evaluate_models.py
data/
  processed/
  raw/
outputs/
  mpm/
models/
  mpm/
```

The existing `pipeline/mpm_pipeline.py` is currently positive-only similarity,
not RF or XGBoost binary classification. Its role and outputs should be retained
as a baseline or renamed clearly to avoid conflating methods.

### 13. Minimum deliverables

For each RF/XGBoost run, preserve:

- source and derived feature list;
- CRS, grid and nodata report;
- modeling-domain mask;
- positive GPKG used;
- positive coordinates and deposit-count QA;
- background sampling rule and seed;
- positive-exclusion buffer;
- fold assignments;
- hyperparameters;
- RF/XGBoost software versions;
- per-fold metrics;
- feature/partial-dependence interpretations;
- model score raster;
- 10-decile or other ranked map;
- coverage mask;
- uncertainty/background sensitivity map;
- a written limitation statement.

### 14. Interpretation and limitations

Potential limitations include:

- catalogue incompleteness;
- positive-only labels;
- arbitrary pseudo-negative selection;
- spatial autocorrelation;
- exploration/sampling bias;
- geological-map scale and age;
- interpolation uncertainty;
- geophysical derivative convention and edge effects;
- correlated and redundant predictors;
- PCA/FA and element overlap;
- calibration and apparent probability;
- model extrapolation outside training strata;
- broad-scale drilling or occurrence data used as predictors.

Maps should be validated against known deposits and independent geological
review, while recognizing that good fit to catalogued deposits may reflect
familiarity or exploration bias rather than predictive discovery potential.
