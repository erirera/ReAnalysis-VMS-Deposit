# ReAnalysis-VMS-Deposit
Reanalysis

# Bathurst Mining Camp VMS Mineral Prospectivity Mapping (MPM)

End-to-end, leakage-free Machine Learning pipeline for **Volcanogenic Massive Sulfide (VMS)** mineral prospectivity mapping across the **Bathurst Mining Camp (BMC), New Brunswick, Canada** (`EPSG:2953`, 100 m grid), using **Random Forest** and **XGBoost**.

---
**Observed Data Constraints That Shape the Pipeline**
Empty study area boundary: studyArea.shp has 0 geometries, so an active survey mask must be derived from the geophysical rasters.
Raw geophysical 0-padding & ratio blowups: The 7 raw GeoTIFFs in data/raw/rasters/ are 4-band uint8 images (~600 m native resolution, nodata=None) with 0-padded borders (49.7% in gravity, 76.8% in magnetics, 71.9%–73.7% in radiometrics). In data/processed/rasters_reprojected/, rad_k_th_bmc.tif and rad_u_th_bmc.tif reach ~2.2e8 from dividing by 0, while mag_rmi_bmc_combined_epsg2953.tif has shifted coordinates (4.68e6, 1.426e7) and must be excluded in favor of mag_rmi_bmc_combined1_epsg2953.tif ((2481060, 7551140) → (2576360, 7635540)).
Different sensor footprints: Gravity (2493088..2562388), radiometrics (2482075..2567225), and magnetics (2481060..2576360) cover different extents, while till IDW layers cover province-wide bounds.
Rich GeoNB vector layers: nb_drill_holes.gpkg (15,403 collars) and nb_mineral_occurrences.gpkg (1,208 occurrences) provide enough verified locations to avoid survey-edge pseudo-absence artifacts (1,213 drillholes survive >= 1,500 m VMS guard + >= 1,000 m Cu/Zn/Pb/Ag/Au occurrence guard + active radiometric/gravity coverage).

The numbers (2493088..2562388, etc.) are Easting (west-to-east) coordinates in metres in EPSG:2953 (NAD83 / New Brunswick Double Stereographic). (In addition, the raw airborne geophysical grids are irregular survey polygons padded with 0s inside those rectangles.)

**Why This Matters for MPM**
If all 43 rasters are stacked onto the 95.3 × 84.4 km magnetic grid without accounting for their different footprints:

**Missing features around the outer ring:** Points or pixels in the outer ~12–14 km rim have Magnetics + Till Geochemistry, but no Gravity (and on the eastern ~9 km strip, no Radiometrics). Those missing layers become NaN (or 0 if borders aren't masked).
**Survey-boundary bias ("missingness = barren" leakage):** Most known VMS deposits sit inside the dense central core where Gravity and Radiometrics were flown. If negative points (barren holes or pseudo-absences) are sampled across the wider magnetic/till box—where Gravity or Radiometrics are missing or 0-padded—the model learns "outside the gravity/radiometric survey = barren" instead of real mineralization geology.
**Imputation artifacts on the final map:** When predicting across the full 95.3 × 84.4 km box, every pixel outside the Gravity footprint gets its missing Gravity values filled with a single constant (the training median), creating artificial steps or flat background predictions along the rectangle edges.

**How to Handle It in the Workflow**
Option A — Strict Common Overlap (cleanest for physics consistency): Restrict modeling and mapping to the inner core where Magnetics, Gravity, Radiometrics, and Till Geochemistry all overlap with real (non-zero-padded) data.
Option B — Footprint-Matched Coverage Mask: Keep the wider camp extent where most sensors overlap (e.g., >= 80% valid non-zero features), and require negative training points to come from the exact same sensor coverage distribution as the positive deposits so missingness never correlates with the label.

**Option B (Footprint-Matched Coverage Mask, `>= 80%` valid sanitized features)** is strongly the better choice for this dataset—and **Option A (Strict 100% Overlap)** is actually destructive here.

Checking the retained `data/processed/rasters_reprojected/` grids on the 100 m master extent (`804,332` pixels = `8,043.3 km²`) shows why:

| Coverage Rule | Valid Area (`100 m` grid) | % of Master Grid | Impact on the 45 Known VMS Deposits |
|---|---:|---:|---|
| **Option A** (`100%` non-zero across all 43 sanitized bands) | **605.9 km²** (`60,588` px) | **7.5%** | **Unusable** — drops over half of the deposits (e.g., `mag_rmi_bmc_combined1` is `0` at 22/45 deposits, `rad_k_bmc` at 6/45, `gra_ggr_hgm_bmc` at 4/45) |
| **Option A (relaxed to FFT mag/grav + non-zero K/Th/U + geochem)** | **2,029.3 km²** (`202,931` px) | **25.2%** | Drops deposits where radiometrics are `0`-padded (`>= 6/45` lost) |
| **Option B** (`>= 80%` valid sanitized features) | **3,960.9 km²** (`396,086` px) | **49.2%** | **Preserves 45 / 45 deposits** (`min = 83.7%`, `median = 97.7%` valid features) |
| **Option B (slightly looser `>= 70%`)** | **4,763.6 km²** (`476,357` px) | **59.2%** | Preserves 45 / 45 deposits, but expands into the outer mag/geochem-only rim |

---

### Why Option B (`>= 80%`) Wins Here

1. **Preserves all 45 positive deposits**: With only 45 VMS deposits total, losing 6–22 positives under Option A severely weakens spatial cross-validation. At `>= 80%` valid sanitized features, **all 45 deposits remain** while the prediction domain (`3,960.9 km²`) matches the core Bathurst Mining Camp footprint.
2. **Keeps ample verified negatives**: Inside the active radiometric + gravity + magnetic footprint (with `>= 1,500 m` VMS guard and `>= 1,000 m` Cu/Zn/Pb/Ag/Au occurrence guard), **1,213 GeoNB drillholes** remain available for declustered negative sampling.
3. **Eliminates survey-edge leakage without sacrificing coverage**: Requiring negatives to meet the same `>= 80%` valid-feature threshold (and matching missingness rates / using `0 -> NaN` border masking + fold-internal imputation) prevents the model from equating missing/zero gravity or radiometrics with *"barren."*

---

### Two Practical Refinements to Pair with Option B

1. **Drop or de-emphasize `mag_rmi_bmc_combined1` (keep its FFT derivatives)**: Because `mag_rmi_bmc_combined1` is `0` at `70.4%` of pixels (and `22/45` deposits) due to `uint8` stretching, whereas its Fourier derivatives (`mag_rmi_as_bmc`, `mag_rmi_fvd_bmc`, `mag_rmi_tdr_bmc`, `mag_rmi_thg_bmc`) are continuous and non-zero at `45/45` deposits, relying on the continuous derivatives avoids artificial `0`/`NaN` gaps on magnetics.
2. **Add a sensor-coverage flag on output targets**: Alongside the prospectivity score on the `3,960.9 km²` Option B map, attach `n_sensors_valid` (or `%` valid features) to every extracted target polygon so geologists can immediately see whether an anomaly is backed by all four sensors (magnetics + gravity + radiometrics + till geochemistry) or missing one radiometric/gravity band.

**Checking the clean GeoNB drillhole counts across spatial declustering distances;**
Inside the Option B `>= 80%` footprint (with `>= 1,500 m` VMS guard and `>= 1,000 m` Cu/Zn/Pb/Ag/Au occurrence guard), [nb_drill_holes.gpkg](actually provides **1,876** clean drillholes:

   | Spatial Declustering Spacing | Clean GeoNB Negatives | Pos : Neg Ratio | Trade-off |
   |---|---:|---:|---|
   | **Unfiltered** | `1,876` | `1 : 41.7` | Over-represents densely drilled property grids |
   | **`>= 250 m`** | `1,118` | `1 : 24.8` | Still somewhat dense near historical drill fences |
   | **`>= 500 m`** | **`778`** | **`1 : 17.3`** | Strong camp-wide background coverage; low clustering bias |
   | **`>= 750 m`** | `593` | `1 : 13.2` | Good balance of spatial spread and sample size |
   | **`>= 1,000 m`** | **`476`** | **`1 : 10.6`** | Matches 1 km guard scale; very clean spatial independence |
   | *Subsampled `1:5`* | *`225`* | *`1 : 5.0`* | *Discards 70%+ of verified barren holes; inflates predicted base-rate* |

---
### Recommendation for Negatives

* **Use all `778` (`>= 500 m` declustered) — or `476` (`>= 1,000 m` declustered) — instead of throwing data away at `225`.**
  Using the full declustered GeoNB set gives much better coverage of non-mineralized rocks across the `3,960.9 km²` camp and reduces false-positive target bloat on the prospectivity map.

---

## Key Design Principles

- **Train / Inference Feature Parity (42 Continuous Raster Layers)**  
  Uses only spatially continuous geophysical and interpolated geochemical raster layers (excluding point-only assay columns that do not exist across the prediction grid, and excluding `uint8`-clipped `mag_rmi_bmc_combined1` in favor of continuous FFT magnetic derivatives).
- **Border-Padding & Ratio Sanitization**  
  Masks `0`-padded airborne survey margins (`uint8` borders in gravity/radiometrics) and radiometric division-by-zero spikes (`> 1e4`) to `NaN` identically during training extraction, full-extent prediction, and SHAP explainability.
- **Option B Primary Footprint (`>= 80%` Valid Features) + Option A Baselines**  
  - **Primary Model (Option B `>= 80%`)**: Covers `3,960.9 km²` on the 100 m BMC grid and preserves all **45 / 45** known VMS deposits.
  - **Target Sensor-Coverage Tagging**: Every extracted target polygon records `mean_valid_feature_frac`, `mean_n_sensors_valid` (`0–4`), and per-sensor availability (`mag`, `grav`, `rad`, `geochem`).
  - **Option A Sensitivity Baselines**: Benchmarks Option B against **Option A-ZeroPadFree** (`34` zero-padding-free features, `45/45` deposits, `0%` missingness) and **Option A-Strict** (`42` features on complete-case points only, `33/45` deposits, `0` imputation) to verify predictions are not driven by missingness or survey boundaries.
- **Verified & Declustered Negatives (`n = 476`)**  
  Replaces unconstrained pseudo-absences with **476** verified GeoNB drillholes inside the Option B `>= 80%` footprint (`>= 1,500 m` from known VMS deposits, `>= 1,000 m` from GeoNB `Cu/Zn/Pb/Ag/Au` occurrences, spatially declustered at `>= 1,000 m`, `1 : 10.6` ratio).
- **Zero-Leakage Nested Spatial Cross-Validation**  
  5-fold Voronoi outer spatial blocks (anchored on `KMeans(5)` clusters of deposit coordinates) × 4-fold inner Optuna HPO. Median imputation and moderate `SMOTE` (`sampling_strategy=0.35`) are wrapped inside `imblearn.pipeline.Pipeline` strictly within each training fold.

---

## Workflow Architecture

```mermaid
flowchart TD
    A["Raw Data: data/raw/<br/>Geophysics (.tif), Till Geochem (.gpkg), GeoNB Drillholes & Occurrences"] --> B["Stage 1: Preprocessing (01_preprocessing/)<br/>IDW + CLR PCA/FA, Geophysical FFT Derivatives, Option B >=80% Study Mask"]
    B --> C["Stage 2: Label Hygiene (02_labels/)<br/>45 VMS Positives + 476 Declustered GeoNB Negatives (>=1,000 m)"]
    C --> D["Stage 3: Nested Spatial CV (03_training/)<br/>5x4 Voronoi CV | Fold-Internal Imputer + SMOTE | RF, XGBoost & Option A Baselines"]
    D --> E["Stage 4: 100 m Prospectivity & Targets (04_mapping/)<br/>RF, XGBoost & Consensus Maps, RF Uncertainty, Sensor-Tagged Target Polygons"]
    D --> F["Stage 5: Explainability (05_explainability/)<br/>Probability-Space TreeSHAP (Global + Dependence)"]
    E --> G["Stage 6: Independent Validation (06_validation/)<br/>Prediction-Area (P-A) Curves + GeoNB Occurrence & Drillhole Density"]
```

---

## Repository Structure

```text
├── data/
│   ├── raw/
│   │   ├── geonb/
│   │   │   ├── nb_drill_holes.gpkg             # 15,403 GeoNB drillhole collars
│   │   │   └── nb_mineral_occurrences.gpkg     # 1,208 GeoNB mineral occurrences
│   │   ├── rasters/
│   │   │   ├── bmc_*.gpkg                      # 17 till geochemistry element layers
│   │   │   ├── gra_ggr_bmc_combined.tif        # Raw Bouguer gravity grid
│   │   │   ├── mag_rmi_bmc_combined1.tif       # Raw residual magnetic grid
│   │   │   └── rad_*_bmc_combined.tif          # Raw radiometric grids (K, Th, U, Th/K, U/K)
│   │   └── nb_till_geochemistry.gpkg           # Compiled till geochemistry (2,753 samples)
│   └── processed/                              # Derivatives, IDW/PCA/FA rasters, masks, labels, CV dataset
└── pipeline/
    ├── config.py                               # Central paths, CRS, guard distances, CV parameters
    ├── mpm_features.py                         # 42- & 34-feature schemas, border masking, sensor coverage
    ├── run_mpm.py                              # End-to-end pipeline orchestrator
    ├── 00_environment/requirements.txt         # Python package dependencies
    ├── 01_preprocessing/                       # Geochemistry IDW/PCA/FA, geophysical derivatives, study masks
    ├── 02_labels/                              # VMS deposit catalog & declustered GeoNB negative builder
    ├── 03_training/                            # Dataset assembly, Nested Spatial CV + Option A baselines, evaluation
    ├── 04_mapping/                             # 100 m prospectivity/uncertainty rasters, targets, PNG maps
    ├── 05_explainability/                      # Probability-space TreeSHAP for RF & XGBoost
    └── 06_validation/                          # P-A curves & GeoNB occurrence/drillhole target validation
```

---

## Feature Inventory (Option B — 42 Continuous Raster Layers)

| Group | Count | Layers |
|---|---:|---|
| **Magnetics (FFT Derivatives)** | 4 | `mag_rmi_fvd_bmc`, `mag_rmi_thg_bmc`, `mag_rmi_as_bmc`, `mag_rmi_tdr_bmc` |
| **Gravity Derivatives** | 6 | `gra_ggr_hgm_bmc`, `gra_ggr_tdr_bmc`, `gra_ggr_fvd_bmc`, `gra_ggr_as_bmc`, `gra_ggr_uc500_bmc`, `gra_ggr_res_bmc` |
| **Radiometrics** | 7 | `rad_k_bmc`, `rad_th_bmc`, `rad_u_bmc`, `rad_k_th_bmc`, `rad_u_th_bmc`, `rad_th_k_bmc`, `rad_u_k_bmc` |
| **Till Geochemistry (IDW, 50 m)** | 17 | `geochem_{ag,as,ba,bi,cd,co,cu,fe,in,mn,mo,ni,pb,sb,sn,tl,zn}_ppm_idw` |
| **Till Multivariate (CLR PCA & FA)** | 8 | `geochem_pca_pc{1..4}_idw`, `geochem_fa_factor{1..4}_idw` |

*(Option A-ZeroPadFree baseline uses the `34` layers free of `0`-border padding: 4 Mag + 5 Grav [excl. `hgm`] + 17 Till IDW + 8 PCA/FA.)*

### How Option A Validates Option B

In `train_models.py` and `evaluate_models.py`, **Option B (`>= 80%`, 42 features, `45/45` deposits)** is directly benchmarked against:
1. **Option A-ZeroPadFree (`34` features, `45/45` deposits)**: Removes every band that has `0`-padding (`gra_ggr_hgm_bmc` and all 7 `rad_*` bands), leaving `0%` missingness and `0%` padding across all 270 training samples.
2. **Option A-Strict (`42` features, complete-case points only, `33/45` deposits)**: Retains all 42 bands including radiometrics, but filters both positives and negatives to `100%` non-NaN rows so zero imputation is performed.

If Option B's OOF ROC-AUC, Average Precision, and spatial target rankings stay consistent with Option A-ZeroPadFree and Option A-Strict, we confirm the prospectivity patterns are **geologically driven rather than artifacts of missingness or survey borders**.

---
---

## Pipeline Stages

| Stage | Script(s) | Purpose | Key Outputs |
|---|---|---|---|
| **1. Preprocessing** | `pipeline/01_preprocessing/*.py`, `build_study_mask.py` | Reproject grids (`EPSG:2953`), compute FFT derivatives, IDW/PCA/FA surfaces, and 100 m active-survey masks | `data/processed/rasters_reprojected/*.tif`, `bmc_valid_mask_100m.tif`, `sensor_coverage_100m.tif` |
| **2. Labels** | `pipeline/02_labels/build_labels.py` | Compile 45 VMS deposits and sample `476` declustered (`>= 1,000 m`) GeoNB drillholes inside Option B footprint | `data/processed/labels/vms_positive_labels.gpkg`, `barren_negative_labels.gpkg` |
| **3. Training** | `pipeline/03_training/build_dataset.py`, `train_models.py`, `evaluate_models.py` | Assemble un-imputed dataset + Voronoi spatial folds; run `5 × 4` Nested Spatial CV (RF, XGBoost, Consensus) + Option A baselines | `models/*.joblib`, `oof_predictions.csv`, `nested_cv_summary.csv`, `sensitivity_optionA_vs_optionB.csv`, `outputs/evaluation_curves.png`, `outputs/model_performance_report.md` |
| **4. Mapping** | `pipeline/04_mapping/predict_prospectivity.py`, `extract_targets.py`, `export_maps.py` | Predict 100 m prospectivity & RF tree-std uncertainty; extract top-5% target polygons (`>= 0.04 km²`) with sensor coverage tags; export maps | `outputs/*_prospectivity_map.tif`, `rf_uncertainty_map.tif`, `*_targets.gpkg`, `outputs/*.png` |
| **5. Explainability** | `pipeline/05_explainability/shap_analysis.py` | Probability-space `TreeSHAP` rankings and summary plots for RF and XGBoost | `outputs/shap/shap_{bar,summary}_{rf,xgb}.png`, `mean_shap_{rf,xgb}.csv` |
| **6. Validation** | `pipeline/06_validation/validate_targets.py` | Camp-wide P-A curves against VMS deposits & held-out GeoNB `Cu/Zn/Pb/Ag/Au` occurrences; classify targets by occurrence & drill density | `outputs/validation/prediction_area_curve.png`, `target_validation_summary.csv`, `validated_targets.gpkg` |

---

## Quickstart

### 1. Install Dependencies
```bash
pip install -r pipeline/00_environment/requirements.txt
```

### 2. Run End-to-End Pipeline
Using existing preprocessed rasters in `data/processed/rasters_reprojected/`:
```bash
python pipeline/run_mpm.py
```

Rebuild all processed grids from `data/raw/` first:
```bash
python pipeline/run_mpm.py --from-raw
```

Optional flags:
```bash
python pipeline/run_mpm.py --trials 25            # Optuna HPO trials per CV fold
python pipeline/run_mpm.py --skip-baselines       # Skip Option A sensitivity runs
```

### 3. Run Individual Stages (Example)
```bash
python pipeline/01_preprocessing/build_study_mask.py
python pipeline/02_labels/build_labels.py
python pipeline/03_training/build_dataset.py
python pipeline/03_training/train_models.py --trials 25
python pipeline/03_training/evaluate_models.py
python pipeline/04_mapping/predict_prospectivity.py
python pipeline/04_mapping/extract_targets.py
python pipeline/04_mapping/export_maps.py
python pipeline/05_explainability/shap_analysis.py
python pipeline/06_validation/validate_targets.py
```
---

Core Configuration & Orchestrator
requirements.txt — Python dependencies (geopandas, rasterio, scikit-learn, xgboost, imbalanced-learn, optuna, shap, matplotlib, pyogrio).
config.py — Central paths, EPSG:2953, 100 m master grid, MIN_VALID_FEATURE_FRACTION = 0.80, VMS_GUARD_M = 1500.0, OCCURRENCE_GUARD_M = 1000.0, NEG_DECLUSTER_SPACING_M = 1000.0 (476 negatives), N_OUTER_FOLDS = 5, N_INNER_FOLDS = 4, SMOTE_SAMPLING_STRATEGY = 0.35.
mpm_features.py — Shared feature contract ensuring 100% train/inference parity:
Option B (42 continuous raster features): 4 magnetic FFT (fvd, thg, as, tdr; excludes uint8-clipped mag_rmi_bmc_combined1), 6 gravity, 7 radiometrics, 17 till IDW, 4 CLR-PCA, 4 CLR-FA.
Option A-ZeroPadFree (34 features): Drops all 8 0-padded bands (gra_ggr_hgm_bmc + 7 rad_*) for zero-padding/zero-missingness baseline testing.
Border sanitization: Masks <= 0 border padding on uint8-derived bands and > 1e4 radiometric ratio spikes to NaN identically at training and grid inference, plus compute_sensor_coverage().
run_mpm.py — Single CLI runner for all stages (--from-raw optional to rebuild data/processed/ from data/raw/).
Stage 1 — Preprocessing & Active Footprint (pipeline/01_preprocessing/)

(Already populated in data/processed/; pass --from-raw to regenerate from data/raw/.)

compile_geochem.py — Merges 17 bmc_*.gpkg element layers (2,753 till samples).
interpolate_geochem.py — Generates 50 m IDW geochemistry grids (geochem_*_ppm_idw.tif).
pca_fa_geochem.py — Computes CLR-transformed PC1–4 and FA1–4 rasters + loadings CSV.
reproject_grids.py — Reprojects raw geophysical grids to EPSG:2953 at 100 m.
compute_mag_derivatives.py — Computes 50 m magnetic FFT derivatives (AS, FVD, THG, TDR).
compute_grav_derivatives.py — Computes 50 m gravity derivatives (HGM, TDR, FVD, AS, UC500, RES).
compute_rad_derivatives.py — Computes 50 m radiometric bands and ratios (K/Th, U/Th, Th/K, U/K) and copies them into rasters_reprojected/.
build_study_mask.py — Builds 100 m active-survey masks (bmc_valid_mask_100m.tif for Option B >= 80%, bmc_strict_mask_100m.tif for Option A 100%, and sensor_coverage_100m.tif).
Stage 2 — Label Curation (pipeline/02_labels/)
_vms_catalog.py — Catalog of the 45 known BMC VMS deposits.
build_labels.py — Builds:
Positives (n = 45): data/processed/labels/vms_positive_labels.gpkg (all 45 pass >= 80% valid features).
Negatives (n = 476): data/processed/labels/barren_negative_labels.gpkg from nb_drill_holes.gpkg filtered by: inside Option B >= 80% footprint, >= 1,500 m from VMS deposits, >= 1,000 m from Cu/Zn/Pb/Ag/Au occurrences in nb_mineral_occurrences.gpkg, and >= 1,000 m spatial declustering.
Stage 3 — Leak-Free Spatial Modeling & Option A Baselines (pipeline/03_training/)
build_dataset.py — Extracts & sanitizes the 42 continuous raster features (preserving NaNs, no pre-CV imputation or SMOTE) and assigns 5-fold Voronoi spatial CV blocks anchored on KMeans(5) clusters of positive deposit coordinates → data/processed/training_dataset/.
train_models.py — Runs 5 outer × 4 inner Optuna Nested Spatial CV for Random Forest, XGBoost, and RF+XGB Consensus, with SimpleImputer(median) → SMOTE(0.35) → Classifier strictly inside every training fold, plus both Option A sensitivity baselines (Option A-ZeroPadFree with 34 features on 45/476, and Option A-Strict complete-case 42 features on 33 deposits with zero imputation) → models/*.joblib, oof_predictions.csv, nested_cv_summary.csv, sensitivity_optionA_vs_optionB.csv.
evaluate_models.py — Generates OOF ROC, PR, Calibration, and OOF Success-Rate curves (outputs/evaluation_curves.png), outputs/spatial_cv_folds_map.png, and outputs/model_performance_report.md.
Stage 4 — 100 m Mapping & Sensor-Tagged Targets (pipeline/04_mapping/)
predict_prospectivity.py — Predicts over the Option B >= 80% mask (3,960.9 km²): rf_prospectivity_map.tif, xgb_prospectivity_map.tif, consensus_prospectivity_map.tif, rf_uncertainty_map.tif (tree std), sensor_coverage_count.tif (0–4), valid_feature_frac.tif, and mask_has_{mag,grav,rad,geochem}.tif.
extract_targets.py — Extracts top-5% contiguous target polygons (>= 0.04 km²) for RF, XGBoost, and Consensus (outputs/*_targets.gpkg & .csv), attaching mean_valid_feature_frac, mean_n_sensors_valid, frac_has_{mag,grav,rad,geochem}, and mean_rf_uncertainty.
export_maps.py — Exports PNG maps with the 45 VMS deposits overlaid.
Stage 5 — Explainability (pipeline/05_explainability/)
shap_analysis.py — Computes probability-space TreeSHAP for RF and XGBoost on the 42 raster features → outputs/shap/shap_{bar,summary}_{rf,xgb}.png, mean_shap_{rf,xgb}.csv, shap_report_{rf,xgb}.txt.
Stage 6 — Independent Validation (pipeline/06_validation/)
validate_targets.py — Computes camp-wide Prediction-Area (P-A) curves against both the 45 VMS deposits and held-out GeoNB Cu/Zn/Pb/Ag/Au occurrences (>= 500 m from training deposits), and classifies extracted target polygons using nearby mineral occurrences and drillhole density into Confirmed / Brownfield, Occurrence-Backed Extension, Under-Explored Greenfield, or Drilled / Tested Anomaly → outputs/validation/.
