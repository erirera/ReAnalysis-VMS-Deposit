# ReAnalysis-VMS-Deposit
Reanalysis

**End-to-End MPM Workflow and Pipeline** incorporating **Option B (`>= 80%` valid features)**, both refinements, and **Option A sensitivity/baseline models**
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

Ran check clean GeoNB barren drillhole counts by spacing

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
* **Handle the `1:17` (or `1:11`) imbalance cleanly without over-synthesizing positives**: instead of full `1:1` SMOTE (which would synthesize ~700 artificial positives from ~36 training deposits per fold), use **moderate fold-internal SMOTE** (e.g. `sampling_strategy=0.3`–`0.5`) or **class weighting (`class_weight="balanced"` / `scale_pos_weight`)**—and optionally log `1:5` (`225`) alongside the full declustered set as a quick ratio sensitivity check.

---

### End-to-End Workflow Overview

```text
[Stage 1: Raw-to-Processed Grids]  data/raw/ (.tif + .gpkg)
   ├─ Geochemistry: 17 bmc_*.gpkg → IDW (50 m) → CLR-PCA (4) + CLR-FA (4)
   ├─ Geophysics:   Mask uint8 0-borders → NaN → EPSG:2953 derivatives + clean ratios
   └─ Study Mask:   bmc_valid_mask_100m.tif (Option B >= 80% valid = 3,960.9 km²)
         │
         ▼
[Stage 2: Label Hygiene]
   ├─ Positives (n = 45): Known BMC VMS deposits (45/45 pass >= 80% mask)
   └─ Negatives (n = 446, 1:10.6): Verified GeoNB drillholes (nb_drill_holes.gpkg)
         • Inside Option B >= 80% footprint & active rad/grav coverage (pool = 1,213)
         • >= 1,500 m from VMS deposits; >= 1,000 m from Cu/Zn/Pb/Ag/Au occurrences
         • Declustered (>= 500 m spacing) & 4x4 spatially stratified
         │
         ▼
[Stage 3: Leak-Free Spatial Modeling + Option A Baselines]
   ├─ Features (42 continuous raster bands; 0 point-only geochem columns)
   │     • 4 Mag FFT (excludes uint8-clipped mag_rmi_bmc_combined1)
   │     • 6 Gravity + 7 Radiometrics + 17 Till IDW + 4 CLR-PCA + 4 CLR-FA
   ├─ 5-Fold Voronoi Spatial Block CV (anchored on KMeans(5) deposit clusters)
   ├─ Nested Spatial CV (5 outer x 4 inner Optuna folds)
   │     • SimpleImputer(median) + SMOTE strictly INSIDE each training fold
   │     • Models: Random Forest, XGBoost, ExtraTrees + Soft-Voting Ensemble
   └─ Option A Sensitivity Baselines (identical CV protocol):
         • Option A-ZeroPadFree (34 features, 45/45 deposits, 0% missingness/padding)
         • Option A-Strict Complete-Case (all 42 features, 33/45 deposits, 0 imputation)
         │
         ▼
[Stage 4: Prospectivity, Uncertainty & Sensor-Tagged Targets]  (100 m grid)
   ├─ Outputs: RF, XGB, ExtraTrees, Ensemble probability + RF tree-std uncertainty
   ├─ Mask: Option B >= 80% footprint (396,086 pixels = 3,960.9 km²)
   └─ Target Polygons: P-A intersection / top-percentile cutoffs (>= 0.04 km²)
         • Tagged with valid_feature_frac, n_sensors_valid, has_mag/grav/rad/geochem
         │
         ▼
[Stage 5: Explainability]
   └─ Probability-space TreeSHAP (global rankings, beeswarm, dependence, driver summary)
         │
         ▼
[Stage 6: Independent Validation]
   ├─ OOF Label-Level Success Rate vs. Camp-Wide Prediction-Area (P-A) Curves
   └─ GeoNB mineral occurrences (excl. training deposits) + drillhole density check
         • Prioritizes targets into Confirmed / Extension / Under-Explored Greenfield
```

---

### Detailed Pipeline Layout (`pipeline/`)

| Stage / File | Responsibility | Inputs | Outputs |
|---|---|---|---|
| **Shared Config** | | | |
| `pipeline/config.py` | Paths, `EPSG:2953`, 100 m master grid, guard distances, CV settings | — | Imported by all scripts |
| `pipeline/mpm_features.py` | 42-feature Option B schema, 34-feature Option A-ZeroPadFree schema, `0 -> NaN` border & `> 1e4` ratio sanitization, `compute_sensor_coverage()` | Processed GeoTIFFs | Sanitized arrays & coverage masks |
| **Stage 1: Preprocessing** (`01_preprocessing/`) | *(Skippable when using existing `data/processed/rasters_reprojected/`, or runnable end-to-end from `data/raw/` via `--from-raw`)* | | |
| `compile_geochem.py`, `interpolate_geochem.py`, `pca_fa_geochem.py` | Merge `bmc_*.gpkg` → 50 m IDW surfaces → CLR-PCA (`PC1–4`) & FA (`FA1–4`) | `data/raw/rasters/bmc_*.gpkg` | `geochem_*_idw.tif`, `geochem_pca/fa_*.tif` |
| `reproject_grids.py`, `compute_*_derivatives.py` | Reproject raw geophysical `.tif`s to `EPSG:2953`, compute FFT derivatives & ratios (with `rad_*.tif` synced to `rasters_reprojected/`) | `data/raw/rasters/*.tif` | `*_derivatives/`, `rasters_reprojected/*.tif` |
| `build_study_mask.py` *(to add)* | Build 100 m Option B (`>= 80%`) mask, Option A complete-case mask, and `n_sensors_valid` (`0–4`) raster | `rasters_reprojected/*.tif` | `data/processed/bmc_valid_mask_100m.tif`, `sensor_coverage_100m.tif` |
| **Stage 2: Labels** (`02_labels/`) | | | |
| `build_labels.py` *(to add)* | Compile 45 VMS deposits + select 225 declustered, guarded GeoNB drillholes inside Option B footprint | `_vms_catalog.py`, `nb_drill_holes.gpkg`, `nb_mineral_occurrences.gpkg` | `data/processed/labels/vms_positive_labels.gpkg`, `barren_negative_labels.gpkg` |
| **Stage 3: Training & Sensitivity** (`03_training/`) | | | |
| `build_dataset.py` *(to add)* | Sample & sanitize 42 raster features at label points (preserving `NaN`s, no SMOTE), assign 5-fold Voronoi spatial CV blocks | Labels + `rasters_reprojected/` | `data/processed/training_dataset/training_data.npz`, `spatial_folds.npy` |
| `train_models.py` *(to add)* | Nested Spatial CV (`5 × 4` Optuna + fold-internal `SimpleImputer → SMOTE → RF/XGB/ET`) + **Option A-ZeroPadFree (34 feat)** & **Option A-Strict (33/45 complete)** baselines | `training_data.npz` | `models/*.joblib`, `oof_predictions.csv`, `nested_cv_summary.csv`, `sensitivity_optionA_vs_optionB.csv` |
| `evaluate_models.py` *(to add)* | Generate OOF ROC, PR, Calibration, OOF Success-Rate curves, spatial fold map, and Option B vs Option A benchmark report | `models/*.csv`, `training_data.npz` | `outputs/evaluation_curves.png`, `spatial_cv_folds_map.png`, `model_performance_report.md` |
| **Stage 4: Mapping & Targets** (`04_mapping/`) | | | |
| `predict_prospectivity.py` *(to add)* | Resample 42 sanitized features onto 100 m grid, apply Option B `>= 80%` mask, predict RF/XGB/ET/Ensemble + RF tree std | `models/*.joblib`, `rasters_reprojected/` | `outputs/*_prospectivity_map.tif`, `rf_uncertainty_map.tif`, `sensor_coverage_100m.tif` |
| `extract_targets.py` *(to add)* | Extract ranked target polygons (`>= 0.04 km²`), attaching `valid_feature_frac`, `n_sensors_valid`, `has_mag/grav/rad/geochem`, and uncertainty stats | Prospectivity + coverage rasters | `outputs/*_targets.gpkg`, `outputs/*_targets.csv` |
| `export_maps.py` *(to add)* | Render publication maps (prospectivity, uncertainty, sensor coverage + VMS deposit overlays) | Prospectivity GeoTIFFs + targets | `outputs/*.png` |
| **Stage 5: Explainability** (`05_explainability/`) | | | |
| `shap_analysis.py` *(to add)* | Probability-space `TreeExplainer` SHAP for RF & XGBoost on the 42-feature raster space | `models/*.joblib`, `training_data.npz` | `outputs/shap/shap_*.png`, `shap_*.csv`, `shap_report.txt` |
| **Stage 6: Validation** (`06_validation/`) | | | |
| `validate_targets.py` *(to add)* | Camp-wide Prediction-Area (P-A) curves; join target polygons with held-out GeoNB mineral occurrences & drillhole counts | Targets, `nb_mineral_occurrences.gpkg`, `nb_drill_holes.gpkg` | `outputs/validation/prediction_area_curve.png`, `target_validation_summary.csv`, `validated_targets.gpkg` |
| **Orchestrator** | | | |
| `pipeline/run_mpm.py` *(to add)* | Single CLI entry point (`--from-raw`, `--trials`, `--skip-baselines`) running Stages 1–6 end-to-end | — | All `models/` & `outputs/` artifacts |

---

### How Option A Validates Option B

In `train_models.py` and `evaluate_models.py`, **Option B (`>= 80%`, 42 features, `45/45` deposits)** is directly benchmarked against:
1. **Option A-ZeroPadFree (`34` features, `45/45` deposits)**: Removes every band that has `0`-padding (`gra_ggr_hgm_bmc` and all 7 `rad_*` bands), leaving `0%` missingness and `0%` padding across all 270 training samples.
2. **Option A-Strict (`42` features, complete-case points only, `33/45` deposits)**: Retains all 42 bands including radiometrics, but filters both positives and negatives to `100%` non-NaN rows so zero imputation is performed.

If Option B's OOF ROC-AUC, Average Precision, and spatial target rankings stay consistent with Option A-ZeroPadFree and Option A-Strict, we confirm the prospectivity patterns are **geologically driven rather than artifacts of missingness or survey borders**.

---
