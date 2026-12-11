# ReAnalysis-VMS-Deposit
Reanalysis

**End-to-End MPM Workflow and Pipeline** incorporating **Option B (`>= 80%` valid features)**, both refinements, and **Option A sensitivity/baseline models**—ready for your sign-off before I build and run the remaining stages.

*(Note: I paused scaffolding after creating [config.py](file:///c:/Users/delef/.gemini/antigravity/bathurst%20VMS/ReAnalysis-VMS-Deposit/pipeline/config.py), [mpm_features.py](file:///c:/Users/delef/.gemini/antigravity/bathurst%20VMS/ReAnalysis-VMS-Deposit/pipeline/mpm_features.py), `pipeline/00_environment/requirements.txt`, `pipeline/01_preprocessing/`, and `pipeline/02_labels/_vms_catalog.py`.)*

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
   └─ Negatives (n = 225, 1:5): Verified GeoNB drillholes (nb_drill_holes.gpkg)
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
