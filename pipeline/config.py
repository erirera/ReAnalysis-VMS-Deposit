"""
config.py — Central configuration for the Bathurst Mining Camp (BMC)
end-to-end VMS Mineral Prospectivity Mapping (MPM) pipeline.
"""

from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = REPO_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
RASTERS_DIR = RAW_DIR / "rasters"
RAW_RASTERS_DIR = RASTERS_DIR
GEONB_DIR = RAW_DIR / "geonb"
BARREN_EVIDENCE_CSV = DATA_DIR / "reference" / "barren_hole_evidence.csv"

PROCESSED_DIR = DATA_DIR / "processed"
REPROJECTED_DIR = PROCESSED_DIR / "rasters_reprojected"
MAG_DERIVATIVES_DIR = PROCESSED_DIR / "mag_derivatives"
GRAV_DERIVATIVES_DIR = PROCESSED_DIR / "grav_derivatives"
RAD_DERIVATIVES_DIR = PROCESSED_DIR / "rad_derivatives"
LABELS_DIR = PROCESSED_DIR / "labels"
DATASET_DIR = PROCESSED_DIR / "training_dataset"
SPATIAL_FOLDS_GPKG = DATASET_DIR / "spatial_folds.gpkg"

MODELS_DIR = REPO_ROOT / "models"
OUTPUTS_DIR = REPO_ROOT / "outputs"
SHAP_DIR = OUTPUTS_DIR / "shap"
VALIDATION_DIR = OUTPUTS_DIR / "validation"

CRS_SOURCE = "EPSG:4326"
CRS_TARGET = "EPSG:2953"

TARGET_RESOLUTION_M = 100
MAG_DERIVATIVE_RESOLUTION_M = 50
DERIVATIVE_RESOLUTION_M = 50
NODATA_VALUE = -9999.0
POSITIVE_BUFFER_M = 500.0

MASTER_RASTER_PATH = REPROJECTED_DIR / "mag_rmi_bmc_combined1_epsg2953.tif"
VALID_MASK_PATH = PROCESSED_DIR / "bmc_valid_mask_100m.tif"
SENSOR_COVERAGE_PATH = PROCESSED_DIR / "sensor_coverage_100m.tif"

VMS_LABELS_GPKG = LABELS_DIR / "vms_positive_labels.gpkg"
BARREN_LABELS_GPKG = LABELS_DIR / "barren_negative_labels.gpkg"
DRILL_HOLES_GPKG = GEONB_DIR / "nb_drill_holes.gpkg"
MINERAL_OCC_GPKG = GEONB_DIR / "nb_mineral_occurrences.gpkg"
TILL_GEOCHEM_GPKG = RAW_DIR / "nb_till_geochemistry.gpkg"
GEOCHEMISTRY_GPKG = TILL_GEOCHEM_GPKG

# Option B primary coverage rule + declustered GeoNB negative hygiene
MIN_VALID_FEATURE_FRACTION = 0.80
VMS_GUARD_M = 1500.0
OCCURRENCE_GUARD_M = 1000.0
NEG_DECLUSTER_SPACING_M = 1000.0
USE_ALL_DECLUSTERED_NEG = True   # Uses all 476 declustered GeoNB holes (>= 1,000 m)
NEGATIVE_SENSITIVITY_QUARTILE = 0.25

# Spatial CV, class-imbalance, and HPO settings
N_OUTER_FOLDS = 5
N_INNER_FOLDS = 4
SPATIAL_CV_BUFFER_M = 5000.0
N_OPTUNA_TRIALS = 25
SMOTE_SAMPLING_STRATEGY = 0.35   # Moderate fold-internal SMOTE (avoids over-synthesizing ~700 points)
RANDOM_STATE = 42
