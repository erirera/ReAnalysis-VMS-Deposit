"""Central paths, layer names, and canonical 100 m grid specification."""

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
RAW_RASTERS_DIR = RAW_DIR / "rasters"
GEONB_DIR = RAW_DIR / "geonb"
LABELS_DIR = RAW_DIR / "labels"

PROCESSED_DIR = DATA_DIR / "processed"
ALIGNED_100M_DIR = PROCESSED_DIR / "aligned_100m"
STUDY_MASK_100M = PROCESSED_DIR / "study_mask_100m.tif"
DERIVATIVES_DIR = ROOT / "outputs" / "geophysics_derivatives"
GEOLOGY_FEATURES_DIR = ROOT / "outputs" / "geology_features"
GEOCHEM_FEATURES_DIR = ROOT / "outputs" / "geochem_features"

# Canonical 100 m grid (matches study_boundary.gpkg & old_map_raster.tif)
TARGET_CRS = "EPSG:2953"
TARGET_WIDTH = 786
TARGET_HEIGHT = 640
TARGET_RESOLUTION_M = 100.0
TARGET_BOUNDS = (2483775.0, 7563912.5, 2562375.0, 7627912.5)
NODATA_VALUE = -9999.0

# Standardized vector files and explicit layer names
STUDY_BOUNDARY_GPKG = GEONB_DIR / "study_boundary.gpkg"
STUDY_BOUNDARY_LAYER = "study_irregular_boundary"

GEOLOGIC_MAP_GPKG = GEONB_DIR / "geologic_map.gpkg"
GEOLOGIC_MAP_LAYER = "Irregular_geologic_map"

GEOLOGIC_CONTACTS_GPKG = GEONB_DIR / "geologic_contacts.gpkg"
GEOLOGIC_CONTACTS_LAYER = "geologic_contacts"

FAULTS_GPKG = GEONB_DIR / "Faults.gpkg"
FAULTS_LAYER = "fault_lines"          # 535 features (canonical full layer)
FAULTS_SUBSET_LAYER = "Faults"        # 465 features (strict subset of fault_lines)

TILL_GEOCHEM_GPKG = GEONB_DIR / "study_till_geochemistry.gpkg"
TILL_GEOCHEM_LAYER = "irregular_study_till_geochemistry"

MINERAL_OCC_GPKG = GEONB_DIR / "study_mineral_occurrence.gpkg"
MINERAL_OCC_LAYER = "mineral_occurrence_irregular_boundary"

VMS_LABELS_GPKG = LABELS_DIR / "vms_deposit_label.gpkg"
VMS_LABELS_LAYER = "vms_deposits_label"

NO_VMS_LABELS_GPKG = LABELS_DIR / "no_VMS_labels.gpkg"
NO_VMS_LABELS_LAYER = "irregular_no_VMS_labels"

DATASET_DIR = PROCESSED_DIR / "training_dataset"
N_OUTER_FOLDS = 5
N_INNER_FOLDS = 4
SPATIAL_CV_BUFFER_M = 5000.0
RANDOM_STATE = 42
