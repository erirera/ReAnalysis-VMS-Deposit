# ReAnalysis-VMS-Deposit (Bathurst Mining Camp)

Workspace for Mineral Prospectivity Mapping (MPM) in the **Bathurst Mining Camp (BMC), New Brunswick, Canada** (`EPSG:2953`).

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

See [LICENSE](LICENSE) for licensing details.
