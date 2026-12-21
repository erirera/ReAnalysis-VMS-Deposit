from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import rasterio
from pyproj import CRS as PyprojCRS
from rasterio.crs import CRS
from rasterio.enums import Resampling
from rasterio.transform import from_origin
from rasterio.warp import reproject


ROOT = Path(__file__).resolve().parents[2]
PROCESSED = ROOT / "data" / "processed" / "rasters_reprojected"
RAW = ROOT / "data" / "raw" / "rasters"
OUTPUT = ROOT / "data" / "processed" / "aligned_100m"
CRS_2953 = CRS.from_epsg(2953)

PROCESSED_NAMES = [
    "geochem_ag_ppm_idw.tif", "geochem_as_ppm_idw.tif", "geochem_ba_ppm_idw.tif",
    "geochem_bi_ppm_idw.tif", "geochem_cd_ppm_idw.tif", "geochem_co_ppm_idw.tif",
    "geochem_cu_ppm_idw.tif", "geochem_fa_factor1_idw.tif", "geochem_fa_factor2_idw.tif",
    "geochem_fa_factor3_idw.tif", "geochem_fa_factor4_idw.tif", "geochem_fe_ppm_idw.tif",
    "geochem_in_ppm_idw.tif", "geochem_mn_ppm_idw.tif", "geochem_mo_ppm_idw.tif",
    "geochem_ni_ppm_idw.tif", "geochem_pb_ppm_idw.tif", "geochem_pca_pc1_idw.tif",
    "geochem_pca_pc2_idw.tif", "geochem_pca_pc3_idw.tif", "geochem_pca_pc4_idw.tif",
    "geochem_sb_ppm_idw.tif", "geochem_sn_ppm_idw.tif", "geochem_tl_ppm_idw.tif",
    "geochem_zn_ppm_idw.tif",
]
RAW_NAMES = [
    "gra_rtz_bmc.tiff", "gra_txz_bmc.tiff", "gra_tyz_bmc.tiff", "gra_tzz_bmc.tiff",
    "mag_rmi_bmc.tiff", "rad_k_bmc.tiff", "rad_th_bmc.tiff", "rad_thk_bmc.tiff",
    "rad_u_bmc.tiff", "rad_uk_bmc.tiff", "rad_uth_bmc.tiff",
]


def align() -> dict:
    OUTPUT.mkdir(parents=True, exist_ok=True)

    # The common raw sensor intersection, snapped to the 100 m grid and kept
    # wholly inside gravity, magnetic, radiometric, and processed footprints.
    transform = from_origin(2482075.0, 7627912.5, 100.0, 100.0)
    width = 803
    height = 640

    paths = [(PROCESSED / name, "processed") for name in PROCESSED_NAMES]
    paths += [(RAW / name, "raw") for name in RAW_NAMES]

    for source_path, source_group in paths:
        with rasterio.open(source_path) as source:
            source_crs = CRS(source.crs) if source.crs else CRS_2953
            pyproj_source = PyprojCRS(source_crs.to_wkt())
            pyproj_epsg = PyprojCRS(CRS_2953.to_wkt())
            same_projection = (
                source_crs.to_epsg() == 2953
                or (
                    pyproj_source.ellipsoid == pyproj_epsg.ellipsoid
                    and pyproj_source.coordinate_operation == pyproj_epsg.coordinate_operation
                )
            )
            if not same_projection:
                raise RuntimeError(f"Unexpected CRS for {source_path}: {source_crs}")
            source_nodata = source.nodata
            source_data = source.read(1).astype("float32")

        destination = np.full((height, width), -9999.0, dtype="float32")
        reproject(
            source=source_data,
            destination=destination,
            src_transform=source.transform,
            src_crs=CRS_2953,
            src_nodata=source_nodata,
            dst_transform=transform,
            dst_crs=CRS_2953,
            dst_nodata=-9999.0,
            resampling=Resampling.bilinear,
        )
        destination[(destination == -9999.0) | ~np.isfinite(destination)] = -9999.0
        if source_group == "raw":
            destination[destination == 0] = -9999.0
        output_path = OUTPUT / source_path.name.replace(".tiff", ".tif")
        profile = {
            "driver": "GTiff",
            "height": height,
            "width": width,
            "count": 1,
            "dtype": "float32",
            "crs": CRS_2953,
            "transform": transform,
            "nodata": -9999.0,
            "compress": "DEFLATE",
        }
        with rasterio.open(output_path, "w", **profile) as target:
            target.write(destination, 1)

    metadata = {
        "crs": "EPSG:2953",
        "resolution_m": [100.0, 100.0],
        "bounds": [2482075.0, 7563912.5, 2562375.0, 7627912.5],
        "width": width,
        "height": height,
        "nodata": -9999.0,
        "processed_count": len(PROCESSED_NAMES),
        "raw_count": len(RAW_NAMES),
        "raw_zero_values_masked": True,
        "negative_labels_used": False,
    }
    (OUTPUT / "alignment_metadata.json").write_text(json.dumps(metadata, indent=2))
    return metadata


if __name__ == "__main__":
    print(json.dumps(align(), indent=2))
