"""
extract_targets.py — Converts top prospectivity zones into ranked exploration
target polygons with attached multi-sensor coverage metadata (Refinement #2).
"""

import sys
import argparse
import logging
from pathlib import Path
import numpy as np
import pandas as pd
import geopandas as gpd
import rasterio
from rasterio.features import shapes
from rasterio.mask import mask as rio_mask
from shapely.geometry import shape, mapping

PIPELINE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PIPELINE_DIR))

from config import OUTPUTS_DIR, NODATA_VALUE

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s", datefmt="%H:%M:%S")
log = logging.getLogger(__name__)


def _polygon_stats(raster_path: Path, geoms: list) -> tuple[list, list]:
    means, maxs = [], []
    with rasterio.open(raster_path) as src:
        nd = src.nodata
        for g in geoms:
            out_img, _ = rio_mask(src, [mapping(g)], crop=True, filled=False)
            vals = out_img[0]
            if hasattr(vals, "compressed"):
                v = vals.compressed().astype(float)
            else:
                v = vals.ravel().astype(float)
            v = v[np.isfinite(v) & (v > -9990)]
            if nd is not None:
                v = v[v != nd]
            means.append(float(np.mean(v)) if len(v) else np.nan)
            maxs.append(float(np.max(v)) if len(v) else np.nan)
    return means, maxs


def extract_for_raster(
    pi_path: Path,
    out_gpkg: Path,
    top_pct: float = 5.0,
    min_area_km2: float = 0.04,
):
    with rasterio.open(pi_path) as src:
        arr = src.read(1).astype(np.float32)
        nd = src.nodata if src.nodata is not None else NODATA_VALUE
        valid = np.isfinite(arr) & (arr != nd) & (arr > -9990)
        cutoff = float(np.quantile(arr[valid], 1.0 - top_pct / 100.0))
        mask_bin = (valid & (arr >= cutoff)).astype(np.uint8)
        geoms = [shape(g) for g, v in shapes(mask_bin, mask=mask_bin, transform=src.transform) if v == 1]
        crs = src.crs

    gdf = gpd.GeoDataFrame(geometry=geoms, crs=crs)
    gdf["area_m2"] = gdf.area
    gdf["area_km2"] = gdf["area_m2"] / 1_000_000.0
    gdf = gdf[gdf["area_km2"] >= min_area_km2].copy().reset_index(drop=True)

    if len(gdf) == 0:
        log.warning(f"No targets >= {min_area_km2} km2 for {pi_path.name} at cutoff={cutoff:.3f}")
        return

    mean_pi, max_pi = _polygon_stats(pi_path, gdf.geometry.tolist())
    gdf["pi_cutoff_used"] = cutoff
    gdf["mean_pi"] = mean_pi
    gdf["max_pi"] = max_pi

    unc_path = OUTPUTS_DIR / "rf_uncertainty_map.tif"
    if unc_path.exists():
        u_mean, _ = _polygon_stats(unc_path, gdf.geometry.tolist())
        gdf["mean_rf_uncertainty"] = u_mean

    # Attach sensor coverage metadata (Refinement #2)
    vfrac_path = OUTPUTS_DIR / "valid_feature_frac.tif"
    nsens_path = OUTPUTS_DIR / "sensor_coverage_count.tif"
    if vfrac_path.exists() and nsens_path.exists():
        vf_mean, _ = _polygon_stats(vfrac_path, gdf.geometry.tolist())
        ns_mean, _ = _polygon_stats(nsens_path, gdf.geometry.tolist())
        gdf["mean_valid_feature_frac"] = vf_mean
        gdf["mean_n_sensors_valid"] = ns_mean
        for sc in ["has_mag", "has_grav", "has_rad", "has_geochem"]:
            sp = OUTPUTS_DIR / f"mask_{sc}.tif"
            if sp.exists():
                s_mean, _ = _polygon_stats(sp, gdf.geometry.tolist())
                gdf[f"frac_{sc}"] = s_mean

    gdf = gdf.sort_values("max_pi", ascending=False).reset_index(drop=True)
    gdf["rank_by_max_pi"] = np.arange(1, len(gdf) + 1)
    gdf["target_id"] = [f"TGT_{i:03d}" for i in range(1, len(gdf) + 1)]
    gdf = gdf.sort_values("mean_pi", ascending=False).reset_index(drop=True)
    gdf["rank_by_mean_pi"] = np.arange(1, len(gdf) + 1)
    gdf = gdf.sort_values("rank_by_max_pi").reset_index(drop=True)

    gdf.to_file(out_gpkg, driver="GPKG")
    gdf.drop(columns="geometry").to_csv(out_gpkg.with_suffix(".csv"), index=False)
    log.info(
        f"Saved {len(gdf)} targets ({gdf['area_km2'].sum():.2f} km2, cutoff={cutoff:.3f}) -> {out_gpkg.name}"
    )


def main():
    parser = argparse.ArgumentParser(description="Extract ranked target polygons with sensor coverage tags.")
    parser.add_argument("--top-pct", type=float, default=5.0, help="Top %% of valid Option B pixels (default: 5.0).")
    parser.add_argument("--min-area-km2", type=float, default=0.04, help="Minimum target polygon area km2 (default: 0.04).")
    args = parser.parse_args()

    for tif_name, out_name in [
        ("rf_prospectivity_map.tif", "rf_targets.gpkg"),
        ("xgb_prospectivity_map.tif", "xgb_targets.gpkg"),
        ("consensus_prospectivity_map.tif", "consensus_targets.gpkg"),
    ]:
        p = OUTPUTS_DIR / tif_name
        if p.exists():
            extract_for_raster(p, OUTPUTS_DIR / out_name, top_pct=args.top_pct, min_area_km2=args.min_area_km2)


if __name__ == "__main__":
    main()
