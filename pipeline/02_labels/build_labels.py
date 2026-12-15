"""
build_labels.py — Builds positive VMS deposit labels (n=45) and declustered,
footprint-matched GeoNB barren drillhole negatives (n=476 at >=1,000 m spacing).
"""

import sys
import logging
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import geopandas as gpd
import rasterio
from shapely.geometry import Point

PIPELINE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PIPELINE_DIR))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from config import (
    LABELS_DIR, VMS_LABELS_GPKG, BARREN_LABELS_GPKG,
    DRILL_HOLES_GPKG, MINERAL_OCC_GPKG, MASTER_RASTER_PATH,
    CRS_SOURCE, CRS_TARGET, POSITIVE_BUFFER_M,
    VMS_GUARD_M, OCCURRENCE_GUARD_M, NEG_DECLUSTER_SPACING_M,
    USE_ALL_DECLUSTERED_NEG, RANDOM_STATE,
)
from mpm_features import (
    OPTION_B_FEATURES,
    sample_rasters_at_points,
    compute_valid_footprint_mask,
)
from _vms_catalog import VMS_DEPOSITS
from negative_label_utils import (
    assign_dissimilarity_strata,
    compute_cosine_dissimilarity,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s", datefmt="%H:%M:%S")
log = logging.getLogger(__name__)


def build_vms_positives() -> gpd.GeoDataFrame:
    records = [
        {"deposit_name": name, "notes": notes, "label": 1, "source": "vms_deposit", "geometry": Point(lon, lat)}
        for name, lon, lat, notes in VMS_DEPOSITS
    ]
    gdf = gpd.GeoDataFrame(records, crs=CRS_SOURCE).to_crs(CRS_TARGET)
    coords = [(g.x, g.y) for g in gdf.geometry]
    fdf = sample_rasters_at_points(coords, OPTION_B_FEATURES)
    ok = compute_valid_footprint_mask(fdf, OPTION_B_FEATURES)
    if not ok.all():
        log.warning(f"Dropping {(~ok).sum()} VMS deposits outside Option B >=80% footprint")
        gdf = gdf.iloc[ok].copy().reset_index(drop=True)
    gdf["buffer_geom_wkt"] = gdf.geometry.buffer(POSITIVE_BUFFER_M).to_wkt()
    return gdf


def build_declustered_geonb_negatives(
    vms_gdf: gpd.GeoDataFrame,
    spacing_m: float = NEG_DECLUSTER_SPACING_M,
    max_count: int | None = None,
    seed: int = RANDOM_STATE,
) -> gpd.GeoDataFrame:
    dh = gpd.read_file(DRILL_HOLES_GPKG)
    if dh.crs != CRS_TARGET:
        dh = dh.to_crs(CRS_TARGET)

    with rasterio.open(MASTER_RASTER_PATH) as src:
        b = src.bounds
    dh_in = dh[
        (dh.geometry.x >= b.left) & (dh.geometry.x <= b.right) &
        (dh.geometry.y >= b.bottom) & (dh.geometry.y <= b.top)
    ].copy()
    log.info(f"GeoNB drillholes in master raster bounds: {len(dh_in):,}")

    dh_in = dh_in[dh_in.geometry.distance(vms_gdf.geometry.union_all()) >= VMS_GUARD_M].copy()
    log.info(f"After >= {VMS_GUARD_M:.0f} m VMS deposit guard: {len(dh_in):,}")

    if MINERAL_OCC_GPKG.exists():
        occ = gpd.read_file(MINERAL_OCC_GPKG)
        if occ.crs != CRS_TARGET:
            occ = occ.to_crs(CRS_TARGET)
        vms_occ = occ[occ["commoditie"].fillna("").str.contains("Cu|Zn|Pb|Ag|Au", case=False, regex=True)]
        if len(vms_occ) > 0:
            dh_in = dh_in[dh_in.geometry.distance(vms_occ.geometry.union_all()) >= OCCURRENCE_GUARD_M].copy()
            log.info(f"After >= {OCCURRENCE_GUARD_M:.0f} m VMS-commodity occurrence guard: {len(dh_in):,}")

    coords = [(g.x, g.y) for g in dh_in.geometry]
    fdf = sample_rasters_at_points(coords, OPTION_B_FEATURES)
    ok = compute_valid_footprint_mask(fdf, OPTION_B_FEATURES)
    dh_clean = dh_in.iloc[ok].copy().reset_index(drop=True)
    log.info(f"Inside Option B >=80% footprint: {len(dh_clean):,}")

    positive_coords = [(g.x, g.y) for g in vms_gdf.geometry]
    positive_features = sample_rasters_at_points(positive_coords, OPTION_B_FEATURES)
    negative_features = sample_rasters_at_points(coords, OPTION_B_FEATURES)
    dissimilarity = compute_cosine_dissimilarity(
        positive_features,
        negative_features.iloc[ok].reset_index(drop=True),
        OPTION_B_FEATURES,
    )
    strata, cut_points = assign_dissimilarity_strata(dissimilarity)
    dh_clean["feature_dissimilarity"] = dissimilarity
    dh_clean["dissimilarity_stratum"] = strata
    log.info(
        "Negative feature dissimilarity: "
        f"min={dissimilarity.min():.3f}, median={np.median(dissimilarity):.3f}, "
        f"max={dissimilarity.max():.3f}"
    )

    rng = np.random.default_rng(seed)
    order = rng.permutation(len(dh_clean))
    xs, ys = dh_clean.geometry.x.values, dh_clean.geometry.y.values
    kept = []
    min_sq = spacing_m ** 2
    for idx in order:
        if not kept:
            kept.append(idx)
            continue
        dx = xs[kept] - xs[idx]
        dy = ys[kept] - ys[idx]
        if np.all(dx * dx + dy * dy >= min_sq):
            kept.append(idx)

    dh_decl = dh_clean.iloc[kept].copy().reset_index(drop=True)
    log.info(f"After >= {spacing_m:.0f} m spatial declustering: {len(dh_decl):,} negatives (ratio 1:{len(dh_decl)/len(vms_gdf):.1f})")

    if max_count is not None and max_count < len(dh_decl):
        dh_decl = dh_decl.sample(n=max_count, random_state=seed).reset_index(drop=True)
        log.info(f"Subsampled negatives to {len(dh_decl)} as requested")

    records = []
    diagnostic_records = []
    for i, row in dh_decl.iterrows():
        hole_name = row.get("label") or row.get("hole_id") or row.get("name") or f"DH_{row.get('objectid', i)}"
        obj_id = row.get("objectid", i)
        depth = row.get("length_m") or row.get("depth_m", 0.0)
        records.append({
            "hole_id": str(hole_name),
            "geonb_objectid": int(obj_id) if pd.notna(obj_id) else int(i),
            "assessment_report_no": str(row.get("rept_no", "")) if pd.notna(row.get("rept_no")) else "",
            "depth_m": float(depth) if pd.notna(depth) else 0.0,
            "year_drilled": str(row.get("yeardrille", "")) if pd.notna(row.get("yeardrille")) else "",
            "label": 0,
            "source": "barren_hole_geonb",
            "geometry": row.geometry,
        })
        stratum = int(row["dissimilarity_stratum"])
        diagnostic_records.append({
            "hole_id": str(hole_name),
            "geonb_objectid": int(obj_id) if pd.notna(obj_id) else int(i),
            "feature_dissimilarity": float(row["feature_dissimilarity"]),
            "dissimilarity_stratum": stratum,
            "stratum_lower": float(cut_points[stratum]),
            "stratum_upper": float(cut_points[stratum + 1]),
        })
    gdf = gpd.GeoDataFrame(records, crs=CRS_TARGET)
    gdf["buffer_geom_wkt"] = gdf.geometry.buffer(POSITIVE_BUFFER_M).to_wkt()
    gdf["feature_dissimilarity"] = dh_decl["feature_dissimilarity"].to_numpy()
    gdf["dissimilarity_stratum"] = dh_decl["dissimilarity_stratum"].to_numpy()

    pd.DataFrame(diagnostic_records).to_csv(
        LABELS_DIR / "negative_label_dissimilarity.csv",
        index=False,
    )
    return gdf


def main():
    parser = argparse.ArgumentParser(description="Build VMS positive and declustered GeoNB negative labels.")
    parser.add_argument("--spacing", type=float, default=NEG_DECLUSTER_SPACING_M, help="Min spacing (m) between negatives (default: 1000).")
    parser.add_argument("--max-neg", type=int, default=None if USE_ALL_DECLUSTERED_NEG else 225, help="Optional cap on negative count.")
    args = parser.parse_args()

    LABELS_DIR.mkdir(parents=True, exist_ok=True)
    log.info("=== Stage 2: Label Construction ===")
    vms_gdf = build_vms_positives()
    vms_gdf.to_file(VMS_LABELS_GPKG, driver="GPKG", layer="vms_deposits")
    log.info(f"Saved {len(vms_gdf)} positive VMS labels -> {VMS_LABELS_GPKG}")

    barren_gdf = build_declustered_geonb_negatives(vms_gdf, spacing_m=args.spacing, max_count=args.max_neg)
    barren_gdf.to_file(BARREN_LABELS_GPKG, driver="GPKG", layer="barren_holes")
    log.info(f"Saved {len(barren_gdf)} negative barren labels -> {BARREN_LABELS_GPKG}")


if __name__ == "__main__":
    main()
