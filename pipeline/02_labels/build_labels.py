"""
build_labels.py — Builds positive VMS deposit labels (n=45) and evidence-validated,
declustered, footprint-matched GeoNB drillhole negatives.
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
    BARREN_EVIDENCE_CSV,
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


def load_documented_barren_holes(dh: gpd.GeoDataFrame, evidence_csv: Path) -> gpd.GeoDataFrame:
    """Retain only GeoNB drill holes backed by documented barren-hole evidence."""
    if not evidence_csv.exists():
        raise FileNotFoundError(
            f"Documented barren-hole evidence is required at {evidence_csv}. "
            "Populate it before building negative labels."
        )

    evidence = pd.read_csv(evidence_csv)
    required = [
        "geonb_objectid",
        "assessment_report_no",
        "collar_evidence",
        "depth_m",
        "geology",
        "assay_evidence",
        "barren_conclusion",
        "source_document",
    ]
    missing = [column for column in required if column not in evidence.columns]
    if missing:
        raise ValueError(f"Barren-hole evidence manifest is missing columns: {missing}")
    if evidence.empty:
        raise ValueError(
            f"No documented barren drill holes are recorded in {evidence_csv}; "
            "refusing to generate pseudo-or synthetic negatives."
        )

    def present(value) -> bool:
        if pd.isna(value):
            return False
        text = str(value).strip().lower()
        return bool(text) and text not in {"0", "no", "none", "n/a", "na", "unknown", "pending"}

    valid_ids = []
    evidence_by_id = {}
    for _, row in evidence.iterrows():
        objectid = row["geonb_objectid"]
        if pd.isna(objectid):
            continue
        objectid = int(objectid)
        required_text = [
            row["assessment_report_no"],
            row["collar_evidence"],
            row["geology"],
            row["assay_evidence"],
            row["barren_conclusion"],
            row["source_document"],
        ]
        try:
            depth_valid = float(row["depth_m"]) > 0
        except (TypeError, ValueError):
            depth_valid = False
        if depth_valid and all(present(value) for value in required_text):
            valid_ids.append(objectid)
            evidence_by_id[objectid] = row

    if not valid_ids:
        raise ValueError(
            "No evidence-manifest rows contain a positive depth and complete collar, "
            "geology, assay, assessment-report, barren-conclusion, and source-document fields."
        )

    dh = dh.copy()
    dh["geonb_objectid"] = pd.to_numeric(dh["objectid"], errors="coerce")
    dh = dh[dh["geonb_objectid"].isin(valid_ids)].copy()
    if dh.empty:
        raise ValueError("Evidence-manifest hole IDs do not match any GeoNB drill-hole collars.")

    manifest_records = []
    for _, row in dh.iterrows():
        evidence_row = evidence_by_id[int(row["geonb_objectid"])]
        manifest_records.append({
            "assessment_report_no": str(evidence_row["assessment_report_no"]),
            "length_m": float(evidence_row["depth_m"]),
            "geology_evidence": str(evidence_row["geology"]),
            "assay_evidence": str(evidence_row["assay_evidence"]),
            "barren_conclusion": str(evidence_row["barren_conclusion"]),
            "source_document": str(evidence_row["source_document"]),
            "collar_evidence": str(evidence_row["collar_evidence"]),
        })

    evidence_columns = pd.DataFrame(manifest_records)
    dh = pd.concat([dh.reset_index(drop=True), evidence_columns], axis=1)
    return gpd.GeoDataFrame(dh, geometry=dh.geometry, crs=dh.crs)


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
    evidence_csv: Path = BARREN_EVIDENCE_CSV,
) -> gpd.GeoDataFrame:
    dh = gpd.read_file(DRILL_HOLES_GPKG)
    if dh.crs != CRS_TARGET:
        dh = dh.to_crs(CRS_TARGET)
    dh = load_documented_barren_holes(dh, evidence_csv)
    log.info(f"Evidence-validated barren GeoNB drillholes: {len(dh):,}")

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
            "assessment_report_no": str(row.get("assessment_report_no", "") or row.get("rept_no", "")),
            "depth_m": float(row.get("length_m", depth)) if pd.notna(row.get("length_m", depth)) else 0.0,
            "year_drilled": str(row.get("yeardrille", "")) if pd.notna(row.get("yeardrille")) else "",
            "label": 0,
            "source": "documented_barren_hole_geonb",
            "evidence_document": str(row.get("source_document", "")),
            "collar_evidence": str(row.get("collar_evidence", "")),
            "geology_evidence": str(row.get("geology_evidence", "")),
            "assay_evidence": str(row.get("assay_evidence", "")),
            "barren_conclusion": str(row.get("barren_conclusion", "")),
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
    parser = argparse.ArgumentParser(description="Build VMS positive and evidence-validated declustered GeoNB negative labels.")
    parser.add_argument("--spacing", type=float, default=NEG_DECLUSTER_SPACING_M, help="Min spacing (m) between negatives (default: 1000).")
    parser.add_argument("--max-neg", type=int, default=None if USE_ALL_DECLUSTERED_NEG else 225, help="Optional cap on negative count.")
    parser.add_argument("--evidence-csv", type=Path, default=BARREN_EVIDENCE_CSV, help="CSV containing documented barren-hole evidence.")
    args = parser.parse_args()

    LABELS_DIR.mkdir(parents=True, exist_ok=True)
    log.info("=== Stage 2: Label Construction ===")
    vms_gdf = build_vms_positives()
    vms_gdf.to_file(VMS_LABELS_GPKG, driver="GPKG", layer="vms_deposits")
    log.info(f"Saved {len(vms_gdf)} positive VMS labels -> {VMS_LABELS_GPKG}")

    barren_gdf = build_declustered_geonb_negatives(
        vms_gdf,
        spacing_m=args.spacing,
        max_count=args.max_neg,
        evidence_csv=args.evidence_csv,
    )
    barren_gdf.to_file(BARREN_LABELS_GPKG, driver="GPKG", layer="barren_holes")
    log.info(f"Saved {len(barren_gdf)} negative barren labels -> {BARREN_LABELS_GPKG}")


if __name__ == "__main__":
    main()
