"""Export the saved easting-quantile validation bands as study-area polygons."""

from __future__ import annotations

import json
from pathlib import Path
import sys

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely
from shapely.geometry import box

from compare_negative_strategies import easting_quantile_folds

PIPELINE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PIPELINE_DIR))
from config import (
    DATASET_DIR, ROOT, STUDY_BOUNDARY_GPKG, STUDY_BOUNDARY_LAYER, TARGET_CRS,
)


def build_fold_polygons(study: gpd.GeoDataFrame, assignments: pd.DataFrame) -> gpd.GeoDataFrame:
    if (study.crs is None or str(study.crs) != TARGET_CRS or study.empty
            or study.geometry.isna().any() or study.geometry.is_empty.any()
            or not study.geometry.is_valid.all()
            or not study.geom_type.isin(["Polygon", "MultiPolygon"]).all()):
        raise ValueError(f"Expected valid study-area polygons in {TARGET_CRS}.")
    if (assignments["point_id"].duplicated().any()
            or set(assignments["label"]) != {0, 1}
            or not np.isfinite(assignments[["x", "y"]].to_numpy(dtype=float)).all()):
        raise ValueError("Expected unique labels, binary classes and finite coordinates.")

    eastings = assignments["x"].to_numpy(dtype=float)
    folds, boundaries = easting_quantile_folds(eastings)
    if not np.array_equal(folds, assignments["easting_quantile_fold"].to_numpy()):
        raise ValueError("Saved fold assignments differ from the easting-quantile rule.")
    boundary = study.geometry.union_all()
    points = shapely.points(eastings, assignments["y"].to_numpy(dtype=float))
    if not shapely.covers(boundary, points).all():
        raise ValueError("A labelled location lies outside the study boundary.")

    min_x, min_y, max_x, max_y = boundary.bounds
    edges = np.concatenate(([min_x], boundaries, [max_x]))
    if not np.all(np.diff(edges) > 0):
        raise ValueError("Fold boundaries must lie strictly inside the study bounds.")
    records = []
    for fold in range(5):
        geometry = boundary.intersection(box(edges[fold], min_y, edges[fold + 1], max_y))
        selected = folds == fold
        if (geometry.is_empty or not geometry.is_valid
                or geometry.geom_type not in ("Polygon", "MultiPolygon")
                or not shapely.covers(geometry, points[selected]).all()):
            raise ValueError(f"Invalid polygon or uncovered validation location in fold {fold}.")
        labels = assignments.loc[selected, "label"]
        records.append({
            "fold": fold,
            "west_m": edges[fold],
            "east_m": edges[fold + 1],
            "label_n": int(selected.sum()),
            "deposit_n": int((labels == 1).sum()),
            "proxy_neg_n": int((labels == 0).sum()),
            "area_km2": geometry.area / 1_000_000,
            "geometry": geometry,
        })
    return gpd.GeoDataFrame(records, crs=study.crs)


def main() -> None:
    source = ROOT / "outputs" / "negative_strategy_scenario3_easting_quantile_core11"
    assignments = pd.read_csv(source / "fold_assignments.csv", float_precision="round_trip")
    frame = pd.read_parquet(DATASET_DIR / "labelled_feature_matrix.parquet")
    if assignments["point_id"].duplicated().any() or frame["point_id"].duplicated().any():
        raise ValueError("Duplicate point IDs in saved assignments or current dataset.")
    aligned = frame[["point_id", "label", "x", "y"]].merge(
        assignments[["point_id", "label", "x", "y", "easting_quantile_fold"]],
        on="point_id", how="outer", suffixes=("_current", "_saved"), validate="one_to_one",
        indicator=True,
    )
    if not (aligned["_merge"] == "both").all():
        raise ValueError("Saved assignments do not match current dataset point IDs.")
    for column in ("label", "x", "y"):
        if not np.array_equal(aligned[f"{column}_current"], aligned[f"{column}_saved"]):
            raise ValueError(f"Saved assignments do not match current dataset {column}.")
    _, boundaries = easting_quantile_folds(assignments["x"].to_numpy(dtype=float))
    metadata = json.loads((source / "metadata.json").read_text(encoding="utf-8"))
    if not np.array_equal(boundaries, metadata["easting_boundaries"]):
        raise ValueError("Saved easting boundaries do not match the label coordinates.")

    study = gpd.read_file(STUDY_BOUNDARY_GPKG, layer=STUDY_BOUNDARY_LAYER)
    polygons = build_fold_polygons(study, assignments)
    output = ROOT / "outputs" / "easting_quantile_folds.gpkg"
    if output.exists():
        raise FileExistsError(f"Move the existing output before exporting: {output}")
    polygons.to_file(output, layer="easting_quantile_folds", driver="GPKG", index=False)
    print(f"Saved {len(polygons)} fold polygons to {output}")


if __name__ == "__main__":
    main()
