"""Compile geological, occurrence, and till context for the selected scenarios."""

from __future__ import annotations

import json
from pathlib import Path
import sys

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from rasterio.transform import rowcol
from scipy.spatial import cKDTree
import shapely

PIPELINE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PIPELINE_DIR))
sys.path.insert(0, str(PIPELINE_DIR / "03_geochemistry"))
from build_till_geochem_features import CORE_11_ELEMENTS
from config import (
    DATASET_DIR, MINERAL_OCC_GPKG, MINERAL_OCC_LAYER, ROOT, STUDY_MASK_100M,
    TILL_GEOCHEM_GPKG, TILL_GEOCHEM_LAYER,
)

SCENARIOS = (
    "area0p5_dist0p5", "area0p5_dist2", "area0p5_dist5",
    "area1_dist0p5", "area1_dist2", "area2_dist0p5", "area2_dist2",
)


def normalize_name(value: object) -> str:
    if pd.isna(value):
        return ""
    return "".join(char for char in str(value).casefold() if char.isalnum())


def occurrence_label_crosscheck(
    occurrences: gpd.GeoDataFrame, labels: pd.DataFrame, transform,
) -> pd.DataFrame:
    coords = labels[["x", "y"]].to_numpy(dtype=float)
    points = np.column_stack((occurrences.geometry.x, occurrences.geometry.y))
    if (not len(coords) or not np.isfinite(coords).all() or not np.isfinite(points).all()
            or labels["point_id"].duplicated().any()):
        raise ValueError("Expected finite coordinates and unique training point IDs.")
    distance, nearest = cKDTree(coords).query(points)
    train_rows, train_cols = rowcol(transform, coords[:, 0], coords[:, 1])
    occ_rows, occ_cols = rowcol(transform, points[:, 0], points[:, 1])
    train_cells = set(zip(train_rows, train_cols))
    names: dict[str, list[str]] = {}
    for name, point_id in zip(labels["name"], labels["point_id"]):
        normalized = normalize_name(name)
        if normalized:
            names.setdefault(normalized, []).append(str(point_id))
    matching_names = [";".join(names.get(normalize_name(name), [])) for name in occurrences["name"]]
    return pd.DataFrame({
        "occurrence_row": np.arange(len(occurrences)),
        "nearest_training_point_id": labels.iloc[nearest]["point_id"].to_numpy(),
        "nearest_training_label": labels.iloc[nearest]["label"].to_numpy(),
        "nearest_training_distance_m": distance,
        "same_training_cell": [int(cell in train_cells) for cell in zip(occ_rows, occ_cols)],
        "same_normalized_name_point_ids": matching_names,
        "same_normalized_name": [int(bool(matches)) for matches in matching_names],
    })


def select_in_zone_or_nearest(distances: np.ndarray) -> tuple[np.ndarray, str]:
    if not len(distances) or not np.isfinite(distances).all() or (distances < 0).any():
        raise ValueError("Record distances must be nonempty, finite, and non-negative.")
    inside = distances == 0
    if inside.any():
        return np.flatnonzero(inside), "intersects_zone"
    return np.flatnonzero(np.isclose(distances, distances.min(), atol=1e-8, rtol=0)), "nearest_outside"


def main() -> None:
    source = ROOT / "outputs" / "core11_shortlist_threshold_sensitivity"
    out = ROOT / "outputs" / "core11_selected_zone_review"
    zones = gpd.read_file(source / "zones_with_scenario_flags.gpkg", layer="zones")
    if zones["zone_id"].duplicated().any() or any(name not in zones.columns for name in SCENARIOS):
        raise ValueError("Expected unique zones and every selected scenario flag.")
    for name in SCENARIOS:
        if not zones[name].isin([0, 1]).all():
            raise ValueError(f"Invalid scenario flag: {name}")
    selected = zones.loc[zones[list(SCENARIOS)].eq(1).any(axis=1)].copy()
    if not len(selected):
        raise ValueError("No zones belong to the requested scenarios.")
    labels = pd.read_parquet(DATASET_DIR / "labelled_feature_matrix.parquet")
    occurrences = gpd.read_file(MINERAL_OCC_GPKG, layer=MINERAL_OCC_LAYER).reset_index(drop=True)
    stations = gpd.read_file(TILL_GEOCHEM_GPKG, layer=TILL_GEOCHEM_LAYER).reset_index(drop=True)
    with rasterio.open(STUDY_MASK_100M) as src:
        if zones.crs != src.crs or occurrences.crs != src.crs or stations.crs != src.crs:
            raise ValueError("Zones, occurrences, and till samples must use the study CRS.")
        checks = occurrence_label_crosscheck(occurrences, labels, src.transform)
    for name, records in (("occurrences", occurrences), ("till samples", stations)):
        if not len(records) or records.geometry.is_empty.any() or not records.geometry.geom_type.eq("Point").all():
            raise ValueError(f"Expected nonempty point geometries for {name}.")
    if np.isinf(stations[CORE_11_ELEMENTS].to_numpy(dtype=float)).any():
        raise ValueError("Infinite core-element till values are invalid.")
    complete_core = np.isfinite(stations[CORE_11_ELEMENTS].to_numpy(dtype=float)).all(axis=1)
    if not complete_core.any():
        raise ValueError("No till samples have all 11 core elements observed.")
    occurrences = pd.concat([occurrences, checks], axis=1)
    stations["station_row"] = np.arange(len(stations))

    occurrence_parts, till_parts, summaries = [], [], []
    for zone in selected.itertuples(index=False):
        occurrence_distance = shapely.distance(zone.geometry, occurrences.geometry.array)
        till_distance = shapely.distance(zone.geometry, stations.geometry.array)
        occ_indices, occ_relation = select_in_zone_or_nearest(occurrence_distance)
        till_indices, till_relation = select_in_zone_or_nearest(till_distance)
        occ = occurrences.iloc[occ_indices].copy()
        occ.insert(0, "zone_id", zone.zone_id)
        occ["zone_distance_m"] = occurrence_distance[occ_indices]
        occ["zone_relation"] = occ_relation
        occurrence_parts.append(occ)
        till = stations.iloc[till_indices].copy()
        till.insert(0, "zone_id", zone.zone_id)
        till["zone_distance_m"] = till_distance[till_indices]
        till["zone_relation"] = till_relation
        till["complete_core"] = complete_core[till_indices].astype(np.uint8)
        till_parts.append(till)
        inside_occurrence = occurrence_distance == 0
        inside_till = till_distance == 0
        summaries.append({
            "zone_id": zone.zone_id,
            "occurrences_intersecting_zone": int(inside_occurrence.sum()),
            "nearest_occurrence_m": float(occurrence_distance.min()),
            "inside_occurrences_same_training_cell": int(occurrences.loc[inside_occurrence, "same_training_cell"].sum()),
            "inside_occurrences_same_training_name": int(occurrences.loc[inside_occurrence, "same_normalized_name"].sum()),
            "till_stations_intersecting_zone": int(inside_till.sum()),
            "complete_core_stations_intersecting_zone": int((inside_till & complete_core).sum()),
            "nearest_till_station_m": float(till_distance.min()),
            "nearest_complete_core_station_m": float(till_distance[complete_core].min()),
        })
    summary = pd.DataFrame(summaries)
    selected = selected.merge(summary, on="zone_id", validate="one_to_one")
    selected = selected.sort_values(["area_km2", "zone_id"], ascending=[False, True])
    point = selected.geometry.representative_point()
    selected["representative_easting_m"] = point.x
    selected["representative_northing_m"] = point.y
    occ_results = gpd.GeoDataFrame(pd.concat(occurrence_parts, ignore_index=True), crs=occurrences.crs)
    till_results = gpd.GeoDataFrame(pd.concat(till_parts, ignore_index=True), crs=stations.crs)
    membership = pd.read_csv(source / "scenario_membership.csv")
    membership = membership.loc[membership["scenario"].isin(SCENARIOS)].copy()
    if set(membership["zone_id"]) != set(selected["zone_id"]):
        raise ValueError("Scenario membership does not match the selected zones.")
    for name in SCENARIOS:
        flagged = set(selected.loc[selected[name] == 1, "zone_id"])
        if flagged != set(membership.loc[membership["scenario"] == name, "zone_id"]):
            raise ValueError(f"Scenario membership disagrees with zone flags: {name}")

    out.mkdir(parents=True, exist_ok=True)
    selected.to_file(out / "selected_zones.gpkg", layer="selected_zones", driver="GPKG")
    selected.drop(columns="geometry").to_csv(out / "selected_zones.csv", index=False)
    membership.to_csv(out / "scenario_membership.csv", index=False)
    occ_results.to_file(out / "occurrence_records.gpkg", layer="occurrence_records", driver="GPKG")
    occ_results.drop(columns="geometry").to_csv(out / "occurrence_records.csv", index=False)
    till_results.to_file(out / "till_records.gpkg", layer="till_records", driver="GPKG")
    till_results.drop(columns="geometry").to_csv(out / "till_records.csv", index=False)
    metadata = {
        "selected_scenarios": SCENARIOS, "unique_zone_count": len(selected),
        "zones_with_occurrences_intersecting": int((selected["occurrences_intersecting_zone"] > 0).sum()),
        "zones_with_till_stations_intersecting": int((selected["till_stations_intersecting_zone"] > 0).sum()),
        "record_selection": "All point records intersecting each zone; if none intersect, all equally nearest records.",
        "occurrence_crosscheck": "Nearest training label distance and class, same 100 m training cell, and exact normalized name; unmatched does not establish independence.",
        "till_complete_core": "All 11 core values finite; zeros are retained as censored observations and are not proof of detection.",
        "till_distance": "Minimum polygon-to-station distance, not cell-by-cell interpolation support.",
        "limitations": "Known deposits and geology informed the models; occurrence commodity names do not establish VMS type or independent validation.",
    }
    (out / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(metadata, indent=2))
    print("\nSelected zones ordered by area, not priority:")
    print(selected.drop(columns="geometry")[[
        "zone_id", "area_km2", "dominant_unit", "nearest_known_vms_m",
        "occurrences_intersecting_zone", "nearest_occurrence_m",
        "till_stations_intersecting_zone", "nearest_complete_core_station_m",
    ]].round(2).to_string(index=False))
    print(f"\nSaved selected-zone review to {out}")


if __name__ == "__main__":
    main()
