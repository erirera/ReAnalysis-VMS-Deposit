"""Compare user-selected minimum area and known-deposit distance criteria."""

from __future__ import annotations

import json
from pathlib import Path
import sys

import geopandas as gpd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd
import rasterio

PIPELINE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PIPELINE_DIR))
from config import DATASET_DIR, GEOLOGY_FEATURES_DIR, ROOT, STUDY_MASK_100M

AREA_THRESHOLDS = (0.5, 1.0, 2.0)
DISTANCE_THRESHOLDS_KM = (0.5, 2.0, 5.0)


def scenario_name(area: float, distance_km: float) -> str:
    return f"area{area:g}_dist{distance_km:g}".replace(".", "p")


def compare_thresholds(
    zones: pd.DataFrame, areas: tuple[float, ...], distances_km: tuple[float, ...], host_units: set[str],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    if zones["zone_id"].duplicated().any() or not (zones["top_percent"] == 10).all():
        raise ValueError("Expected distinct top-10% agreement zones.")
    numeric = zones[["area_km2", "nearest_known_vms_m"]].to_numpy(dtype=float)
    if not len(zones) or not np.isfinite(numeric).all() or (numeric < 0).any():
        raise ValueError("Zone areas and distances must be finite and non-negative.")
    if (not areas or not distances_km or len(set(areas)) != len(areas)
            or len(set(distances_km)) != len(distances_km)
            or not np.isfinite(areas).all() or not np.isfinite(distances_km).all()
            or min(areas) < 0 or min(distances_km) < 0):
        raise ValueError("Area and distance thresholds must be distinct, finite, and non-negative.")
    flags = pd.DataFrame({"zone_id": zones["zone_id"]})
    summary, selected_rows = [], []
    for area in areas:
        for distance in distances_km:
            name = scenario_name(area, distance)
            selected = (zones["area_km2"] >= area) & (zones["nearest_known_vms_m"] >= distance * 1000)
            flags[name] = selected.astype(np.uint8)
            subset = zones.loc[selected]
            summary.append({
                "scenario": name, "min_area_km2": area, "min_distance_km": distance,
                "zone_count": len(subset), "area_km2": float(subset["area_km2"].sum()),
                "host_dominated_zone_count": int(subset["dominant_unit"].isin(host_units).sum()),
            })
            selected_rows.append(pd.DataFrame({
                "scenario": name, "min_area_km2": area, "min_distance_km": distance,
                "zone_id": subset["zone_id"].to_numpy(),
            }))
    return pd.DataFrame(summary), flags, pd.concat(selected_rows, ignore_index=True)


def main() -> None:
    review = ROOT / "outputs" / "core11_geological_review"
    out = ROOT / "outputs" / "core11_shortlist_threshold_sensitivity"
    zones = gpd.read_file(review / "reviewed_zones_top_10.gpkg", layer="reviewed_zones")
    lookup = pd.read_csv(GEOLOGY_FEATURES_DIR / "geol_unit_lookup.csv")
    host_units = set(lookup.loc[lookup["is_vms_host_group"] == 1, "geologic_unit"])
    if not host_units:
        raise ValueError("Geological unit lookup has no VMS host groups.")
    summary, flags, membership = compare_thresholds(
        zones, AREA_THRESHOLDS, DISTANCE_THRESHOLDS_KM, host_units
    )
    zones = zones.merge(flags, on="zone_id", validate="one_to_one")
    frame = pd.read_parquet(DATASET_DIR / "labelled_feature_matrix.parquet")
    known_xy = frame.loc[frame["label"] == 1, ["x", "y"]].to_numpy(dtype=float)
    if not len(known_xy) or not np.isfinite(known_xy).all():
        raise ValueError("Expected finite known deposit coordinates.")
    with rasterio.open(STUDY_MASK_100M) as src:
        study = src.read(1) == 1
        bounds = src.bounds
        if zones.crs != src.crs:
            raise ValueError("Target zones do not match the study CRS.")

    out.mkdir(parents=True, exist_ok=True)
    summary.to_csv(out / "scenario_summary.csv", index=False)
    membership.to_csv(out / "scenario_membership.csv", index=False)
    zones.to_file(out / "zones_with_scenario_flags.gpkg", layer="zones", driver="GPKG")
    zones.drop(columns="geometry").to_csv(out / "zones_with_scenario_flags.csv", index=False)
    fig, axes = plt.subplots(len(AREA_THRESHOLDS), len(DISTANCE_THRESHOLDS_KM),
                             figsize=(13, 12), constrained_layout=True)
    background = np.ma.masked_where(~study, np.ones(study.shape))
    for i, area in enumerate(AREA_THRESHOLDS):
        for j, distance in enumerate(DISTANCE_THRESHOLDS_KM):
            ax = axes[i, j]
            name = scenario_name(area, distance)
            chosen = zones.loc[zones[name] == 1]
            ax.imshow(background, extent=(bounds.left, bounds.right, bounds.bottom, bounds.top),
                      origin="upper", cmap="Greys", vmin=0, vmax=8, interpolation="nearest")
            if len(chosen):
                chosen.boundary.plot(ax=ax, color="#b2182b", linewidth=1.0)
            ax.scatter(known_xy[:, 0], known_xy[:, 1], s=10, marker="*", color="black")
            ax.set_title(f"Area ≥ {area:g} km²; distance ≥ {distance:g} km\n{len(chosen)} zones")
            ax.ticklabel_format(useOffset=False, style="plain")
            ax.xaxis.set_major_locator(MaxNLocator(nbins=3))
            ax.yaxis.set_major_locator(MaxNLocator(nbins=4))
            ax.tick_params(axis="x", labelsize=7, labelrotation=20)
            ax.tick_params(axis="y", labelsize=7)
            if i == len(AREA_THRESHOLDS) - 1:
                ax.set_xlabel("Easting (m)")
            if j == 0:
                ax.set_ylabel("Northing (m)")
    fig.suptitle("Top-10% shared zones: threshold sensitivity\nStars are known training deposits; no independent validation")
    fig.savefig(out / "scenario_maps.png", dpi=180)
    plt.close(fig)
    metadata = {
        "description": "Sensitivity of the existing top-10% shared zones to area and distance cutoffs.",
        "area_thresholds_km2": AREA_THRESHOLDS,
        "distance_thresholds_km": DISTANCE_THRESHOLDS_KM,
        "distance_definition": "Minimum Euclidean distance from the zone polygon to any known training VMS location.",
        "filter_rule": "A zone is selected if its whole-zone area and minimum distance both meet or exceed the thresholds.",
        "flags": {row["scenario"]: {"min_area_km2": row["min_area_km2"],
                                    "min_distance_km": row["min_distance_km"]} for row in summary.to_dict("records")},
        "limitations": "Cutoffs are user-selected, not validated; geology and known deposits were inputs to the models.",
        "zero_scenarios": "Scenarios with zero selected zones remain in the summary and have no membership rows.",
    }
    (out / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(summary.to_string(index=False))
    print(f"\nSaved shortlist threshold sensitivity to {out}")


if __name__ == "__main__":
    main()
