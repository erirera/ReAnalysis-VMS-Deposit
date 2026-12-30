"""Screen areas ranked highly by both preliminary core-geochemistry models."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import geopandas as gpd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd
import rasterio
from rasterio.features import shapes
from rasterio.transform import rowcol
from scipy import ndimage
from scipy.stats import rankdata
import shapely

PIPELINE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PIPELINE_DIR))
from config import DATASET_DIR, ROOT, STUDY_MASK_100M

PERCENTAGES = (10, 20, 30)


def agreement_map(
    rf: np.ndarray, xgb: np.ndarray, study: np.ndarray, percentage: int,
) -> tuple[np.ndarray, float, float]:
    if rf.shape != study.shape or xgb.shape != study.shape or not study.any():
        raise ValueError("Both scores must match a non-empty study mask.")
    if not 0 < percentage < 100:
        raise ValueError("Percentage must be between 0 and 100.")
    if not np.isfinite(rf[study]).all() or not np.isfinite(xgb[study]).all():
        raise ValueError("Study cells must have finite scores in both models.")
    if ((rf[study] < 0) | (rf[study] > 1) | (xgb[study] < 0) | (xgb[study] > 1)).any():
        raise ValueError("Model scores must be within [0, 1].")
    rf_cutoff = float(np.quantile(rf[study], 1 - percentage / 100))
    xgb_cutoff = float(np.quantile(xgb[study], 1 - percentage / 100))
    classes = np.full(study.shape, 255, dtype=np.uint8)
    classes[study] = ((rf[study] >= rf_cutoff).astype(np.uint8)
                      + 2 * (xgb[study] >= xgb_cutoff).astype(np.uint8))
    return classes, rf_cutoff, xgb_cutoff


def zone_features(
    classes: np.ndarray, transform, crs, rf: np.ndarray, xgb: np.ndarray,
    rf_rank: np.ndarray, xgb_rank: np.ndarray, known_xy: np.ndarray, percentage: int,
) -> gpd.GeoDataFrame:
    zones, count = ndimage.label(classes == 3, structure=ndimage.generate_binary_structure(2, 1))
    if count == 0:
        return gpd.GeoDataFrame(
            {name: pd.Series(dtype=dtype) for name, dtype in {
                "zone_id": "int64", "top_percent": "int64", "cell_count": "int64",
                "area_km2": "float64", "rf_mean_score": "float64", "xgb_mean_score": "float64",
                "rf_mean_percentile": "float64", "xgb_mean_percentile": "float64",
                "known_vms_count": "int64", "nearest_known_vms_m": "float64",
            }.items()}, geometry=gpd.GeoSeries([], crs=crs), crs=crs,
        )
    cells = np.bincount(zones.ravel(), minlength=count + 1)
    sums = {}
    for name, data in (("rf_mean_score", rf), ("xgb_mean_score", xgb),
                       ("rf_mean_percentile", rf_rank), ("xgb_mean_percentile", xgb_rank)):
        sums[name] = np.bincount(zones[classes == 3], weights=data[classes == 3], minlength=count + 1)
    rows, cols = rowcol(transform, known_xy[:, 0], known_xy[:, 1])
    rows, cols = np.asarray(rows), np.asarray(cols)
    if ((rows < 0) | (rows >= zones.shape[0]) | (cols < 0) | (cols >= zones.shape[1])).any():
        raise ValueError("A known deposit lies outside the raster grid.")
    known_counts = np.bincount(zones[rows, cols], minlength=count + 1)
    geometry_by_id = {}
    for geometry, value in shapes(zones.astype(np.int32), mask=zones > 0, transform=transform, connectivity=4):
        zone_id = int(value)
        if zone_id in geometry_by_id:
            raise ValueError(f"Zone {zone_id} has multiple polygon records.")
        geometry_by_id[zone_id] = shapely.make_valid(shapely.geometry.shape(geometry))
    if set(geometry_by_id) != set(range(1, count + 1)):
        raise ValueError("Polygonized zones do not match labelled raster components.")
    geometries = np.array([geometry_by_id[i] for i in range(1, count + 1)], dtype=object)
    cell_area = abs(transform.a * transform.e - transform.b * transform.d)
    if not np.allclose(shapely.area(geometries), cells[1:] * cell_area, rtol=0, atol=1e-5):
        raise ValueError("Polygon areas do not match their raster cell counts.")
    nearest = np.full(count, np.inf)
    for point in shapely.points(known_xy[:, 0], known_xy[:, 1]):
        nearest = np.minimum(nearest, shapely.distance(geometries, point))
    if not np.isfinite(nearest).all():
        raise ValueError("Could not calculate distances to known VMS locations.")
    data = {
        "zone_id": np.arange(1, count + 1), "top_percent": percentage, "cell_count": cells[1:],
        "area_km2": cells[1:] * cell_area / 1e6,
        **{name: values[1:] / cells[1:] for name, values in sums.items()},
        "known_vms_count": known_counts[1:], "nearest_known_vms_m": nearest,
    }
    return gpd.GeoDataFrame(data, geometry=geometries, crs=crs)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenario", choices=("1", "3"), help="Screen the fixed-model scenario maps.")
    args = parser.parse_args()
    model_dir = (ROOT / "outputs" / "scenario1_scenario3_fixed_maps_core11" if args.scenario else
                 ROOT / "outputs" / "preliminary_prospectivity_maps_core11")
    metadata = json.loads((model_dir / "metadata.json").read_text(encoding="utf-8"))
    if args.scenario:
        if metadata.get("description") != "Exploratory full-data fixed-model maps for Scenarios 1 and 3":
            raise ValueError("Input metadata does not identify the fixed-model scenario maps.")
    elif metadata.get("geochemistry_selection") != "core11":
        raise ValueError("Input model metadata does not identify the core-only models.")
    with rasterio.open(STUDY_MASK_100M) as src:
        study = src.read(1) == 1
        reference = src.profile.copy()
        bounds = src.bounds
    grids = []
    for name in ("random_forest", "xgboost"):
        filename = f"scenario{args.scenario}_{name}.tif" if args.scenario else f"{name}_score.tif"
        with rasterio.open(model_dir / filename) as src:
            if (src.count != 1 or src.shape != study.shape or src.crs != reference["crs"]
                    or src.transform != reference["transform"] or src.nodata is None):
                raise ValueError(f"Score raster does not match the study grid: {name}")
            if args.scenario and (
                src.tags().get("scenario") != f"scenario{args.scenario}" or src.tags().get("model") != name
            ):
                raise ValueError(f"Score raster has incorrect scenario or model metadata: {filename}")
            data = src.read(1)
            if np.any(data[~study] != src.nodata) or np.any(data[study] == src.nodata):
                raise ValueError(f"Score raster has an unexpected mask: {name}")
            grids.append(data)
    rf, xgb = grids
    frame = pd.read_parquet(DATASET_DIR / "labelled_feature_matrix.parquet")
    known_xy = frame.loc[frame["label"] == 1, ["x", "y"]].to_numpy(dtype=float)
    if len(known_xy) == 0 or not np.isfinite(known_xy).all():
        raise ValueError("Expected finite known deposit coordinates.")
    rr, cc = rowcol(reference["transform"], known_xy[:, 0], known_xy[:, 1])
    rr, cc = np.asarray(rr), np.asarray(cc)
    if ((rr < 0) | (rr >= study.shape[0]) | (cc < 0) | (cc >= study.shape[1])).any() or not study[rr, cc].all():
        raise ValueError("A known deposit lies outside the study area.")
    ranks = []
    for scores in (rf, xgb):
        rank = np.full(study.shape, np.nan, dtype=float)
        rank[study] = 100 * rankdata(scores[study], method="average") / study.sum()
        ranks.append(rank)

    out = (model_dir / f"scenario{args.scenario}_shared_targets" if args.scenario else
           ROOT / "outputs" / "core11_shared_target_screen")
    if args.scenario and out.exists():
        raise FileExistsError(f"Move the existing output directory before exporting: {out}")
    out.mkdir(parents=True, exist_ok=True)
    profile = reference.copy()
    profile.update(driver="GTiff", count=1, dtype="uint8", nodata=255, compress="deflate")
    fig, axes = plt.subplots(1, 3, figsize=(18, 7), constrained_layout=True)
    cmap = ListedColormap(["#dedede", "#3288bd", "#fdae61", "#762a83"])
    norm = BoundaryNorm([-0.5, 0.5, 1.5, 2.5, 3.5], cmap.N)
    summaries = []
    for ax, percentage in zip(axes, PERCENTAGES):
        classes, rf_cutoff, xgb_cutoff = agreement_map(rf, xgb, study, percentage)
        with rasterio.open(out / f"agreement_top_{percentage}.tif", "w", **profile) as dst:
            dst.write(classes, 1)
            dst.update_tags(
                classes="0 neither; 1 random forest only; 2 xgboost only; 3 both; 255 outside study",
                cutoff_rule="Per-model score quantile over study cells; ties included",
            )
        zones = zone_features(classes, reference["transform"], reference["crs"], rf, xgb,
                              ranks[0], ranks[1], known_xy, percentage)
        if len(zones):
            zones.to_file(out / f"shared_zones_top_{percentage}.gpkg", layer="shared_zones", driver="GPKG")
        else:
            raise ValueError(f"No shared zones at top {percentage}%; no polygon layer written.")
        zones.drop(columns="geometry").to_csv(out / f"shared_zones_top_{percentage}.csv", index=False)
        category_counts = np.bincount(classes[study], minlength=4)
        summaries.append({
            "top_percent": percentage, "study_cells": int(study.sum()),
            "rf_score_cutoff": rf_cutoff, "xgb_score_cutoff": xgb_cutoff,
            "rf_top_cells": int(category_counts[1] + category_counts[3]),
            "xgb_top_cells": int(category_counts[2] + category_counts[3]),
            "both_cells": int(category_counts[3]), "both_pct_study": 100 * category_counts[3] / study.sum(),
            "both_area_km2": float(zones["area_km2"].sum()), "zone_count": len(zones),
            "known_vms_in_shared_cells": int((classes[rr, cc] == 3).sum()),
        })
        ax.imshow(np.ma.masked_where(~study, classes), extent=(bounds.left, bounds.right, bounds.bottom, bounds.top),
                  origin="upper", cmap=cmap, norm=norm, interpolation="nearest")
        ax.scatter(known_xy[:, 0], known_xy[:, 1], s=13, marker="*", facecolors="white",
                   edgecolors="black", linewidths=0.4)
        ax.set_title(f"Top {percentage}% per model")
        ax.set_xlabel("Easting (m)")
        ax.set_ylabel("Northing (m)")
        ax.ticklabel_format(useOffset=False, style="plain")
        ax.xaxis.set_major_locator(MaxNLocator(nbins=3))
        ax.tick_params(axis="x", labelsize=8, labelrotation=20)
    fig.legend(handles=[
        Patch(color="#dedede", label="Neither"), Patch(color="#3288bd", label="Random Forest only"),
        Patch(color="#fdae61", label="XGBoost only"), Patch(color="#762a83", label="Both"),
    ], loc="lower center", ncol=4, title="Within each model's top area")
    title = f"Scenario {args.scenario}" if args.scenario else "Preliminary"
    fig.suptitle(f"{title} model agreement; stars are training deposits, not independent validation")
    fig.savefig(out / "shared_target_screen.png", dpi=180)
    plt.close(fig)
    pd.DataFrame(summaries).to_csv(out / "summary.csv", index=False)
    metadata = {
        "status": "exploratory screening, not confirmed deposits or independent validation",
        "source_models": str(model_dir.relative_to(ROOT)),
        "selection": "Per-model score quantiles over all study cells; threshold ties included.",
        "class_codes": {"0": "neither", "1": "random forest only", "2": "xgboost only", "3": "both", "255": "outside"},
        "zone_definition": "Four-neighbour connected components of shared cells; no area filtering or exclusions.",
        "known_vms_count": "Number of known deposit training points in cells of the zone.",
        "nearest_known_vms_m": "Minimum Euclidean distance from the zone polygon boundary or interior to a known deposit.",
        "mean_percentile": "Mean study-cell percentile rank per model, using average ranks for score ties.",
        "caveats": "Scores use full-survey geochemistry and training deposits; no independent external validation.",
    }
    if args.scenario:
        metadata["scenario"] = f"scenario{args.scenario}"
        metadata["models"] = "Fixed untuned full-data models; easting folds evaluate but do not define these maps."
    (out / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(pd.DataFrame(summaries).round(4).to_string(index=False))
    print(f"\nSaved preliminary shared-target screen to {out}")


if __name__ == "__main__":
    main()
