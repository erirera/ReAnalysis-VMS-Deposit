"""Export per-model ranked target polygons as multilayer GeoPackages."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import rasterio
from rasterio.transform import rowcol
from scipy.stats import rankdata

from identify_shared_targets import PERCENTAGES, agreement_map, zone_features

PIPELINE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PIPELINE_DIR))
from config import DATASET_DIR, ROOT, STUDY_MASK_100M


def model_zones(
    classes, model_flag, transform, crs, rf, xgb, rf_rank, xgb_rank, known_xy, percentage, cutoff
):
    if model_flag not in (1, 2) or not np.isfinite(cutoff):
        raise ValueError("Expected a model flag of 1 or 2 and a finite cutoff.")
    selected = (classes == model_flag) | (classes == 3)
    if not selected.any():
        raise ValueError(f"No selected cells for model flag {model_flag} at {percentage}%.")
    target_classes = np.where(selected, 3, 0).astype(np.uint8)
    result = zone_features(
        target_classes, transform, crs, rf, xgb, rf_rank, xgb_rank, known_xy, percentage
    )
    result.insert(1, "model", "RF" if model_flag == 1 else "XGBoost")
    result.insert(3, "score_cutoff", cutoff)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenario", choices=("1", "3"), help="Export targets for the fixed-model scenario maps.")
    parser.add_argument("--model-dir", type=Path, help="Read RF and XGBoost score rasters from this directory.")
    parser.add_argument("--output-dir", type=Path, help="Write target GeoPackages to this directory.")
    args = parser.parse_args()
    if args.scenario and args.model_dir:
        raise ValueError("--scenario cannot be combined with --model-dir.")
    if args.model_dir:
        model_dir = args.model_dir.resolve()
        out = (args.output_dir.resolve() if args.output_dir else model_dir / "targets")
        metadata = None
    elif args.scenario:
        model_dir = ROOT / "outputs" / "scenario1_scenario3_fixed_maps_core11"
        out = model_dir / f"scenario{args.scenario}_targets"
        metadata = json.loads((model_dir / "metadata.json").read_text(encoding="utf-8"))
    else:
        model_dir = ROOT / "outputs" / "preliminary_prospectivity_maps_core11"
        out = args.output_dir.resolve() if args.output_dir else ROOT / "outputs" / "core11_model_targets"
        metadata = json.loads((model_dir / "metadata.json").read_text(encoding="utf-8"))
    if args.scenario and metadata is not None:
        if (metadata.get("description") != "Exploratory full-data fixed-model maps for Scenarios 1 and 3"
                or len(metadata.get("features", [])) != 45):
            raise ValueError("Expected the fixed-model Scenario 1 and 3 core-feature maps.")
    elif not args.model_dir and metadata.get("geochemistry_selection") != "core11":
        raise ValueError("Expected the saved core-feature models.")
    with rasterio.open(STUDY_MASK_100M) as src:
        study = src.read(1) == 1
        reference = src.profile.copy()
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
            if args.model_dir and src.tags().get("model") not in (None, name):
                raise ValueError(f"Score raster has incorrect model metadata: {filename}")
            data = src.read(1)
            if np.any(data[~study] != src.nodata) or np.any(data[study] == src.nodata):
                raise ValueError(f"Score raster has an unexpected mask: {name}")
            grids.append(data)
    rf, xgb = grids
    frame = pd.read_parquet(DATASET_DIR / "labelled_feature_matrix.parquet")
    known_xy = frame.loc[frame["label"] == 1, ["x", "y"]].to_numpy(dtype=float)
    if len(known_xy) == 0 or not np.isfinite(known_xy).all():
        raise ValueError("Expected finite known deposit coordinates.")
    rows, cols = rowcol(reference["transform"], known_xy[:, 0], known_xy[:, 1])
    rows, cols = np.asarray(rows), np.asarray(cols)
    if ((rows < 0) | (rows >= study.shape[0]) | (cols < 0) | (cols >= study.shape[1])).any():
        raise ValueError("A known deposit lies outside the raster grid.")
    if not study[rows, cols].all():
        raise ValueError("A known deposit lies outside the study area.")
    ranks = []
    for scores in grids:
        rank = np.full(study.shape, np.nan, dtype=float)
        rank[study] = 100 * rankdata(scores[study], method="average") / study.sum()
        ranks.append(rank)

    paths = {1: out / "RF_targets.gpkg", 2: out / "XGBoost_targets.gpkg"}
    output_files = list(paths.values())
    write_metadata = args.scenario is not None or args.model_dir is not None
    if write_metadata:
        output_files.extend((out / "summary.csv", out / "metadata.json"))
    existing = [str(path) for path in output_files if path.exists()]
    if existing:
        raise FileExistsError(f"Move existing output files before exporting: {existing}")
    out.mkdir(parents=True, exist_ok=True)
    summaries = []
    for percentage in PERCENTAGES:
        classes, rf_cutoff, xgb_cutoff = agreement_map(rf, xgb, study, percentage)
        for flag, cutoff in ((1, rf_cutoff), (2, xgb_cutoff)):
            zones = model_zones(
                classes, flag, reference["transform"], reference["crs"], rf, xgb,
                ranks[0], ranks[1], known_xy, percentage, cutoff,
            )
            zones.to_file(paths[flag], layer=f"top_{percentage}", driver="GPKG", index=False)
            summaries.append({
                "model": "RF" if flag == 1 else "XGBoost", "top_percent": percentage,
                "score_cutoff": cutoff, "zone_count": len(zones),
                "cell_count": int(zones.cell_count.sum()), "area_km2": float(zones.area_km2.sum()),
            })
            print(
                f"{paths[flag].name} top_{percentage}: {len(zones)} zones, "
                f"{int(zones.cell_count.sum())} cells, {zones.area_km2.sum():.2f} km2",
                flush=True,
            )
    if write_metadata:
        pd.DataFrame(summaries).to_csv(out / "summary.csv", index=False)
        details = {
            "scenario": f"scenario{args.scenario}" if args.scenario else None,
            "source_maps": str(model_dir.relative_to(ROOT)),
            "models": (
                "Fixed untuned full-data RF and XGBoost."
                if args.scenario else
                "RF and XGBoost full-data models loaded from the requested model directory."
            ),
            "selection": "Per-model full-study score quantiles at top 10%, 20%, and 30%; ties included.",
            "zones": "Four-neighbour connected components, including model-only and shared cells; no area or distance filter.",
            "known_vms_count": "Training deposits in zone cells, not independently held-out discoveries.",
            "limitations": "Exploratory relative uncalibrated scores; not independent validation or confirmed deposits.",
        }
        (out / "metadata.json").write_text(json.dumps(details, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved model target GeoPackages to {out}")


if __name__ == "__main__":
    main()
