"""Describe label coverage relative to the mapped study area and predictors."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import rasterio
from rasterio.transform import rowcol
from scipy.spatial import cKDTree

from build_dataset import FEATURE_RASTERS

PIPELINE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PIPELINE_DIR))

from config import DATASET_DIR, GEOLOGY_FEATURES_DIR, ROOT, STUDY_MASK_100M


def summarize_geology(
    area_codes: np.ndarray,
    point_codes: np.ndarray,
    labels: np.ndarray,
    lookup: pd.DataFrame,
    pixel_area_km2: float,
) -> pd.DataFrame:
    """Compare rasterized geological units using all study cells and label points."""
    ids = lookup["unit_id"].to_numpy()
    if 0 in ids or len(np.unique(ids)) != len(ids):
        raise ValueError("Geological unit IDs must be unique and nonzero.")
    observed = np.union1d(np.unique(area_codes), np.unique(point_codes))
    if not np.isin(observed, np.append(ids, 0)).all():
        raise ValueError("Geology raster contains IDs absent from the unit lookup.")

    units = [(0, "Unmapped (no raster value)")] + list(
        lookup[["unit_id", "geologic_unit"]].itertuples(index=False, name=None)
    )
    rows = []
    for code, name in units:
        row = {
            "unit_id": code,
            "geologic_unit": name,
            "study_cells": int(np.count_nonzero(area_codes == code)),
            "area_km2": float(np.count_nonzero(area_codes == code) * pixel_area_km2),
            "study_area_pct": float(100 * np.mean(area_codes == code)),
        }
        for label, group in [(1, "positive"), (0, "negative")]:
            mask = labels == label
            row[f"{group}_n"] = int(np.count_nonzero(point_codes[mask] == code))
            row[f"{group}_pct"] = float(100 * np.mean(point_codes[mask] == code))
        rows.append(row)
    return pd.DataFrame(rows)


def distribution(values: np.ndarray, total: int) -> dict[str, float | int]:
    """Summarize finite observations without filling missing values."""
    finite = values[np.isfinite(values)]
    result: dict[str, float | int] = {
        "total_n": total,
        "valid_n": len(finite),
        "missing_n": total - len(finite),
        "valid_pct": 100.0 * len(finite) / total,
    }
    if len(finite):
        quantiles = np.quantile(finite, [0.05, 0.25, 0.5, 0.75, 0.95])
    else:
        quantiles = np.full(5, np.nan)
    for name, value in zip(("p05", "p25", "median", "p75", "p95"), quantiles):
        result[name] = float(value)
    return result


def read_aligned(path: Path, reference: rasterio.DatasetReader) -> np.ma.MaskedArray:
    with rasterio.open(path) as src:
        if (src.crs, src.transform, src.width, src.height) != (
            reference.crs, reference.transform, reference.width, reference.height
        ):
            raise ValueError(f"Raster is not aligned with the study mask: {path}")
        return src.read(1, masked=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=ROOT / "outputs" / "label_diagnostics")
    args = parser.parse_args()

    frame = pd.read_parquet(DATASET_DIR / "labelled_feature_matrix.parquet")
    feature_names = pd.read_csv(DATASET_DIR / "feature_names.csv", header=None)[0].tolist()
    if feature_names != [name for name, _ in FEATURE_RASTERS]:
        raise ValueError("Training feature names do not match the dataset builder's raster list.")
    labels = frame["label"].to_numpy()
    if set(labels) != {0, 1} or not np.isfinite(frame[["x", "y"]].to_numpy()).all():
        raise ValueError("Expected finite coordinates and both binary label classes.")

    with rasterio.open(STUDY_MASK_100M) as reference:
        mask = reference.read(1) == 1
        if not mask.any():
            raise ValueError("Study mask has no study cells.")
        rows, cols = rowcol(reference.transform, frame["x"].to_numpy(), frame["y"].to_numpy())
        rows, cols = np.asarray(rows), np.asarray(cols)
        if ((rows < 0) | (rows >= reference.height) | (cols < 0) | (cols >= reference.width)).any():
            raise ValueError("A label lies outside the study grid.")
        if not mask[rows, cols].all():
            raise ValueError("A label lies outside the study mask.")

        geology = read_aligned(GEOLOGY_FEATURES_DIR / "geol_unit_id.tif", reference).filled(0)
        lookup = pd.read_csv(GEOLOGY_FEATURES_DIR / "geol_unit_lookup.csv")
        pixel_area_km2 = abs(reference.transform.a * reference.transform.e -
                             reference.transform.b * reference.transform.d) / 1e6
        geological_summary = summarize_geology(
            geology[mask], geology[rows, cols], labels, lookup, pixel_area_km2
        )

        feature_rows = []
        for name, path in FEATURE_RASTERS:
            grid = read_aligned(path, reference).astype(np.float64).filled(np.nan)
            samples = grid[rows, cols]
            if not np.allclose(samples, frame[name].to_numpy(), equal_nan=True):
                raise ValueError(f"Dataset values differ from the current raster for {name}.")
            for group, values, total in [
                ("study_area", grid[mask], int(mask.sum())),
                ("positive", samples[labels == 1], int((labels == 1).sum())),
                ("negative", samples[labels == 0], int((labels == 0).sum())),
            ]:
                feature_rows.append({"feature": name, "group": group, **distribution(values, total)})

    coords = frame[["x", "y"]].to_numpy()
    negative = frame.loc[labels == 0, ["point_id", "name", "rept_no", "spatial_fold"]].copy()
    negative["nearest_known_vms_m"] = cKDTree(coords[labels == 1]).query(coords[labels == 0])[0]
    folds = pd.crosstab(frame["spatial_fold"], frame["label"]).rename(
        columns={0: "negative_n", 1: "positive_n"}
    ).reset_index()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    geological_summary.to_csv(args.out_dir / "geological_coverage.csv", index=False)
    pd.DataFrame(feature_rows).to_csv(args.out_dir / "predictor_distributions.csv", index=False)
    negative.to_csv(args.out_dir / "negative_distance_to_known_vms.csv", index=False)
    folds.to_csv(args.out_dir / "fold_label_counts.csv", index=False)
    print(f"Saved descriptive label diagnostics to {args.out_dir}")
    print(f"Study cells: {int(mask.sum())}; positives: {(labels == 1).sum()}; negatives: {(labels == 0).sum()}")


if __name__ == "__main__":
    main()
