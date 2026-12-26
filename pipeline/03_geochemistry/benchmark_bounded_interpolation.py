"""Compare bounded IDW variants at held-out till-station locations."""

from __future__ import annotations

from pathlib import Path
import sys

import geopandas as gpd
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from sklearn.cluster import KMeans
from sklearn.model_selection import KFold

from build_till_geochem_features import idw_interpolate_to_grid

PIPELINE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PIPELINE_DIR))

from config import RANDOM_STATE, ROOT, TARGET_CRS, TILL_GEOCHEM_GPKG, TILL_GEOCHEM_LAYER


ELEMENTS = ("as_ppm", "cu_ppm", "mo_ppm", "pb_ppm", "zn_ppm")
MAX_DISTANCE_M = 5000.0
METHODS = (
    ("idw_p2_k12", 2.0, 12, None),
    ("idw_p1_k12", 1.0, 12, None),
    ("idw_p3_k12", 3.0, 12, None),
    ("idw_p2_k6", 2.0, 6, None),
    ("idw_p2_k20", 2.0, 20, None),
    ("aniso_75_p2_k12", 2.0, 12, 75.0),
    ("aniso_90_p2_k12", 2.0, 12, 90.0),
)


def interpolate_anisotropic(
    train_xy: np.ndarray,
    train_values: np.ndarray,
    test_xy: np.ndarray,
    azimuth_deg: float,
    max_distance_m: float,
    k: int = 12,
) -> np.ndarray:
    """Choose nearest anisotropic neighbours within a Euclidean radius."""
    angle = np.deg2rad(azimuth_deg)
    rotation = np.array([[np.sin(angle), np.cos(angle)], [-np.cos(angle), np.sin(angle)]])
    predictions = np.full(len(test_xy), np.nan)
    neighbourhoods = cKDTree(train_xy).query_ball_point(test_xy, r=max_distance_m)
    for i, indices in enumerate(neighbourhoods):
        if not indices:
            continue
        indices = np.asarray(indices)
        delta = (train_xy[indices] - test_xy[i]) @ rotation.T
        delta[:, 1] *= 2.0
        distances = np.linalg.norm(delta, axis=1)
        selected = np.argsort(distances)[:k]
        distances, indices = distances[selected], indices[selected]
        if distances[0] == 0:
            predictions[i] = train_values[indices[0]]
        else:
            weights = distances ** -2
            predictions[i] = np.dot(weights, train_values[indices]) / weights.sum()
    return predictions


def scores(observed: np.ndarray, predicted: np.ndarray) -> dict[str, float | int]:
    covered = np.isfinite(predicted)
    actual, estimate = observed[covered], predicted[covered]
    n = len(actual)
    if not n:
        return {"validation_n": len(observed), "predicted_n": 0, "coverage_pct": 0.0,
                "rmse": float("nan"), "mae": float("nan"), "r2": float("nan")}
    residual = actual - estimate
    denominator = np.square(actual - actual.mean()).sum()
    return {
        "validation_n": len(observed), "predicted_n": n,
        "coverage_pct": 100.0 * n / len(observed),
        "rmse": float(np.sqrt(np.mean(residual ** 2))),
        "mae": float(np.mean(np.abs(residual))),
        "r2": float(1 - np.square(residual).sum() / denominator) if n >= 2 and denominator > 0 else float("nan"),
    }


def main() -> None:
    stations = gpd.read_file(TILL_GEOCHEM_GPKG, layer=TILL_GEOCHEM_LAYER)
    if stations.crs is None or str(stations.crs) != TARGET_CRS:
        raise ValueError(f"Till stations must use {TARGET_CRS}.")
    xy = np.column_stack([stations.geometry.x, stations.geometry.y])
    if not np.isfinite(xy).all():
        raise ValueError("Till station coordinates must be finite.")
    random_folds = np.empty(len(stations), dtype=int)
    for fold, (_, test) in enumerate(KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE).split(xy)):
        random_folds[test] = fold
    spatial_folds = KMeans(n_clusters=5, random_state=RANDOM_STATE, n_init=20).fit_predict(xy)

    metrics, predictions = [], []
    for element in ELEMENTS:
        raw = stations[element].to_numpy(dtype=float)
        if np.isinf(raw).any():
            raise ValueError(f"Infinite till values in {element}.")
        observed = np.isfinite(raw)
        for scheme, folds in (("station_5fold", random_folds), ("spatial_block_5fold", spatial_folds)):
            for fold in sorted(np.unique(folds)):
                train = observed & (folds != fold)
                test = observed & (folds == fold)
                train_raw = raw[train]
                positive = train_raw[train_raw > 0]
                if not len(positive) or not test.any():
                    raise ValueError(f"Insufficient training or validation data for {element}, {scheme}, {fold}.")
                replacement = 0.5 * float(positive.min())
                train_log = np.log10(np.where(train_raw <= 0, replacement, train_raw))
                test_raw = raw[test]
                test_log = np.log10(np.where(test_raw <= 0, replacement, test_raw))
                train_xy, test_xy = xy[train], xy[test]
                station_ids = np.flatnonzero(test)
                for method, power, k, azimuth in METHODS:
                    if azimuth is None:
                        predicted, _ = idw_interpolate_to_grid(
                            train_xy, train_log, test_xy, k=k, power=power, max_distance=MAX_DISTANCE_M
                        )
                    else:
                        predicted = interpolate_anisotropic(
                            train_xy, train_log, test_xy, azimuth, MAX_DISTANCE_M, k
                        )
                    metrics.append({
                        "element": element, "cv_scheme": scheme, "fold": fold, "method": method,
                        "train_n": len(train_raw), "train_zero_replacement": replacement,
                        **scores(test_log, predicted),
                    })
                    for station, actual, estimate in zip(station_ids, test_log, predicted):
                        predictions.append({
                            "element": element, "cv_scheme": scheme, "fold": fold, "method": method,
                            "station_index": station, "observed_log10": actual,
                            "predicted_log10": estimate,
                        })

    result = pd.DataFrame(metrics)
    summary = result.groupby(["cv_scheme", "method"], as_index=False).agg(
        mean_fold_element_rmse=("rmse", "mean"),
        mean_fold_element_mae=("mae", "mean"),
        mean_fold_element_r2=("r2", "mean"),
        mean_fold_element_coverage_pct=("coverage_pct", "mean"),
        fold_element_cases=("rmse", "count"),
    )
    out = ROOT / "outputs" / "bounded_interpolation_benchmark"
    out.mkdir(parents=True, exist_ok=True)
    result.to_csv(out / "fold_metrics.csv", index=False)
    summary.to_csv(out / "summary.csv", index=False)
    pd.DataFrame(predictions).to_csv(out / "station_predictions.csv", index=False)
    print(summary.round(4).to_string(index=False))
    print(f"\nSaved bounded interpolation comparison to {out}")


if __name__ == "__main__":
    main()
