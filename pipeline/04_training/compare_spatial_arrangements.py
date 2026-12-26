"""Compare existing and class-constrained, cluster-preserving spatial folds."""

from __future__ import annotations

from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import lil_matrix
from scipy.spatial import cKDTree
from shapely.geometry import MultiPoint, Point
from sklearn.cluster import KMeans

PIPELINE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PIPELINE_DIR))
from config import DATASET_DIR, RANDOM_STATE, ROOT, SPATIAL_CV_BUFFER_M
from spatial_cv import assign_cluster_grouped_spatial_folds, spatial_fold_diagnostics


def constrained_folds(
    coords: np.ndarray,
    labels: np.ndarray,
    components: np.ndarray,
    n_folds: int,
    min_positive: int,
    min_negative: int,
    anchor_seed: int = RANDOM_STATE,
    anchor_starts: int = 20,
) -> np.ndarray:
    """Assign intact components to fixed spatial anchors with minimum class counts."""
    data = pd.DataFrame({
        "component": components, "x": coords[:, 0], "y": coords[:, 1], "label": labels,
    })
    grouped = data.groupby("component", sort=True)
    centers = grouped[["x", "y"]].mean().to_numpy()
    sizes = grouped.size().to_numpy()
    positives = grouped["label"].sum().to_numpy()
    negatives = sizes - positives
    if len(centers) < n_folds:
        raise ValueError("There are fewer spatial components than folds.")
    km = KMeans(n_clusters=n_folds, n_init=anchor_starts, random_state=anchor_seed)
    km.fit(centers, sample_weight=sizes)
    anchors = km.cluster_centers_
    order = np.lexsort((anchors[:, 1], anchors[:, 0]))
    anchors = anchors[order]
    cost = (sizes[:, None] * ((centers[:, None, :] - anchors[None, :, :]) ** 2).sum(axis=2)
            / 1_000_000.0).ravel()

    n = len(centers)
    matrix = lil_matrix((n + 2 * n_folds, n * n_folds), dtype=float)
    lower = np.zeros(n + 2 * n_folds)
    upper = np.full(n + 2 * n_folds, np.inf)
    for i in range(n):
        matrix[i, i * n_folds:(i + 1) * n_folds] = 1
        lower[i] = upper[i] = 1
    for fold in range(n_folds):
        matrix[n + fold, fold::n_folds] = positives
        matrix[n + n_folds + fold, fold::n_folds] = negatives
        lower[n + fold] = min_positive
        lower[n + n_folds + fold] = min_negative
    result = milp(
        c=cost, integrality=np.ones(n * n_folds),
        bounds=Bounds(0, 1),
        constraints=LinearConstraint(matrix.tocsc(), lower, upper),
    )
    if not result.success:
        raise RuntimeError(f"Spatial cluster assignment failed: {result.message}")
    assignment = result.x.reshape(n, n_folds).argmax(axis=1)
    return data["component"].map(dict(zip(grouped.size().index, assignment))).to_numpy()


def spatial_sum_squared_distance(coords: np.ndarray, folds: np.ndarray) -> float:
    return sum(
        float(np.square(coords[folds == fold] - coords[folds == fold].mean(axis=0)).sum())
        for fold in np.unique(folds)
    )


def compact_candidate(coords: np.ndarray, labels: np.ndarray, components: np.ndarray,
                      n_folds: int, min_positive: int) -> np.ndarray:
    candidates = [constrained_folds(coords, labels, components, n_folds, min_positive, 5)]
    for seed in range(RANDOM_STATE, RANDOM_STATE + 12):
        candidates.append(constrained_folds(coords, labels, components, n_folds, min_positive, 5,
                                            anchor_seed=seed, anchor_starts=1))
    return min(candidates, key=lambda candidate: spatial_sum_squared_distance(coords, candidate))


def characterize(coords: np.ndarray, labels: np.ndarray, components: np.ndarray,
                 folds: np.ndarray, scenario: str) -> pd.DataFrame:
    df = pd.DataFrame({"component": components, "fold": folds})
    if df.groupby("component")["fold"].nunique().max() != 1:
        raise ValueError(f"{scenario} splits a 5 km component.")
    diagnostics = spatial_fold_diagnostics(coords, labels, folds, SPATIAL_CV_BUFFER_M)
    diagnostics.insert(0, "scenario", scenario)
    for i, record in diagnostics.iterrows():
        fold = record["spatial_fold"]
        val = folds == fold
        pts = coords[val]
        train = coords[~val]
        min_dist = cKDTree(pts).query(train)[0].min()
        if min_dist <= SPATIAL_CV_BUFFER_M:
            raise ValueError(f"{scenario} has folds within the 5 km separation distance.")
        hull = MultiPoint(pts).convex_hull
        center = pts.mean(axis=0)
        diagnostics.loc[i, "val_component_count"] = len(np.unique(components[val]))
        diagnostics.loc[i, "val_positive_component_count"] = len(np.unique(components[val & (labels == 1)]))
        diagnostics.loc[i, "mean_distance_to_centroid_km"] = np.linalg.norm(pts - center, axis=1).mean() / 1000
        diagnostics.loc[i, "max_distance_to_centroid_km"] = np.linalg.norm(pts - center, axis=1).max() / 1000
        diagnostics.loc[i, "other_fold_points_inside_hull"] = sum(hull.covers(Point(p)) for p in train)
    return diagnostics


def main() -> None:
    frame = pd.read_parquet(DATASET_DIR / "labelled_feature_matrix.parquet")
    coords = frame[["x", "y"]].to_numpy(dtype=float)
    labels = frame["label"].to_numpy()
    existing = frame["spatial_fold"].to_numpy()
    components = frame["spatial_cluster_5km"].to_numpy()
    if (frame["point_id"].duplicated().any() or set(labels) != {0, 1}
            or pd.isna(existing).any() or not np.isfinite(coords).all()):
        raise ValueError("Expected unique points, binary labels, finite coordinates, and valid folds.")
    _, recomputed = assign_cluster_grouped_spatial_folds(
        coords, link_distance_m=SPATIAL_CV_BUFFER_M, n_folds=5, random_state=RANDOM_STATE
    )
    if not np.array_equal(components[:, None] == components[None, :],
                          recomputed[:, None] == recomputed[None, :]):
        raise ValueError("Stored components do not match the current 5 km spatial components.")

    arrangements = {
        "existing_5": existing,
        "candidate_5": compact_candidate(coords, labels, components, 5, 6),
        "candidate_4": compact_candidate(coords, labels, components, 4, 9),
    }
    results = pd.concat([
        characterize(coords, labels, components, assignment, name)
        for name, assignment in arrangements.items()
    ], ignore_index=True)
    assignments = frame[["point_id", "label", "x", "y", "spatial_cluster_5km"]].copy()
    for name, assignment in arrangements.items():
        assignments[name] = assignment

    out = ROOT / "outputs" / "spatial_fold_comparison"
    out.mkdir(parents=True, exist_ok=True)
    results.to_csv(out / "fold_diagnostics.csv", index=False)
    assignments.to_csv(out / "fold_assignments.csv", index=False)

    fig, axes = plt.subplots(1, 3, figsize=(15, 5), sharex=True, sharey=True, constrained_layout=True)
    for ax, (name, assignment) in zip(axes, arrangements.items()):
        for label, marker, title in ((0, "o", "Negative"), (1, "^", "Positive")):
            mask = labels == label
            ax.scatter(coords[mask, 0] / 1000, coords[mask, 1] / 1000,
                       c=assignment[mask], cmap="tab10", vmin=0, vmax=9,
                       marker=marker, s=35, edgecolors="black", linewidths=0.3, label=title)
        ax.set_title(name)
        ax.set_xlabel("Easting (km, EPSG:2953)")
        ax.set_aspect("equal")
    axes[0].set_ylabel("Northing (km, EPSG:2953)")
    axes[0].legend(loc="best")
    fig.suptitle("Fold assignments: colours denote folds, not comparable across panels")
    fig.savefig(out / "fold_assignments.png", dpi=160)
    plt.close(fig)
    print(results[["scenario", "spatial_fold", "val_pos", "val_neg", "train_pos", "train_neg",
                   "min_train_val_dist_m", "mean_distance_to_centroid_km",
                   "other_fold_points_inside_hull"]].round(2).to_string(index=False))
    print(f"\nSaved fold comparison to {out}")


if __name__ == "__main__":
    main()
