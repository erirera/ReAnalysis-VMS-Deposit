"""Feature-space representativity diagnostics for negative mineral labels."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import MinMaxScaler


def compute_cosine_dissimilarity(
    positive_features: pd.DataFrame,
    candidate_features: pd.DataFrame,
    feature_cols: list[str],
) -> np.ndarray:
    """Return mean cosine distance from each candidate to positive labels."""
    pos = positive_features[feature_cols]
    candidates = candidate_features[feature_cols]

    imputer = SimpleImputer(strategy="median")
    pos_imputed = imputer.fit_transform(pos)
    candidate_imputed = imputer.transform(candidates)

    scaler = MinMaxScaler()
    pos_scaled = scaler.fit_transform(pos_imputed)
    candidate_scaled = scaler.transform(candidate_imputed)

    similarities = cosine_similarity(candidate_scaled, pos_scaled)
    return np.clip(1.0 - similarities.mean(axis=1), 0.0, 2.0)


def assign_dissimilarity_strata(
    scores: np.ndarray,
    n_strata: int = 4,
) -> tuple[np.ndarray, np.ndarray]:
    """Assign equal-frequency strata and return labels plus cut points."""
    if len(scores) == 0:
        return np.array([], dtype=int), np.array([], dtype=float)
    if n_strata < 2:
        raise ValueError("n_strata must be at least 2")

    quantiles = np.linspace(0.0, 1.0, n_strata + 1)
    cut_points = np.quantile(scores, quantiles)
    cut_points[0] = -np.inf
    cut_points[-1] = np.inf
    strata = np.searchsorted(cut_points[1:-1], scores, side="right")
    return strata.astype(int), cut_points
