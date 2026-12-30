import numpy as np
import pandas as pd
import pytest
from sklearn.impute import SimpleImputer
from sklearn.covariance import LedoitWolf
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.metrics.pairwise import cosine_similarity

from compare_negative_strategies import (
    combine_negative_sources, dissimilar_candidates, easting_quantile_folds, eligible_cells, geological_coverage,
    mahalanobis_candidates, sample_candidates,
)
from negative_label_sensitivity import make_model


def test_easting_quantile_folds_are_ordered_and_group_tied_eastings():
    eastings = np.array([4., 1., 3., 2., 2., 5., 6., 7., 8., 9.])
    folds, boundaries = easting_quantile_folds(eastings, n_folds=5)
    np.testing.assert_array_equal(folds, np.searchsorted(boundaries, eastings, side="left"))
    assert set(folds) == set(range(5))
    assert folds[3] == folds[4]
    assert np.all(np.diff(folds[np.argsort(eastings)]) >= 0)
    np.testing.assert_array_equal(
        np.searchsorted(boundaries, boundaries, side="left"), np.arange(4)
    )


def test_easting_quantiles_reject_nonfinite_and_unsplittable_inputs():
    with pytest.raises(ValueError, match="finite easting"):
        easting_quantile_folds(np.array([1., 2., np.nan, 4., 5.]))
    with pytest.raises(ValueError, match="without splitting ties"):
        easting_quantile_folds(np.ones(10))


def test_dissimilarity_uses_mean_cosine_after_training_region_preprocessing():
    grid = np.array([[0, 2], [1, 1], [2, 0], [0.5, np.nan], [100, 100]], dtype=float)
    eligible = np.array([True, True, True, True, False])
    deposits = np.array([[2, 0], [1, 1]], dtype=float)
    candidates, scores, info = dissimilar_candidates(grid, eligible, deposits, quantile=0.5)

    imputer = SimpleImputer(strategy="median").fit(grid[eligible])
    scaler = MinMaxScaler().fit(imputer.transform(grid[eligible]))
    expected = cosine_similarity(
        scaler.transform(imputer.transform(grid[eligible])),
        scaler.transform(imputer.transform(deposits)),
    ).mean(axis=1)
    np.testing.assert_allclose(scores[eligible], expected)
    assert np.isnan(scores[4])
    np.testing.assert_array_equal(candidates, np.flatnonzero(expected <= np.quantile(expected, 0.5)))
    assert info["candidate_cells"] == len(candidates)
    assert info["eligible_missing_any_pct"] == 25
    assert info["candidate_missing_any_pct"] == 100 * np.isnan(grid[candidates]).any(axis=1).mean()


def test_zero_cosine_vectors_and_missing_predictors_are_handled_explicitly():
    grid = np.array([[0., 0.], [1., 1.], [0.5, 0.5]])
    candidates, scores, info = dissimilar_candidates(grid, np.ones(3, dtype=bool), grid[1:2])
    assert info["zero_vector_cells"] == 1
    assert np.isnan(scores[0])
    assert 0 not in candidates
    with pytest.raises(ValueError, match="training deposit"):
        dissimilar_candidates(grid, np.ones(3, dtype=bool), grid[0:1])
    with pytest.raises(ValueError, match="no observed values"):
        dissimilar_candidates(np.full((3, 2), np.nan), np.ones(3, dtype=bool), grid[1:2])


def test_buffer_excludes_validation_neighbours_and_all_labelled_cells():
    coords = np.array([[0., 0.], [3., 4.], [5.1, 0.], [10., 0.]])
    eligible, distances = eligible_cells(coords, np.array([2]), np.array([[0., 0.]]), 5.)
    np.testing.assert_array_equal(eligible, [False, False, False, True])
    assert distances[1] == 5.
    full, _ = eligible_cells(coords, np.array([2]), np.empty((0, 2)), 5.)
    np.testing.assert_array_equal(full, [True, True, False, True])


def test_sampling_is_reproducible_unique_and_rejects_insufficient_candidates():
    candidates = np.arange(30)
    chosen = sample_candidates(candidates, 10, 42)
    np.testing.assert_array_equal(chosen, sample_candidates(candidates, 10, 42))
    assert len(np.unique(chosen)) == 10
    assert np.isin(chosen, candidates).all()
    with pytest.raises(ValueError, match="enough unique"):
        sample_candidates(candidates, 31, 42)


def test_mahalanobis_uses_complete_training_deposits_and_grid_candidates():
    grid = np.array([[0, 0], [1, 0], [0, 1], [1, 1], [4, 3], [np.nan, 2], [100, 100]], dtype=float)
    eligible = np.array([True, True, True, True, True, True, False])
    deposits = np.array([[0.1, 0.1], [0.8, 0.2], [0.2, 0.8], [np.nan, 50]])
    candidates, distances, info = mahalanobis_candidates(grid, eligible, deposits, quantile=0.8)
    valid = np.array([0, 1, 2, 3, 4])
    scaler = StandardScaler().fit(grid[valid])
    scaled = scaler.transform(grid[valid])
    covariance = LedoitWolf().fit(scaler.transform(deposits[:3]))
    delta = scaled - covariance.location_
    expected = np.sqrt(np.einsum("ij,jk,ik->i", delta, np.linalg.inv(covariance.covariance_), delta))
    np.testing.assert_allclose(distances[valid], expected)
    assert np.isnan(distances[5:]).all()
    np.testing.assert_array_equal(candidates, valid[expected >= np.quantile(expected, 0.8)])
    assert info["training_deposits"] == 4
    assert info["complete_training_deposits"] == 3
    assert info["complete_eligible_cells"] == 5


def test_mahalanobis_rejects_missing_or_degenerate_reference_data():
    grid = np.array([[0., 0.], [1., 1.], [2., np.nan]])
    with pytest.raises(ValueError, match="at least two complete"):
        mahalanobis_candidates(grid, np.ones(3, dtype=bool), np.array([[1., 1.], [np.nan, 2.]]))
    with pytest.raises(ValueError, match="not positive definite"):
        mahalanobis_candidates(grid, np.ones(3, dtype=bool), np.array([[1., 1.], [1., 1.]]))


def test_geology_coverage_reports_complete_and_selected_cells():
    codes = np.array([1, 1, 2, 2, 0])
    complete = np.array([True, False, True, True, False])
    eligible = np.array([True, True, True, False, True])
    lookup = pd.DataFrame({"unit_id": [1, 2], "geologic_unit": ["A", "B"]})
    result = geological_coverage(codes, complete, eligible, np.array([0, 2]), lookup).set_index("unit_id")
    assert result.loc[1, "complete_pct"] == 50
    assert result.loc[2, "eligible_complete_cells"] == 1
    assert result["selected_cells"].sum() == 2
    with pytest.raises(ValueError, match="Invalid geology"):
        geological_coverage(codes, complete, eligible, np.array([1]), lookup)


def test_combination_preserves_reviewed_labels_and_adds_complete_negatives():
    reviewed = np.array([[1., np.nan], [2., 3.], [4., 5.]])
    labels = np.array([1, 0, 0])
    generated = np.array([[6., 7.], [8., 9.]])
    combined, combined_labels = combine_negative_sources(reviewed, labels, generated)
    np.testing.assert_array_equal(combined[:3], reviewed)
    np.testing.assert_array_equal(combined[3:], generated)
    np.testing.assert_array_equal(combined_labels, [1, 0, 0, 0, 0])
    model = make_model("xgboost", 42, int((combined_labels == 0).sum()), int((combined_labels == 1).sum()))
    assert model[-1].scale_pos_weight == 4
    with pytest.raises(ValueError, match="complete generated"):
        combine_negative_sources(reviewed, labels, np.array([[1., np.nan]]))
