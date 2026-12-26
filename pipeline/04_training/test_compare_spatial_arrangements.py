import numpy as np
import pytest

from compare_spatial_arrangements import characterize, constrained_folds


def test_assignment_preserves_clusters_and_minimum_class_counts():
    coords = np.array([[0, 0], [1, 0], [10, 0], [11, 0],
                       [100, 0], [101, 0], [110, 0], [111, 0]], dtype=float) * 1000
    labels = np.tile([0, 1], 4)
    components = np.repeat(np.arange(4), 2)
    folds = constrained_folds(coords, labels, components, 2, 2, 2)
    for component in np.unique(components):
        assert len(np.unique(folds[components == component])) == 1
    for fold in range(2):
        assert (labels[folds == fold] == 1).sum() >= 2
        assert (labels[folds == fold] == 0).sum() >= 2
    assert len(characterize(coords, labels, components, folds, "test")) == 2


def test_infeasible_minimum_is_reported():
    coords = np.array([[0, 0], [10000, 0], [20000, 0], [30000, 0]], dtype=float)
    with pytest.raises(RuntimeError, match="assignment failed"):
        constrained_folds(coords, np.array([0, 1, 0, 1]), np.arange(4), 2, 2, 1)
