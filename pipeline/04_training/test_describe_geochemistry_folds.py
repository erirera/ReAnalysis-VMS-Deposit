import numpy as np
import pytest

from describe_geochemistry_folds import describe_values


def test_distribution_compares_observed_values_and_preserves_missing():
    result = describe_values(np.array([0.0, 1.0, 5.0, np.nan]), np.array([0.0, 2.0, 4.0]))
    assert result["total_n"] == 4
    assert result["valid_n"] == 3
    assert result["missing_n"] == 1
    assert result["median"] == 1
    assert result["below_train_p05_n"] == 1
    assert result["above_train_p95_n"] == 1


def test_distribution_rejects_insufficient_training_reference():
    with pytest.raises(ValueError, match="two observed training values"):
        describe_values(np.array([1.0]), np.array([np.nan, 2.0]))
