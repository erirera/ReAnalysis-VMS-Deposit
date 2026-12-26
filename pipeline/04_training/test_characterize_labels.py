import numpy as np
import pandas as pd
import pytest

from characterize_labels import distribution, summarize_geology


def test_geological_coverage_accounts_for_unmapped_cells_and_both_classes():
    lookup = pd.DataFrame({"unit_id": [1, 2], "geologic_unit": ["A", "B"]})
    result = summarize_geology(
        np.array([0, 1, 1, 2]),
        np.array([1, 2, 0]),
        np.array([1, 1, 0]),
        lookup,
        0.01,
    ).set_index("unit_id")
    assert result.loc[0, "study_cells"] == 1
    assert result.loc[1, "study_area_pct"] == 50
    assert result.loc[1, "positive_pct"] == 50
    assert result.loc[0, "negative_pct"] == 100
    assert result["area_km2"].sum() == pytest.approx(0.04)


def test_geological_coverage_rejects_unknown_units():
    lookup = pd.DataFrame({"unit_id": [1], "geologic_unit": ["A"]})
    with pytest.raises(ValueError, match="absent from the unit lookup"):
        summarize_geology(np.array([1, 2]), np.array([1, 1]), np.array([0, 1]), lookup, 0.01)


def test_distribution_preserves_missingness():
    result = distribution(np.array([1.0, np.nan, 3.0]), 3)
    assert result["valid_n"] == 2
    assert result["missing_n"] == 1
    assert result["median"] == 2
