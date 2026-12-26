import numpy as np
import pytest

from compare_interpolation_models import aniso_75


def test_anisotropic_adapter_respects_radius_and_reweights_neighbours():
    stations = np.array([[1000.0, 0.0], [0.0, 1000.0], [6000.0, 0.0]])
    values = np.array([1.0, 3.0, 100.0])
    predictions = aniso_75(stations, values, np.array([[0.0, 0.0], [20000.0, 0.0]]), 12, 2.0, 5000.0)
    assert 1.0 < predictions[0] < 2.0
    assert np.isnan(predictions[1])
    with pytest.raises(ValueError, match="power 2"):
        aniso_75(stations, values, np.array([[0.0, 0.0]]), 12, 1.0, 5000.0)
