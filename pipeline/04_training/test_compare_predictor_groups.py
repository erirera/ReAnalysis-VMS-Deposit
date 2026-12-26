import pytest

from compare_predictor_groups import predictor_groups


def test_predictor_groups_are_disjoint_and_integrated_preserves_order():
    names = ["gra_a", "geol_a", "geochem_a", "dist_faults_m", "mag_b", "fault_density_2km"]
    groups = predictor_groups(names)
    assert groups["geophysics"] == ["gra_a", "mag_b"]
    assert groups["geochemistry"] == ["geochem_a"]
    assert groups["geology"] == ["geol_a", "dist_faults_m", "fault_density_2km"]
    assert groups["geophysics_geochemistry"] == ["gra_a", "geochem_a", "mag_b"]
    assert groups["integrated"] == names


def test_unknown_feature_and_empty_group_are_rejected():
    with pytest.raises(ValueError, match="Unknown feature"):
        predictor_groups(["gra_a", "geochem_a", "geol_a", "unexpected"])
    with pytest.raises(ValueError, match="Each predictor group"):
        predictor_groups(["gra_a", "geochem_a"])
