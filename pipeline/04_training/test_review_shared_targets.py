import numpy as np
import pandas as pd
import pytest

from review_shared_targets import describe_zone_cells, parent_zones


def test_zone_geology_coverage_and_structural_distances():
    zones = np.array([[1, 1, 0], [2, 2, 2]])
    units = np.array([[1, 255, 255], [2, 2, 1]])
    lookup = pd.DataFrame({
        "unit_id": [1, 2], "geologic_unit": ["Host", "Cover"],
        "is_vms_host_group": [1, 0], "is_cover_or_intrusive": [0, 1],
    })
    distances = {"fault": np.array([[0, 100, -9999], [200, 300, 400]])}
    stats, composition = describe_zone_cells(zones, units, lookup, distances)
    stats = stats.set_index("zone_id")
    assert stats.loc[1, "geology_coverage_pct"] == 50
    assert stats.loc[1, "vms_host_pct_mapped"] == 100
    assert stats.loc[2, "dominant_unit"] == "Cover"
    assert stats.loc[2, "vms_host_pct_mapped"] == pytest.approx(100 / 3)
    assert stats.loc[2, "fault_min"] == 200 and stats.loc[2, "fault_mean"] == 300
    assert composition.groupby("zone_id")["pct_zone"].sum().tolist() == [100, 100]
    distances["fault"][1, 1] = -9999
    with pytest.raises(ValueError, match="structural distances"):
        describe_zone_cells(zones, units, lookup, distances)


def test_nested_zone_parent_must_be_unique_and_cover_child():
    child = np.array([[1, 1, 0], [0, 2, 0]])
    parent = np.array([[4, 4, 0], [0, 5, 0]])
    links = parent_zones(child, parent)
    assert links.to_dict("records") == [{"child": 1, "parent": 4}, {"child": 2, "parent": 5}]
    parent[0, 1] = 5
    with pytest.raises(ValueError, match="multiple parent"):
        parent_zones(child, parent)
