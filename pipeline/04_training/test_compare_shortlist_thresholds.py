import numpy as np
import pandas as pd
import pytest

from compare_shortlist_thresholds import compare_thresholds


def test_scenarios_use_inclusive_thresholds_and_keep_empty_combinations():
    zones = pd.DataFrame({
        "zone_id": [1, 2, 3], "top_percent": [10, 10, 10],
        "area_km2": [0.5, 1.0, 2.0], "nearest_known_vms_m": [500, 2000, 4999],
        "dominant_unit": ["Host", "Other", "Host"],
    })
    summary, flags, members = compare_thresholds(zones, (0.5, 2.0), (0.5, 2.0, 5.0), {"Host"})
    assert len(summary) == 6
    assert flags["area0p5_dist0p5"].tolist() == [1, 1, 1]
    assert flags["area0p5_dist2"].tolist() == [0, 1, 1]
    assert flags["area2_dist2"].tolist() == [0, 0, 1]
    assert flags["area2_dist5"].tolist() == [0, 0, 0]
    assert summary.set_index("scenario").loc["area2_dist5", "zone_count"] == 0
    assert summary.set_index("scenario").loc["area2_dist2", "host_dominated_zone_count"] == 1
    assert set(members.loc[members.scenario == "area0p5_dist2", "zone_id"]) == {2, 3}


def test_scenarios_reject_invalid_values():
    zones = pd.DataFrame({"zone_id": [1], "top_percent": [10], "area_km2": [0.5],
                          "nearest_known_vms_m": [np.nan], "dominant_unit": ["Host"]})
    with pytest.raises(ValueError, match="finite"):
        compare_thresholds(zones, (0.5,), (1.0,), {"Host"})
