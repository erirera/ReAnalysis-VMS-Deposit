import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
from rasterio.transform import from_origin

from review_selected_zones import occurrence_label_crosscheck, select_in_zone_or_nearest


def test_occurrence_checks_names_cells_and_nearest_training_label():
    labels = pd.DataFrame({
        "point_id": ["VMS_0", "NEG_0"], "name": ["Key-Anacon", "Drill 1"],
        "label": [1, 0], "x": [10.0, 210.0], "y": [190.0, 190.0],
    })
    occurrences = gpd.GeoDataFrame(
        {"name": ["Other", "KEY ANACON", "No match"]},
        geometry=gpd.points_from_xy([50, 350, 290], [150, 150, 190]), crs="EPSG:2953",
    )
    result = occurrence_label_crosscheck(occurrences, labels, from_origin(0, 200, 100, 100))
    assert result["same_training_cell"].tolist() == [1, 0, 1]
    assert result["same_normalized_name"].tolist() == [0, 1, 0]
    assert result.loc[1, "same_normalized_name_point_ids"] == "VMS_0"
    assert result.loc[2, "nearest_training_point_id"] == "NEG_0"
    assert result.loc[2, "nearest_training_distance_m"] == pytest.approx(80)


def test_point_selection_keeps_all_inside_or_all_tied_nearest():
    indices, relation = select_in_zone_or_nearest(np.array([0.0, 3.0, 0.0]))
    assert indices.tolist() == [0, 2] and relation == "intersects_zone"
    indices, relation = select_in_zone_or_nearest(np.array([2.0, 2.0, 3.0]))
    assert indices.tolist() == [0, 1] and relation == "nearest_outside"
    with pytest.raises(ValueError, match="finite"):
        select_in_zone_or_nearest(np.array([np.nan]))
