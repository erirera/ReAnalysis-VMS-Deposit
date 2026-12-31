import numpy as np
import pandas as pd
import pytest

import explain_nested_model_comparison as explanation


@pytest.mark.parametrize("scenario", ["scenario2", "scenario3", "scenario4"])
def test_additional_case_uses_its_actual_training_rows(tmp_path, monkeypatch, scenario):
    features = ["a", "b"]
    frame = pd.DataFrame({
        "a": [1., 2., 3.],
        "b": [2., 3., 4.],
        "label": [1, 0, 0],
        "point_id": ["deposit", "reviewed1", "reviewed2"],
    })
    monkeypatch.setattr(explanation.pd, "read_parquet", lambda _: frame)
    monkeypatch.setattr(explanation, "ADDITIONAL_DIRS", {"spatial": tmp_path})
    monkeypatch.setattr(explanation, "EASTING_DIR", tmp_path)
    pd.DataFrame({
        "scenario": [scenario, scenario],
        "stage": ["final_map_fit", "final_map_fit"],
        "row": [0, 0],
        "col": [0, 1],
    }).to_csv(tmp_path / "generated_negative_selections.csv", index=False)
    grid = np.array([[10., np.nan], [11., 12.]]) if scenario == "scenario2" else np.array([
        [10., 11.], [11., 12.],
    ])
    case = scenario + ("_easting" if scenario == "scenario3" else "_spatial")
    _, X, labels, ids, sources = explanation.load_case(
        case, features, grid, np.ones((1, 2), dtype=bool),
    )

    reviewed = frame[features].to_numpy()
    expected_x = np.concatenate((reviewed if scenario == "scenario4" else reviewed[:1], grid))
    np.testing.assert_array_equal(X, expected_x)
    assert labels.tolist() == (
        [1, 0, 0, 0, 0] if scenario == "scenario4" else [1, 0, 0]
    )
    assert ids[-2:].tolist() == ["GRID_R0_C0", "GRID_R0_C1"]
    assert sources[-2:].tolist() == ["generated_negative", "generated_negative"]
