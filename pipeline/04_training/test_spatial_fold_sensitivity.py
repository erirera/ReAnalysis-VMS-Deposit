import pandas as pd
import pytest

from spatial_fold_sensitivity import align_assignments


def test_assignment_alignment_preserves_dataset_order():
    frame = pd.DataFrame({
        "point_id": ["a", "b"], "label": [1, 0], "x": [1., 2.], "y": [3., 4.],
        "spatial_cluster_5km": [0, 1], "spatial_fold": [0, 1],
    })
    assignments = frame.drop(columns="spatial_fold").assign(existing_5=[0, 1], candidate_5=[1, 0])
    joined = align_assignments(frame, assignments.iloc[::-1])
    assert joined["candidate_5"].tolist() == [1, 0]
    assignments.loc[0, "label"] = 0
    with pytest.raises(ValueError, match="stale label"):
        align_assignments(frame, assignments)


def test_assignment_rejects_missing_points():
    frame = pd.DataFrame({
        "point_id": ["a", "b"], "label": [1, 0], "x": [1., 2.], "y": [3., 4.],
        "spatial_cluster_5km": [0, 1], "spatial_fold": [0, 1],
    })
    assignments = frame.iloc[:1].drop(columns="spatial_fold").assign(existing_5=[0], candidate_5=[0])
    with pytest.raises(ValueError, match="point IDs"):
        align_assignments(frame, assignments)
