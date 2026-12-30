import numpy as np

from nested_negative_scenario_tuning import scenario_training_data


def test_scenario1_keeps_the_reviewed_training_rows():
    features = np.array([[0., 0.], [1., 0.], [0., 1.], [2., 2.]])
    labels = np.array([1, 1, 0, 0])
    train = np.array([True, True, True, False])

    train_x, train_y, chosen, distances = scenario_training_data(
        "scenario1", features, labels, train, np.empty((0, 2)),
        np.empty((0, 2)), np.empty(0, dtype=int), np.empty((0, 2)), 42,
    )

    np.testing.assert_array_equal(train_x, features[train])
    np.testing.assert_array_equal(train_y, labels[train])
    assert len(chosen) == len(distances) == 0


def test_scenario3_samples_complete_negatives_outside_validation_buffer():
    features = np.array([
        [0., 0.], [1., 0.], [0., 1.], [0.2, 0.2], [0.3, 0.4], [2., 2.],
    ])
    labels = np.array([1, 1, 1, 0, 0, 0])
    train = np.array([True, True, True, True, True, False])
    grid = np.column_stack((np.linspace(-2, 4, 41), np.linspace(3, -2, 41)))
    grid[40] = [4., 4.]
    grid_coords = np.column_stack((np.arange(40, dtype=float) * 10000, np.zeros(40)))
    grid_coords = np.vstack((grid_coords, [1000001., 0.]))
    label_indices = np.arange(6)
    validation_coords = np.array([[1000000., 0.]])
    geographic_candidates = grid_coords[:, 0] < 200000

    train_x, train_y, chosen, distances = scenario_training_data(
        "scenario3", features, labels, train, grid, grid_coords,
        label_indices, validation_coords, 42, geographic_candidates,
    )

    assert len(chosen) == int((train & (labels == 0)).sum()) == 2
    assert len(np.unique(chosen)) == 2
    assert not np.isin(chosen, label_indices).any()
    assert np.all(np.isfinite(grid[chosen]))
    assert np.all(np.linalg.norm(grid_coords[chosen] - validation_coords[0], axis=1) > 5000)
    assert geographic_candidates[chosen].all()
    np.testing.assert_array_equal(train_x[:3], features[train & (labels == 1)])
    np.testing.assert_array_equal(train_x[3:], grid[chosen])
    np.testing.assert_array_equal(train_y, [1, 1, 1, 0, 0])
    assert np.isfinite(distances[chosen]).all()
