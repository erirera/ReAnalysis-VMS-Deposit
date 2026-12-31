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


def test_scenario2_selects_cosine_negatives_without_held_out_labels():
    features = np.array([[1., 1.], [1., 0.8], [0.2, 0.3], [0.3, 0.4]])
    labels = np.array([1, 1, 0, 0])
    train = np.array([True, True, True, False])
    grid = np.column_stack((np.linspace(0.1, 2, 100), np.linspace(2, 0.1, 100)))
    coords = np.column_stack((np.arange(100) * 10000., np.zeros(100)))
    allowed = coords[:, 0] < 700000
    valid_coords = np.array([[500000., 0.]])

    train_x, train_y, chosen, scores = scenario_training_data(
        "scenario2", features, labels, train, grid, coords,
        np.arange(4), valid_coords, 42, allowed,
    )

    assert len(chosen) == 1
    assert allowed[chosen].all() and not np.isin(chosen, np.arange(4)).any()
    assert np.all(np.linalg.norm(coords[chosen] - valid_coords[0], axis=1) > 5000)
    np.testing.assert_array_equal(train_x, np.concatenate((features[:2], grid[chosen])))
    np.testing.assert_array_equal(train_y, [1, 1, 0])
    assert np.isfinite(scores[chosen]).all()


def test_scenario4_combines_reviewed_and_same_mahalanobis_negatives():
    features = np.array([[0., 0.], [1., 0.], [0., 1.], [0.2, 0.2], [0.3, 0.4]])
    labels = np.array([1, 1, 1, 0, 0])
    train = np.ones(5, dtype=bool)
    grid = np.column_stack((np.linspace(-2, 4, 100), np.linspace(3, -2, 100)))
    coords = np.column_stack((np.arange(100) * 10000., np.zeros(100)))
    args = (features, labels, train, grid, coords, np.arange(5), np.empty((0, 2)), 42)

    _, _, scenario3_chosen, _ = scenario_training_data("scenario3", *args)
    train_x, train_y, chosen, _ = scenario_training_data("scenario4", *args)

    np.testing.assert_array_equal(chosen, scenario3_chosen)
    np.testing.assert_array_equal(train_x, np.concatenate((features, grid[chosen])))
    np.testing.assert_array_equal(train_y, [1, 1, 1, 0, 0, 0, 0])
