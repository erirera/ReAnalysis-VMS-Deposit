import sys
import unittest
from pathlib import Path

import numpy as np

PIPELINE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PIPELINE_DIR))

from spatial_cv import assign_balanced_spatial_folds, buffered_training_mask


class SpatialCvTests(unittest.TestCase):
    def test_folds_are_balanced_by_sample_and_positive_count(self):
        rng = np.random.default_rng(42)
        coords = np.column_stack([
            rng.uniform(0, 100_000, 120),
            rng.uniform(0, 100_000, 120),
        ])
        y = np.array([1] * 20 + [0] * 100)

        folds = assign_balanced_spatial_folds(coords, y, 5, 42)

        self.assertEqual([24] * 5, [int((folds == fold).sum()) for fold in range(5)])
        self.assertEqual([4] * 5, [int(((folds == fold) & (y == 1)).sum()) for fold in range(5)])

    def test_training_mask_excludes_points_inside_buffer(self):
        coords = np.array([
            [0.0, 0.0],
            [4_000.0, 0.0],
            [6_000.0, 0.0],
            [20_000.0, 0.0],
            [25_000.0, 0.0],
        ])
        folds = np.array([0, 0, 1, 1, 1])

        training_mask = buffered_training_mask(coords, folds, 0, 5_000)

        np.testing.assert_array_equal(training_mask, [False, False, False, True, True])


if __name__ == "__main__":
    unittest.main()
