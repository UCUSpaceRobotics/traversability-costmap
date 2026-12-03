import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'preprocessing'))
from src.labels.e8_vibration import at  # noqa: E402


class E8LookupTests(unittest.TestCase):
    def test_nearest_window_and_nan_outside(self):
        series = (np.array([0, 10, 20], dtype=np.int64), np.array([.1, np.nan, .9]))
        out = at(np.array([-1, 4, 6, 19, 21], dtype=np.int64), series)
        np.testing.assert_array_equal(out[[1, 3]], [.1, .9])
        self.assertTrue(np.isnan(out[[0, 2, 4]]).all())  # before, NaN window (masked), after


if __name__ == '__main__':
    unittest.main()
