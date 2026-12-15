import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'preprocessing'))
from src.labels.vibration_cost import CONSTANTS, at, band_power, log_cost, normalise_band_power, var_cost  # noqa: E402

HZ = 100
T = np.arange(HZ) / HZ  # one 1 s window


class BandPowerTests(unittest.TestCase):
    def test_sine_in_band_has_known_power(self):
        a = 2.0  # sine power = a²/2 = 2 (m/s²)²; gravity offset must not count
        p = band_power(9.81 + a * np.sin(2 * np.pi * 10 * T), HZ)
        self.assertAlmostEqual(p, a ** 2 / 2, delta=.1)

    def test_out_of_band_and_constant_are_zero(self):
        self.assertLess(band_power(9.81 + np.sin(2 * np.pi * 40 * T), HZ), .02)  # 40 Hz > 30 Hz band
        self.assertLess(band_power(np.full(HZ, 9.81), HZ), 1e-12)

    def test_batched_and_normalised(self):
        w = np.stack([np.sin(2 * np.pi * 10 * T), 3 * np.sin(2 * np.pi * 10 * T)])
        p = band_power(w, HZ)
        self.assertAlmostEqual(p[1] / p[0], 9, delta=.01)
        np.testing.assert_allclose(normalise_band_power(p, p[1] / 2), [p[0] / p[1] * 2, 1.])


class LogCostTests(unittest.TestCase):
    def test_fixed_points_and_caps(self):
        c = CONSTANTS
        np.testing.assert_allclose(log_cost(np.array([c['band_power_p01'], c['band_power_p99']])), [0., .9], atol=1e-12)
        self.assertEqual(log_cost(0.), 0.)  # eps keeps zero vibration finite
        self.assertEqual(log_cost(1e6), 1.)
        self.assertTrue(.55 < log_cost(5.27) < .65)  # training median: mid-scale, not squashed near 0


class VarCostTests(unittest.TestCase):
    def test_matching_noise_is_half(self):
        x = np.random.default_rng(0).normal(9.8, .3, 100_000)
        self.assertAlmostEqual(var_cost(x, 9.8, .3), .5, delta=.01)

    def test_extremes(self):
        self.assertAlmostEqual(var_cost(np.full(5, 9.8), 9.8, .3), 0.)
        self.assertAlmostEqual(var_cost(np.array([9.8 + 3, 9.8 - 3]), 9.8, .3), 1., places=6)  # 10 sigma


class LookupTests(unittest.TestCase):
    def test_nearest_window_and_nan_outside(self):
        series = (np.array([0, 10, 20], dtype=np.int64), np.array([.1, np.nan, .9]))
        out = at(np.array([-1, 4, 6, 19, 21], dtype=np.int64), series)
        np.testing.assert_array_equal(out[[1, 3]], [.1, .9])
        self.assertTrue(np.isnan(out[[0, 2, 4]]).all())  # before, NaN window (masked), after


if __name__ == '__main__':
    unittest.main()
