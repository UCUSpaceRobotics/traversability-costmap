import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from geometry_layer import cell_distance, combine, features, geometry_cost, height_map  # noqa: E402

B = {'xbound': [-2.0, 8.0, 0.1], 'ybound': [-5.0, 5.0, 0.1]}
SHAPE = (100, 100)


def cloud(zfun, rng, n=200_000, x=(0, 4), y=(-2, 2), noise=0.):
    p = np.c_[rng.uniform(*x, n), rng.uniform(*y, n), np.zeros(n)]
    p[:, 2] = zfun(p[:, 0], p[:, 1]) + rng.normal(0, noise, n) if noise else zfun(p[:, 0], p[:, 1])
    return p


def cell(x, y):
    return int((B['xbound'][1] - x) / .1), int((B['ybound'][1] - y) / .1)


class HeightMap(unittest.TestCase):
    def test_no_data_and_bounds(self):
        rng = np.random.default_rng(0)
        p = np.r_[cloud(lambda x, y: 0 * x, rng, x=(1, 2), y=(0, 1)), [[50., 0, 9], [0, -50, 9]]]  # 2 points far outside
        h, n = height_map(p, B, SHAPE)
        self.assertEqual(n.sum(), len(p) - 2)
        self.assertTrue(np.isnan(h[cell(5, 3)]) and n[cell(5, 3)] == 0)
        self.assertAlmostEqual(h[cell(1.55, 0.55)], 0.)

    def test_median_ignores_outlier(self):
        p = np.array([[1.05, .05, z] for z in (.10, .11, .12, 5.)])
        h, n = height_map(p, B, SHAPE)
        self.assertEqual(n[cell(1.05, .05)], 4)
        self.assertAlmostEqual(h[cell(1.05, .05)], .115)
        h, _ = height_map(p[:2], B, SHAPE)
        self.assertTrue(np.isnan(h[cell(1.05, .05)]))  # 2 points < min_points: no data


class Features(unittest.TestCase):
    def test_flat_noisy(self):
        rng = np.random.default_rng(1)
        h, _ = height_map(cloud(lambda x, y: 0 * x, rng, noise=.01), B, SHAPE)
        step, slope, rough = features(h)
        c = cell(2, 0)
        self.assertLess(step[c], .02)
        self.assertLess(slope[c], 1.)
        self.assertLess(rough[c], .005)  # median of ~100 points per cell shrinks the noise

    def test_tilted_plane(self):
        rng = np.random.default_rng(2)
        t = np.tan(np.radians(10))
        h, _ = height_map(cloud(lambda x, y: t * (.6 * x + .8 * y), rng), B, SHAPE)
        _, slope, rough = features(h)
        self.assertAlmostEqual(slope[cell(2, 0)], 10., delta=.5)
        self.assertLess(rough[cell(2, 0)], .005)

    def test_box(self):
        rng = np.random.default_rng(3)
        box = lambda x, y: np.where((x > 2) & (x < 2.5) & (abs(y) < .25), .15, 0.)  # noqa: E731
        h, _ = height_map(cloud(box, rng), B, SHAPE)
        step, _, rough = features(h)
        self.assertAlmostEqual(step[cell(2.05, 0)], .15, delta=.01)  # box edge
        self.assertLess(step[cell(1.5, 0)], .01)  # flat floor 50 cm away
        self.assertLess(step[cell(2.25, 0)], .01)  # box top
        self.assertGreater(rough[cell(2.05, 0)], .03)

    def test_sparse_is_nan(self):
        h = np.full(SHAPE, np.nan)
        h[50, 50] = h[50, 51] = 0.
        step, slope, rough = features(h)
        self.assertEqual(step[50, 50], 0.)
        self.assertTrue(np.isnan(slope[50, 50]) and np.isnan(rough[50, 50]))  # 2 cells < 6 for a plane
        self.assertTrue(np.isnan(step[10, 10]))


class Combination(unittest.TestCase):
    def test_ramps(self):
        step = np.array([.05, .08, .14, .20, .30, 0., 0., np.nan, .25, np.nan])
        slope = np.array([0., 0., 0., 0., 0., 30., 45., 30., np.nan, np.nan])
        np.testing.assert_allclose(geometry_cost(step, slope), [0, 0, .5, 1, 1, .5, 1, .5, 1, np.nan])

    def test_worst_wins_and_range(self):
        d = cell_distance(B, SHAPE)
        self.assertAlmostEqual(d[cell(1.05, .05)], np.hypot(1.05, .05))
        learned = np.full(SHAPE, .3)
        geo = np.full(SHAPE, .8)
        geo[cell(1.05, .05)] = .1
        geo[cell(2.05, .05)] = np.nan
        out = combine(learned, geo, d)
        self.assertEqual(out[cell(1.55, .05)], .8)  # geometry worse
        self.assertEqual(out[cell(1.05, .05)], .3)  # learned worse
        self.assertEqual(out[cell(2.05, .05)], .3)  # no data -> learned
        self.assertEqual(out[cell(3.55, .05)], .3)  # beyond 3 m -> learned


if __name__ == '__main__':
    unittest.main()
