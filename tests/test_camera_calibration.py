import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from calibrate_camera import angles, cam2base_from_floor, floor_plane  # noqa: E402


def camera(height, pitch_deg, roll_deg, yaw_deg=10., x=.3, y=-.06):
    """base_footprint <- optical camera transform built from Euler angles, independent of the code under test."""
    def rot(axis, deg):
        c, s = np.cos(np.radians(deg)), np.sin(np.radians(deg))
        i, j = [(1, 2), (2, 0), (0, 1)][axis]
        R = np.eye(3)
        R[i, i], R[i, j], R[j, i], R[j, j] = c, -s, s, c
        return R
    optical = np.array([[0, 0, 1], [-1, 0, 0], [0, -1, 0]], float)  # columns: optical x, y, z in body axes
    T = np.eye(4)
    T[:3, :3] = rot(2, yaw_deg) @ rot(1, pitch_deg) @ rot(0, roll_deg) @ optical
    T[:3, 3] = x, y, height
    return T


class FloorFitTests(unittest.TestCase):
    def test_recovers_height_tilt_and_puts_floor_at_zero(self):
        rng = np.random.default_rng(1)
        true = camera(.55, 12., -2.)
        floor = np.c_[rng.uniform(.5, 4, 3000), rng.uniform(-2, 2, 3000), rng.normal(0, .005, 3000)]
        rocks = np.c_[rng.uniform(1, 3, 900), rng.uniform(-1, 1, 900), rng.uniform(.05, .4, 900)]  # 23% outliers
        world = np.r_[floor, rocks]
        pts = (np.linalg.inv(true) @ np.c_[world, np.ones(len(world))].T)[:3].T
        wrong = camera(.70, 0., 0.)  # current TF 15 cm too high and level
        n, h, _ = floor_plane(pts, wrong[2, :3], rng)
        pitch, roll = angles(n)
        self.assertAlmostEqual(h, .55, delta=.003)
        self.assertAlmostEqual(pitch, 12., delta=.2)
        self.assertAlmostEqual(roll, -2., delta=.2)
        self.assertAlmostEqual(angles(true[2, :3])[0], 12., places=6)  # same convention for a TF as for the fit
        new = cam2base_from_floor(n, h, camera(.70, 0., 0., yaw_deg=10.))
        z = (new @ np.c_[pts[:3000], np.ones(3000)].T)[2]
        self.assertLess(abs(np.median(z)), .003)
        np.testing.assert_allclose(new @ np.c_[pts, np.ones(len(pts))].T, true @ np.c_[pts, np.ones(len(pts))].T, atol=.02)


if __name__ == '__main__':
    unittest.main()
