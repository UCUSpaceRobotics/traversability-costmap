"""Clean-odometry checks and clip cutting (preprocessing/src/clips.py)."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest import mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'preprocessing'))
from src.clips import Odom, clean_odometry_segments, continuous_label_segments, detect_odom_anomalies  # noqa: E402


def odom_at(t_s, x=0.0, y=0.0, heading=0.0, v=0.3, w=0.2):
    from math import sin, cos
    return Odom(int(t_s*1e9), int(t_s*1e9), 'odom','base_footprint',
                np.array([x,y,0.0]), np.array([cos(heading/2),0,0,sin(heading/2)]),
                np.array([v,w]), False)


class AnomalyTests(unittest.TestCase):
    def make_odom(self):
        return [odom_at(1+i*.05, x=i*.025, v=.5, w=0.) for i in range(161)]

    def test_observed_velocity_spike_and_position_jump(self):
        odom = self.make_odom()
        odom[20].measured[0] = 1.425
        odom[50].p[0] = odom[49].p[0] + .11
        original = odom[50].p.copy()
        valid, intervals, reasons, interval_reasons = detect_odom_anomalies(odom)
        self.assertFalse(valid[20])
        self.assertIn('velocity_spike', reasons[20])
        self.assertFalse(intervals[19]); self.assertFalse(intervals[20])
        self.assertFalse(intervals[49])
        self.assertIn('position_discontinuity', interval_reasons[49])
        np.testing.assert_array_equal(odom[50].p, original)

    def test_heading_timestamp_and_gap(self):
        for mode in ('heading', 'duplicate', 'gap', 'missing_stamp', 'nan'):
            odom = self.make_odom()
            s = odom[30]
            if mode == 'heading':
                odom[30] = odom_at(2.5, x=.75, heading=.4, v=.5, w=0.)
            elif mode == 'duplicate':
                odom[30] = odom_at(2.45, x=.75, v=.5, w=0.)
            elif mode == 'gap':
                odom[30] = odom_at(3., x=.75, v=.5, w=0.)
            elif mode == 'missing_stamp':
                odom[30] = Odom(s.t_ns, s.rx_ns, s.frame, s.child, s.p, s.q, s.measured, True)
            else:
                s.p[0] = np.nan
            valid, intervals, _, _ = detect_odom_anomalies(odom)
            self.assertFalse(intervals[29], mode)
            if mode != 'heading':
                self.assertFalse(valid[30] if mode != 'gap' else intervals[29], mode)


class ClipTests(unittest.TestCase):
    def test_segmentation_never_bridges_invalid_estimate(self):
        rows = [dict(timestamp_ns=i*1_000_000_000, valid=int(i != 40)) for i in range(81)]
        clips = continuous_label_segments(rows, 30.)
        self.assertEqual([(c[0]['timestamp_ns']//10**9, c[-1]['timestamp_ns']//10**9)
                          for c in clips], [(0, 39), (41, 80)])
        self.assertTrue(all(all(r['valid'] for r in c) for c in clips))

    def test_short_intervals_do_not_have_future_coverage(self):
        rows = [dict(timestamp_ns=i*1_000_000_000, valid=1) for i in range(30)]
        self.assertEqual(continuous_label_segments(rows, 30.), [])
        rows.append(dict(timestamp_ns=30_000_000_000, valid=1))
        self.assertEqual(len(continuous_label_segments(rows, 30.)), 1)

    def test_vibration_clips_split_only_at_odometry_faults(self):
        odom = [odom_at(10+i/10, x=.3*i/10, w=0.) for i in range(400)]  # 40 s straight
        odom[200].p[0] += .11  # pose jump into and out of sample 200
        args = NS(odom_topic='/rover/odom', odom_frame='odom', base_frame='base_footprint', max_odom_gap=.2,
                  rhe_max_speed=2., rhe_max_yaw_rate=1.5, rhe_max_position_error=.05, rhe_max_heading_error=.1,
                  future_seconds=15.)
        with mock.patch('src.clips.read_odom', return_value=odom):
            clips, summary = clean_odometry_segments(Path('bag'), args)
            self.assertEqual([(c[0]['timestamp_ns'], c[-1]['timestamp_ns']) for c in clips],
                             [(10_000_000_000, 29_900_000_000), (30_200_000_000, 49_900_000_000)])
            self.assertEqual(summary['anomaly_reasons'], {'position_discontinuity': 2})
            args.future_seconds = 20.
            self.assertEqual(clean_odometry_segments(Path('bag'), args)[0], [])


if __name__ == '__main__':
    unittest.main()
