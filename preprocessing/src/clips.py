"""Training clips: maximal runs of clean /rover/odom (no gap, timestamp fault, speed/yaw-rate spike or pose jump).

Moved from the former labels/rhe_pipeline.py (slip-label code, archived at tag archive/experiments).
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from rosbags.highlevel import AnyReader

from .base import ODOM_TOPIC, normalize_frame
from .validation import format_timestamp


@dataclass(frozen=True)
class Odom:
    t_ns: int
    rx_ns: int
    frame: str
    child: str
    p: np.ndarray      # x, y, z in parent frame
    q: np.ndarray      # w, x, y, z
    measured: np.ndarray  # vx, wz in child frame (assumed ROS Odometry convention)
    used_receive_stamp: bool


def header_ns(message, receive_ns: int) -> tuple[int, bool]:
    header = getattr(message, 'header', None)
    stamp = getattr(header, 'stamp', None)
    if stamp is not None:
        ns = int(stamp.sec) * 1_000_000_000 + int(stamp.nanosec)
        if ns > 0 and 0 <= int(stamp.nanosec) < 1_000_000_000:
            return ns, False
    return int(receive_ns), True


def get_odom(message, receive_ns: int) -> Odom:
    timestamp, fallback = header_ns(message, receive_ns)
    pos, quat = message.pose.pose.position, message.pose.pose.orientation
    twist = message.twist.twist
    return Odom(
        t_ns=timestamp,
        rx_ns=int(receive_ns),
        frame=str(message.header.frame_id).lstrip('/'),
        child=str(message.child_frame_id).lstrip('/'),
        p=np.asarray([pos.x, pos.y, pos.z], dtype=np.float64),
        q=np.asarray([quat.w, quat.x, quat.y, quat.z], dtype=np.float64),
        measured=np.asarray([twist.linear.x, twist.angular.z], dtype=np.float64),
        used_receive_stamp=fallback,
    )


def read_odom(bag: Path, odom_topic: str = ODOM_TOPIC) -> list[Odom]:
    with AnyReader([bag]) as reader:
        conns = [c for c in reader.connections if c.topic == odom_topic]
        return [get_odom(reader.deserialize(raw, conn.msgtype), receive_ns)
                for conn, receive_ns, raw in reader.messages(connections=conns)]


def planar_yaw(q):
    """ROS quaternion order w,x,y,z; heading of the body x axis in the XY plane."""
    w, x, y, z = np.asarray(q, dtype=float).T
    return np.arctan2(2 * (w*z + x*y), 1 - 2 * (y*y + z*z))


def wrap_angle(error: np.ndarray) -> np.ndarray:
    return np.arctan2(np.sin(error), np.cos(error))


def detect_odom_anomalies(odom, max_odom_gap=.2, max_speed=1., max_yaw_rate=1.5,
                          max_position_error=.05, max_heading_error=.10):
    """Return boolean measurement/interval masks and reasons. Never repair data.

    Absolute speed limits and pose-versus-twist consistency are independent of
    commanded motion. Interval i connects measurements i and i+1.
    """
    reasons = [[] for _ in odom]
    intervals = [[] for _ in odom]
    yaw = planar_yaw([s.q for s in odom])
    for i, s in enumerate(odom):
        if (s.used_receive_stamp or s.t_ns <= 0 or
                abs(s.rx_ns - s.t_ns) > 1_000_000_000 or
                (i and s.t_ns <= odom[i-1].t_ns)):
            reasons[i].append('timestamp')
        if (not np.isfinite(np.r_[s.p, s.q, s.measured]).all() or
                abs(np.linalg.norm(s.q) - 1) > .001):
            reasons[i].append('invalid_values')
        if abs(s.measured[0]) > max_speed:
            reasons[i].append('velocity_spike')
        if abs(s.measured[1]) > max_yaw_rate:
            reasons[i].append('yaw_rate_spike')
    valid = np.array([not r for r in reasons], dtype=bool)
    for i in range(len(odom)-1):
        a, b = odom[i:i+2]
        dt = (b.t_ns - a.t_ns) / 1e9
        if not valid[i] or not valid[i+1]:
            intervals[i].append('invalid_measurement')
        if not 0 < dt <= max_odom_gap:
            intervals[i].append('odom_gap')
        if intervals[i]:
            continue
        delta = b.p[:2] - a.p[:2]
        heading_delta = float(wrap_angle(yaw[i+1] - yaw[i]))
        velocity = np.array([a.measured[0], b.measured[0]])
        expected_delta = dt/2 * np.sum(velocity[:, None] *
                                      np.column_stack((np.cos(yaw[i:i+2]), np.sin(yaw[i:i+2]))), axis=0)
        if (np.linalg.norm(delta) > max_speed * dt or
                np.linalg.norm(delta - expected_delta) > max_position_error):
            intervals[i].append('position_discontinuity')
        expected_heading = dt/2 * (a.measured[1] + b.measured[1])
        if (abs(heading_delta) > max_yaw_rate * dt or
                abs(wrap_angle(heading_delta - expected_heading)) > max_heading_error):
            intervals[i].append('heading_discontinuity')
    if intervals:
        intervals[-1].append('end_of_recording')
    interval_valid = np.array([not r for r in intervals], dtype=bool)
    return valid, interval_valid, reasons, intervals


def continuous_label_segments(estimates, future_seconds=30.):
    """Never bridge a rejected endpoint, including an isolated rejected sample."""
    segments, run = [], []
    for row in [*estimates, {'valid': 0}]:
        if row['valid']:
            run.append(row)
        else:
            if len(run) >= 2 and (run[-1]['timestamp_ns'] - run[0]['timestamp_ns']) / 1e9 >= future_seconds:
                segments.append(run)
            run = []
    return segments


def clean_odometry_segments(bag, args):
    """Training clips: maximal runs of clean odometry, at least
    --future-seconds long. Clean = no gap, timestamp fault, speed/yaw-rate spike or pose jump
    (detect_odom_anomalies, --rhe-max-* limits)."""
    odom = read_odom(bag, args.odom_topic)
    if len(odom) < 3:
        raise ValueError('Clip selection needs odometry')
    if any((s.frame, s.child) != (normalize_frame(args.odom_frame), normalize_frame(args.base_frame)) for s in odom):
        raise ValueError('Odometry parent/child frames do not match the selected base')
    limits = dict(max_speed=args.rhe_max_speed, max_yaw_rate=args.rhe_max_yaw_rate,
                  max_position_error=args.rhe_max_position_error,
                  max_heading_error=args.rhe_max_heading_error)
    valid, interval_valid, reasons, intervals = detect_odom_anomalies(odom, args.max_odom_gap, **limits)
    ok = valid & np.r_[True, interval_valid[:-1]]  # a sample joins a run only if the step into it is clean
    rows = [dict(timestamp_ns=s.t_ns, timestamp=format_timestamp(s.t_ns), valid=int(k)) for s, k in zip(odom, ok)]
    segments = continuous_label_segments(rows, args.future_seconds)
    runs = continuous_label_segments(rows, 0.)
    duration = lambda s: (s[-1]['timestamp_ns'] - s[0]['timestamp_ns']) / 1e9  # noqa: E731
    summary = dict(
        source_bag=str(bag.resolve()), method='clean-odometry runs (vibration cost, ROADMAP Change 1)',
        settings=dict(**limits, max_odom_gap=args.max_odom_gap, future_seconds=args.future_seconds),
        measurements=len(odom), recording_s=(odom[-1].t_ns - odom[0].t_ns) / 1e9,
        anomaly_reasons=dict(Counter(r for rs in (*reasons, *intervals) for r in rs if r not in ('end_of_recording', 'invalid_measurement'))),
        clean_runs=len(runs), clean_s=sum(map(duration, runs)), longest_clean_run_s=max(map(duration, runs), default=0.),
        candidate_clips=len(segments), exported_clip_count=0, exported_duration_s=0., exported_clips=[], skipped_clips=[])
    return segments, summary
