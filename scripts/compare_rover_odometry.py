#!/usr/bin/env python3
"""Compare /rover/odom with /rover/wheels/odom near a suspected pose jump.

Read-only: processes one ROS 2 MCAP bag and writes comparison.csv and
odometry_comparison.png to --output-dir.

ROS nav_msgs/Odometry semantics:
  pose: expressed in header.frame_id
  twist: expressed in child_frame_id (REP-147)

The script compares these directly ONLY when the two topics have matching
parent and child frames. Wheel and fused sources may share estimates, so
agreement is not an independent measurement of physical speed.
"""
from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from pathlib import Path
import sys

import numpy as np

FUSED = "/rover/odom"
WHEELS = "/rover/wheels/odom"


@dataclass
class Odom:
    topic: str
    t_ns: np.ndarray
    xyz: np.ndarray
    yaw: np.ndarray
    vx: np.ndarray
    wz: np.ndarray
    pose_speed: np.ndarray
    pose_forward: np.ndarray
    dt_s: np.ndarray
    dx: np.ndarray
    dy: np.ndarray
    parent: str
    child: str
    receive_delay_ms: np.ndarray


def from_records(topic: str, records: list[tuple]) -> Odom:
    """(stamp_ns, receive_ns, x, y, z, yaw, vx, wz, parent, child)."""
    if len(records) < 2:
        raise ValueError(f"{topic}: need at least two valid odometry messages")
    parents = {r[8].lstrip('/') for r in records}
    children = {r[9].lstrip('/') for r in records}
    if len(parents) != 1 or len(children) != 1 or not next(iter(parents)) or not next(iter(children)):
        raise ValueError(f"{topic}: inconsistent or empty frame IDs: {parents}, {children}")
    records.sort(key=lambda r: r[0])
    times = np.array([r[0] for r in records], dtype=np.int64)
    if np.any(np.diff(times) == 0):
        raise ValueError(f"{topic}: duplicate header timestamps; cannot construct reliable velocity")
    xyz = np.array([r[2:5] for r in records], dtype=float)
    yaw = np.unwrap(np.array([r[5] for r in records], dtype=float))
    vx = np.array([r[6] for r in records], dtype=float)
    wz = np.array([r[7] for r in records], dtype=float)
    if not all(np.isfinite(a).all() for a in [xyz, yaw, vx, wz]):
        raise ValueError(f"{topic}: non-finite odometry data")

    n = len(records)
    dt = np.full(n, np.nan)
    dx = np.full(n, np.nan)
    dy = np.full(n, np.nan)
    pose_speed = np.full(n, np.nan)
    pose_forward = np.full(n, np.nan)
    dt[1:] = np.diff(times).astype(np.float64) / 1e9
    dx[1:] = np.diff(xyz[:, 0])
    dy[1:] = np.diff(xyz[:, 1])
    valid = (dt > 0) & (dt <= 0.2)  # avoid speeds across missing telemetry
    pose_speed[valid] = np.hypot(dx[valid], dy[valid]) / dt[valid]
    mid_yaw = np.empty(n)
    mid_yaw[0] = np.nan
    mid_yaw[1:] = (yaw[1:] + yaw[:-1]) / 2
    pose_forward[valid] = (
        dx[valid] * np.cos(mid_yaw[valid])
        + dy[valid] * np.sin(mid_yaw[valid])
    ) / dt[valid]
    receive = np.array([r[1] for r in records], dtype=np.int64)
    delay_ms = (receive - times).astype(np.float64) / 1e6
    return Odom(topic, times, xyz, yaw, vx, wz, pose_speed,
                pose_forward, dt, dx, dy, parents.pop(), children.pop(), delay_ms)


def yaw_from_quaternion(q) -> float:
    """ROS planar heading from geometry_msgs/Quaternion (x,y,z,w)."""
    x, y, z, w = (float(q.x), float(q.y), float(q.z), float(q.w))
    norm = np.sqrt(x*x + y*y + z*z + w*w)
    if not np.isfinite(norm) or norm < 1e-8:
        raise ValueError("invalid quaternion norm")
    x, y, z, w = x/norm, y/norm, z/norm, w/norm
    return float(np.arctan2(2 * (w*z + x*y), 1 - 2 * (y*y + z*z)))


def read_bag(bag: Path) -> dict[str, Odom]:
    try:
        from rosbags.highlevel import AnyReader
    except ImportError as e:
        raise SystemExit("Missing rosbags. Install: uv pip install rosbags") from e
    if not bag.exists():
        raise FileNotFoundError(f"Bag not found: {bag}")
    if bag.is_file() and bag.suffix != '.mcap':
        raise ValueError('Input must be a ROS bag directory or .mcap file')
    records: dict[str, list[tuple]] = {FUSED: [], WHEELS: []}
    invalid_counts: dict[str, int] = {FUSED: 0, WHEELS: 0}

    # AnyReader supports ROS 2 bag directory metadata and standalone MCAP files.
    with AnyReader([bag]) as reader:
        selected = [c for c in reader.connections if c.topic in records]
        found = {c.topic for c in selected}
        missing = set(records) - found
        if missing:
            raise ValueError(f"Missing topics in MCAP: {sorted(missing)}")
        for connection, receive_ns, raw in reader.messages(connections=selected):
            msg = reader.deserialize(raw, connection.msgtype)
            try:
                if not hasattr(msg, 'header') or not hasattr(msg, 'pose') or not hasattr(msg, 'twist'):
                    raise ValueError('unexpected message type (not nav_msgs/Odometry)')
                stamp = msg.header.stamp
                header_ns = int(stamp.sec) * 1_000_000_000 + int(stamp.nanosec)
                if header_ns <= 0:
                    raise ValueError('missing header timestamp')
                p = msg.pose.pose.position
                q = msg.pose.pose.orientation
                v = msg.twist.twist
                row = (header_ns, int(receive_ns), float(p.x), float(p.y), float(p.z),
                       yaw_from_quaternion(q), float(v.linear.x), float(v.angular.z),
                       str(msg.header.frame_id), str(msg.child_frame_id))
                if not all(np.isfinite(float(a)) for a in row[2:8]):
                    raise ValueError('non-finite pose or twist')
                records[connection.topic].append(row)
            except (ValueError, TypeError, AttributeError):
                invalid_counts[connection.topic] += 1

    for topic, n in invalid_counts.items():
        if n:
            print(f"WARNING: {topic}: skipped {n} malformed messages", file=sys.stderr)
    return {k: from_records(k, v) for k, v in records.items()}


def assert_comparable(fused: Odom, wheels: Odom) -> None:
    print(f"Fused:  parent={fused.parent!r}, child={fused.child!r}, messages={len(fused.t_ns)}")
    print(f"Wheels: parent={wheels.parent!r}, child={wheels.child!r}, messages={len(wheels.t_ns)}")
    if (fused.parent, fused.child) != (wheels.parent, wheels.child):
        raise ValueError("Odometry frames differ; do not compare pose/twist directly without a TF transformation")


def interpolate_at(source: Odom, target_ns: np.ndarray, max_bracket_s: float) -> dict[str, np.ndarray]:
    """Linear interpolation with no extrapolation and a bounded bracketing interval.

    All calculations use integer nanoseconds, subtracting the same origin
    BEFORE converting to float seconds to retain submillisecond precision.
    """
    t = source.t_ns
    right = np.searchsorted(t, target_ns, side='left')
    left = np.clip(right - 1, 0, len(t) - 1)
    right = np.clip(right, 0, len(t) - 1)
    exact = t[right] == target_ns
    left = np.where(exact, right, left)
    gap_ns = t[right] - t[left]
    valid = (target_ns >= t[0]) & (target_ns <= t[-1]) & (
        exact | ((gap_ns > 0) & (gap_ns <= max_bracket_s * 1e9))
    )
    alpha = np.zeros(len(target_ns), dtype=float)
    nonzero = gap_ns > 0
    alpha[nonzero] = ((target_ns[nonzero] - t[left[nonzero]]).astype(float)
                      / gap_ns[nonzero].astype(float))
    nearest_gap_ns = np.minimum(np.abs(target_ns - t[left]), np.abs(t[right] - target_ns))

    def interp(field):
        f = np.asarray(field, dtype=float)
        a = alpha[:, None] if f.ndim == 2 else alpha
        result = f[left] * (1 - a) + f[right] * a
        result[~valid] = np.nan
        return result

    return {
        'xyz': interp(source.xyz),
        'vx': interp(source.vx),
        'wz': interp(source.wz),
        'pose_speed': interp(source.pose_speed),
        'pose_forward': interp(source.pose_forward),
        'nearest_ms': nearest_gap_ns.astype(float) / 1e6,
        'valid': valid,
    }


def run_comparison(fused: Odom, wheels: Odom, *, center_ns: int,
                   window_s: float, max_bracket_s: float,
                   output_dir: Path) -> None:
    assert_comparable(fused, wheels)
    output_dir.mkdir(parents=True, exist_ok=True)
    limit_ns = int(window_s * 1e9)
    indices = np.flatnonzero(np.abs(fused.t_ns - center_ns) <= limit_ns)
    if len(indices) < 2:
        raise ValueError("No fused odometry data around --center-ns; verify timestamp and window")
    if not (wheels.t_ns[0] <= center_ns <= wheels.t_ns[-1]):
        raise ValueError("Wheel odometry does not cover requested center timestamp")
    t = fused.t_ns[indices]
    inter = interpolate_at(wheels, t, max_bracket_s)
    if not inter['valid'].any():
        raise ValueError("No wheel measurements can be synchronized near requested timestamp")
    ms = (t - center_ns).astype(float) / 1e6
    wheel_indices = np.flatnonzero(np.abs(wheels.t_ns - center_ns) <= limit_ns)
    wheel_ms = (wheels.t_ns[wheel_indices] - center_ns).astype(float) / 1e6

    # Keep native 100-Hz wheel samples as well: resampling them onto the 20-Hz
    # fused timestamps could conceal a short-duration wheel odometry spike.
    wheel_raw_path = output_dir / 'wheel_odometry_raw.csv'
    with wheel_raw_path.open('w', newline='') as wf:
        wheel_writer = csv.writer(wf)
        wheel_writer.writerow(['timestamp_ns', 'relative_ms', 'x_m', 'y_m',
                               'reported_vx_mps', 'reported_wz_radps',
                               'pose_speed_mps', 'pose_forward_mps', 'step_dx_m', 'dt_s'])
        for j, i in enumerate(wheel_indices):
            wheel_writer.writerow([int(wheels.t_ns[i]), wheel_ms[j],
                                   wheels.xyz[i, 0], wheels.xyz[i, 1],
                                   wheels.vx[i], wheels.wz[i],
                                   wheels.pose_speed[i], wheels.pose_forward[i],
                                   wheels.dx[i], wheels.dt_s[i]])

    fields = [
        'timestamp_ns', 'relative_ms', 'fused_x_m', 'fused_y_m',
        'wheel_x_m_interp', 'wheel_y_m_interp',
        'fused_vx_mps', 'wheel_vx_mps_interp', 'fused_wz_radps', 'wheel_wz_radps_interp',
        'fused_pose_speed_mps', 'wheel_pose_speed_mps_interp',
        'fused_pose_forward_mps', 'wheel_pose_forward_mps_interp',
        'fused_step_dx_m', 'fused_step_dy_m', 'fused_dt_s',
        'wheel_nearest_offset_ms', 'wheel_match_valid'
    ]
    csv_path = output_dir / 'odometry_comparison.csv'
    with csv_path.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for j, i in enumerate(indices):
            writer.writerow(dict(zip(fields, [
                int(t[j]), round(ms[j], 6), fused.xyz[i, 0], fused.xyz[i, 1],
                inter['xyz'][j, 0], inter['xyz'][j, 1],
                fused.vx[i], inter['vx'][j], fused.wz[i], inter['wz'][j],
                fused.pose_speed[i], inter['pose_speed'][j],
                fused.pose_forward[i], inter['pose_forward'][j],
                fused.dx[i], fused.dy[i], fused.dt_s[i],
                inter['nearest_ms'][j], int(inter['valid'][j])
            ])))

    # Print measurements around the exact suspicious event (+/- 200ms).
    focal = np.flatnonzero(np.abs(t - center_ns) <= 200_000_000)
    print('\nLOCAL COMPARISON (wheel interpolated to fused timestamps)')
    print('relative_ms  fused_vx  wheel_vx  fused_pose_fwd  wheel_pose_fwd  fused_dx  wheel_nearest_ms')
    for j in focal:
        print(f'{ms[j]:+11.1f}  {fused.vx[indices[j]]:+8.3f}  '
              f'{inter["vx"][j]:+8.3f}  {fused.pose_forward[indices[j]]:+14.3f}  '
              f'{inter["pose_forward"][j]:+14.3f}  '
              f'{fused.dx[indices[j]]:+8.4f}  {inter["nearest_ms"][j]:9.2f}')

    center_i = indices[np.argmin(np.abs(t - center_ns))]
    print(f'\nNearest fused header stamp: {fused.t_ns[center_i]} '
          f'({(fused.t_ns[center_i]-center_ns)/1e6:+.3f} ms from requested)')
    good = inter['valid']
    print(f'Wheel interpolation matched: {int(good.sum())}/{len(good)} fused samples')
    print(f'Max |fused reported vx| in window: {np.max(np.abs(fused.vx[indices])):.3f} m/s')
    print(f'Max |wheel reported vx| at matched samples: {np.nanmax(np.abs(inter["vx"])):.3f} m/s')
    if len(wheel_indices):
        print(f'Max |wheel reported vx| at native wheel timestamps: {np.max(np.abs(wheels.vx[wheel_indices])):.3f} m/s')
    print('NOTE: position-derived forward speed is calculated from consecutive poses;')
    print('      it is NOT independent ground truth. Wheel and fused odometry may share inputs.')

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(5, 1, sharex=True, figsize=(12, 12), constrained_layout=True)
    wx = inter['xyz']
    base_j = np.flatnonzero(good)[0]
    base_i = indices[base_j]
    plots = [
        ('Reported forward velocity (body x)', 'm/s', fused.vx[indices], wheels.vx[wheel_indices]),
        ('Position-derived forward velocity', 'm/s', fused.pose_forward[indices], wheels.pose_forward[wheel_indices]),
        ('Relative position x (each series zeroed at first matching sample)', 'm',
         fused.xyz[indices, 0] - fused.xyz[base_i, 0], wheels.xyz[wheel_indices, 0] - wx[base_j, 0]),
        ('Relative position y (each series zeroed at first matching sample)', 'm',
         fused.xyz[indices, 1] - fused.xyz[base_i, 1], wheels.xyz[wheel_indices, 1] - wx[base_j, 1]),
        ('Reported angular velocity', 'rad/s', fused.wz[indices], wheels.wz[wheel_indices]),
    ]
    for ax, (title, ylabel, a, b) in zip(axes, plots):
        ax.plot(ms / 1e3, a, '.-', ms=3, lw=1.2, label='/rover/odom')
        ax.plot(wheel_ms / 1e3, b, '.-', ms=1.5, lw=0.9, label='/rover/wheels/odom (native samples)')
        ax.axvline(0, linestyle='--', color='k', lw=0.9)
        ax.set(ylabel=ylabel, title=title)
        ax.grid(alpha=0.25)
        ax.legend(loc='best', fontsize=8)
    axes[-1].set_xlabel('Time relative to suspicious timestamp (s)')
    fig.suptitle('Fused vs wheel odometry near velocity spike')
    fig.savefig(output_dir / 'odometry_comparison.png', dpi=160)
    plt.close(fig)
    print(f'\nSaved: {csv_path}')
    print(f'Saved: {output_dir / "odometry_comparison.png"}')


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument('--bag', type=Path, required=True,
                        help='ROS 2 bag directory containing metadata.yaml and .mcap files')
    parser.add_argument('--center-ns', type=int, default=1792423525098009439,
                        help='Suspicious odometry header timestamp (integer nanoseconds)')
    parser.add_argument('--window-s', type=float, default=1.5,
                        help='Half width of diagnostic window')
    parser.add_argument('--max-bracket-s', type=float, default=0.08,
                        help='Maximum gap between bracketing wheel timestamps for interpolation')
    parser.add_argument('--output-dir', type=Path, default=Path('results/rhe/odom_comparison'))
    args = parser.parse_args()
    if args.window_s <= 0 or args.max_bracket_s <= 0:
        parser.error('Window sizes must be positive')
    try:
        series = read_bag(args.bag)
        run_comparison(series[FUSED], series[WHEELS],
                       center_ns=args.center_ns, window_s=args.window_s,
                       max_bracket_s=args.max_bracket_s, output_dir=args.output_dir)
    except (ValueError, FileNotFoundError) as e:
        parser.exit(1, f'ERROR: {e}\n')


if __name__ == '__main__':
    main()
