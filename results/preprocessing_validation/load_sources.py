"""Read the three odometry sources, IMU gyro and commands of one bag, all as base_footprint.

Shared by the diagnostics in this directory. Read-only on data/raw.
ZED odometry reports ^odom T_zed2i_camera_link; it is re-expressed as
^odom T_base_footprint with the static TF chain (no dynamic tilt), i.e.
T_odom_base = T_odom_cam @ inv(T_base_cam). Its twist (child frame) is rotated
into the base frame; the lever arm only adds a lateral term, so base vx is exact.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from rosbags.highlevel import AnyReader
from scipy.spatial.transform import Rotation

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / 'preprocessing'))
from src.base import cam2base_from_tf, tf_to_matrix  # noqa: E402
from src.labels.rhe_pipeline import get_command, Odom  # noqa: E402

FUSED, WHEELS, ZED = '/rover/odom', '/rover/wheels/odom', '/rover/zed2i/odom'
IMU, CMD = '/rover/zed2i/imu/data', '/rover/cmd_vel'
SOURCES = {'fused': FUSED, 'wheels': WHEELS, 'zed': ZED}


def stamp(msg) -> int:
    return int(msg.header.stamp.sec) * 1_000_000_000 + int(msg.header.stamp.nanosec)


def load(bag: Path) -> dict:
    raw = {k: [] for k in SOURCES}
    imu, commands, static = [], [], {}
    topics = {FUSED, WHEELS, ZED, IMU, CMD, '/tf_static'}
    with AnyReader([bag]) as reader:
        conns = [c for c in reader.connections if c.topic in topics]
        for conn, rx, data in reader.messages(connections=conns):
            m = reader.deserialize(data, conn.msgtype)
            if conn.topic == CMD:
                commands.append(get_command(m, rx))
            elif conn.topic == '/tf_static':
                for t in m.transforms:
                    static[(t.header.frame_id.lstrip('/'), t.child_frame_id.lstrip('/'))] = tf_to_matrix(t.transform)
            elif conn.topic == IMU:
                q, w = m.orientation, m.angular_velocity
                imu.append((stamp(m), q.x, q.y, q.z, q.w, w.x, w.y, w.z))
            else:
                name = next(k for k, v in SOURCES.items() if v == conn.topic)
                p, q, tw = m.pose.pose.position, m.pose.pose.orientation, m.twist.twist
                raw[name].append((stamp(m), rx, p.x, p.y, p.z, q.x, q.y, q.z, q.w,
                                  tw.linear.x, tw.linear.y, tw.linear.z,
                                  tw.angular.x, tw.angular.y, tw.angular.z,
                                  m.header.frame_id.lstrip('/'), m.child_frame_id.lstrip('/'),
                                  np.asarray(m.pose.covariance).reshape(6, 6).diagonal().copy()))
    out = {'commands': commands, 'static_tf': static, 'frames': {}, 'pose_cov_diag': {}}
    for name, rows in raw.items():
        if not rows:
            continue
        frames = {(r[15], r[16]) for r in rows}
        out['frames'][name] = sorted(frames)
        t = np.array([r[0] for r in rows], dtype=np.int64)
        rx = np.array([r[1] for r in rows], dtype=np.int64)
        a = np.array([r[2:15] for r in rows], dtype=float)
        T = np.repeat(np.eye(4)[None], len(a), 0)
        T[:, :3, :3] = Rotation.from_quat(a[:, 3:7]).as_matrix()
        T[:, :3, 3] = a[:, 0:3]
        v_lin, v_ang = a[:, 7:10], a[:, 10:13]
        child = rows[0][16]
        if child != 'base_footprint':
            base_cam = cam2base_from_tf(static, child, 'base_footprint')  # ^base T_child
            T = T @ np.linalg.inv(base_cam)
            v_lin = v_lin @ base_cam[:3, :3].T
            v_ang = v_ang @ base_cam[:3, :3].T
        R = T[:, :3, :3]
        out[name] = dict(t=t, rx=rx, x=T[:, 0, 3], y=T[:, 1, 3], z=T[:, 2, 3],
                         yaw=np.arctan2(R[:, 1, 0], R[:, 0, 0]),
                         quat_xyzw=Rotation.from_matrix(R).as_quat(),
                         vx=v_lin[:, 0], wz=v_ang[:, 2], child=child)
        out['pose_cov_diag'][name] = (rows[0][17], rows[-1][17])
    if imu:
        a = np.array(imu, dtype=float)
        t = np.array([r[0] for r in imu], dtype=np.int64)
        # Yaw rate about gravity: rotate the body gyro with the IMU's own attitude.
        w_world = Rotation.from_quat(a[:, 1:5]).apply(a[:, 5:8])
        out['imu'] = dict(t=t, wz=w_world[:, 2])
    return out


def as_rhe_odom(src: dict, min_dt_s: float = 0.045) -> list[Odom]:
    """rhe_pipeline.Odom list, thinned to ~20 Hz so all sources share a sampling rate."""
    keep, last = [], None
    for i, t in enumerate(src['t']):
        if last is None or t - last >= min_dt_s * 1e9:
            keep.append(i)
            last = t
    out = []
    for i in keep:
        q = src['quat_xyzw'][i]
        out.append(Odom(t_ns=int(src['t'][i]), rx_ns=int(src['rx'][i]), frame='odom', child='base_footprint',
                        p=np.array([src['x'][i], src['y'][i], src['z'][i]]),
                        q=np.array([q[3], q[0], q[1], q[2]]),
                        measured=np.array([src['vx'][i], src['wz'][i]]), used_receive_stamp=False))
    return out


def bag_path(session: str, bag: str) -> Path:
    return REPO / 'data' / 'raw' / session / bag
