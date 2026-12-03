"""EXPLORATORY "safe speed" label from vibration (results/label_experiments PLAN.md §6, E8).

vib = RMS of gravity-axis IMU acceleration high-passed at 2 Hz over a 3 s window; v = ZED path speed
(base_footprint) over the same window; k = vib / v^ALPHA; v_max = (A_LIM / k)^(1/ALPHA);
label = clip(v_max / 1 m/s, 0, 1). Windows are centred on the returned timestamps.
NaN where v < 0.2 m/s or the window has an IMU gap. The label failed E8's held-out
speed-independence check (|rho| 0.33 > 0.3) and A_LIM is a placeholder.
"""
import numpy as np
from rosbags.highlevel import AnyReader
from scipy.signal import butter, sosfiltfilt
from scipy.spatial.transform import Rotation

from ..base import cam2base_from_tf, tf_to_matrix

ALPHA = 1.7109617675419702  # frozen: results/label_experiments/e8/results.json, commit 17b41cc
A_LIM = 7.597251300964794   # frozen placeholder: 95th percentile of asphalt k, same file
ZED_TOPIC, IMU_TOPIC = '/rover/zed2i/odom', '/rover/zed2i/imu/data'
HZ, WIN_S, MIN_SPEED, MAX_IMU_GAP_S = 100, 3.0, 0.2, 0.05


def _stamp(msg):
    return int(msg.header.stamp.sec) * 1_000_000_000 + int(msg.header.stamp.nanosec)


def read_zed_imu(bag):
    """ZED odometry re-expressed in base_footprint via /tf_static, and IMU (t, quat xyzw, accel)."""
    zed, imu, static = [], [], {}
    with AnyReader([bag]) as reader:
        conns = [c for c in reader.connections if c.topic in (ZED_TOPIC, IMU_TOPIC, '/tf_static')]
        for conn, _, raw in reader.messages(connections=conns):
            m = reader.deserialize(raw, conn.msgtype)
            if conn.topic == '/tf_static':
                for t in m.transforms:
                    static[(t.header.frame_id.lstrip('/'), t.child_frame_id.lstrip('/'))] = tf_to_matrix(t.transform)
            elif conn.topic == ZED_TOPIC:
                p, q = m.pose.pose.position, m.pose.pose.orientation
                zed.append((_stamp(m), p.x, p.y, p.z, q.x, q.y, q.z, q.w, m.child_frame_id.lstrip('/')))
            else:
                q, a = m.orientation, m.linear_acceleration
                imu.append((_stamp(m), q.x, q.y, q.z, q.w, a.x, a.y, a.z))
    if len(zed) < 2 or len(imu) < 2:
        raise ValueError(f'{bag.name}: E8 label needs {ZED_TOPIC} and {IMU_TOPIC}')
    T = np.repeat(np.eye(4)[None], len(zed), 0)
    a = np.array([z[1:8] for z in zed], dtype=float)
    T[:, :3, :3] = Rotation.from_quat(a[:, 3:7]).as_matrix()
    T[:, :3, 3] = a[:, :3]
    if zed[0][8] != 'base_footprint':
        T = T @ np.linalg.inv(cam2base_from_tf(static, zed[0][8], 'base_footprint'))
    zt = np.array([z[0] for z in zed], dtype=np.int64)
    it = np.array([r[0] for r in imu], dtype=np.int64)
    return zt, T[:, 0, 3], T[:, 1, 3], it, np.array([r[1:] for r in imu], dtype=float)


def e8_labels(bag):
    """(t_ns, label) on a 100 Hz grid; each value describes the 3 s window centred on t_ns."""
    zt, x, y, it, imu = read_zed_imu(bag)
    g = np.arange(max(zt[0], it[0]), min(zt[-1], it[-1]), 1e9 / HZ).astype(np.int64)
    rel = lambda t: (t - g[0]) / 1e9  # noqa: E731
    W = int(WIN_S * HZ)
    path = np.interp(rel(g), rel(zt), np.cumsum(np.r_[0., np.hypot(np.diff(x), np.diff(y))]))
    acc_z = np.interp(rel(g), rel(it), Rotation.from_quat(imu[:, :4]).apply(imu[:, 4:7])[:, 2])
    c = np.r_[0., np.cumsum(sosfiltfilt(butter(4, 2., 'highpass', fs=HZ, output='sos'), acc_z) ** 2)]
    gaps = np.r_[0., np.cumsum(np.diff(it) / 1e9 > MAX_IMU_GAP_S)]
    gap_count = np.interp(rel(g), rel(it), gaps)  # rises inside an IMU gap
    ends = np.arange(W, len(g))  # window = grid samples [end-W, end]
    speed = (path[ends] - path[ends - W]) / WIN_S
    vib = np.sqrt((c[ends] - c[ends - W]) / W)
    k = vib / np.maximum(speed, 1e-6) ** ALPHA
    label = np.clip((A_LIM / np.maximum(k, 1e-12)) ** (1 / ALPHA), 0, 1)
    bad = (speed < MIN_SPEED) | (gap_count[ends] != gap_count[ends - W]) | ~np.isfinite(label)
    return g[ends - W // 2], np.where(bad, np.nan, label)


def at(stamps_ns, series):
    """Label for each pose: nearest centred-window value (grid is 10 ms); NaN outside the series."""
    t, v = series
    i = np.clip(np.searchsorted(t, stamps_ns), 1, len(t) - 1)
    i -= (stamps_ns - t[i - 1]) < (t[i] - stamps_ns)
    out = v[i].astype(float)
    out[(stamps_ns < t[0]) | (stamps_ns > t[-1])] = np.nan
    return out
