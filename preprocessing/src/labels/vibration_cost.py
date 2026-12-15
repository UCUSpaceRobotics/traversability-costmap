"""Vibration-cost labels (ROADMAP Change 1); costs: 0 = smooth, higher = rougher.
Step 1a compared band_power and var_cost; the trained label is log_cost(band_power), via vibration_labels();
at() looks it up for each pose.

Input: windows of vertical (gravity-axis) acceleration in m/s², shape (..., n). Both papers use the
robot's z-axis acceleration (HDIF Sec. III-A, Zhu Sec. 2.2). Our IMU sits in the ZED, pitched ~17°
down (body-frame z mean 9.36, x mean -2.8 m/s² on a cinema bag), so callers rotate the IMU sample into
the world frame with the IMU orientation and take z, as the E5a / E8 labels already do.
"""
from pathlib import Path

import numpy as np
import yaml
from rosbags.highlevel import AnyReader
from scipy.signal import welch
from scipy.special import erfc
from scipy.spatial.transform import Rotation

CONSTANTS = yaml.safe_load((Path(__file__).resolve().parents[3] / 'config' / 'vibration_cost.yaml').read_text())
IMU_TOPIC, HZ, MAX_IMU_GAP_S = '/rover/zed2i/imu/data', 100, 0.05

BAND_HZ = (1., 30.)  # HDIF Sec. III-A eq. (1): 1-30 Hz "highly correlates with human-labeled roughness"; < our 50 Hz Nyquist
WIN_S = 1.0  # HDIF Sec. III-D: one second of IMU data. HDIF takes the last second; we centre it on the pose (±0.5 s, as E8)
# so the label describes where the rover is, not the 0.3-1 m it drove before reaching it.
ZHU_FRAMES = 5  # Zhu Sec. 2.4: average over "five consecutive frames" of IMU data at each position


def band_power(win, hz):
    """HDIF Sec. III-A eq. (1): integral of the Welch PSD of vertical acceleration over BAND_HZ, in (m/s²)².

    Welch segment length is not given in HDIF. Ours: 0.5 s segments, 50% overlap, so a 1 s window at
    100 Hz averages 3 segments (the point of Welch over a single periodogram). Bin width is then 2 Hz,
    so the band actually covers 2-30 Hz; below 2 Hz is driving motion (accelerating, pitching), which
    our E5a label also removed with a 2 Hz high-pass. Mean (gravity) is removed by Welch's detrend.
    """
    n = min(win.shape[-1], int(hz / 2))
    f, p = welch(win, fs=hz, nperseg=n, noverlap=n // 2, axis=-1)
    band = (f >= BAND_HZ[0]) & (f <= BAND_HZ[1])
    return p[..., band].sum(-1) * (f[1] - f[0])


def normalise_band_power(p, scale):
    """HDIF App. A normalises the cost to [0, 1] with "statistics from recorded trajectories", no formula.
    Ours: divide by `scale` = 99th percentile of the training bags' band power, clip at 1. A plain
    max would let one pothole squash every other value towards 0."""
    return np.clip(p / scale, 0., 1.)


def var_cost(win, mu, sigma):
    """Zhu Sec. 2.2: |(a - mu)/sigma| is half-normal; each sample is taken as VaR_alpha and its risk level
    alpha = P[|Z| > z] = erfc(z / sqrt 2) (1 = lowest cost). Averaged over the window (Sec. 2.4) and
    returned as 1 - alpha so higher = rougher, like band_power.
    mu, sigma: Zhu derive them from "data recorded during a steady motion"; the caller supplies them.
    Note: on terrain whose vibration matches (mu, sigma) the mean alpha is 0.5 (alpha of a matching
    sample is uniform on [0, 1]), so typical terrain sits at cost 0.5, not 0.
    """
    return 1. - erfc(np.abs(win - mu) / sigma / np.sqrt(2.)).mean(-1)


def log_cost(p, c=CONSTANTS):
    """The trained label: log band power, 1st training percentile -> 0, 99th -> cost_at_p99 (0.9), capped to [0, 1].
    Log because band power spans 3 orders of magnitude (0.03-75 (m/s²)²) and a linear scale squashes
    all ground into the bottom 5%. Constants are fixed in config/vibration_cost.yaml."""
    lo, hi = np.log(c['band_power_p01'] + c['eps']), np.log(c['band_power_p99'] + c['eps'])
    return np.clip(c['cost_at_p99'] * (np.log(p + c['eps']) - lo) / (hi - lo), 0., 1.)


def vibration_labels(bag):
    """(t_ns, cost) on a 100 Hz grid; each cost describes the 1 s window centred on t_ns (see WIN_S).
    NaN where the window has an IMU gap. Vertical = world z from the IMU orientation (see module docstring)."""
    imu = []
    with AnyReader([bag]) as reader:
        for conn, _, raw in reader.messages(connections=[c for c in reader.connections if c.topic == IMU_TOPIC]):
            m = reader.deserialize(raw, conn.msgtype)
            q, a = m.orientation, m.linear_acceleration
            imu.append((int(m.header.stamp.sec) * 1_000_000_000 + int(m.header.stamp.nanosec), q.x, q.y, q.z, q.w, a.x, a.y, a.z))
    if len(imu) < 2:
        raise ValueError(f'{bag.name}: vibration label needs {IMU_TOPIC}')
    imu = np.array(imu, dtype=float)
    it = imu[:, 0].astype(np.int64)
    g = np.arange(it[0], it[-1], 1e9 / HZ).astype(np.int64)
    rel = lambda t: (t - g[0]) / 1e9  # noqa: E731
    acc_z = np.interp(rel(g), rel(it), Rotation.from_quat(imu[:, 1:5]).apply(imu[:, 5:8])[:, 2])
    gaps = np.interp(rel(g), rel(it), np.r_[0., np.cumsum(np.diff(it) / 1e9 > MAX_IMU_GAP_S)])  # rises inside a gap
    W = int(WIN_S * HZ)
    cost = log_cost(band_power(np.lib.stride_tricks.sliding_window_view(acc_z, W), HZ))
    return g[W // 2:len(g) - W + 1 + W // 2], np.where(gaps[W - 1:] == gaps[:len(g) - W + 1], cost, np.nan)


def at(stamps_ns, series):
    """Label for each pose: nearest centred-window value (grid is 10 ms); NaN outside the series."""
    t, v = series
    i = np.clip(np.searchsorted(t, stamps_ns), 1, len(t) - 1)
    i -= (stamps_ns - t[i - 1]) < (t[i] - stamps_ns)
    out = v[i].astype(float)
    out[(stamps_ns < t[0]) | (stamps_ns > t[-1])] = np.nan
    return out
