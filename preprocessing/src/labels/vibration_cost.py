"""Two candidate vibration-cost labels (ROADMAP Change 1). Both return a cost: 0 = smooth, higher = rougher.

Input: windows of vertical (gravity-axis) acceleration in m/s², shape (..., n). Both papers use the
robot's z-axis acceleration (HDIF Sec. III-A, Zhu Sec. 2.2). Our IMU sits in the ZED, pitched ~17°
down (body-frame z mean 9.36, x mean -2.8 m/s² on a cinema bag), so callers rotate the IMU sample into
the world frame with the IMU orientation and take z, as the E5a / E8 labels already do.
"""
import numpy as np
from scipy.signal import welch
from scipy.special import erfc

BAND_HZ = (1., 30.)  # HDIF Sec. III-A eq. (1): 1-30 Hz "highly correlates with human-labeled roughness"; < our 50 Hz Nyquist
WIN_S = 1.0  # HDIF Sec. III-D: "sliding window of the last one second" of IMU data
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
