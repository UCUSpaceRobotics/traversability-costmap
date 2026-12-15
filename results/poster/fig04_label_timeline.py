#!/usr/bin/env python3
"""Figure 4, label timeline: about 60 s of the cinema validation recording 20261019_160254 (ground -> stones ->
ground): vertical acceleration (IMU, world z, gravity removed), the vibration label (config/vibration_cost.yaml,
1 s window centred on the pose, computed by preprocessing/src/labels/vibration_cost.py), ZED speed, and the
annotated terrain (results/label_experiments/terrain_segments.csv) as shading. Clock: seconds since the first
RGB frame, as the annotation. CPU, ~20 s, needs data/raw. Run from the repo root."""
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from rosbags.highlevel import AnyReader
from scipy.spatial.transform import Rotation

from style import ACCENT, COL_W, GREY, GREY_LIGHT, INK, INK2, REPO, comma_axis, note, save

sys.path.insert(0, str(REPO / 'preprocessing'))
from src.labels.vibration_cost import CONSTANTS, IMU_TOPIC, vibration_labels  # noqa: E402

BAG, SESSION, T0, T1 = '20261019_160254_v0p5', '2026-10-19_ucu-cinema', 45, 105
path = REPO / 'data/raw' / SESSION / BAG
w = pd.read_csv(REPO / 'results/label_experiments/windows' / f'{BAG}.csv', usecols=['t_ns', 't_s', 'speed_zed'])
off = float(np.median(w.t_ns / 1e9 - w.t_s))  # absolute s -> annotation clock
segs = pd.read_csv(REPO / 'results/label_experiments/terrain_segments.csv').query('bag == @BAG')

imu = []
with AnyReader([path]) as r:
    for c, _, raw in r.messages(connections=[c for c in r.connections if c.topic == IMU_TOPIC]):
        m = r.deserialize(raw, c.msgtype)
        q, a = m.orientation, m.linear_acceleration
        imu.append((m.header.stamp.sec + m.header.stamp.nanosec * 1e-9, q.x, q.y, q.z, q.w, a.x, a.y, a.z))
imu = np.array(imu)
t_imu = imu[:, 0] - off
acc = Rotation.from_quat(imu[:, 1:5]).apply(imu[:, 5:8])[:, 2] - 9.81
t_lab, cost = vibration_labels(path)
t_lab = t_lab / 1e9 - off
v_at = np.interp(t_lab, w.t_s, w.speed_zed)
cost = np.where(v_at > CONSTANTS['min_speed_mps'], cost, np.nan)  # label is undefined when slow, as in training

fig, axes = plt.subplots(3, 1, figsize=(COL_W, COL_W * 1.15), layout='constrained', sharex=True,
                         gridspec_kw=dict(height_ratios=[1.1, 1, .8]))
for ax in axes:
    for s in segs.itertuples():
        if s.terrain == 'stones' and s.t_end > T0 and s.t_start < T1:
            ax.axvspan(max(s.t_start, T0), min(s.t_end, T1), color=GREY_LIGHT, alpha=.55, lw=0)
k = (t_imu >= T0) & (t_imu <= T1)
axes[0].plot(t_imu[k], acc[k], color=GREY, lw=.5)
axes[0].set_ylabel('прискорення\nвертик., м/с²')
k = (t_lab >= T0) & (t_lab <= T1)
axes[1].plot(t_lab[k], cost[k], color=ACCENT, lw=2)
axes[1].set(ylim=(0, 1), yticks=[0, .5, 1])
axes[1].set_ylabel('мітка\nвібрації')
comma_axis(axes[1], 'y', 1)
k = (w.t_s >= T0) & (w.t_s <= T1)
axes[2].plot(w.t_s[k], w.speed_zed[k], color=INK, lw=2)
axes[2].set(ylim=(0, .7), yticks=[0, .3, .6])
axes[2].set_ylabel('швидкість,\nм/с')
comma_axis(axes[2], 'y', 1)
axes[2].set_xlabel('час, с')
axes[2].set_xlim(T0, T1)
for s in segs.itertuples():
    mid = min(max((max(s.t_start, T0) + min(s.t_end, T1)) / 2, T0 + 5), T1 - 5)
    if s.t_end > T0 + 3 and s.t_start < T1 - 3:
        axes[0].text(mid, 1.02, {'stones': 'каміння', 'ground': 'ґрунт'}.get(s.terrain, s.terrain),
                     transform=axes[0].get_xaxis_transform(), ha='center', va='bottom', color=INK2)
note(fig, 'Сіра смуга — розмічене каміння. Валідаційний запис\n20261019_160254 (кінотеатр), обмеження 0,5 м/с.', caveat=False)
save(fig, 'fig04_label_timeline')
