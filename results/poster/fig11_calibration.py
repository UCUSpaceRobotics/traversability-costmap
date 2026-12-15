#!/usr/bin/env python3
"""Figure 11, camera calibration (cinema): the driven path (next 8 s) drawn on the ground plane z = 0 of the camera
image with the old transform from the rover's TF (camera 37 deg down) and with the fitted one (floor-plane fit,
config/camera_calibration/2026-10-19_ucu-cinema.json: 0.50 m high, 16.9 deg down). Same frame and same path code
as the cinema-stones tile of results/camera_calibration/swap_paths.jpg (middle cinema-stones row of surfaces.csv;
path_in_frame from surface_check.py, heading-only as in the WayFASTER dataloader). Run from the repo root."""
import json
import sys

import cv2
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from style import ACCENT, COL_W, REPO, note, save

sys.path.insert(0, str(REPO / 'results/camera_calibration'))
from surface_check import DATA, decode_matrix, path_in_frame  # noqa: E402

f = pd.read_csv(REPO / 'results/camera_calibration/surfaces.csv')
g = f[(f.site == 'cinema') & (f.surface == 'stones')]
r = g.iloc[len(g) // 2]
row = pd.read_csv(DATA / r['clip'] / 'images.csv').iloc[r['frame']]
img = cv2.cvtColor(cv2.imread(str(DATA / r['clip'] / row.image)), cv2.COLOR_BGR2RGB)
K = decode_matrix(row.intrinsics, (3, 3))
old = decode_matrix(row.cam2base, (4, 4))
fit = np.array(json.loads((REPO / 'config/camera_calibration/2026-10-19_ucu-cinema.json').read_text()))
path = path_in_frame(r['clip'], r['t'])

fig, ax = plt.subplots(figsize=(COL_W, COL_W * .68), layout='constrained')
ax.imshow((img / 255) ** .7)  # brightened for print
for T, col, name in ((old, '#5E5D59', 'стара калібровка (TF ровера)'), (fit, ACCENT, 'підігнана до площини підлоги')):
    cam = np.linalg.inv(T) @ np.c_[path, np.zeros(len(path)), np.ones(len(path))].T
    ok = cam[2] > .3
    u, v = (K @ cam[:3, ok])[:2] / cam[2, ok]
    ax.plot(u, v, '-', color=col, lw=5, solid_capstyle='round', label=name,
            path_effects=[pe.Stroke(linewidth=8, foreground='white'), pe.Normal()])
ax.set(xlim=(0, img.shape[1]), ylim=(img.shape[0], 0))
ax.set_axis_off()
ax.legend(loc='upper center', bbox_to_anchor=(.5, -.01), ncol=1, handlelength=1.5)
note(fig, 'Шлях, яким ровер проїхав наступні 8 с, спроєктований на підлогу.\n'
          'Стара: камера нахилена на 37°; підігнана: 17°, висота 0,50 м.', caveat=False)
save(fig, 'fig11_calibration')
print(r['clip'], r['frame'])
