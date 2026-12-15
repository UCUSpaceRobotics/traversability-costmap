#!/usr/bin/env python3
"""Figure 1, hero: validation frame 1329 (cinema, rocks 2-4 m ahead). Left: camera image with the driven path,
dots coloured by the measured vibration label. Right: combined costmap (max of learned cost at 0.5 m/s and
geometry within 3 m), same colour scale. Data: cache/frame_1329.npz from poster_maps.py (showcase frame, row 2e)."""
import matplotlib.pyplot as plt
import numpy as np

from style import CMAP, COL_W, VMAX, VMIN, cost_colorbar, costmap_panel, scale_bar, load_frame, note, save

f = load_frame(1329)
x0, x1 = 140, 500  # square crop around the path (image is 640 x 360)
fig = plt.figure(figsize=(COL_W, COL_W * .74), layout='constrained')
gs = fig.add_gridspec(2, 2, height_ratios=[1, .045], width_ratios=[1, .8])
ax = fig.add_subplot(gs[0, 0])
ax.imshow(f['rgb'][:, x0:x1])
ok = f['in_front'] & np.isfinite(f['label'])
u, v = f['uv'][:, ok]
ax.scatter(u - x0, v, c=f['label'][ok], cmap=CMAP, vmin=VMIN, vmax=VMAX, s=22, edgecolors='white', linewidths=.4)
ax.set(xlim=(0, x1 - x0), ylim=(360, 0))
ax.axis('off')
ax.set_title('камера, пройдений шлях', loc='left')
ax = fig.add_subplot(gs[0, 1])
im = costmap_panel(ax, f['combined'], f['extent'], f['states'], xlim=(3, -3), ylim=(-0.8, 6.6), axes=False)
scale_bar(ax, x=2.6, y=-.55)
ax.set_title('карта вартості', loc='left')
cost_colorbar(fig, fig.add_subplot(gs[1, :]), im)
note(fig)
save(fig, 'fig01_hero')
