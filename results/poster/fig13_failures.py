#!/usr/bin/env python3
"""Figure 13, known failures on validation frame 119 (smooth cinema floor):
(a) the rover's own wheel is in the camera's depth, so the geometry layer marks a false obstacle ~0.6 m
    front-left (open item: rover-body mask); camera crop | combined costmap zoom.
(b) beyond ~3 m the depth is noisy and the step-height map shows stripes on a flat floor; this is why
    geometry is used only within 3 m (dashed). Grey = no depth.
Data: cache/frame_119.npz from poster_maps.py (showcase frame, rows 2 and 2e)."""
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Circle, Ellipse

from style import ACCENT, COL_W, GREY_LIGHT, INK, cost_colorbar, costmap_panel, load_frame, note, save

f = load_frame(119)
STEP_CMAP = LinearSegmentedColormap.from_list('step', plt.get_cmap('Purples')(np.linspace(.2, 1, 256)))  # 0 cm is not white
fig = plt.figure(figsize=(COL_W, COL_W * 1.42), layout='constrained')
gs = fig.add_gridspec(4, 2, height_ratios=[1, .05, 1.25, .05], width_ratios=[1.1, 1])

ax = fig.add_subplot(gs[0, 0])
crop = f['rgb'][150:360, 0:240].astype(float) / 255
ax.imshow(crop ** .6)  # brightened: the cinema frames are dark
ax.add_patch(Ellipse((28, 103), 80, 90, fill=False, ec=ACCENT, lw=3))
ax.axis('off')
ax.set_title('а) колесо ровера в кадрі', loc='left')
ax = fig.add_subplot(gs[0, 1])
im = costmap_panel(ax, f['combined'], f['extent'], xlim=(1.6, -1.6), ylim=(-.6, 2.4))
ax.add_patch(Circle((.55, .6), .32, fill=False, ec=ACCENT, lw=3))
ax.set_title('хибна перешкода', loc='left')
cost_colorbar(fig, fig.add_subplot(gs[1, :]), im)

ax = fig.add_subplot(gs[2, :])
ax.set_facecolor(GREY_LIGHT)
e = f['extent']
st = ax.imshow(np.where(np.isfinite(f['step']), f['step'] * 100, np.nan), extent=e, origin='upper',
               cmap=STEP_CMAP, vmin=0, vmax=10)
t = np.linspace(0, np.pi, 100)
ax.plot(3 * np.cos(t), 3 * np.sin(t), ls='--', color=INK, lw=2)
ax.text(-3.25, .1, '3 м', ha='left', va='bottom')
ax.plot(0, 0, marker='^', color=INK, ms=11, mec='white', mew=1.2)
ax.set(xlim=(4.5, -4.5), ylim=(-.6, 7.2), aspect='equal', xlabel='вбік, м', ylabel='вперед, м')
ax.set_xticks([4, 2, 0, -2, -4], labels=['4', '2', '0', '−2', '−4'])
ax.set_yticks([0, 2, 4, 6])
ax.set_title('б) смуги глибини далі 3 м', loc='left')
cb = fig.colorbar(st, cax=fig.add_subplot(gs[3, :]), orientation='horizontal')
cb.outline.set_visible(False)
cb.set_label('висота сходинки, см; сіре — немає глибини')
note(fig)
save(fig, 'fig13_failures')
