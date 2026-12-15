#!/usr/bin/env python3
"""Figure 10, progression: validation frame 1329 (cinema, rocks 2-4 m ahead), costmap only, after each change:
old fine-tune (E8 epoch 5; another label, shown as 1 - safe speed) -> vibration cost (epoch 3) -> calibrated
camera (epoch 2) -> combined with geometry (max, geometry within 3 m). Speed-conditioned maps at 0.5 m/s.
Data: cache/frame_1329.npz from poster_maps.py (the same frames as results/showcase 0, 1, 2a, 2e)."""
import matplotlib.pyplot as plt

from style import COL_W, cost_colorbar, costmap_panel, load_frame, note, save, scale_bar

f = load_frame(1329)
panels = [('map_old', '1  старе дотренування*'), ('map_vib', '2  вібраційна мітка'),
          ('map_cal', '3  калібрована камера'), ('combined', '4  + геометрія (max)')]
fig = plt.figure(figsize=(COL_W, COL_W * 1.3), layout='constrained')
gs = fig.add_gridspec(3, 2, height_ratios=[1, 1, .06])
for i, (key, title) in enumerate(panels):
    ax = fig.add_subplot(gs[i // 2, i % 2])
    im = costmap_panel(ax, f[key], f['extent'], f['states'], xlim=(3, -3), ylim=(-0.8, 6.6), axes=False)
    ax.set_title(title, loc='left')
    if i == 0:
        scale_bar(ax, x=2.6, y=-.55)
cost_colorbar(fig, fig.add_subplot(gs[2, :]), im)
note(fig, '* інша мітка: 1 − безпечна швидкість')
save(fig, 'fig10_progression')
