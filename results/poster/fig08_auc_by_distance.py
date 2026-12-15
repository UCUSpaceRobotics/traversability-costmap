#!/usr/bin/env python3
"""Figure 8, stones-vs-ground AUC by distance from the rover (0-2, 2-4, 4-8 m along the driven path): the learned
model vs geometry-only features (step height, roughness), and below it the share of path points that have depth
(geometry coverage; the learned model always covers 100%). Data: results/evaluation/vib_cal_epoch2/metrics.json,
key by_distance (step, slope and roughness share one coverage per band within 0.1%)."""
import json

import matplotlib.pyplot as plt
import numpy as np

from style import ACCENT, COL_W, GREY, GREY_LIGHT, HIGHER, INK, INK2, REPO, comma_axis, note, num, save

d = json.loads((REPO / 'results/evaluation/vib_cal_epoch2/metrics.json').read_text())['by_distance']
bands, ticks = ['0-2 m', '2-4 m', '4-8 m'], ['0–2 м', '2–4 м', '4–8 м']
series = [('model', 'наша модель', ACCENT), ('geo_step', 'геометрія: сходинка', GREY),
          ('geo_rough', 'геометрія: шорсткість', GREY_LIGHT)]
fig, (ax, bx) = plt.subplots(2, 1, figsize=(COL_W, COL_W * 1.05), layout='constrained', sharex=True,
                             gridspec_kw=dict(height_ratios=[2.4, 1]))
x, w = np.arange(len(bands)), .27
for i, (k, name, c) in enumerate(series):
    v = np.array([d[b]['auc_stones_vs_ground'][k] for b in bands])
    ax.bar(x + (i - 1) * w, v - .5, w - .03, bottom=.5, color=c, label=name)
    for xi, vi in zip(x + (i - 1) * w, v):
        ax.text(xi, vi + .008, num(vi, 2).lstrip('0'), ha='center', va='bottom', color=INK if k == 'model' else INK2)
ax.set_ylim(.5, 1.04)
ax.set_yticks([.5, .6, .7, .8, .9, 1])
comma_axis(ax, 'y', 1)
ax.set_ylabel('AUC, ' + HIGHER)
ax.legend(loc='lower center', bbox_to_anchor=(.5, 1.0), ncol=1, handlelength=1, borderaxespad=.2)

cov = np.array([d[b]['coverage']['geo_step'] for b in bands]) * 100
bx.bar(x - w / 2, 100, w - .03, color=ACCENT)
bx.bar(x + w / 2, cov, w - .03, color=GREY)
for xi, c in zip(x, cov):
    bx.text(xi + w / 2, c + 3, f'{c:.0f}', ha='center', va='bottom', color=INK2)
    bx.text(xi - w / 2, 103, '100', ha='center', va='bottom', color=INK)
bx.set_ylim(0, 135)
bx.set_yticks([0, 50, 100])
bx.set_ylabel('покриття, %')
bx.set_xticks(x, ticks)
bx.set_xlabel('відстань від ровера вздовж шляху')
note(fig, 'AUC: каміння проти ґрунту; 0,5 — навмання, 1 — ідеально.\n'
          'Покриття — частка точок шляху з даними глибини.')
save(fig, 'fig08_auc_by_distance')
