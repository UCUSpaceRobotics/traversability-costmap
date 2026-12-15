#!/usr/bin/env python3
"""Figure 9, cost vs speed per terrain (restyle of results/evaluation/vib_cal_epoch2/speed_check.png): mean predicted
cost under the driven path if the rover drove at 0.3 / 0.5 / 0.8 m/s (model) next to the mean measured label of
path points actually driven at 0.2-0.4 / 0.4-0.6 / 0.6-0.9 m/s (label, drawn at 0.3 / 0.5 / 0.75).
Data: metrics.json key speed_check; point counts per speed bin from path_points.csv (not in git; if missing, no counts).
Bins with < 1000 path points are drawn hollow (few validation points above 0.6 m/s)."""
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from style import ACCENT, COL_W, GREY, INK2, REPO, TERRAIN_UA, comma_axis, note, save

EV = REPO / 'results/evaluation/vib_cal_epoch2'
sc = json.loads((EV / 'metrics.json').read_text())['speed_check']
BINS = ((.2, .4), (.4, .6), (.6, .9))
try:
    pp = pd.read_csv(EV / 'path_points.csv', usecols=['v', 'terrain'])
    counts = {t: [int(((x.v >= lo) & (x.v < hi)).sum()) for lo, hi in BINS] for t, x in pp.groupby('terrain')}
except FileNotFoundError:
    counts = {}
fig, axes = plt.subplots(2, 2, figsize=(COL_W, COL_W * 1.0), layout='constrained', sharex=True, sharey=True)
for ax, t in zip(axes.flat, ['ground', 'stones', 'leaves', 'grass']):
    s = sc[t]
    ax.plot([.3, .5, .8], [s[f'model_at_{v}'] for v in (.3, .5, .8)], '-o', color=ACCENT, lw=2.5, ms=8, label='модель')
    lab = [s[f'label_v_{lo}_{hi}'] for lo, hi in BINS]
    n = counts.get(t, [None] * 3)
    for xv, y, k in zip([.3, .5, .75], lab, n):
        if np.isfinite(y):
            few = k is not None and k < 1000
            ax.plot(xv, y, 's', ms=9, mfc='white' if few else GREY, mec=GREY, mew=2,
                    label='мітка' if xv == .3 else None)
    ax.set_title(TERRAIN_UA[t], loc='left')
    ax.set(ylim=(0, .8), xlim=(.2, .9), xticks=[.3, .5, .8], yticks=[0, .2, .4, .6, .8])
    ax.grid(axis='y')
    comma_axis(ax, 'both', 1)
axes[0, 0].legend(loc='upper left', handlelength=1.2, borderaxespad=0)
fig.supxlabel('швидкість, м/с')
fig.supylabel('вартість (0 — гладко, 1 — непрохідно)')
note(fig, 'Краще — коли модель близька до мітки.\nПорожні квадрати: < 1000 точок шляху на цій швидкості.')
save(fig, 'fig09_cost_vs_speed')
print({t: c for t, c in counts.items()})
