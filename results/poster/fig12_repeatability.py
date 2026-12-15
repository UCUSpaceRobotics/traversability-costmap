#!/usr/bin/env python3
"""Figure 12, label repeatability: vibration label on pass A vs pass B over the same spot (< 0.15 m apart, > 20 s
apart, speeds within 0.1 m/s; 14 cinema recordings). Pearson r and the noise floor (half the mean squared pass
difference = the lowest error any model can reach on this label) are recomputed from the pairs and must match
results/label_checks/results.json. Data: cache/repeat_pairs.csv from repeat_pairs.py."""
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from style import ACCENT, COL_W, HERE, INK, INK2, REPO, comma_axis, note, num, save

p = pd.read_csv(HERE / 'cache/repeat_pairs.csv')
ref = json.loads((REPO / 'results/label_checks/results.json').read_text())['repeatability']
r = np.corrcoef(p.a, p.b)[0, 1]
floor = ((p.a - p.b) ** 2).mean() / 2
assert len(p) == ref['n_pairs'] and abs(r - ref['pearson_r_between_passes']) < 1e-6 and abs(floor - ref['noise_floor_mse']) < 1e-6
lo, hi = ref['noise_floor_ci']
fig, ax = plt.subplots(figsize=(COL_W, COL_W * .95), layout='constrained')
ax.scatter(p.a, p.b, s=9, color=ACCENT, alpha=.25, lw=0, rasterized=True)
ax.plot([0, 1], [0, 1], color=INK, lw=1.5, ls='--')
ax.text(.97, .86, 'A = B', ha='right', va='top', color=INK)
ax.set(xlim=(0, 1), ylim=(0, 1), aspect='equal', xticks=[0, .5, 1], yticks=[0, .5, 1])
comma_axis(ax, 'both', 1)
ax.set_xlabel('мітка вібрації, проїзд A')
ax.set_ylabel('мітка вібрації, проїзд B')
ax.text(.03, .97, f'r = {num(r, 2)}  ' + '↑ краще\n'
        f'межа шуму: СКП {num(floor, 3)}\n({num(lo, 3)}–{num(hi, 3)}) ↓ краще\n' + f'{len(p):,} пар точок'.replace(',', '\u2009'),
        transform=ax.transAxes, ha='left', va='top', color=INK, linespacing=1.4)
note(fig, 'Одне місце, два проїзди (< 0,15 м, > 20 с між ними); 14 записів у кінотеатрі.\n'
          'Межа шуму — найменша похибка, яку може мати будь-яка модель.', caveat=False)
save(fig, 'fig12_repeatability')
