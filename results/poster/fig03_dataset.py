#!/usr/bin/env python3
"""Figure 3, dataset: minutes of driving (ZED speed > 0.2 m/s) per site x terrain, stacked train | validation.
Data: results/label_experiments/windows/*.csv + terrain_segments.csv + data/manifest.csv (see data.py).
Known overstatement: 20261119_135544 is tagged asphalt only in the manifest but drives ~25 s over leaves/grass.
Validation = two whole reserved recordings (cinema 20261019_160254, park 20261119_135047)."""
import matplotlib.pyplot as plt
import pandas as pd

from data import DT, driving_windows
from style import ACCENT, ACCENT_LIGHT, COL_W, INK, INK2, OUT, SITE_UA, TERRAIN_UA, note, num, save

d = driving_windows()
MAIN = {('cinema', 'ground'), ('cinema', 'stones'), ('park', 'asphalt'), ('park', 'leaves'), ('park', 'grass')}
# Annotated terrains with < 1.1 min each (debris, cobbles, pavers, ground+leaves, park ground) are folded into 'other'.
d['terrain'] = [t if (s, t) in MAIN or t == 'unannotated' else 'other' for s, t in zip(d.site, d.terrain)]
t = (d.groupby(['site', 'terrain', 'split']).size() * DT / 60).unstack('split', fill_value=0)
order = [('cinema', 'ground'), ('cinema', 'stones'), ('cinema', 'other'), ('cinema', 'unannotated'),
         ('park', 'leaves'), ('park', 'asphalt'), ('park', 'grass'), ('park', 'other'), ('park', 'unannotated')]
t = t.reindex([o for o in order if o in t.index]).fillna(0)
OUT.mkdir(exist_ok=True)
t.round(2).to_csv(OUT / 'fig03_dataset.csv')
names = [{**TERRAIN_UA, 'other': 'інше', 'unannotated': 'не розмічено'}[te] for _, te in t.index]
fig, ax = plt.subplots(figsize=(COL_W, COL_W * .95), layout='constrained')
y = range(len(t))[::-1]
y = [i + (1.0 if s == 'cinema' else 0) for i, (s, _) in zip(y, t.index)]  # gap between sites
ax.barh(y, t['train'], color=ACCENT, height=.72, label='навчання')
ax.barh(y, t['val'], left=t['train'], color=ACCENT_LIGHT, height=.72, label='валідація', edgecolor='white', lw=2)
for yi, (k, r) in zip(y, t.iterrows()):
    ax.text(r.sum() + 1, yi, num(r.sum(), 0) if r.sum() >= 1 else '<1', va='center', color=INK2)
ax.set_yticks(y, names)
for s, label in SITE_UA.items():
    ys = [yi for yi, (si, _) in zip(y, t.index) if si == s]
    ax.text(0, max(ys) + .8, label, ha='left', va='center', weight='bold', color=INK)
ax.set_xlabel('хвилин руху')
ax.set_ylim(-.6, max(y) + 1.2)
ax.legend(loc='lower right', handlelength=1)
note(fig, 'Валідація — два цілі окремі записи; рух: швидкість > 0,2 м/с;\nінше — уламки, бруківка, плитка (< 1,1 хв кожне).', caveat=False)
assert abs(t.values.sum() - len(d) * DT / 60) < 1e-6, 'a terrain fell out of the figure'
save(fig, 'fig03_dataset')
print(t.round(1), t.sum().round(1))
