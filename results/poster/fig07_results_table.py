#!/usr/bin/env python3
"""Figure 7, results table: error vs the vibration label per terrain (mean squared, lower = better) and
stones-vs-ground AUC (higher = better) for the model and baselines, plus the label's noise floor.
Data: results/evaluation/vib_cal_epoch2/metrics.json (calibrated model, epoch 2) and
results/label_checks/results.json (noise floor 0.014). Writes figures/fig07_results_table.{csv,png,pdf}.
Geometry has other units (step height / roughness), so it has an AUC but no error; its AUC is roughness (best of
the three features; step 0.71, slope 0.65). The label row's AUC is the label's own separation (upper reference)."""
import json

import matplotlib.pyplot as plt
import pandas as pd

from style import ACCENT_LIGHT, COL_W, GRID, HIGHER, INK, INK2, LOWER, OUT, REPO, note, num, save

m = json.loads((REPO / 'results/evaluation/vib_cal_epoch2/metrics.json').read_text())
floor = json.loads((REPO / 'results/label_checks/results.json').read_text())['repeatability']['noise_floor_mse']
TER = ['all', 'ground', 'stones', 'leaves', 'grass']
ROWS = [('model', 'модель (наша)', 'model'), ('speed_only', 'лише швидкість', 'speed_only'),
        ('constant', 'константа', 'constant'), ('geometry', 'лише геометрія', 'geo_rough'),
        ('label', 'сама мітка', 'label_itself')]
rows = []
for key, name, auc_key in ROWS:
    r = {'row': key, 'назва': name}
    for t in TER:
        r[f'mse_{t}'] = m[t][key]['mse'] if key in m[t] and 'mse' in m[t][key] else None
    r['auc_stones_vs_ground'] = m['auc_stones_vs_ground'][auc_key]
    rows.append(r)
rows.append({'row': 'noise_floor', 'назва': 'межа шуму мітки', 'mse_all': floor, 'auc_stones_vs_ground': None})
df = pd.DataFrame(rows)
OUT.mkdir(exist_ok=True)
df.to_csv(OUT / 'fig07_results_table.csv', index=False, float_format='%.4f')

# Rendered transposed (models as columns): 7 columns at 14 pt do not fit a 12.5 cm column.
MOD = [('model', 'наша\nмодель'), ('speed_only', 'лише\nшвид-\nкість'), ('constant', 'кон-\nстан-\nта'),
       ('geometry', 'лише\nгео-\nметрія'), ('label', 'сама\nмітка')]
LINES = [('mse_all', 'усі'), ('mse_ground', 'ґрунт'), ('mse_stones', 'каміння'), ('mse_leaves', 'листя'),
         ('mse_grass', 'трава'), ('auc_stones_vs_ground', 'каміння/ґрунт')]
t = df.set_index('row')
xs = [.0, .35, .5, .64, .79, .92]
fig = plt.figure(figsize=(COL_W, COL_W * .85))
ax = fig.add_axes([0, 0, 1, 1])
ax.axis('off')
ax.set(xlim=(0, 1), ylim=(9.4, -1.2))
ax.fill_between([xs[1] - .075, xs[1] + .075], -1.1, 9.1, color=ACCENT_LIGHT, alpha=.45, lw=0)
for x, (k, h) in zip(xs[1:], MOD):
    ax.text(x, -.3, h, ha='center', va='center', weight='bold' if k == 'model' else 'normal', color=INK if k == 'model' else INK2)
ax.text(0, 1.3, 'похибка (СКП), ' + LOWER, ha='left', va='center', weight='bold')
ax.text(0, 7.6, 'AUC, ' + HIGHER, ha='left', va='center', weight='bold')
y = 1.3
for c, name in LINES:
    y += 1 if c != 'auc_stones_vs_ground' else 2.3
    ax.axhline(y + .5, color=GRID, lw=1)
    ax.text(0, y, name, ha='left', va='center')
    vals = {k: t.loc[k, c] for k, _ in MOD}
    comp = [vals[k] for k in ('model', 'speed_only', 'constant', 'geometry') if pd.notna(vals[k])]
    best = min(comp) if c.startswith('mse') else max(comp)
    for x, (k, _) in zip(xs[1:], MOD):
        v = vals[k]
        s = '—' if pd.isna(v) else num(v, 3 if c.startswith('mse') else 2)
        if k == 'label' and c == 'mse_all':
            s = num(floor, 3) + '*'
        ax.text(x, y, s, ha='center', va='center', color=INK if k == 'model' else INK2,
                weight='bold' if pd.notna(v) and v == best and k != 'label' else 'normal')
note(fig, '* межа шуму мітки: розбіжність двох проїздів того самого місця (кінотеатр).\n'
          'AUC: 0,5 — навмання, 1 — ідеально. Жирне — найкраще серед моделі й базових ліній; геометрія — шорсткість.')
save(fig, 'fig07_results_table')
