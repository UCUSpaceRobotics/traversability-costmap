#!/usr/bin/env python3
"""Accepted RHE mu/nu per terrain group and odometry source (from out/odometry/*/rhe_*.csv).
Usage: python label_distributions.py -> out/label_distributions.png, out/label_distributions.csv"""
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from odometry_sources import OUT, manifest_rows

terrain = {m['bag']: m['terrain'] for m in manifest_rows()}
frames = []
for f in sorted((OUT / 'odometry').glob('*/rhe_*.csv')):
    e = pd.read_csv(f)
    e = e[e.valid == 1].assign(bag=f.parent.name, source=f.stem[4:], terrain=terrain[f.parent.name])
    frames.append(e[['bag', 'source', 'terrain', 'mu', 'nu']])
d = pd.concat(frames)
stats = d.groupby(['terrain', 'source'])[['mu', 'nu']].describe(percentiles=[.1, .5, .9]).round(3)
stats.to_csv(OUT / 'label_distributions.csv')
print(stats[[('mu', 'count'), ('mu', '10%'), ('mu', '50%'), ('mu', '90%'), ('nu', '50%')]])
groups = sorted(d.terrain.unique())
fig, ax = plt.subplots(2, 3, figsize=(15, 7), sharey='row')
for j, src in enumerate(['fused', 'wheels', 'zed']):
    for i, k in enumerate(['mu', 'nu']):
        s = d[d.source == src]
        ax[i, j].boxplot([s[s.terrain == g][k] for g in groups], showfliers=False)
        ax[i, j].set_xticks(range(1, len(groups) + 1), groups, rotation=25, fontsize=8)
        ax[i, j].set(title=f'{k} from {src}', ylim=(0, 1.05))
        ax[i, j].grid(alpha=.3)
fig.tight_layout()
fig.savefig(OUT / 'label_distributions.png', dpi=100)
