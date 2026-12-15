#!/usr/bin/env python3
"""ROADMAP Change 2 step 3 proposal: "too high a step" / "too steep" from what the rover actually drove over.

Every driven path point was passable, so a high percentile of step height / slope on the path is a
"seen and survived" level. Points within 0-4 m only (depth gets noisy beyond; see by_distance in metrics.json).
Run from the repo root:  python results/geometry/thresholds.py [results/evaluation/vib_cal_epoch2/path_points.csv]
Writes thresholds.json and thresholds.png next to this file.
Validation bags double as the test set and share sites with training.
"""
import json
import sys
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).resolve().parent
FEATS = {'geo_step': ('step height', 'm'), 'geo_slope': ('slope', 'deg'), 'geo_rough': ('roughness', 'm')}
Q = (50, 90, 99, 99.9)


def main():
    src = sys.argv[1] if len(sys.argv) > 1 else HERE.parent / 'evaluation' / 'vib_cal_epoch2' / 'path_points.csv'
    d = pd.read_csv(src, usecols=['terrain', 'dist', 'label', *FEATS])
    d = d[d.dist < 4]
    out = {'source': str(src), 'points_0_4m': len(d), 'percentiles_on_driven_path': {}}
    for k in FEATS:
        out['percentiles_on_driven_path'][k] = {t: {f'p{q}': float(np.nanpercentile(x[k], q)) for q in Q} | {'n': int(x[k].notna().sum())}
                                                for t, x in [('all', d), *d.groupby('terrain')]}
    p = out['percentiles_on_driven_path']
    out['proposal'] = {'step_m': round(p['geo_step']['all']['p99'], 3), 'slope_deg': round(p['geo_slope']['all']['p99'], 1),
                       'rule': '99th percentile of the driven path (0-4 m); raise only once the rover specs allow it'}
    (HERE / 'thresholds.json').write_text(json.dumps(out, indent=2))
    print(json.dumps(out['proposal'], indent=1))

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for ax, (k, (name, unit)) in zip(axes, FEATS.items()):
        hi = np.nanpercentile(d[k], 99.9)
        for t, x in d.groupby('terrain'):
            ax.hist(x[k].dropna(), bins=60, range=(0, hi), histtype='step', lw=2, density=True, label=t)
        if k in ('geo_step', 'geo_slope'):
            ax.axvline(p[k]['all']['p99'], color='k', ls='--', label='99th percentile (all)')
        ax.set(title=f'{name} on the driven path (0-4 m)', xlabel=unit, ylabel='density', yscale='log')
        ax.legend(fontsize=8)
    fig.suptitle('Geometry features where the rover drove (all passable). '
                 'Validation bags double as the test set and share sites with training.', fontsize=9, x=.01, ha='left')
    fig.tight_layout()
    fig.savefig(HERE / 'thresholds.png', dpi=100)


if __name__ == '__main__':
    main()
