#!/usr/bin/env python3
"""Step e checks, as fixed in REPORT.md before running (floor check, AUC check).

Run from the repo root:  python results/geometry/combined_check.py [path_points.csv]  -> combined_check.json
Validation bags double as the test set and share sites with training.
"""
import json
import sys
from pathlib import Path

import pandas as pd
from scipy.stats import mannwhitneyu

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / 'scripts'))
from geometry_layer import GEO_RANGE_M, combine, geometry_cost  # noqa: E402


def auc(a, b):
    """P(a > b) + 0.5 P(a == b), same as train_e8's auc; 0.5 = random."""
    return float(mannwhitneyu(a, b).statistic / (len(a) * len(b)))


CINEMA = '20261019_160254_v0p5'


def main():
    src = sys.argv[1] if len(sys.argv) > 1 else HERE.parent / 'evaluation' / 'vib_cal_epoch2' / 'path_points.csv'
    d = pd.read_csv(src, usecols=['bag', 'terrain', 'dist', 'model', 'geo_step', 'geo_slope'])
    d['geo_cost'] = geometry_cost(d.geo_step.to_numpy(), d.geo_slope.to_numpy())
    d['combined'] = combine(d.model.to_numpy(), d.geo_cost.to_numpy(), d.dist.to_numpy())

    floor = d[(d.bag == CINEMA) & (d.terrain == 'ground') & (d.dist <= GEO_RANGE_M) & d.geo_cost.notna()]
    share = float((floor.geo_cost >= 1).mean())
    near = d[d.dist < 2]
    st, gr = near[near.terrain == 'stones'], near[near.terrain == 'ground']
    a = {k: auc(st[k].to_numpy(), gr[k].to_numpy()) for k in ('model', 'combined')}
    out = {
        'floor_check': {'points': len(floor), 'share_geo_cost_1': share, 'limit': .005, 'pass': share < .005,
                        'share_geo_cost_over_0.5': float((floor.geo_cost > .5).mean())},
        'auc_check_0_2m': {'learned': a['model'], 'combined': a['combined'], 'pass': a['combined'] >= a['model'],
                           'stones_points': len(st), 'ground_points': len(gr)},
        'geometry_changes_cost': {  # how often geometry wins, 0-3 m, per terrain
            t: float((x.combined > x.model).mean()) for t, x in d[d.dist <= GEO_RANGE_M].groupby('terrain')},
        'caveat': 'Validation bags double as the test set and share sites with training.'}
    (HERE / 'combined_check.json').write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=1))


if __name__ == '__main__':
    main()
