"""Driving time per recording, site and terrain, from the label-experiment windows (one row every 0.2 s,
results/label_experiments/windows/<bag>.csv, ZED odometry speed) and data/manifest.csv.
Driving = ZED speed > 0.2 m/s (the label's own cut-off). Terrain: the manifest tag for single-terrain recordings,
else the annotated segment containing the window time (results/label_experiments/terrain_segments.csv, the
same rule as results/label_experiments/PLAN.md §5, amendment 4); time in no annotated segment is 'unannotated'."""
import numpy as np
import pandas as pd

from style import REPO

LAB = REPO / 'results/label_experiments'
DT = 0.2  # s between windows


def manifest(splits=('train', 'val')):
    m = pd.read_csv(REPO / 'data/manifest.csv')
    m = m[m.split.isin(splits)].drop_duplicates('bag')  # park-raw duplicates are 'exclude'
    m['site'] = np.where(m.session.str.contains('cinema'), 'cinema', 'park')
    return m


def driving_windows(splits=('train', 'val')):
    segs = pd.read_csv(LAB / 'terrain_segments.csv')
    out = []
    for r in manifest(splits).itertuples():
        d = pd.read_csv(LAB / 'windows' / f'{r.bag}.csv', usecols=['t_s', 'speed_zed'])
        d = d[d.speed_zed > .2].copy()
        if ';' not in r.terrain:
            d['terrain'] = r.terrain
        else:
            d['terrain'] = 'unannotated'
            for s in segs[segs.bag == r.bag].itertuples():
                d.loc[(d.t_s >= s.t_start) & (d.t_s <= s.t_end), 'terrain'] = s.terrain
        d['bag'], d['site'], d['split'], d['session'] = r.bag, r.site, r.split, r.session
        out.append(d)
    return pd.concat(out, ignore_index=True)
