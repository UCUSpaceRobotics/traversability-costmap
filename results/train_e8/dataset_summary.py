#!/usr/bin/env python3
"""Step-3 check of wayfaster/dataset/rover_e8: clips per split, channel-1 label histogram per terrain,
timeline of one bag. Terrain: manifest single-tag bags, else results/label_experiments/terrain_segments.csv
(seconds since the bag's first RGB frame, recovered from the E1-E6 window files).
Usage: python dataset_summary.py [bag_for_timeline]  -> clips.csv, label_hist.png/.csv, timeline_<bag>.png/.csv"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
DATA = REPO / 'wayfaster' / 'dataset' / 'rover_e8'
LAB = REPO / 'results' / 'label_experiments'
GROUPS = {'stones': 'stones', 'ground': 'ground', 'leaves': 'leaves/grass/asphalt', 'grass': 'leaves/grass/asphalt',
          'asphalt': 'leaves/grass/asphalt'}
COLORS = {'stones': '#ee7fac', 'ground': '#257de0', 'leaves/grass/asphalt': '#00b894'}


def vec(col):
    return np.array([np.fromstring(x.strip('[]'), sep=' ') for x in col])


def poses():
    man = pd.read_csv(REPO / 'data' / 'manifest.csv').drop_duplicates('bag').set_index('bag')
    segs = pd.read_csv(LAB / 'terrain_segments.csv')
    rows, clips = [], []
    for split in ('train', 'val'):
        for clip in sorted(p for p in (DATA / split).iterdir() if p.is_dir()):
            bag = clip.name.split('__')[1]
            s = pd.read_csv(clip / 'states.csv', dtype={'timestamp': str})
            t = s.timestamp.astype(str).map(lambda x: int(x.split('.')[0]) * 10**9 + int(x.split('.')[1].ljust(9, '0'))).to_numpy()
            n_img = len(pd.read_csv(clip / 'images.csv'))
            clips.append(dict(split=split, clip=clip.name, bag=bag, images=n_img, labeled_s=(t[-1] - t[0]) / 1e9))
            w = pd.read_csv(LAB / 'windows' / f'{bag}.csv', usecols=['t_ns', 't_s'])
            t_s = (t - np.median(w.t_ns - w.t_s * 1e9)) / 1e9
            tag = man.loc[bag, 'terrain']
            terr = np.full(len(t), tag if ';' not in tag else None, dtype=object)
            for r in segs[segs.bag == bag].itertuples():
                terr[(t_s >= r.t_start) & (t_s <= r.t_end)] = r.terrain
            y = vec(s.traversability)
            rows.append(pd.DataFrame(dict(split=split, bag=bag, clip=clip.name, t_s=t_s, terrain=terr,
                                          speed=vec(s.action)[:, 0], ch1=y[:, 0], ch2=y[:, 1])))
    return pd.DataFrame(clips), pd.concat(rows, ignore_index=True)


def main(bag):
    clips, d = poses()
    clips.to_csv(HERE / 'clips.csv', index=False)
    per = clips.groupby('split').agg(clips=('clip', 'size'), bags=('bag', 'nunique'), images=('images', 'sum'),
                                     labeled_minutes=('labeled_s', lambda x: x.sum() / 60))
    print(per.round(1).to_string())

    d['group'] = d.terrain.map(GROUPS)
    fig, ax = plt.subplots(figsize=(8, 4))
    rows = []
    for g, c in COLORS.items():
        x = d[d.group == g].ch1
        ok = x.dropna()
        h, edges = np.histogram(ok, bins=np.linspace(0, 1, 21))
        frac = h / max(len(ok), 1)
        ax.step(edges[1:], frac, where='pre', color=c, lw=2,
                label=f'{g}: {len(x)} poses, {x.isna().mean():.0%} NaN (masked), {(ok >= 1).mean():.0%} of labeled = 1.0')
        rows += [dict(group=g, bin_lo=lo, bin_hi=hi, fraction=f, count=n) for lo, hi, f, n in zip(edges[:-1], edges[1:], frac, h)]
    ax.set_xlabel('channel 1 = safe-speed label (v_max / 1 m/s)'), ax.set_ylabel('fraction of labeled poses')
    ax.set_yscale('log'), ax.legend(fontsize=7, loc='upper left'), ax.grid(alpha=.3)
    ax.set_title('EXPLORATORY label per terrain, train + val poses in rover_e8', fontsize=10)
    fig.savefig(HERE / 'label_hist.png', dpi=110, bbox_inches='tight')
    pd.DataFrame(rows).to_csv(HERE / 'label_hist.csv', index=False)
    print(d.groupby('group').ch1.describe().round(3).to_string())

    x = d[d.bag == bag].sort_values('t_s')
    fig, axes = plt.subplots(3, 1, figsize=(12, 6), sharex=True)
    for clip, y in x.groupby('clip'):
        axes[0].plot(y.t_s, y.speed, color='#191919', lw=1)
        axes[1].plot(y.t_s, y.ch1, '.', ms=2, color='#191919')
        axes[2].plot(y.t_s, y.ch2, '.', ms=2, color='#666666')
    axes[0].set_ylabel('speed, m/s'), axes[1].set_ylabel('ch1 safe speed'), axes[2].set_ylabel('ch2 μ')
    for ax in axes[1:]:
        ax.set_ylim(-.05, 1.05)
    for ax in axes:
        for _, g in x.groupby((x.terrain != x.terrain.shift()).cumsum()):
            t = g.terrain.iloc[0]
            ax.axvspan(g.t_s.min(), g.t_s.max(), color={'stones': '#ee7fac', 'ground': '#257de0'}.get(t, '#999999'), alpha=.2, lw=0)
    axes[0].set_title(f'{bag} (val), exported clips only. Background: blue = ground, pink = stones, grey = other/unannotated. EXPLORATORY', fontsize=9)
    axes[2].set_xlabel('t, s since the bag\'s first RGB frame')
    fig.savefig(HERE / f'timeline_{bag}.png', dpi=110, bbox_inches='tight')
    x.to_csv(HERE / f'timeline_{bag}.csv', index=False)


if __name__ == '__main__':
    main(sys.argv[1] if len(sys.argv) > 1 else '20261019_160254_v0p5')
