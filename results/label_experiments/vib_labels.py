#!/usr/bin/env python3
"""ROADMAP step 1a: compare the HDIF band-power label and the Zhu VaR label on existing recordings.

  python vib_labels.py   -> vib_labels/{results.json, distributions.png, distributions.csv}

Decision rule, fixed before computing: the higher stones-vs-ground AUC wins (cinema 10-19 + 10-17
annotated windows pooled); if the AUCs differ by < 0.03, the label with less saturation wins
(share of windows with cost <= 0.01 or >= 0.99). Only the 1 s variants compete; Zhu's 5-frame
window is reported next to them.
Labels come from preprocessing/src/labels/vibration_cost.py; paper choices are cited there.
"""
import json

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view
from scipy.spatial.transform import Rotation

import analyse as A
from experiments import read_extra
from load_sources import REPO, bag_path, load
from src.labels.vibration_cost import WIN_S, ZHU_FRAMES, band_power, normalise_band_power, var_cost

HERE = A.HERE
OUT = HERE / 'vib_labels'
HZ = 100  # ZED 2i IMU rate (config/recording.yaml)
W, STRIDE = int(WIN_S * HZ), 10  # one label every 0.1 s = WayFASTER's DT
MIN_SPEED, STEADY_DV, MAX_GAP_S = .2, .1, .05
TERRAINS = ['ground', 'asphalt', 'leaves', 'grass', 'stones']
LABELS = {'hdif_1s': 'HDIF band power, 1 s', 'zhu_1s': 'Zhu VaR cost, 1 s', 'zhu_5f': 'Zhu VaR cost, 5 frames (50 ms)'}


def bag_windows(session, bag):
    path = bag_path(session, bag)
    zed = load(path)['zed']
    imu, _, t_rgb = read_extra(path)
    g = np.arange(max(zed['t'][0], imu[0, 0]), min(zed['t'][-1], imu[-1, 0]), 1e9 / HZ).astype(np.int64)
    rel = lambda t: (t - g[0]) / 1e9  # noqa: E731
    acc_z = np.interp(rel(g), rel(imu[:, 0]), Rotation.from_quat(imu[:, 1:5]).apply(imu[:, 5:8])[:, 2])
    path_m = np.interp(rel(g), rel(zed['t']), np.cumsum(np.r_[0., np.hypot(np.diff(zed['x']), np.diff(zed['y']))]))
    gaps = np.interp(rel(g), rel(imu[:, 0]), np.r_[0., np.cumsum(np.diff(imu[:, 0]) / 1e9 > MAX_GAP_S)])
    e = np.arange(W, len(g), STRIDE)  # window = grid samples (e-W, e]; t_s = its centre (vibration_cost.WIN_S)
    h = W // 2
    v1, v2 = (path_m[e - h] - path_m[e - W]) / (h / HZ), (path_m[e] - path_m[e - h]) / (h / HZ)
    return dict(bag=bag, session=session, acc=acc_z, e=e, t_s=(g[e - W + 1 + W // 2] - t_rgb) / 1e9,
                speed=(path_m[e] - path_m[e - W]) / WIN_S, steady=np.abs(v2 - v1) < STEADY_DV,
                ok=gaps[e] == gaps[e - W])


def main():
    import matplotlib.pyplot as plt
    OUT.mkdir(exist_ok=True)
    man = pd.read_csv(REPO / 'data' / 'manifest.csv').drop_duplicates('bag').set_index('bag')
    segs = pd.read_csv(HERE / 'terrain_segments.csv')
    names = sorted(set(man.index[man.split == 'train']) | set(segs.bag))
    bags = [bag_windows(man.session[b], b) for b in names if bag_path(man.session[b], b).exists()]
    print(f'{len(bags)} of {len(names)} bags read', flush=True)

    rows = []
    for b in bags:
        wins = sliding_window_view(b['acc'], W)[b['e'] - W + 1]  # (n, W), last sample = grid index e
        rows.append(pd.DataFrame(dict(bag=b['bag'], session=b['session'], t_s=b['t_s'], speed=b['speed'],
                                      steady=b['steady'], ok=b['ok'], hdif_raw=band_power(wins, HZ))))
        b['wins'] = wins
    d = pd.concat(rows, ignore_index=True)
    moving = d.ok & (d.speed > MIN_SPEED)
    train = moving & d.bag.map(man.split).eq('train').to_numpy()

    # Normalisation statistics from training bags only (val bags double as the test set).
    scale = float(np.percentile(d.hdif_raw[train], 99))
    # source of config/vibration_cost.yaml (copied there once; never recomputed by the converter)
    train_stats = dict(train_band_power_quantiles={q: float(np.quantile(d.hdif_raw[train], q)) for q in (0, .001, .01, .5, .99, 1)},
                       n_train_windows=int(train.sum()), n_train_bags=int(d.bag[train].nunique()))
    acc_steady = np.concatenate([b['wins'][(b['steady'] & b['ok'] & (b['speed'] > MIN_SPEED))][:, -STRIDE:].ravel()
                                 for b in bags if man.split[b['bag']] == 'train'])  # each sample once
    mu, sigma = float(acc_steady.mean()), float(acc_steady.std())
    d['hdif_1s'] = normalise_band_power(d.hdif_raw, scale)
    d['zhu_1s'] = np.concatenate([var_cost(b['wins'], mu, sigma) for b in bags])
    d['zhu_5f'] = np.concatenate([var_cost(b['wins'][:, -ZHU_FRAMES:], mu, sigma) for b in bags])

    d['terrain'] = None
    for s in segs.itertuples():  # window inside a segment for >= 80% of its length, as analyse.load_all
        m = d.bag == s.bag
        cover = (np.minimum(d.t_s[m] + WIN_S / 2, s.t_end) - np.maximum(d.t_s[m] - WIN_S / 2, s.t_start)).clip(lower=0)
        d.loc[m & (cover >= .8 * WIN_S).reindex(d.index, fill_value=False), 'terrain'] = s.terrain
    d = d[moving & d.terrain.notna()]

    cinema = d[d.session.str.contains('cinema')]
    res = dict(n_windows=len(d), n_bags=int(d.bag.nunique()), hdif_scale_p99=scale, zhu_mu=mu, zhu_sigma=sigma,
               n_steady_samples=len(acc_steady), labels={}, **train_stats)
    for k in LABELS:
        g = lambda x: x.assign(group=x.terrain.map({'stones': 'flat', 'ground': 'veg'}))  # noqa: E731 - 'flat' = stones
        res['labels'][k] = dict(
            auc_cinema=A.auc_block(g(cinema), k),
            auc_10_19=A.auc_block(g(cinema[cinema.session.str.startswith('2026-10-19')]), k),
            auc_10_17=A.auc_block(g(cinema[cinema.session.str.startswith('2026-10-17')]), k),
            # not part of the rule: same commanded speed only, since faster bags shake more on any terrain
            auc_cinema_0p5=A.auc_block(g(cinema[cinema.bag.map(man.max_speed_ms).eq(.5).to_numpy()]), k),
            saturation=float(((d[k] <= .01) | (d[k] >= .99)).mean()),
            saturation_per_terrain={t: float(((x[k] <= .01) | (x[k] >= .99)).mean()) for t, x in d.groupby('terrain')},
            quantiles={t: [float(q) for q in np.percentile(x[k], [5, 25, 50, 75, 95])] for t, x in d.groupby('terrain')})
    a, b = (res['labels'][k]['auc_cinema']['auc'] for k in ('hdif_1s', 'zhu_1s'))
    if abs(a - b) >= .03:
        res['winner'], res['rule'] = ('hdif_1s' if a > b else 'zhu_1s'), 'AUC'
    else:
        sa, sb = (res['labels'][k]['saturation'] for k in ('hdif_1s', 'zhu_1s'))
        res['winner'], res['rule'] = ('hdif_1s' if sa < sb else 'zhu_1s'), 'saturation (AUCs within 0.03)'
    res['n_windows_per_terrain'] = d.terrain.value_counts().to_dict()
    res['n_bags_per_terrain'] = d.groupby('terrain').bag.nunique().to_dict()
    (OUT / 'results.json').write_text(json.dumps(res, indent=2, default=float))
    print(json.dumps({k: (v['auc_cinema']['auc'], v['auc_cinema']['ci_lo'], v['auc_cinema']['ci_hi'], v['saturation'])
                      for k, v in res['labels'].items()}), res['winner'], res['rule'])

    fig, axes = plt.subplots(len(LABELS), 1, figsize=(12, 2.8 * len(LABELS)), sharex=True)
    ts = [t for t in TERRAINS if t in res['n_windows_per_terrain']]
    for ax, (k, title) in zip(axes, LABELS.items()):
        parts = ax.violinplot([d[d.terrain == t][k] for t in ts], showmedians=True, widths=.8)
        for body, t in zip(parts['bodies'], ts):
            body.set_facecolor(A.tcolor(t)), body.set_alpha(.7)
        r = res['labels'][k]
        au = r['auc_cinema']
        ax.set_title(f"{title}: stones-vs-ground AUC {au['auc']:.2f} [{au['ci_lo']:.2f}, {au['ci_hi']:.2f}], "
                     f"saturated {r['saturation']:.0%}", fontsize=9)
        ax.set_ylim(-.03, 1.03), ax.set_ylabel('cost (0 = smooth)'), ax.grid(axis='y', alpha=.3)
    axes[-1].set_xticks(range(1, len(ts) + 1),
                        [f"{t}\n{res['n_windows_per_terrain'][t]} windows, {res['n_bags_per_terrain'][t]} bags\n"
                         f"median speed {d[d.terrain == t].speed.median():.2f} m/s" for t in ts], fontsize=8)
    fig.tight_layout()
    A.PLOTS = OUT
    A.save(fig, 'distributions', d[['bag', 'session', 't_s', 'terrain', 'speed', *LABELS]].round(4))


if __name__ == '__main__':
    main()
