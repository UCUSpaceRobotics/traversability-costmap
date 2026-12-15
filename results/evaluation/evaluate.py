#!/usr/bin/env python3
"""ROADMAP step 3: the vibration-cost model next to simple baselines, per terrain, on the validation set.

Run from wayfaster/ (config paths are relative to it):
  <venv>/bin/python ../results/evaluation/evaluate.py [--weights W] [--cfg C] [--name N] [--max-samples K] [--reuse-points]
(~30 min on the GPU; --reuse-points recomputes the metrics from an existing path_points.csv in ~1 min)
Defaults: the published epoch-3 model. Writes results/evaluation/<name>/:
  metrics.json      per terrain and overall: error vs label (mean squared), stones-vs-ground AUC,
                    Spearman with the label, 95% CIs from resampling ~10 s blocks of samples
  speed_check.png   predicted cost at 0.3 / 0.5 / 0.8 m/s per terrain, next to the label by speed
  path_points.csv   (not in git) every labelled in-map path point with all scores

Rows: model (at the speed actually driven) | speed only (training-set mean label per 0.05 m/s bin) |
constant (most common training label, 0.01 bins) | geometry only (step height from the depth point
cloud, no learning) | old fine-tune (E8 epoch 5, 1 - safe speed; trained on another label, so only
rank metrics) | label itself (reference). Geometry and old fine-tune have other units: AUC and Spearman only.
Validation bags double as the test set and share sites with training.
"""
import argparse
import importlib.util
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from scipy.ndimage import maximum_filter, minimum_filter
from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parent
sys.path.insert(0, 'wayfaster')
sys.path.insert(0, str(HERE.parent / 'train_vib'))
from compare_frame import load  # noqa: E402
_spec = importlib.util.spec_from_file_location('e8_eval', HERE.parent / 'train_e8' / 'evaluate.py')  # same file name as this one
_e8 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_e8)
auc, terrain_lookup = _e8.auc, _e8.terrain_lookup
from train.dataloader import Dataset  # noqa: E402
from train.train_configs import get_cfg  # noqa: E402

CAVEAT = 'Validation bags double as the test set and share sites with training.'
E8 = 'checkpoints/finetune_rover_e8/checkpoint_epoch=5-valid_loss=0.1020.ckpt'
TERRAINS = ['ground', 'stones', 'leaves', 'grass', 'asphalt']
SPEEDS = (0.3, 0.5, 0.8)
BLOCK = 75  # samples per bootstrap block, ~10 s of frames (neighbouring samples share most of their path)
PIX = 4  # depth pixel stride for the geometry score


def geometry_map(ds, rb, j, bounds, shape):
    """Step height (m) per 10 cm map cell: 90th minus 10th percentile of point heights in its 30 x 30 cm
    neighbourhood, from the depth images of the sample's 6 frames in the current base frame. NaN = < 5 points."""
    frames = range(j, j + ds.n_frames)
    stamps = [rb['image_timestamp'][f] for f in frames]
    ext = ds.get_extrinsics(rb, stamps, [rb['cam2base'][f].copy() for f in frames])
    pts = []
    for f, E in zip(frames, ext):
        d = cv2.imread(rb['depth_image'][f], -1)[::PIX, ::PIX] * 1e-3
        v, u = np.nonzero((d > 0) & (d < 8))
        z = d[v, u]
        cam = np.linalg.inv(rb['intrinsics'][f]) @ np.stack((u * PIX * z, v * PIX * z, z))
        pts.append((E[:3, :3] @ cam).T + E[:3, 3])
    p = np.concatenate(pts)
    r = ((bounds['xbound'][1] - p[:, 0]) / bounds['xbound'][2]).astype(int)
    c = ((bounds['ybound'][1] - p[:, 1]) / bounds['ybound'][2]).astype(int)
    ok = (r >= 0) & (r < shape[0]) & (c >= 0) & (c < shape[1])
    g = pd.DataFrame(dict(cell=r[ok] * shape[1] + c[ok], z=p[ok, 2])).groupby('cell').z
    q = g.quantile([.1, .9]).unstack()
    lo, hi, n = (np.full(shape[0] * shape[1], v) for v in (np.inf, -np.inf, 0))
    lo[q.index], hi[q.index], n[q.index] = q[.1], q[.9], g.size()
    lo, hi, n = lo.reshape(shape), hi.reshape(shape), n.reshape(shape)
    step = maximum_filter(hi, 3) - minimum_filter(lo, 3)
    return np.where((n >= 5) & np.isfinite(step), step, np.nan)


def train_baselines(c):
    """Speed-only table and constant from the training labels."""
    tr = Dataset(c, c.DATASET.TRAIN_DATA)
    v = np.abs(np.concatenate([np.asarray(b['action'])[:, 0] for b in tr.rosbags]))
    y = np.concatenate([np.asarray(b['traversability'])[:, 0] for b in tr.rosbags])
    ok = np.isfinite(y)
    v, y = v[ok], y[ok]
    bins = np.round(v / .05).astype(int)
    table = pd.Series(y).groupby(bins).mean()
    hist, edges = np.histogram(y, bins=100, range=(0, 1))
    return table, float(edges[hist.argmax()] + .005)


def metrics(d, cols, mse_cols):
    out = {}
    for name, x in [('all', d)] + [(t, d[d.terrain == t]) for t in TERRAINS]:
        if not len(x):
            out[name] = 'no validation data'
            continue
        out[name] = {'n_points': len(x)}
        for k in cols:
            ok = x[k].notna()
            r = {'spearman': float(spearmanr(x[k][ok], x.label[ok]).statistic) if ok.sum() > 10 and x[k][ok].nunique() > 1 else None,
                 'coverage': float(ok.mean())}
            if k in mse_cols:
                r['mse'] = float(((x[k] - x.label) ** 2).mean())
            out[name][k] = r
    st, gr = d[d.terrain == 'stones'], d[d.terrain == 'ground']
    out['auc_stones_vs_ground'] = {k: auc(st[k].dropna().to_numpy(), gr[k].dropna().to_numpy()) for k in cols}
    return out


def boot_stats(x, cols, mse_cols):
    """The bootstrapped numbers only (Spearman is skipped: too slow for hundreds of resamples)."""
    out = {('all', k): float(((x[k] - x.label) ** 2).mean()) for k in mse_cols}
    for t, y in x.groupby('terrain'):
        out |= {(t, k): float(((y[k] - y.label) ** 2).mean()) for k in mse_cols}
    st, gr = x[x.terrain == 'stones'], x[x.terrain == 'ground']
    return out | {('auc', k): auc(st[k].dropna().to_numpy(), gr[k].dropna().to_numpy()) for k in cols}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--weights', default='checkpoints/finetune_rover_vib/wayfaster_vib_epoch3.pt')
    ap.add_argument('--name', default='vib_epoch3')
    ap.add_argument('--max-samples', type=int, default=0, help='quick test; 0 = all')
    ap.add_argument('--reuse-points', action='store_true', help='skip inference, read <name>/path_points.csv')
    ap.add_argument('--cfg', default='configs/finetune_rover_vib.yaml', help="the model's training config (its validation data)")
    a = ap.parse_args()
    c = get_cfg(a.cfg)
    out = HERE / a.name
    out.mkdir(exist_ok=True)
    if a.reuse_points:
        d = pd.read_csv(out / 'path_points.csv')
        n = int(d['sample'].max()) + 1
    else:
        d, n = infer(a, c, out)
    constant = float(d.constant.iloc[0])
    report(a, d, n, constant, out)


def infer(a, c, out):
    speed_table, constant = train_baselines(c)
    val = Dataset(c, c.DATASET.VALID_DATA)
    new, old = load(a.weights, True, c.MODEL), load(E8, False, c.MODEL)
    b = c.MODEL.GRID_BOUNDS
    looks = {}
    rows = []
    n = min(len(val), a.max_samples or len(val))
    with torch.no_grad():
        for i in range(n):
            raw = int(val.keep[i])
            bi = int(np.searchsorted(val.bag_sizes, raw, side='right') - 1)
            rb, j = val.rosbags[bi], raw - val.bag_sizes[bi]
            bag = Path(rb['color_image'][0]).parts[-3].split('__')[1]
            img, pc, K, E, states, label, w, dt, dm = [x.unsqueeze(0).cuda() for x in val[i]]
            u = 2 * (states[..., 0] - b['xbound'][0]) / (b['xbound'][1] - b['xbound'][0]) - 1
            v_ = 2 * (states[..., 1] - b['ybound'][0]) / (b['ybound'][1] - b['ybound'][0]) - 1
            grid = torch.stack((-v_, -u), -1).unsqueeze(1)
            keep = ((grid.abs() <= 1).all(-1).squeeze(1) & (w[..., 0] > 0))[0]
            if not keep.any():
                continue
            k = keep.nonzero()[:, 0]
            g = grid[:, :, k]
            feat = new(img, pc, K, E, dt)[0]
            sp = states[0, k, 3:5]
            f_pts = F.grid_sample(feat, g, align_corners=True)
            row = dict(sample=i, bag=bag, t_point=rb['image_timestamp'][j] + k.cpu().numpy() * c.TRAINING.DT,
                       v=sp[:, 0].abs().cpu().numpy(), label=label[0, k, 0].cpu().numpy(),
                       model=new.cost(f_pts, sp[:, 0][None, None], sp[:, 1][None, None])[0, 0, 0].cpu().numpy())
            for s in SPEEDS:
                row[f'model_at_{s}'] = new.cost(f_pts, s, 0.)[0, 0, 0].cpu().numpy()
            row['old_finetune'] = 1 - F.grid_sample(old(img, pc, K, E, dt)[0][:, :1], g, align_corners=True)[0, 0, 0].cpu().numpy()
            geo = geometry_map(val, rb, j, b, feat.shape[2:])
            gt = torch.from_numpy(np.nan_to_num(geo, nan=-1.)).float()[None, None].cuda()
            gv = F.grid_sample(gt, g, mode='nearest', align_corners=True)[0, 0, 0].cpu().numpy()
            row['geometry'] = np.where(gv < 0, np.nan, gv)
            rows.append(pd.DataFrame(row))
            if i % 200 == 0:
                print(f'{i}/{n}', flush=True)
    d = pd.concat(rows, ignore_index=True)
    d['speed_only'] = speed_table.reindex(np.round(d.v / .05).astype(int)).to_numpy()
    d['constant'] = constant
    d['label_itself'] = d.label
    d['terrain'] = None
    for bag in d.bag.unique():
        looks[bag] = terrain_lookup(bag)
        sel = d.bag == bag
        d.loc[sel, 'terrain'] = looks[bag](d.loc[sel, 't_point'].to_numpy())
    d.to_csv(out / 'path_points.csv', index=False)
    return d, n


def report(a, d, n, constant, out):
    cols = ['model', 'speed_only', 'constant', 'geometry', 'old_finetune', 'label_itself']
    mse_cols = ['model', 'speed_only', 'constant']
    res = dict(caveat=CAVEAT, weights=a.weights, cfg=getattr(a, 'cfg', None), n_samples=n, constant_value=constant, **metrics(d, cols, mse_cols))
    # 95% CIs: resample ~10 s blocks of samples.
    blocks = d['sample'] // BLOCK
    groups = {k: x for k, x in d.groupby(blocks)}
    rng, boot = np.random.default_rng(0), []
    for _ in range(300):
        x = pd.concat([groups[k] for k in rng.choice(list(groups), len(groups))])
        boot.append(boot_stats(x, cols, mse_cols))
    bt = pd.DataFrame(boot)
    res['ci95'] = {f'{t}/{k}': [float(q) for q in bt[(t, k)].quantile([.025, .975])] for t, k in bt.columns}
    res['speed_check'] = {t: {**{f'model_at_{s}': float(x[f'model_at_{s}'].mean()) for s in SPEEDS},
                              **{f'label_v_{lo}_{hi}': float(x.label[(x.v >= lo) & (x.v < hi)].mean())
                                 for lo, hi in ((.2, .4), (.4, .6), (.6, .9))}}
                          for t, x in d.groupby('terrain')}
    (out / 'metrics.json').write_text(json.dumps(res, indent=2, default=float))
    print(json.dumps({k: res[k] for k in ('all', 'auc_stones_vs_ground')}, indent=1, default=float))

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    ts = [t for t in TERRAINS if t in res['speed_check']]
    fig, axes = plt.subplots(1, len(ts), figsize=(3.2 * len(ts), 3.4), sharey=True)
    for ax, t in zip(np.atleast_1d(axes), ts):
        s = res['speed_check'][t]
        ax.plot(SPEEDS, [s[f'model_at_{v}'] for v in SPEEDS], 'o-', color='#257de0', lw=2, label='model, cost at speed')
        ax.plot([.3, .5, .75], [s['label_v_0.2_0.4'], s['label_v_0.4_0.6'], s['label_v_0.6_0.9']], 's--', color='#f47230', lw=2, label='label at that speed')
        ax.set(title=t, xlabel='speed, m/s', ylim=(0, 1))
        ax.grid(alpha=.3)
    np.atleast_1d(axes)[0].set_ylabel('mean cost on the path')
    np.atleast_1d(axes)[0].legend(fontsize=8)
    fig.suptitle(f'Predicted cost vs speed per terrain (validation). {CAVEAT}', fontsize=9, x=.01, ha='left')
    fig.tight_layout()
    fig.savefig(out / 'speed_check.png', dpi=110)


if __name__ == '__main__':
    main()
