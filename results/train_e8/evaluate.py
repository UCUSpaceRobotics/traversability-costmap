#!/usr/bin/env python3
"""HISTORICAL: needs the code as of commit fa6748c (git worktree add ../e8 fa6748c). Later commits removed
Dataset(weights=...) and made TrainingModule build the vibration-cost head, so this crashes on current code.
Step 5 evaluation of the EXPLORATORY E8 fine-tune on the val bags, for one model.

Run from wayfaster/:
  python ../results/train_e8/evaluate.py configs/finetune_rover.yaml <weights> <name> [--max-batches N]
<weights>: pretrained/wayfaster_weights_only.pt or a checkpoints/finetune_rover_e8/*.ckpt file.
Writes results/train_e8/eval_<name>/:
  metrics.json     val loss exactly as train.py's valid_loss (same loss, same train-set bin weights,
                   same loader), plus per-channel losses and the stones-vs-ground check on 160254
  path_points.csv  every in-map path point with a finite channel-1 target: predicted vs target, terrain
  examples.png     6 frames of 160254 (3 stones, 3 ground): RGB, predicted channel-1 map, path coloured by label
"""
import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402

sys.path.insert(0, 'wayfaster')
from train.dataloader import Dataset  # noqa: E402
from train.train_configs import get_cfg  # noqa: E402
from train.trainer import TrainingModule  # noqa: E402

HERE = Path(__file__).resolve().parent
LAB = HERE.parents[0] / 'label_experiments'
BAG = '20261019_160254_v0p5'
BLOCK = 75  # samples per bootstrap block, ~10 s of frames


def load_weights(m, path):
    # Own checkpoints carry Lightning hparams, so weights_only=False; only load files you produced.
    sd = torch.load(path, map_location='cpu', weights_only=path.endswith('.pt'))['state_dict']
    m.model.load_state_dict({k.removeprefix('model.'): v for k, v in sd.items() if k.startswith('model.')})


def terrain_lookup(bag):
    """Seconds-since-first-RGB-frame offset and annotated segments of a bag."""
    w = pd.read_csv(LAB / 'windows' / f'{bag}.csv', usecols=['t_ns', 't_s'])
    segs = pd.read_csv(LAB / 'terrain_segments.csv').query('bag == @bag')
    t0 = float(np.median(w.t_ns / 1e9 - w.t_s))

    def terrain(t_abs):  # t_abs: seconds, same clock as images.csv
        t = np.asarray(t_abs) - t0
        out = np.full(t.shape, None, dtype=object)
        for r in segs.itertuples():
            out[(t >= r.t_start) & (t <= r.t_end)] = r.terrain
        return out
    terrain.t0 = t0
    return terrain


def auc(a, b):
    """P(a > b) + 0.5 P(a == b); 0.5 = random."""
    if len(a) == 0 or len(b) == 0:
        return float('nan')
    r = pd.Series(np.r_[a, b]).rank().to_numpy()
    return float((r[:len(a)].sum() - len(a) * (len(a) + 1) / 2) / (len(a) * len(b)))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('cfg'), p.add_argument('weights'), p.add_argument('name')
    p.add_argument('--max-batches', type=int, default=0, help='for a quick test; 0 = whole val set')
    a = p.parse_args()
    c = get_cfg(a.cfg)
    out = HERE / f'eval_{a.name}'
    out.mkdir(exist_ok=True)
    train = Dataset(c, c.DATASET.TRAIN_DATA, train=True)  # only for the loss bin weights, as in train.py
    val = Dataset(c, c.DATASET.VALID_DATA, weights=train.weights)
    loader = DataLoader(val, batch_size=c.TRAINING.BATCHSIZE, shuffle=False, num_workers=c.TRAINING.WORKERS,
                        drop_last=True)  # same loader settings as train.py's validation
    m = TrainingModule(c)
    load_weights(m, a.weights)
    m = m.cuda().eval()

    # Sample index -> bag, time of the newest input frame, path-point times (path starts at the oldest frame).
    meta = []
    for b, rb in enumerate(val.rosbags):
        bag = Path(rb['color_image'][0]).parts[-3].split('__')[1]
        ts = np.asarray(rb['image_timestamp'], dtype=float)
        for j in range(val.bag_sizes[b + 1] - val.bag_sizes[b]):
            meta.append((bag, ts[j], ts[j + val.n_frames - 1]))
    look = terrain_lookup(BAG)
    in_bag = [i for i, mm in enumerate(meta) if mm[0] == BAG]
    now_terrain = look([meta[i][2] for i in in_bag])
    picks = []
    for t in ('stones', 'ground'):  # 3 each, evenly spaced over the bag's frames of that terrain
        cand = [i for i, tt in zip(in_bag, now_terrain) if tt == t]
        picks += [cand[int((q + .5) / 3 * len(cand))] for q in range(3)]
    examples = {}

    losses, rows, n = [], [], 0
    with torch.no_grad(), torch.autocast('cuda', dtype=torch.float16):
        for bi, batch in enumerate(loader):
            if a.max_batches and bi >= a.max_batches:
                break
            color, pcloud, intr, extr, path, target, weights, depth_t, depth_m = [x.cuda() for x in batch]
            trav_map, pred_depth, _ = m.model(color, pcloud, intr, extr, depth_t)
            trav_loss, _, _ = m.trav_criterion(path, trav_map.float(), target, weights)
            depth_loss = m.depth_criterion(pred_depth.float(), depth_t.view(-1, *depth_t.shape[2:]), depth_m.view(-1, *depth_m.shape[2:]))
            # Same sampling as trav_criterion, kept per channel and per point.
            g = c.MODEL.GRID_BOUNDS
            u = 2 * (path[..., 0] - g['xbound'][0]) / (g['xbound'][1] - g['xbound'][0]) - 1
            v = 2 * (path[..., 1] - g['ybound'][0]) / (g['ybound'][1] - g['ybound'][0]) - 1
            grid = torch.stack((-v, -u), -1).unsqueeze(1)
            inside = ((grid.abs() <= 1).all(-1)).squeeze(1)
            pred = F.grid_sample(trav_map.float(), grid, align_corners=True).permute(0, 2, 3, 1).squeeze(1)
            err = F.smooth_l1_loss(pred, target, reduction='none', beta=.1) * weights
            losses.append(dict(loss=float(trav_loss + c.TRAINING.DEPTH_WEIGHT * depth_loss), trav=float(trav_loss),
                               depth=float(depth_loss), ch1=float(err[..., 0][inside].mean()), ch2=float(err[..., 1][inside].mean())))
            for s in range(color.shape[0]):
                idx = n + s
                bag, t_first, t_now = meta[idx]
                ok = (inside[s] & (weights[s, :, 0] > 0)).cpu().numpy()
                k = np.flatnonzero(ok)
                rows.append(pd.DataFrame(dict(sample=idx, bag=bag, t_point=t_first + k * c.TRAINING.DT, after_now=t_first + k * c.TRAINING.DT >= t_now,
                                              pred_ch1=pred[s, k, 0].cpu().numpy(), target_ch1=target[s, k, 0].cpu().numpy(),
                                              pred_ch2=pred[s, k, 1].cpu().numpy(), target_ch2=target[s, k, 1].cpu().numpy())))
                if idx in picks:
                    examples[idx] = (color[s, -1].float().cpu().permute(1, 2, 0).numpy(), trav_map[s, 0].float().cpu().numpy(),
                                     path[s].cpu().numpy(), target[s, :, 0].cpu().numpy(), ok)
            n += color.shape[0]

    pts = pd.concat(rows, ignore_index=True)
    pts['terrain'] = None
    sel = pts.bag == BAG
    pts.loc[sel, 'terrain'] = look(pts.loc[sel, 't_point'].to_numpy())
    pts.to_csv(out / 'path_points.csv', index=False)
    L = pd.DataFrame(losses)
    st, gr = pts[pts.terrain == 'stones'], pts[pts.terrain == 'ground']
    # CI: resample ~10 s blocks of samples (neighbouring frames share most of their path).
    blocks = (pts.loc[sel, 'sample'] // BLOCK).unique()
    rng, boot = np.random.default_rng(0), []
    for _ in range(1000):
        pick = rng.choice(blocks, len(blocks))
        s_ = pd.concat([st[st['sample'] // BLOCK == b] for b in pick])
        g_ = pd.concat([gr[gr['sample'] // BLOCK == b] for b in pick])
        boot.append(auc(g_.pred_ch1.to_numpy(), s_.pred_ch1.to_numpy()))
    res = dict(model=a.weights, batches=len(L), samples=n, exploratory=True,
               valid_loss=float(L.loss.mean()), valid_trav_loss=float(L.trav.mean()), valid_depth_loss=float(L.depth.mean()),
               loss_ch1_safe_speed=float(L.ch1.mean()), loss_ch2_mu=float(L.ch2.mean()),
               bag=BAG, n_points_stones=len(st), n_points_ground=len(gr),
               pred_ch1_mean_stones=float(st.pred_ch1.mean()), pred_ch1_mean_ground=float(gr.pred_ch1.mean()),
               target_ch1_mean_stones=float(st.target_ch1.mean()), target_ch1_mean_ground=float(gr.target_ch1.mean()),
               auc_pred_ground_gt_stones=auc(gr.pred_ch1.to_numpy(), st.pred_ch1.to_numpy()),
               auc_ci=[float(x) for x in np.nanpercentile(boot, [2.5, 97.5])],
               auc_target_ground_gt_stones=auc(gr.target_ch1.to_numpy(), st.target_ch1.to_numpy()))
    (out / 'metrics.json').write_text(json.dumps(res, indent=2))
    print(json.dumps(res))

    if not examples:  # only with --max-batches: the chosen frames were not reached
        return
    fig, axes = plt.subplots(3, 6, figsize=(22, 10), gridspec_kw=dict(height_ratios=[1, 1.6, .15]))
    for col, idx in enumerate(picks):
        if idx not in examples:
            continue
        rgb, tmap, path, tgt, ok = examples[idx]
        axes[0, col].imshow(np.clip(rgb, 0, 1))
        axes[0, col].set_title(f'{look([meta[idx][2]])[0]}, t = {meta[idx][2] - look.t0:.1f} s', fontsize=9)
        im = axes[1, col].imshow(tmap, vmin=0, vmax=1, cmap='viridis', extent=(5, -5, -2, 8))  # row 0 = x +8 m, col 0 = y +5 m
        sc = axes[1, col].scatter(path[ok, 1], path[ok, 0], c=tgt[ok], vmin=0, vmax=1, cmap='viridis', s=12, edgecolor='white', linewidth=.4)
        axes[1, col].set_xlabel('y, m (left +)'), axes[1, col].set_ylabel('x, m (forward)')
        for r in (0, 1):
            axes[r, col].tick_params(labelsize=7)
        axes[0, col].axis('off')
    for ax in axes[2]:
        ax.axis('off')
    fig.colorbar(im, ax=axes[2].tolist(), orientation='horizontal', fraction=.9,
                 label='channel 1 = safe speed (map: model prediction; dots on the driven path: label). EXPLORATORY')
    fig.suptitle(f'{a.name}: {BAG} (val). Top: newest RGB frame. Middle: predicted channel-1 map, 10 m x 10 m.', fontsize=11)
    fig.savefig(out / 'examples.png', dpi=90, bbox_inches='tight')


if __name__ == '__main__':
    main()
