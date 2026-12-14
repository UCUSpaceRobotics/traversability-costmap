#!/usr/bin/env python3
"""One validation frame with stones a few metres ahead: new vibration-cost model vs the earlier models.

Run from wayfaster/ (paths in the config are relative to it):
  <venv>/bin/python ../results/train_vib/compare_frame.py [raw sample index]
Writes results/train_vib/compare_stones.png and compare_stones.json.
Frame choice: cinema validation clip (stones at 60-92 s and 198-230 s); the sample whose driven path
1-5 m ahead has the highest label minus the label in its first metre, i.e. rocks ahead, not under the wheels. The published figure uses sample 1329 (picked by eye among the
top candidates: separate rocks 2-3 m ahead on smooth ground; the top-scoring 1200 shows mostly gravel).
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, 'wayfaster')
from models.traversability_net import TravNet  # noqa: E402
from train.dataloader import Dataset  # noqa: E402
from train.train_configs import get_cfg  # noqa: E402

NEW = 'checkpoints/finetune_rover_vib/checkpoint_epoch=3-valid_loss=0.0977.ckpt'
E8 = 'checkpoints/finetune_rover_e8/checkpoint_epoch=5-valid_loss=0.1020.ckpt'
PRE = 'pretrained/wayfaster_weights_only.pt'
SPEEDS = (0.3, 0.5, 0.8)


def load(path, vibration_cost, m):
    # Own Lightning checkpoints carry the EasyDict config, which weights_only=True refuses; only load files you made.
    sd = torch.load(path, map_location='cpu', weights_only=path.endswith('.pt'))['state_dict']
    net = TravNet(m.GRID_BOUNDS, m.INPUT_SIZE, downsample=m.DOWNSAMPLE, image_dim=m.LATENT_DIM,
                  temporal_length=m.TIME_LENGTH, predict_depth=m.PREDICT_DEPTH, fuse_pcloud=m.FUSE_PCLOUD,
                  vibration_cost=vibration_cost)
    net.load_state_dict({k.removeprefix('model.'): v for k, v in sd.items() if k.startswith('model.')}, strict=True)
    return net.cuda().eval()


def pick(ds, bag_idx=0, stride=5):
    """Raw sample index in bag `bag_idx` with the strongest 'rough 1-5 m ahead, smooth in the first metre'."""
    bag, best = ds.rosbags[bag_idx], (-np.inf, None)
    for i in range(0, len(bag['image_timestamp']) - ds.n_frames + 1, stride):
        states, label = ds.get_states(bag, bag['image_timestamp'][i:i + ds.n_frames], np.eye(4))
        x, y, lab = states[:, 0], states[:, 1], label[:, 0]
        ahead, near = (x > 1) & (x < 5) & (abs(y) < 2) & np.isfinite(lab), (x > -.5) & (x < 1) & np.isfinite(lab)
        if ahead.sum() > 10 and near.sum() > 3:
            score = lab[ahead].mean() - lab[near].mean()
            best = max(best, (score, i), key=lambda s: s[0])
    return ds.bag_sizes[bag_idx] + best[1], best[0]


def at_path(grid_map, states, bounds):
    """Nearest map cell under each path point (rows: x from xbound max down; cols: y from ybound max down)."""
    r = np.round((bounds['xbound'][1] - states[:, 0]) / bounds['xbound'][2] - .5).astype(int)
    c = np.round((bounds['ybound'][1] - states[:, 1]) / bounds['ybound'][2] - .5).astype(int)
    ok = (r >= 0) & (r < grid_map.shape[0]) & (c >= 0) & (c < grid_map.shape[1])
    return np.where(ok, grid_map[r.clip(0, grid_map.shape[0] - 1), c.clip(0, grid_map.shape[1] - 1)], np.nan)


def main():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    c = get_cfg('configs/finetune_rover_vib.yaml')
    ds = Dataset(c, c.DATASET.VALID_DATA)
    raw, score = (int(sys.argv[1]), float('nan')) if len(sys.argv) > 1 else pick(ds)
    idx = int(np.searchsorted(ds.keep, raw))
    assert ds.keep[idx] == raw, 'chosen sample has no labelled path point'
    img, pc, K, E, states, label, w, dt, dm = [x.unsqueeze(0).cuda() for x in ds[idx]]
    states, label = states[0].cpu().numpy(), label[0, :, 0].cpu().numpy()
    label[w[0, :, 0].cpu().numpy() == 0] = np.nan
    on = np.isfinite(states[:, 0])
    states, label = states[on], label[on]

    maps = {}
    with torch.no_grad():
        net = load(NEW, True, c.MODEL)
        feat = net(img, pc, K, E, dt)[0]
        for v in SPEEDS:
            maps[f'new model, cost at {v} m/s'] = net.cost(feat, v, 0.)[0, 0].cpu().numpy()
        maps['old fine-tune (E8): 1 - safe speed'] = 1 - load(E8, False, c.MODEL)(img, pc, K, E, dt)[0][0, 0].cpu().numpy()
        maps['original WayFASTER: 1 - μ'] = 1 - load(PRE, False, c.MODEL)(img, pc, K, E, dt)[0][0, 0].cpu().numpy()

    b = c.MODEL.GRID_BOUNDS
    ext = (b['ybound'][1], b['ybound'][0], b['xbound'][0], b['xbound'][1])  # left = +y (rover's left), up = +x
    lab_ok = np.isfinite(label)
    stats = {}
    fig = plt.figure(figsize=(16, 8.6))
    gs = fig.add_gridspec(2, 5, height_ratios=[1.05, 1])
    ax = fig.add_subplot(gs[0, 1:4])
    ax.imshow(img[0, -1].permute(1, 2, 0).cpu().numpy())
    ax.set_title(f'Latest camera frame (validation, cinema 2026-10-19 16:02; sample {raw})', fontsize=10, loc='left')
    ax.axis('off')
    for k, (name, m) in enumerate(maps.items()):
        ax = fig.add_subplot(gs[1, k])
        im = ax.imshow(m, extent=ext, vmin=0, vmax=1, cmap='RdYlGn_r', origin='upper')
        ax.plot(states[:, 1], states[:, 0], color='k', lw=3.5, alpha=.6)
        ax.scatter(states[lab_ok, 1], states[lab_ok, 0], c=label[lab_ok], cmap='RdYlGn_r', vmin=0, vmax=1, s=7, zorder=3)
        ax.plot(0, 0, marker='^', color='k', ms=8)
        ax.set_xlim(4, -4), ax.set_ylim(-1, 8)
        pred = at_path(m, states, b)
        r = float(np.corrcoef(pred[lab_ok & np.isfinite(pred)], label[lab_ok & np.isfinite(pred)])[0, 1])
        stats[name] = dict(pearson_r_vs_label_on_path=r)
        ax.set_title(f'{name}\npath r = {r:.2f}', fontsize=9)
        ax.set_xlabel('left ← y (m) → right', fontsize=8)
        if k == 0:
            ax.set_ylabel('ahead x (m)', fontsize=8)
    fig.colorbar(im, ax=fig.axes[1:], shrink=.8, label='cost: 0 = smooth (green), 1 = rough (red)')
    fig.text(.01, .97, 'Bottom: top-down maps, rover at ▲ facing up. Dots = driven path coloured by the measured\n'
             'vibration label. r = correlation between the map under the path and the label (1 = same pattern).',
             fontsize=9, va='top')
    fig.savefig(HERE / 'compare_stones.png', dpi=110, bbox_inches='tight')
    (HERE / 'compare_stones.json').write_text(json.dumps(dict(sample=raw, selection_score=float(score), **stats), indent=2))
    print(json.dumps(stats, indent=1), raw, score)


if __name__ == '__main__':
    main()
