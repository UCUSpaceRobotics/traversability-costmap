#!/usr/bin/env python3
"""Fixed showcase frames from validation, rendered the same way after every change.

Run from wayfaster/:  <venv>/bin/python ../results/showcase/showcase.py <step> [--weights W] [--cfg C]
(--cfg = the model's training config, so it sees the validation data converted the way it was trained)
Writes results/showcase/<step>.png. Per frame: camera image with the driven path | top-down costmap with the
path coloured by the measured label | label and map value along the path | geometry layer: step height, slope,
roughness (scripts/geometry_layer.py; grey = no depth) | combined cost (worse of learned and geometry, geometry within 3 m).
Speed-conditioned models are shown at 0.5 m/s; older models as 1 - their first output channel (safe speed / μ).
Validation bags double as the test set and share sites with training.
"""
import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, 'wayfaster')
sys.path.insert(0, str(HERE.parent / 'train_vib'))
sys.path.insert(0, str(HERE.parents[1] / 'scripts'))
from compare_frame import at_path, load  # noqa: E402
from geometry_layer import cell_distance, combine, features, geometry_cost, height_map, sample_points  # noqa: E402
from train.dataloader import Dataset  # noqa: E402
from train.train_configs import get_cfg  # noqa: E402

# Raw sample indices into rover_vib/val (Dataset.bag_sizes order), picked by eye from results/evaluation.
FRAMES = {'rocks 2-4 m ahead (cinema)': 1329,
          'smooth ground (cinema)': 119,
          'leaves (park)': 2700}
SPEED = 0.5
GEO = [('step height (m)', 0, .2), ('slope (deg)', 0, 30), ('roughness (m)', 0, .05)]  # colour ranges


def main():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    ap = argparse.ArgumentParser()
    ap.add_argument('step', help='output name, e.g. 1_vibration_cost')
    ap.add_argument('--weights', default='checkpoints/finetune_rover_vib/wayfaster_vib_epoch3.pt')
    ap.add_argument('--cfg', default='configs/finetune_rover_vib.yaml')
    a = ap.parse_args()
    c = get_cfg(a.cfg)
    ds = Dataset(c, c.DATASET.VALID_DATA)
    sd = torch.load(a.weights, map_location='cpu', weights_only=a.weights.endswith('.pt'))['state_dict']
    vib = any('cost_head' in k for k in sd)
    net = load(a.weights, vib, c.MODEL)
    b = c.MODEL.GRID_BOUNDS
    ext = (b['ybound'][1], b['ybound'][0], b['xbound'][0], b['xbound'][1])  # left = +y, up = +x (ahead)
    fig, axes = plt.subplots(len(FRAMES), 7, figsize=(33, 5 * len(FRAMES)), gridspec_kw=dict(width_ratios=[1.6, 1, 1.1, 1, 1, 1, 1]))
    for row, (title, raw) in zip(axes, FRAMES.items()):
        idx = int(np.searchsorted(ds.keep, raw))
        assert ds.keep[idx] == raw, f'sample {raw} has no labelled path point'
        img, pc, K, E, states, label, w, dt, dm = [x.unsqueeze(0).cuda() for x in ds[idx]]
        with torch.no_grad():
            out = net(img, pc, K, E, dt)[0]
            m = (net.cost(out, SPEED, 0.) if vib else 1 - out[:, :1])[0, 0].cpu().numpy()
        st, lab = states[0].cpu().numpy(), label[0, :, 0].cpu().numpy()
        lab[w[0, :, 0].cpu().numpy() == 0] = np.nan
        on = np.isfinite(st[:, 0])
        st, lab = st[on], lab[on]
        ok = np.isfinite(lab)

        # Camera image at full resolution, path drawn on the ground plane z = 0 of the current extrinsics.
        bi = int(np.searchsorted(ds.bag_sizes, raw, side='right') - 1)
        rb, j = ds.rosbags[bi], raw - ds.bag_sizes[bi] + ds.n_frames - 1
        rgb = cv2.cvtColor(cv2.imread(rb['color_image'][j]), cv2.COLOR_BGR2RGB)
        cam = np.linalg.inv(rb['cam2base'][j]) @ np.c_[st[:, :2], np.zeros(len(st)), np.ones(len(st))].T
        front = cam[2] > .3
        uv = rb['intrinsics'][j] @ cam[:3]
        ax = row[0]
        ax.imshow(rgb)
        ax.scatter(uv[0, front & ok] / uv[2, front & ok], uv[1, front & ok] / uv[2, front & ok], c=lab[front & ok],
                   cmap='RdYlGn_r', vmin=0, vmax=1, s=6)
        ax.set(xlim=(0, rgb.shape[1]), ylim=(rgb.shape[0], 0))
        ax.set_title(f'{title}: sample {raw}', loc='left', fontsize=10)
        ax.axis('off')

        ax = row[1]
        im = ax.imshow(m, extent=ext, vmin=0, vmax=1, cmap='RdYlGn_r', origin='upper')
        ax.plot(st[:, 1], st[:, 0], color='k', lw=3.5, alpha=.6)
        ax.scatter(st[ok, 1], st[ok, 0], c=lab[ok], cmap='RdYlGn_r', vmin=0, vmax=1, s=7, zorder=3)
        ax.plot(0, 0, marker='^', color='k', ms=8)
        ax.set(xlim=(4, -4), ylim=(-1, 8), xlabel='left ← y (m) → right', ylabel='ahead x (m)')
        ax.set_title('costmap' + (f' at {SPEED} m/s' if vib else ''), fontsize=10)

        ax = row[2]
        s = np.r_[0, np.cumsum(np.hypot(*np.diff(st[:, :2], axis=0).T))] + st[0, 0]  # path distance, 0 = rover
        pred = at_path(m, st, b)
        ax.plot(s, lab, color='#f47230', lw=2, label='measured label')
        ax.plot(s, pred, color='#257de0', lw=2, label='costmap under the path')
        good = ok & np.isfinite(pred)
        r = np.corrcoef(pred[good], lab[good])[0, 1] if good.sum() > 10 else np.nan
        ax.set(ylim=(0, 1), xlabel='distance along the driven path (m, 0 = rover)', ylabel='cost')
        ax.set_title(f'along the path: correlation {r:.2f}, mean abs. error {np.nanmean(abs(pred - lab)):.2f}', fontsize=10)
        ax.grid(alpha=.3)
        ax.legend(fontsize=8, loc='upper right')

        # Geometry layer (no learning): height map of the sample's depth frames; grey = no data.
        h, _ = height_map(sample_points(ds, rb, raw - ds.bag_sizes[bi]), b, m.shape)
        geo = features(h)
        for ax, g, (name, lo, hi) in zip(row[3:6], geo, GEO):
            ax.set_facecolor('#bbbbbb')
            gi = ax.imshow(g, extent=ext, vmin=lo, vmax=hi, cmap='magma_r', origin='upper')
            ax.plot(st[:, 1], st[:, 0], color='#257de0', lw=1.5)
            ax.plot(0, 0, marker='^', color='k', ms=8)
            ax.set(xlim=(4, -4), ylim=(-1, 8), xlabel='left ← y (m) → right')
            ax.set_title(f'geometry: {name}; grey = no depth', fontsize=10)
            fig.colorbar(gi, ax=ax, fraction=.046, pad=.02)

        # Step e: worst of learned cost and geometry cost (geometry only within 3 m).
        comb = combine(m, geometry_cost(geo[0], geo[1]), cell_distance(b, m.shape))
        ax = row[6]
        ax.imshow(comb, extent=ext, vmin=0, vmax=1, cmap='RdYlGn_r', origin='upper')
        ax.plot(st[:, 1], st[:, 0], color='k', lw=1.5, alpha=.6)
        ax.add_patch(plt.Circle((0, 0), 3, fill=False, ls='--', color='k', lw=1))
        ax.plot(0, 0, marker='^', color='k', ms=8)
        ax.set(xlim=(4, -4), ylim=(-1, 8), xlabel='left ← y (m) → right')
        ax.set_title('combined: max(learned, geometry); dashed = 3 m', fontsize=10)
    fig.colorbar(im, ax=axes[:, :3], orientation='horizontal', fraction=.02, pad=.04, label='cost: 0 = smooth (green), 1 = rough (red)')
    fig.suptitle(f'{a.step}   ({a.weights})\nPath dots = measured vibration label. '
                 'Validation bags double as the test set and share sites with training.', x=.01, ha='left', fontsize=11)
    fig.savefig(HERE / f'{a.step}.png', dpi=80, bbox_inches='tight')


if __name__ == '__main__':
    main()
