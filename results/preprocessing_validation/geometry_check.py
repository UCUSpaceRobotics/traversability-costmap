#!/usr/bin/env python3
"""Geometric alignment + time-sync check on converted recordings, using the unchanged
WayFASTER dataloader (read_data/get_states/get_extrinsics/read_pcloud).

For 6-frame windows: the future path (states, frame of the last image) is compared with
the depth points of the same window. If poses, extrinsics and frames agree, depth points
under the path (0.5-6 m ahead) lie at z ~ 0 in base_footprint and the path stays on ground.
Usage: python geometry_check.py <recording_dir> [...]; writes out/geometry_<name>.png/.json.
A dummy traversability column is added IN MEMORY only (read_data requires one); labels are not used.
"""
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pandas as pd
import yaml

from odometry_sources import OUT, REPO

sys.path.insert(0, str(REPO / 'wayfaster'))
from wayfaster.train.dataloader import Dataset  # noqa: E402

cfg = yaml.safe_load((REPO / 'wayfaster/configs/finetune_rover.yaml').read_text())
ds = Dataset.__new__(Dataset)
ds.dt, ds.horizon = cfg['TRAINING']['DT'], cfg['TRAINING']['HORIZON']
ds.grid_bounds, ds.verbose = cfg['MODEL']['GRID_BOUNDS'], False
T = cfg['MODEL']['TIME_LENGTH']


def check(rec: Path):
    states = pd.read_csv(rec / 'states_unlabeled.csv')
    states['traversability'] = '[0 0]'
    data = ds.read_data(states, pd.read_csv(rec / 'images.csv'), str(rec))
    n = len(data['image_timestamp'])
    results, examples = [], []
    for i in range(0, n - T + 1, 5):
        stamps = data['image_timestamp'][i:i + T]
        st, _ = ds.get_states(data, stamps, np.eye(4))
        ext = ds.get_extrinsics(data, stamps, [c.copy() for c in data['cam2base'][i:i + T]])
        path = st[np.isfinite(st[:, 0]), :2]
        ahead = path[(path[:, 0] > 0.5) & (path[:, 0] < 6) & (np.abs(path[:, 1]) < 4)]
        if len(ahead) < 10:
            continue  # rover not moving forward in this window
        depth = cv2.imread(data['depth_image'][i + T - 1], -1).astype(float)
        K = data['intrinsics'][i + T - 1]
        v, u = np.nonzero(depth > 0)
        z = depth[v, u] * 1e-3
        pts = (ext[-1][:3, :3] @ (np.linalg.inv(K) @ np.vstack([u * z, v * z, z])) + ext[-1][:3, 3:4]).T
        # Depth points within 10 cm (xy) of any path sample ahead.
        d = np.full(len(pts), np.inf)
        for p in ahead[::3]:
            d = np.minimum(d, np.hypot(pts[:, 0] - p[0], pts[:, 1] - p[1]))
        under = pts[d < 0.10]
        if len(under) < 50:
            continue
        results.append(dict(index=i, path_points_ahead=len(ahead), depth_points_under_path=len(under),
                            ground_z_median_m=float(np.median(under[:, 2])),
                            ground_z_p90_abs_m=float(np.percentile(np.abs(under[:, 2]), 90)),
                            frac_under_path_above_0p25m=float(np.mean(under[:, 2] > 0.25))))
        if len(examples) < 3 and i % 40 == 0:
            examples.append((i, path, ext, K, data))
    sync = pd.read_csv(rec / 'synchronization.csv')
    r = pd.DataFrame(results)
    summary = dict(recording=rec.name, windows=len(r),
                   ground_z_median_of_medians_m=float(r.ground_z_median_m.median()),
                   ground_z_median_p10_p90_m=[float(r.ground_z_median_m.quantile(.1)), float(r.ground_z_median_m.quantile(.9))],
                   windows_with_obstacle_frac_gt_5pct=int((r.frac_under_path_above_0p25m > .05).sum()),
                   sync_pairs=len(sync),
                   depth_minus_rgb_ns_max_abs=int(sync.depth_minus_rgb_ns.abs().max()),
                   nearest_odom_offset_ms_median=float(sync.nearest_odom_offset_ns.median() / 1e6),
                   nearest_odom_offset_ms_max=float(sync.nearest_odom_offset_ns.max() / 1e6),
                   rgb_period_ms_median=float(np.median(np.diff(sync.rgb_timestamp_ns)) / 1e6),
                   rgb_period_ms_max=float(np.max(np.diff(sync.rgb_timestamp_ns)) / 1e6))
    r.to_csv(OUT / f'geometry_{rec.name}.csv', index=False)
    (OUT / f'geometry_{rec.name}.json').write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    plot(rec.name, examples)


def plot(name, examples):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(len(examples), 2, figsize=(14, 4.5 * len(examples)), squeeze=False)
    for row, (i, path, ext, K, data) in zip(ax, examples):
        rgb = cv2.cvtColor(cv2.imread(data['color_image'][i + T - 1]), cv2.COLOR_BGR2RGB)
        cam = np.linalg.inv(ext[-1]) @ np.c_[path, np.zeros(len(path)), np.ones(len(path))].T
        ok = cam[2] > 0.3
        uv = K @ cam[:3, ok]
        row[0].imshow(rgb)
        row[0].plot(uv[0] / uv[2], uv[1] / uv[2], 'r.', ms=2)
        row[0].set(xlim=(0, rgb.shape[1]), ylim=(rgb.shape[0], 0), title=f'{name} idx {i}: future path (z=0) on last RGB')
        depths = [cv2.imread(data['depth_image'][i + t], -1) for t in range(T)]
        grid = ds.read_pcloud(depths, [data['intrinsics'][i + t] for t in range(T)], ext)
        # grid: T x Z x X x Y with X index 0 = +8 m, Y index 0 = +5 m (dataloader convention)
        occ = grid[-1].max(0)
        row[1].imshow(occ, cmap='gray_r', extent=(5, -5, -2, 8), origin='upper')
        row[1].plot(path[:, 1], path[:, 0], 'r-', lw=1.5)
        row[1].set(xlim=(5, -5), ylim=(-2, 8), xlabel='y (m, left +)', ylabel='x (m, forward)',
                   title='BEV occupancy (read_pcloud, last frame) + path')
    fig.tight_layout()
    fig.savefig(OUT / f'geometry_{name}.png', dpi=90)
    plt.close(fig)


if __name__ == '__main__':
    for arg in sys.argv[1:]:
        check(Path(arg))
