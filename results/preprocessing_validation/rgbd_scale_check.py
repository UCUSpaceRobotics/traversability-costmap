#!/usr/bin/env python3
"""Independent distance reference: frame-to-frame RGB-D PnP (ORB + registered depth +
solvePnPRansac) on converted images, compared with wheel / ZED / fused distance over the
same image intervals. Shares only the ZED depth calibration with ZED odometry, not its tracker.
Usage: python rgbd_scale_check.py <bag_dir> <converted_recording_dir>  -> out/scale_<name>.json
shortcut: frame-to-frame only (no keyframes/BA); fine for ratios over ~40 s, not for paths.
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from load_sources import load, SOURCES
from odometry_sources import OUT

bag, rec = Path(sys.argv[1]), Path(sys.argv[2])
imgs = pd.read_csv(rec / 'images.csv', dtype={'timestamp': str})
t_img = np.array([int(s.replace('.', '')) for s in imgs.timestamp], dtype=np.int64)
K = np.fromstring(imgs.intrinsics[0].replace('[', ' ').replace(']', ' '), sep=' ').reshape(3, 3)
orb, bf = cv2.ORB_create(1500), cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
d = load(bag)


def dist(src, a, b):
    s = d[src]
    x, y = np.interp([a, b], s['t'], s['x']), np.interp([a, b], s['t'], s['y'])
    sel = (s['t'] > a) & (s['t'] < b)
    xs, ys = np.r_[x[0], s['x'][sel], x[1]], np.r_[y[0], s['y'][sel], y[1]]
    return float(np.hypot(np.diff(xs), np.diff(ys)).sum())


rows, prev = [], None
for i in range(len(imgs)):
    gray = cv2.cvtColor(cv2.imread(str(rec / imgs.image[i])), cv2.COLOR_BGR2GRAY)
    depth = cv2.imread(str(rec / imgs.depth[i]), -1).astype(float) / 1000
    kp, des = orb.detectAndCompute(gray, None)
    if prev is not None and des is not None and prev[1] is not None:
        kp0, des0, depth0 = prev
        m = bf.match(des0, des)
        obj, img = [], []
        for mm in m:
            u, v = map(int, kp0[mm.queryIdx].pt)
            z = depth0[v, u]
            if 0.5 < z < 8:
                obj.append(np.linalg.inv(K) @ [u * z, v * z, z])
                img.append(kp[mm.trainIdx].pt)
        if len(obj) >= 30:
            ok, rv, tv, inl = cv2.solvePnPRansac(np.array(obj), np.array(img), K, None,
                                                 reprojectionError=2.0, iterationsCount=200)
            if ok and inl is not None and len(inl) >= 25:
                rows.append(dict(i=i, inliers=len(inl), pnp_m=float(np.linalg.norm(tv)),
                                 **{f'{s}_m': dist(s, t_img[i - 1], t_img[i]) for s in SOURCES}))
    prev = (kp, des, depth)

r = pd.DataFrame(rows)
moving = r[r.wheels_m > 0.03]  # skip standstill, where ratios are noise
summary = dict(recording=rec.name, frame_pairs=len(r), moving_pairs=len(moving),
               pnp_total_m=float(moving.pnp_m.sum()),
               **{f'{s}_over_pnp': float(moving[f'{s}_m'].sum() / moving.pnp_m.sum()) for s in SOURCES})
r.to_csv(OUT / f'scale_{rec.name}.csv', index=False)
(OUT / f'scale_{rec.name}.json').write_text(json.dumps(summary, indent=2))
print(json.dumps(summary, indent=2))
