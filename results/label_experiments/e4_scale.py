#!/usr/bin/env python3
"""E4: ZED distance scale vs frame-to-frame RGB-D PnP, decoding images in memory.

Same ORB + registered depth + solvePnPRansac logic as ../preprocessing_validation/rgbd_scale_check.py.
Only straight moving frame pairs are used (|cmd ω| < 0.05 rad/s, wheel speed > 0.2 m/s): PnP measures the
camera's translation, which equals the base's only when not turning.
Step 1 (amendment 2): PnP/wheel on the cinema-ground bags; |ratio-1| > 3% -> E4 inconclusive.
Usage: python e4_scale.py [--jobs 3]  -> e4/pairs_<bag>.csv, e4_scale.csv, e4_summary.json
shortcut: frame-to-frame only (no keyframes/BA); fine for distance ratios over minutes, not for paths.
"""
import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from rosbags.highlevel import AnyReader

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'preprocessing_validation'))
from load_sources import bag_path, load  # noqa: E402
from src.base import CAMERA_TOPIC, depth_from_compressed  # noqa: E402
from src.synchronization import iter_rgbd_pairs  # noqa: E402

BAGS = {'20261019_152249_v0p5': ('2026-10-19_ucu-cinema', 'ground'),
        '20261019_170619_v0p8': ('2026-10-19_ucu-cinema', 'ground'),
        '20261119_135544_v0p8': ('2026-11-19_stryiskiy-park', 'asphalt'),
        '20261119_142319_v1p0': ('2026-11-19_stryiskiy-park', 'asphalt'),
        '20261115_140803_v0p8': ('2026-11-15_stryiskiy-park', 'leaves'),
        '20261119_134414_v0p5': ('2026-11-19_stryiskiy-park', 'leaves;grass')}
BLOCK = 75  # pairs per bootstrap block, ~10 s at 7.5 Hz
RNG = np.random.default_rng(0)


def dist(s, a, b):
    x, y = np.interp([a, b], s['t'], s['x']), np.interp([a, b], s['t'], s['y'])
    sel = (s['t'] > a) & (s['t'] < b)
    return float(np.hypot(np.diff(np.r_[x[0], s['x'][sel], x[1]]), np.diff(np.r_[y[0], s['y'][sel], y[1]])).sum())


def run(bag):
    session, terrain = BAGS[bag]
    path = bag_path(session, bag)
    d = load(path)
    ct = np.array([c.t_ns for c in d['commands']])
    cw = np.array([c.omega for c in d['commands']])
    orb, bf = cv2.ORB_create(1500), cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
    rows, prev, K = [], None, None
    with AnyReader([path]) as reader:
        for conn, _, raw in reader.messages(connections=[c for c in reader.connections if c.topic == CAMERA_TOPIC]):
            K = np.asarray(reader.deserialize(raw, conn.msgtype).k, dtype=float).reshape(3, 3)
            break
        for t, rm, _, dm in iter_rgbd_pairs(reader, int(30e6), int(10e9), {}):
            gray = cv2.imdecode(np.frombuffer(bytes(rm.data), np.uint8), cv2.IMREAD_GRAYSCALE)
            depth = depth_from_compressed(dm)
            assert depth.shape == gray.shape, (depth.shape, gray.shape)  # registered depth shares K
            kp, des = orb.detectAndCompute(gray, None)
            if prev is not None and des is not None and prev[1] is not None:
                t0, kp0, des0, depth0 = prev
                obj, img = [], []
                for mm in bf.match(des0, des):
                    u, v = map(int, kp0[mm.queryIdx].pt)
                    z = depth0[v, u]
                    if 0.5 < z < 8:
                        obj.append(np.linalg.inv(K) @ [u * z, v * z, z])
                        img.append(kp[mm.trainIdx].pt)
                if len(obj) >= 30:
                    ok, _, tv, inl = cv2.solvePnPRansac(np.array(obj), np.array(img), K, None,
                                                        reprojectionError=2.0, iterationsCount=200)
                    if ok and inl is not None and len(inl) >= 25:
                        j = np.clip(np.searchsorted(ct, [t0, t], side='right') - 1, 0, len(ct) - 1)
                        rows.append(dict(t_ns=t, dt_s=(t - t0) / 1e9, inliers=len(inl), pnp_m=float(np.linalg.norm(tv)),
                                         zed_m=dist(d['zed'], t0, t), wheel_m=dist(d['wheels'], t0, t),
                                         cmd_w_abs=float(np.abs(cw[j[0]:j[1] + 1]).max())))
            prev = (t, kp, des, depth)
    r = pd.DataFrame(rows)
    (HERE / 'e4').mkdir(exist_ok=True)
    r.to_csv(HERE / 'e4' / f'pairs_{bag}.csv', index=False)
    s = straight(r)
    print(f'{bag}: {len(r)} pairs, {len(s)} straight moving, zed/pnp {s.zed_m.sum() / s.pnp_m.sum():.3f}, '
          f'pnp/wheel {s.pnp_m.sum() / s.wheel_m.sum():.3f}', flush=True)
    return bag


def straight(r):
    return r[(r.cmd_w_abs < .05) & (r.wheel_m / r.dt_s > .2)].reset_index(drop=True)


def block_boot(s, num, den, n=2000):
    """95% CI of sum(num)/sum(den) with ~10 s block resampling (neighbouring pairs are correlated)."""
    blocks = [s.iloc[i:i + BLOCK] for i in range(0, len(s), BLOCK)]
    nb, db = np.array([b[num].sum() for b in blocks]), np.array([b[den].sum() for b in blocks])
    k = RNG.integers(0, len(blocks), (n, len(blocks)))
    return np.percentile(nb[k].sum(1) / db[k].sum(1), [2.5, 97.5]), nb, db


def summarize():
    rows, per = [], {}
    for bag, (_, terrain) in BAGS.items():
        s = straight(pd.read_csv(HERE / 'e4' / f'pairs_{bag}.csv'))
        ci, nb, db = block_boot(s, 'zed_m', 'pnp_m')
        ci_w, _, _ = block_boot(s, 'pnp_m', 'wheel_m')
        per[bag] = (nb, db)
        rows.append(dict(bag=bag, terrain=terrain, group='flat' if terrain in ('ground', 'asphalt') else 'veg',
                         straight_pairs=len(s), pnp_m=s.pnp_m.sum(), zed_m=s.zed_m.sum(), wheel_m=s.wheel_m.sum(),
                         zed_over_pnp=s.zed_m.sum() / s.pnp_m.sum(), zed_over_pnp_lo=ci[0], zed_over_pnp_hi=ci[1],
                         pnp_over_wheel=s.pnp_m.sum() / s.wheel_m.sum(), pnp_over_wheel_lo=ci_w[0], pnp_over_wheel_hi=ci_w[1]))
    t = pd.DataFrame(rows)
    t.to_csv(HERE / 'e4_scale.csv', index=False)
    ground = t[t.terrain == 'ground']
    val = float(ground.pnp_m.sum() / ground.wheel_m.sum())
    inconclusive = abs(val - 1) > .03
    # Scale difference veg - flat: resample bags within each group, then ~10 s blocks within each bag.
    diffs = []
    for _ in range(2000):
        m = {}
        for g, x in t.groupby('group'):
            vals = []
            for bag in RNG.choice(x.bag.to_numpy(), len(x)):
                nb, db = per[bag]
                k = RNG.integers(0, len(nb), len(nb))
                vals.append(nb[k].sum() / db[k].sum())
            m[g] = np.mean(vals)
        diffs.append(m['veg'] - m['flat'])
    gm = t.groupby('group').zed_over_pnp.mean()
    out = dict(validation_pnp_over_wheel_cinema_ground=val, validation_tolerance=.03,
               artefact_test_inconclusive=bool(inconclusive),
               scale_veg_minus_flat=float(gm['veg'] - gm['flat']),
               scale_diff_ci=[float(x) for x in np.percentile(diffs, [2.5, 97.5])],
               n_bags_flat=int((t.group == 'flat').sum()), n_bags_veg=int((t.group == 'veg').sum()))
    ci = out['scale_diff_ci']
    out['terrain_dependent_scale'] = bool(abs(out['scale_veg_minus_flat']) >= .05 and (ci[0] > 0 or ci[1] < 0))
    (HERE / 'e4_summary.json').write_text(json.dumps(out, indent=2))
    print(json.dumps(out))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--jobs', type=int, default=3)
    p.add_argument('--summary-only', action='store_true')
    a = p.parse_args()
    if not a.summary_only:
        with ProcessPoolExecutor(a.jobs) as ex:
            list(ex.map(run, BAGS))
    summarize()
