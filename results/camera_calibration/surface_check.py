#!/usr/bin/env python3
"""Did the camera mount change between the cinema (October) and park (November) sessions?

Run from the repo root: ../.venv/bin/python results/camera_calibration/surface_check.py   (~5 min)
1. Floor fit (scripts/calibrate_camera.py) on every 10th frame (every asphalt frame: it is rare) of every rover_vib
   clip whose view is one annotated surface (terrain at t, t+1.5 s and t+3 s the same; results/label_experiments/terrain_segments.csv) -> surfaces.csv.
2. Calibrations from hard flat surfaces only: cinema floor ('ground') and park asphalt.
3. Swap test: each calibration applied to the other site's hard-surface frames; ground height under the rover and
   slope ahead / sideways after each -> swap.json. Level = |height| <= 3 cm and |slopes| <= 1 deg.
4. swap_paths.jpg: driven path drawn on the floor with the current TF (red), own-site fit (green), other site's (blue).
5. Heading test per recording: tilt = mount + surface slope x cos/sin(heading). A sloped floor shows up as an amplitude.
6. config/camera_calibration/<session>.json for convert --cam2base-json: one fit for all sessions if it levels both
   sites, else each site's own hard-surface fit (the mount probably changed).
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / 'scripts'))
from calibrate_camera import angles, cam2base_from_floor, decode_matrix, fit_frame  # noqa: E402

DATA = REPO / 'wayfaster/dataset/rover_vib'
LAB = REPO / 'results/label_experiments'
HARD = {'cinema': 'ground', 'park': 'asphalt'}
HEIGHT_TOL, SLOPE_TOL = .03, 1.


def terrain_lookup(bag):
    """Annotated surface at absolute image time (s); None outside the segments. Same clock rule as train_e8/evaluate.py."""
    w = pd.read_csv(LAB / 'windows' / f'{bag}.csv', usecols=['t_ns', 't_s'])
    t0 = float(np.median(w.t_ns / 1e9 - w.t_s))
    segs = pd.read_csv(LAB / 'terrain_segments.csv').query('bag == @bag')

    def at(t):
        hit = segs[(segs.t_start <= t - t0) & (segs.t_end >= t - t0)].terrain
        return hit.iat[0] if len(hit) else None
    return at


def fit_all():
    rows, rng = [], np.random.default_rng(0)
    for clip in sorted(DATA.glob('*/*__clip*')):
        bag = clip.name.split('__')[1]
        if not (LAB / 'windows' / f'{bag}.csv').exists():
            continue
        at = terrain_lookup(bag)
        imgs = pd.read_csv(clip / 'images.csv')
        name = str(clip.relative_to(DATA))
        _, yaw = heading(name)
        has_asphalt = 'asphalt' in set(pd.read_csv(LAB / 'terrain_segments.csv').query('bag == @bag').terrain)
        for i, r in imgs.iloc[::1 if has_asphalt else 10].iterrows():
            s = {at(r.timestamp + dt) for dt in (0, 1.5, 3)}
            if len(s) != 1 or None in s or (i % 10 and s != {'asphalt'}):
                continue
            f = fit_frame(clip, r, rng)
            if f:
                rows.append(dict(f, clip=name, frame=i, surface=s.pop(), yaw=yaw(r.timestamp),
                                 site='cinema' if 'cinema' in clip.name else 'park', session=clip.name.split('__')[0]))
    return pd.DataFrame(rows)


def calibration(f):
    n = np.median(np.stack(f.n), 0)
    return n / np.linalg.norm(n), float(f.height_m.median())


def ground_in_base(f, T_of):
    """Per frame: floor height under base_footprint (m) and slope ahead / to the left (deg) with T_of(frame)."""
    out = []
    for r in f.itertuples():
        T = T_of(r)
        nb = T[:3, :3] @ r.n
        out.append(((nb @ T[:3, 3] - r.height_m) / nb[2], np.degrees(np.arctan(-nb[0] / nb[2])),
                    np.degrees(np.arctan(-nb[1] / nb[2]))))
    o = pd.DataFrame(out, columns=['height_m', 'slope_ahead_deg', 'slope_left_deg'])
    return {k: dict(median=float(o[k].median()), p10_p90=[float(q) for q in o[k].quantile([.1, .9])]) for k in o}


def heading(clip):
    """Odometry states of a clip and a function: time -> heading (rad)."""
    s = pd.read_csv(DATA / clip / 'states.csv')
    q = np.stack(s.quaternion.map(lambda v: np.fromstring(v.strip('[]'), sep=' ')))  # w x y z
    yaw = 2 * np.arctan2(q[:, 3], q[:, 0])
    return s, lambda t: yaw[min(int(np.searchsorted(s.timestamp, t)), len(s) - 1)]


def path_in_frame(clip, t, seconds=8):
    """Driven path (x ahead, y left) in the base frame at time t, heading-only as in the WayFASTER dataloader."""
    s, yaw_at = heading(clip)
    p = np.stack(s.position.map(lambda v: np.fromstring(v.strip('[]'), sep=' ')))[:, :2]
    i = min(int(np.searchsorted(s.timestamp, t)), len(s) - 1)
    sel = (s.timestamp >= t) & (s.timestamp <= t + seconds)
    d = p[sel.to_numpy()] - p[i]
    c, sn = np.cos(yaw_at(t)), np.sin(yaw_at(t))
    return np.c_[c * d[:, 0] + sn * d[:, 1], -sn * d[:, 0] + c * d[:, 1]]


def heading_test(f):
    """Per recording with >= 30 frames: constant tilt/roll and the heading-dependent amplitude (deg)."""
    out = {}
    for bag, g in f.groupby(f['clip'].str.split('__').str[1]):
        if len(g) < 30:
            continue
        A = np.c_[np.ones(len(g)), np.cos(g.yaw), np.sin(g.yaw)]
        out[bag] = dict(frames=len(g), heading_span_deg=float(np.degrees(np.ptp(np.unwrap(g.yaw.to_numpy())))))
        for k in ('pitch_deg', 'roll_deg'):
            c = np.linalg.lstsq(A, g[k], rcond=None)[0]
            out[bag][k] = dict(constant=float(c[0]), heading_amplitude=float(np.hypot(c[1], c[2])),
                               r2=float(1 - ((g[k] - A @ c) ** 2).sum() / ((g[k] - g[k].mean()) ** 2).sum()))
    return out


def render(f, cal, out):
    tiles = []
    for site, surface in [('cinema', 'ground'), ('cinema', 'stones'), ('park', 'asphalt'), ('park', 'leaves')]:
        g = f[(f.site == site) & (f.surface == surface)]
        if not len(g):
            continue
        r = g.iloc[len(g) // 2]
        clip = DATA / r['clip']
        img_row = pd.read_csv(clip / 'images.csv').iloc[r['frame']]
        im = cv2.imread(str(clip / img_row.image))
        K = decode_matrix(img_row.intrinsics, (3, 3))
        path = path_in_frame(r['clip'], r['t'])
        other = 'park' if site == 'cinema' else 'cinema'
        for T, col in ((r['old'], (0, 0, 255)), (cam2base_from_floor(*cal[site], r['old']), (0, 200, 0)),
                       (cam2base_from_floor(*cal[other], r['old']), (255, 120, 0))):
            cam = np.linalg.inv(T) @ np.c_[path, np.zeros(len(path)), np.ones(len(path))].T
            ok = cam[2] > .3
            uv = (K @ cam[:3, ok])[:2] / cam[2, ok]
            for x, y in uv.T:
                if abs(x) < 1e4 and abs(y) < 1e4:
                    cv2.circle(im, (int(x), int(y)), 4, col, -1)
        cv2.putText(im, f'{site} {surface}', (12, 40), 0, 1.3, (0, 0, 0), 8)
        cv2.putText(im, f'{site} {surface}', (12, 40), 0, 1.3, (255, 255, 255), 3)
        tiles.append(cv2.resize(im, (640, 360)))
    legend = np.full((50, 640 * len(tiles), 3), 255, np.uint8)
    cv2.putText(legend, 'red: current TF   green: fit from this site\'s hard surface   blue: fit from the other site',
                (12, 34), 0, .9, (0, 0, 0), 2)
    cv2.imwrite(str(out), np.vstack([np.hstack(tiles), legend]), [cv2.IMWRITE_JPEG_QUALITY, 85])


def main():
    f = fit_all()
    f.drop(columns=['n', 'old']).to_csv(HERE / 'surfaces.csv', index=False)
    table = f.groupby(['site', 'session', 'surface']).agg(
        frames=('height_m', 'size'), height_m=('height_m', 'median'), pitch_deg=('pitch_deg', 'median'),
        roll_deg=('roll_deg', 'median'), height_p10=('height_m', lambda x: x.quantile(.1)),
        height_p90=('height_m', lambda x: x.quantile(.9)))
    print(table.round(3).to_string())
    hard = {s: f[(f.site == s) & (f.surface == HARD[s])] for s in HARD}
    cal = {s: calibration(hard[s]) for s in HARD}
    res = dict(calibrations={s: dict(surface=HARD[s], frames=len(hard[s]), height_m=cal[s][1],
                                     pitch_deg=angles(cal[s][0])[0], roll_deg=angles(cal[s][0])[1]) for s in HARD})
    res['cinema_minus_park'] = {k: res['calibrations']['cinema'][k] - res['calibrations']['park'][k]
                                for k in ('height_m', 'pitch_deg', 'roll_deg')}
    res['ground_after'] = {}
    for target in HARD:
        for name, T_of in [('current TF', lambda r: r.old)] + [
                (f'{src} fit', lambda r, c=cal[src]: cam2base_from_floor(*c, r.old)) for src in HARD]:
            g = ground_in_base(hard[target], T_of)
            g['level'] = bool(abs(g['height_m']['median']) <= HEIGHT_TOL and
                              all(abs(g[k]['median']) <= SLOPE_TOL for k in ('slope_ahead_deg', 'slope_left_deg')))
            res['ground_after'][f'{target} {HARD[target]}, {name}'] = g
    res['one_calibration_levels_both'] = {src: all(res['ground_after'][f'{t} {HARD[t]}, {src} fit']['level'] for t in HARD)
                                          for src in HARD}
    res['heading_test'] = heading_test(f)
    single = [src for src, ok in res['one_calibration_levels_both'].items() if ok]
    res['calibration_files'] = {}
    out = REPO / 'config/camera_calibration'
    out.mkdir(parents=True, exist_ok=True)
    for session, g in f.groupby('session'):
        src = single[0] if single else g.site.iat[0]
        T = cam2base_from_floor(*cal[src], g.old.iat[0])  # x, y, heading from this session's TF
        (out / f'{session}.json').write_text(json.dumps(T.round(6).tolist()))
        res['calibration_files'][session] = f'{src} {HARD[src]} fit'
    (HERE / 'swap.json').write_text(json.dumps(res, indent=1))
    print(json.dumps({k: res[k] for k in ('calibrations', 'cinema_minus_park', 'one_calibration_levels_both',
                                          'calibration_files')}, indent=1))
    render(f, cal, HERE / 'swap_paths.jpg')


if __name__ == '__main__':
    main()
