#!/usr/bin/env python3
"""Camera height and tilt: a hand measurement checked against a floor-plane fit in the depth images.

Rerun whenever the camera mount changes. Needs one converted recording (preprocess_wayfaster.py convert)
driven or parked on flat floor; only its depth images, intrinsics and current cam2base are read.

  python scripts/calibrate_camera.py <converted_recording_dir> \
      --height-m 0.55 --pitch-deg 12 [--roll-deg 0] [--out config/camera_calibration/<name>.json]

Hand measurement: --height-m = left ZED lens centre above the floor; --pitch-deg = how far the camera looks
down (positive = down), e.g. a phone inclinometer on the camera's top face; --roll-deg positive = right side down.
The fit takes the dominant plane in each depth frame (RANSAC, 2 cm inliers, at most 30 deg from the current
TF's floor) and reports the median over frames. If hand and fit agree within 3 cm and 1 deg, --out gets a
4x4 base_footprint<-camera matrix for `convert --cam2base-json`: height, pitch and roll from the fit, and
x, y and heading kept from the current TF (a floor plane cannot measure them). Exit 1 = disagree, 2 = no hand values, 3 = too few flat-floor frames.
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'preprocessing'))
from src.make_npz import decode_matrix  # noqa: E402
from src.transforms import validate_transform  # noqa: E402

HEIGHT_TOL_M, ANGLE_TOL_DEG = 0.03, 1.0


def floor_plane(pts, up_guess, rng, iters=200, tol=.02):
    """Unit normal n (pointing from the floor to the camera) and camera height h, so floor points satisfy n.p = -h."""
    best, best_n = None, -1
    for _ in range(iters):
        a, b, c = pts[rng.choice(len(pts), 3, replace=False)]
        n = np.cross(b - a, c - a)
        if np.linalg.norm(n) < 1e-9:
            continue
        n /= np.linalg.norm(n)
        n = n if n @ up_guess > 0 else -n
        if n @ up_guess < np.cos(np.radians(30)):
            continue  # a wall or a rubble face, not the floor
        inl = np.abs(pts @ n - a @ n) < tol
        if inl.sum() > best_n:
            best, best_n = inl, inl.sum()
    if best is None:
        return None
    p = pts[best]
    n = np.linalg.svd(p - p.mean(0))[2][-1]  # least-squares refit on the inliers
    n = n if n @ up_guess > 0 else -n
    return n, float(-(p.mean(0) @ n)), float(best.mean())


def angles(n):
    """Camera pitch down and roll (deg) from the floor normal in optical coordinates (x right, y down, z ahead)."""
    return float(np.degrees(-np.arcsin(n[2]))), float(np.degrees(np.arctan2(-n[0], -n[1])))


def cam2base_from_floor(n, h, old):
    """Rotation from the floor normal, heading and x, y from the old transform; floor points land on z = 0."""
    x = old[0, :3] - (old[0, :3] @ n) * n  # old base forward axis in camera coords, made parallel to the floor
    x /= np.linalg.norm(x)
    T = np.eye(4)
    T[:3, :3] = np.stack((x, np.cross(n, x), n))
    T[:3, 3] = old[0, 3], old[1, 3], h
    return validate_transform(T)


def fit_frame(rec, r, rng, step=4, max_range=4.):
    """Floor fit of one images.csv row: dict with the camera-frame normal n and height, or None."""
    K, old = decode_matrix(r.intrinsics, (3, 3)), decode_matrix(r.cam2base, (4, 4))
    d = cv2.imread(str(rec / r.depth), -1)[::step, ::step] * 1e-3
    v, u = np.nonzero((d > .3) & (d < max_range))
    z = d[v, u]
    pts = (np.linalg.inv(K) @ np.stack((u * step * z, v * step * z, z))).T
    if len(pts) < 500:
        return None
    fit = floor_plane(pts, old[2, :3], rng)
    if fit is None or fit[2] < .3:
        return None  # floor not the dominant surface in this frame
    n, h, share = fit
    return dict(t=r.timestamp, height_m=h, pitch_deg=angles(n)[0], roll_deg=angles(n)[1], inliers=share, n=n, old=old)


def fit_recording(rec, n_frames, rng):
    imgs = pd.read_csv(rec / 'images.csv')
    rows = [fit_frame(rec, r, rng) for _, r in imgs.iloc[np.linspace(0, len(imgs) - 1, n_frames).astype(int)].iterrows()]
    return pd.DataFrame([r for r in rows if r]), decode_matrix(imgs.cam2base.iloc[-1], (4, 4))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('recording', type=Path)
    ap.add_argument('--height-m', type=float)
    ap.add_argument('--pitch-deg', type=float)
    ap.add_argument('--roll-deg', type=float, default=0.)
    ap.add_argument('--frames', type=int, default=100)
    ap.add_argument('--out', type=Path, help='write the calibrated cam2base JSON here if hand and fit agree')
    a = ap.parse_args()
    f, old = fit_recording(a.recording, a.frames, np.random.default_rng(0))
    if len(f) < 10:
        print(f'only {len(f)} frames had the floor as the dominant plane; use a flat-floor recording', file=sys.stderr)
        sys.exit(3)
    n = np.median(np.stack(f.n), 0)
    n /= np.linalg.norm(n)
    h = float(f.height_m.median())
    fit = dict(height_m=h, pitch_deg=angles(n)[0], roll_deg=angles(n)[1])
    spread = {k: [float(q) for q in f[k].quantile([.1, .9])] for k in fit}
    tf = dict(height_m=float(old[2, 3]), pitch_deg=angles(old[2, :3])[0], roll_deg=angles(old[2, :3])[1])
    new = cam2base_from_floor(n, h, old)
    report = dict(recording=str(a.recording), frames_used=len(f), frames_tried=a.frames,
                  median_inlier_share=float(f.inliers.median()), floor_fit=fit, floor_fit_p10_p90=spread,
                  current_tf=tf,
                  # the floor point straight below the camera, as the current TF places it (should be 0)
                  floor_height_in_current_tf_m=float((old[:3, :3] @ (-h * n) + old[:3, 3])[2]))
    print(json.dumps(report, indent=1))
    if a.height_m is None or a.pitch_deg is None:
        print('\nNo hand measurement given (--height-m, --pitch-deg): nothing written.')
        sys.exit(2)
    diff = dict(height_m=h - a.height_m, pitch_deg=fit['pitch_deg'] - a.pitch_deg, roll_deg=fit['roll_deg'] - a.roll_deg)
    ok = abs(diff['height_m']) <= HEIGHT_TOL_M and all(abs(diff[k]) <= ANGLE_TOL_DEG for k in ('pitch_deg', 'roll_deg'))
    print(f'\nfit - hand: {json.dumps({k: round(v, 3) for k, v in diff.items()})} -> '
          f'{"AGREE" if ok else "DISAGREE"} (tolerance {HEIGHT_TOL_M * 100:.0f} cm, {ANGLE_TOL_DEG:.0f} deg)')
    if not ok:
        sys.exit(1)
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(new.round(6).tolist()))
        print(f'wrote {a.out}')


if __name__ == '__main__':
    main()
