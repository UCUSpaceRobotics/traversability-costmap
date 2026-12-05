#!/usr/bin/env python3
"""Lag-compensated regression of the fused (/rover/odom) twist on wheel, ZED and gyro twist,
plus a /rover/cmd_vel sanity summary. Usage: python fusion_check.py; writes out/fusion_check.csv."""
import csv
import numpy as np
from load_sources import load, bag_path, SOURCES
from odometry_sources import manifest_rows, grid_interp, zoh, best_lag, OUT

HZ = 50

def shifted(y, lag_s):
    k = int(round(lag_s * HZ))
    return np.r_[np.full(k, y[0]), y[:len(y) - k]] if k > 0 else y

rows = []
for meta in manifest_rows():
    d = load(bag_path(meta['session'], meta['bag']))
    cmd_v = np.array([c.v for c in d['commands']]); cmd_w = np.array([c.omega for c in d['commands']])
    t0 = max(d[k]['t'][0] for k in SOURCES) + int(.5e9); t1 = min(d[k]['t'][-1] for k in SOURCES) - int(.5e9)
    g = np.arange(t0, t1, int(1e9 / HZ), dtype=np.int64)
    s = {k: {f: grid_interp(g, d[k]['t'], d[k][f]) for f in ('vx', 'wz')} for k in SOURCES}
    gyro = grid_interp(g, d['imu']['t'], d['imu']['wz'])
    fv, fw = s['fused']['vx'], s['fused']['wz']
    # Shift each input by its own best lag towards the fused signal, then fit fused = a*in1 + b*in2.
    lw = best_lag(s['wheels']['vx'], fv, HZ)[0]; lz = best_lag(s['zed']['vx'], fv, HZ)[0]
    A = np.column_stack([shifted(s['wheels']['vx'], lw), shifted(s['zed']['vx'], lz)])
    cv, *_ = np.linalg.lstsq(A, fv, rcond=None); r2v = 1 - np.var(fv - A @ cv) / np.var(fv)
    r2v_w = 1 - np.var(fv - A[:, :1] @ np.linalg.lstsq(A[:, :1], fv, rcond=None)[0]) / np.var(fv)
    r2v_z = 1 - np.var(fv - A[:, 1:] @ np.linalg.lstsq(A[:, 1:], fv, rcond=None)[0]) / np.var(fv)
    lg = best_lag(gyro, fw, HZ)[0]; lww = best_lag(s['wheels']['wz'], fw, HZ)[0]
    B = np.column_stack([shifted(s['wheels']['wz'], lww), shifted(gyro, lg)])
    cw, *_ = np.linalg.lstsq(B, fw, rcond=None); r2w = 1 - np.var(fw - B @ cw) / np.var(fw)
    cmd_dt = np.diff([c.t_ns for c in d['commands']]) / 1e9
    rows.append(dict(bag=meta['bag'], terrain=meta['terrain'],
                     cmd_count=len(cmd_v), cmd_median_dt_s=float(np.median(cmd_dt)) if len(cmd_dt) else np.nan,
                     cmd_max_gap_s=float(cmd_dt.max()) if len(cmd_dt) else np.nan,
                     cmd_v_nonzero_frac=float(np.mean(cmd_v != 0)) if len(cmd_v) else np.nan,
                     cmd_v_unique=len(np.unique(cmd_v)),
                     fused_vx_from_wheels=round(cv[0], 3), fused_vx_from_zed=round(cv[1], 3), fused_vx_r2=round(r2v, 3),
                     fused_vx_r2_wheels_only=round(r2v_w, 3), fused_vx_r2_zed_only=round(r2v_z, 3),
                     fused_wz_from_wheels=round(cw[0], 3), fused_wz_from_gyro=round(cw[1], 3), fused_wz_r2=round(r2w, 3)))
with (OUT / 'fusion_check.csv').open('w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
for r in rows: print(r)
