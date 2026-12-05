#!/usr/bin/env python3
"""Compare /rover/odom, /rover/wheels/odom and /rover/zed2i/odom per bag, and run the
unchanged RHE functions (produce_samples, estimate_rows, continuous_label_segments)
on each source. Reference signals: /rover/cmd_vel and the ZED IMU gyro (yaw rate
about gravity, independent of wheels and of visual tracking).

Usage (from this directory): python odometry_sources.py [--jobs 6] [--skip-rhe]
Writes out/odometry/<bag>/... and out/odometry_metrics.csv, out/windows.csv, out/rhe_summary.csv.
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from load_sources import SOURCES, as_rhe_odom, bag_path, load, REPO
from src.labels import rhe_pipeline as rp

HERE = Path(__file__).resolve().parent
OUT = HERE / 'out'
WINDOW_S = 3.0  # the RHE horizon


def manifest_rows():
    with (REPO / 'data' / 'manifest.csv').open(newline='') as f:
        rows = [r for r in csv.DictReader(f) if r['split'] in ('train', 'val')]
    return [r for r in rows if any(bag_path(r['session'], r['bag']).glob('*.mcap'))]


def grid_interp(t_grid, t, values):
    return np.interp((t_grid - t[0]) / 1e9, (t - t[0]) / 1e9, values)


def zoh(t_grid, t, values):
    j = np.clip(np.searchsorted(t, t_grid, side='right') - 1, 0, len(t) - 1)
    return values[j]


def best_lag(a, b, hz, max_lag_s=0.6):
    """Lag (s) maximizing corr(a(t), b(t+lag)); positive = b lags a."""
    best = (np.nan, -2.0)
    for k in range(-int(max_lag_s * hz), int(max_lag_s * hz) + 1):
        x, y = (a[:len(a) - k], b[k:]) if k >= 0 else (a[-k:], b[:len(b) + k])
        if np.std(x) > 1e-6 and np.std(y) > 1e-6:
            c = float(np.corrcoef(x, y)[0, 1])
            if c > best[1]:
                best = (k / hz, c)
    return best


def analyse(meta):
    session, name = meta['session'], meta['bag']
    d = load(bag_path(session, name))
    out_dir = OUT / 'odometry' / name
    out_dir.mkdir(parents=True, exist_ok=True)
    cmd_t = np.array([c.t_ns for c in d['commands']], dtype=np.int64)
    cmd_v = np.array([c.v for c in d['commands']])
    cmd_w = np.array([c.omega for c in d['commands']])
    imu = d['imu']
    t0 = max(d[k]['t'][0] for k in SOURCES) + int(0.5e9)
    t1 = min(d[k]['t'][-1] for k in SOURCES) - int(0.5e9)
    hz = 50
    g = np.arange(t0, t1, int(1e9 / hz), dtype=np.int64)
    s = {k: dict(vx=grid_interp(g, d[k]['t'], d[k]['vx']), wz=grid_interp(g, d[k]['t'], d[k]['wz']))
         for k in SOURCES}
    gyro = grid_interp(g, imu['t'], imu['wz'])
    cv, cw = zoh(g, cmd_t, cmd_v), zoh(g, cmd_t, cmd_w)
    stationary = (np.abs(s['wheels']['vx']) < 0.005) & (np.abs(s['wheels']['wz']) < 0.005) & (cv == 0) & (cw == 0)
    bias = float(np.median(gyro[stationary])) if stationary.sum() > 100 else 0.0
    gyro = gyro - bias

    metrics = []
    lags = {
        'cmd_v->wheels_vx': best_lag(cv, s['wheels']['vx'], hz),
        'wheels_vx->fused_vx': best_lag(s['wheels']['vx'], s['fused']['vx'], hz),
        'zed_vx->fused_vx': best_lag(s['zed']['vx'], s['fused']['vx'], hz),
        'gyro->fused_wz': best_lag(gyro, s['fused']['wz'], hz),
        'gyro->wheels_wz': best_lag(gyro, s['wheels']['wz'], hz),
        'gyro->zed_wz': best_lag(gyro, s['zed']['wz'], hz),
        'cmd_w->gyro': best_lag(cw, gyro, hz),
    }
    # Which inputs explain the fused twist? (least squares, no intercept, lag 0)
    def fit(y, cols):
        A = np.column_stack(cols)
        coef, *_ = np.linalg.lstsq(A, y, rcond=None)
        resid = y - A @ coef
        return [float(c) for c in coef], float(1 - resid.var() / y.var())
    reg_v = fit(s['fused']['vx'], [s['wheels']['vx'], s['zed']['vx']])
    reg_w = fit(s['fused']['wz'], [s['wheels']['wz'], gyro, s['zed']['wz']])

    gyro_yaw = np.r_[0, np.cumsum((gyro[1:] + gyro[:-1]) / 2 / hz)]
    for k in SOURCES:
        src = d[k]
        dt = np.diff(src['t']) / 1e9
        step = np.hypot(np.diff(src['x']), np.diff(src['y']))
        dyaw = np.abs(rp.wrap_angle(np.diff(src['yaw'])))
        ok = (dt > 0) & (dt <= 0.2)
        in_range = (src['t'][1:] >= t0) & (src['t'][1:] <= t1)
        yaw_u = np.unwrap(src['yaw'])
        yaw_g = grid_interp(g, src['t'], yaw_u) - np.interp(0, (src['t'] - g[0]) / 1e9, yaw_u)
        o = as_rhe_odom(src)
        valid, ivalid, reasons, ireasons = rp.detect_odom_anomalies(o)
        anomaly = Counter(x for r in reasons + ireasons for x in r
                          if x not in ('end_of_recording', 'invalid_measurement'))
        metrics.append(dict(
            session=session, bag=name, terrain=meta['terrain'], split=meta['split'], source=k,
            child_frame=src['child'], rate_hz=float(1 / np.median(dt)),
            path_length_m=float(step[ok & in_range].sum()),
            jumps_step_over_0p3m=int(np.sum(step[in_range] > 0.3)),
            jumps_speed_over_2p5mps=int(np.sum((step / np.maximum(dt, 1e-9) > 2.5) & ok & in_range)),
            jumps_yawrate_over_3radps=int(np.sum((dyaw / np.maximum(dt, 1e-9) > 3) & ok & in_range)),
            twist_vx_p99_abs=float(np.percentile(np.abs(src['vx']), 99)),
            twist_vx_max_abs=float(np.max(np.abs(src['vx']))),
            yaw_drift_vs_gyro_deg=float(np.degrees(yaw_g[-1] - gyro_yaw[-1])),
            duration_s=float((t1 - t0) / 1e9),
            gyro_bias_radps=bias, gyro_bias_samples=int(stationary.sum()),
            rhe_anomalies_20hz=json.dumps(dict(anomaly)),
            pose_cov_xx_first_last=f"{d['pose_cov_diag'][k][0][0]:.3g}->{d['pose_cov_diag'][k][1][0]:.3g}",
        ))

    # 3-second windows (non-overlapping): commanded vs measured motion per source.
    windows = []
    edges = np.arange(t0, t1 - int(WINDOW_S * 1e9), int(WINDOW_S * 1e9), dtype=np.int64)
    for a in edges:
        b = a + int(WINDOW_S * 1e9)
        sub = g[(g >= a) & (g <= b)]
        c_d, c_t = rp.integrate_commands_zoh(int(a), int(b), cmd_t, cmd_v, cmd_w)
        gy = float(np.interp((b - g[0]) / 1e9, (g - g[0]) / 1e9, gyro_yaw) -
                   np.interp((a - g[0]) / 1e9, (g - g[0]) / 1e9, gyro_yaw))
        row = dict(bag=name, terrain=meta['terrain'], t_start_ns=int(a), cmd_dist_m=c_d, cmd_turn_rad=c_t,
                   gyro_turn_rad=gy)
        for k in SOURCES:
            src = d[k]
            sel = (src['t'] >= a - int(0.2e9)) & (src['t'] <= b + int(0.2e9))
            ts = src['t'][sel]
            if len(ts) < 3 or np.max(np.diff(ts)) > 0.2e9 or ts[0] > a or ts[-1] < b:
                row[f'{k}_fwd_m'] = row[f'{k}_turn_rad'] = np.nan
                continue
            x, y = grid_interp(sub, ts, src['x'][sel]), grid_interp(sub, ts, src['y'][sel])
            yaw = grid_interp(sub, ts, np.unwrap(src['yaw'][sel]))
            row[f'{k}_fwd_m'] = float(np.sum(np.diff(x) * np.cos(yaw[:-1]) + np.diff(y) * np.sin(yaw[:-1])))
            row[f'{k}_turn_rad'] = float(yaw[-1] - yaw[0])
        windows.append(row)
    lag_row = {f'lag_{k}_s': v[0] for k, v in lags.items()} | {f'corr_{k}': v[1] for k, v in lags.items()}
    lag_row |= dict(bag=name, fused_vx_coef_wheels_zed=reg_v[0], fused_vx_r2=reg_v[1],
                    fused_wz_coef_wheels_gyro_zed=reg_w[0], fused_wz_r2=reg_w[1])
    plot_bag(d, name, meta['terrain'], g, gyro_yaw, hz, out_dir)
    return metrics, windows, lag_row


def plot_bag(d, name, terrain, g, gyro_yaw, hz, out_dir):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(14, 6))
    for k in SOURCES:
        src = d[k]
        # Align each path at its first sample (start at origin, heading +x).
        c, s_ = np.cos(-src['yaw'][0]), np.sin(-src['yaw'][0])
        x, y = src['x'] - src['x'][0], src['y'] - src['y'][0]
        ax[0].plot(c * x - s_ * y, s_ * x + c * y, lw=1, label=k)
        yaw = np.unwrap(src['yaw'])
        tt = (src['t'] - g[0]) / 1e9
        ax[1].plot(tt, np.degrees(yaw - np.interp(0, tt, yaw)), lw=1, label=k)
    ax[1].plot((g - g[0]) / 1e9, np.degrees(gyro_yaw), 'k--', lw=1, label='IMU gyro (integrated)')
    ax[0].set(title=f'{name} ({terrain}): start-aligned paths', xlabel='x (m)', ylabel='y (m)')
    ax[0].axis('equal')
    ax[1].set(title='Heading change since start', xlabel='t (s)', ylabel='deg')
    for a in ax:
        a.grid(alpha=.3)
        a.legend()
    fig.tight_layout()
    fig.savefig(out_dir / 'paths_and_heading.png', dpi=110)
    plt.close(fig)


def rhe_source(args):
    meta, source = args
    name = meta['bag']
    d = load(bag_path(meta['session'], name))
    odom = as_rhe_odom(d[source])
    rows = rp.produce_samples(odom, d['commands'], 0.15, 0.2)
    est = rp.estimate_rows(rows, horizon_seconds=WINDOW_S)
    clips = rp.continuous_label_segments(est, 30.)
    keep = ['timestamp_ns', 'mu', 'nu', 'valid', 'mu_valid', 'nu_valid', 'linear_excitation_m',
            'angular_excitation_rad', 'rms_xy_m', 'rms_yaw_rad', 'rejection_reasons']
    out_dir = OUT / 'odometry' / name
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / f'rhe_{source}.csv').open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=keep)
        w.writeheader()
        w.writerows({k: e[k] for k in keep} for e in est)
    mu = np.array([e['mu'] for e in est if e['valid']])
    nu = np.array([e['nu'] for e in est if e['valid']])
    q = lambda a, p: float(np.percentile(a, p)) if len(a) else np.nan
    reasons = Counter(r for e in est if not e['valid'] for r in e['rejection_reasons'].split(';') if r)
    return dict(bag=name, terrain=meta['terrain'], source=source, endpoints=len(est),
                accepted=int(sum(e['valid'] for e in est)),
                accepted_frac=float(np.mean([e['valid'] for e in est])),
                clips_30s=len(clips), clip_seconds=float(sum((c[-1]['timestamp_ns'] - c[0]['timestamp_ns']) / 1e9 for c in clips)),
                mu_p10=q(mu, 10), mu_p50=q(mu, 50), mu_p90=q(mu, 90), mu_frac_ge_0p99=float(np.mean(mu >= .99)) if len(mu) else np.nan,
                nu_p10=q(nu, 10), nu_p50=q(nu, 50), nu_p90=q(nu, 90), nu_frac_ge_0p99=float(np.mean(nu >= .99)) if len(nu) else np.nan,
                top_rejections=json.dumps(dict(reasons.most_common(5))))


def write(path, rows):
    with path.open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--jobs', type=int, default=6)
    p.add_argument('--skip-rhe', action='store_true')
    args = p.parse_args()
    OUT.mkdir(exist_ok=True)
    bags = manifest_rows()
    print('bags:', [b['bag'] for b in bags])
    with ProcessPoolExecutor(args.jobs) as ex:
        results = list(ex.map(analyse, bags))
        write(OUT / 'odometry_metrics.csv', [m for r in results for m in r[0]])
        write(OUT / 'windows.csv', [w for r in results for w in r[1]])
        write(OUT / 'lags_and_fusion.csv', [r[2] for r in results])
        print('telemetry metrics written')
        if not args.skip_rhe:
            jobs = [(b, s) for b in bags for s in SOURCES]
            write(OUT / 'rhe_summary.csv', list(ex.map(rhe_source, jobs)))
            print('rhe summary written')


if __name__ == '__main__':
    main()
