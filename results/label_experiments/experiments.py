#!/usr/bin/env python3
"""E1, E2, E3 (raw columns), E5 (raw vibration), E6 per window, per bag (PLAN.md §2).

One row per 3 s window ending every 0.2 s on a uniform 100 Hz grid; RHE variants run the
unchanged rhe_pipeline functions and are joined by nearest window end (<= 0.11 s).
Terrain is NOT assigned here (rule: PLAN.md §5, amendment 4), so annotation edits need no rerun.
Usage: python experiments.py [--jobs 4]  -> windows/<bag>.csv, lags.csv
"""
import argparse
import csv
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from rosbags.highlevel import AnyReader
from scipy.signal import butter, sosfiltfilt
from scipy.spatial.transform import Rotation

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'preprocessing_validation'))
from load_sources import as_rhe_odom, bag_path, load, stamp  # noqa: E402
from odometry_sources import manifest_rows  # noqa: E402
from src.labels import rhe_pipeline as rp  # noqa: E402

RGB = '/rover/zed2i/rgb/image_rect_color/compressed'
IMU, JOINTS = '/rover/zed2i/imu/data', '/rover/joint_states'
WHEEL_JOINTS = ['fl_wheel_joint', 'fr_wheel_joint', 'bl_wheel_joint', 'br_wheel_joint']
HZ, WIN_S, STRIDE_S = 100, 3.0, 0.2
W, S = int(WIN_S * HZ), int(STRIDE_S * HZ)
RHE_LIMITS = dict(max_speed=2.0)  # the pipeline's --rhe-max-speed default since d980c17


def read_extra(bag):
    """IMU (orientation, accel, gyro), wheel joint velocities, first RGB header stamp."""
    imu, joints, t_rgb = [], [], None
    with AnyReader([bag]) as reader:
        for conn, _, raw in reader.messages(connections=[c for c in reader.connections if c.topic == RGB]):
            t_rgb = stamp(reader.deserialize(raw, conn.msgtype))
            break
        conns = [c for c in reader.connections if c.topic in (IMU, JOINTS)]
        for conn, _, raw in reader.messages(connections=conns):
            m = reader.deserialize(raw, conn.msgtype)
            if conn.topic == IMU:
                q, a, w = m.orientation, m.linear_acceleration, m.angular_velocity
                imu.append((stamp(m), q.x, q.y, q.z, q.w, a.x, a.y, a.z, w.x, w.y, w.z))
            else:
                idx = [list(m.name).index(j) for j in WHEEL_JOINTS]
                joints.append((stamp(m), *np.abs(np.asarray(m.velocity)[idx])))
    return np.array(imu, dtype=float), np.array(joints, dtype=float), t_rgb


def wsum(x):
    """Sum over the trailing window for every window end index (cumsum trick)."""
    c = np.r_[0., np.cumsum(x)]
    return c[W:] - c[:-W]


def rhe(odom, commands, delay_s):
    shifted = [rp.Command(c.t_ns + int(round(delay_s * 1e9)), c.v, c.omega, c.timestamp_source) for c in commands]
    rows = rp.produce_samples(odom, shifted, .15, .2, **RHE_LIMITS)
    return pd.DataFrame(rp.estimate_rows(rows, horizon_seconds=WIN_S, stride=4))[
        ['timestamp_ns', 'mu', 'nu', 'mu_valid', 'nu_valid', 'rms_xy_m', 'rms_yaw_rad',
         'linear_excitation_m', 'angular_excitation_rad']]


def run(meta):
    name = meta['bag']
    path = bag_path(meta['session'], name)
    d = load(path)
    imu, joints, t_rgb = read_extra(path)
    zed, wh, cmd = d['zed'], d['wheels'], d['commands']
    ct = np.array([c.t_ns for c in cmd], dtype=np.int64)
    cv, cw = np.array([c.v for c in cmd]), np.array([c.omega for c in cmd])

    t0 = max(zed['t'][0], wh['t'][0], imu[0, 0], ct[0])
    t1 = min(zed['t'][-1], wh['t'][-1], imu[-1, 0], ct[-1])
    g = np.arange(t0, t1, 1e9 / HZ).astype(np.int64)
    rel = lambda t: (t - g[0]) / 1e9  # noqa: E731
    gi = lambda t, v: np.interp(rel(g), rel(t), v)  # noqa: E731
    ends = np.arange(W, len(g) + 1, S)  # window = samples [end-W, end)
    pick = lambda arr: arr[ends - W]  # noqa: E731 - window sums are indexed by their start

    # E1c: path lengths; windows with a ZED gap > 0.2 s or a jump (> 2 m/s step) are invalid.
    def path_len(src):
        step = np.r_[0., np.hypot(np.diff(src['x']), np.diff(src['y']))]
        return gi(src['t'], np.cumsum(step)), step
    zc, zstep = path_len(zed)
    wc, _ = path_len(wh)
    zdt = np.r_[np.inf, np.diff(zed['t']) / 1e9]
    bad = ((zdt > .2) | (zstep / np.maximum(zdt, 1e-3) > 2.)).astype(float)
    zbad = np.interp(rel(g), rel(zed['t']), np.cumsum(bad))
    e = ends - 1
    d_zed, d_wh = zc[e] - zc[ends - W], wc[e] - wc[ends - W]
    zed_ok = (zbad[e] - zbad[ends - W]) == 0

    # E5: gravity-axis acceleration (2 Hz high-pass) and horizontal (roll/pitch) rate in the world frame.
    rot = Rotation.from_quat(imu[:, 1:5])
    acc_z = gi(imu[:, 0], rot.apply(imu[:, 5:8])[:, 2])
    gyro_w = rot.apply(imu[:, 8:11])
    vib = np.sqrt(pick(wsum(sosfiltfilt(butter(4, 2., 'highpass', fs=HZ, output='sos'), acc_z) ** 2)) / W)
    hp = butter(2, .1, 'highpass', fs=HZ, output='sos')  # gyro bias removal only
    rock = np.sqrt(pick(wsum(sum(sosfiltfilt(hp, gi(imu[:, 0], gyro_w[:, k])) ** 2 for k in (0, 1)))) / W)

    # E6: command lagged onto wheels; steady = (max-min of cmd v over window) / 3 s < 0.05 m/s^2.
    lag_cw, _ = rp.estimate_command_delay(as_rhe_odom(wh), cmd)
    j = np.clip(np.searchsorted(ct + int(lag_cw * 1e9), g, side='right') - 1, 0, len(ct) - 1)
    cmd_v, cmd_w = cv[j], cw[j]
    roll = pd.Series(cmd_v).rolling(W)
    cmd_rng = (roll.max() - roll.min()).to_numpy()[e]
    cmd_vm, cmd_wm = pick(wsum(cmd_v)) / W, pick(wsum(np.abs(cmd_w))) / W
    wh_vm = pick(wsum(gi(wh['t'], wh['vx']))) / W
    jv = np.column_stack([gi(joints[:, 0], joints[:, k]) for k in range(1, 5)])
    wheel_cv = pick(wsum(jv.std(1) / np.maximum(jv.mean(1), 1e-3))) / W

    out = pd.DataFrame(dict(
        t_ns=g[e], t_s=(g[e] - t_rgb) / 1e9,
        x=np.interp(rel(g[e]), rel(zed['t']), zed['x']), y=np.interp(rel(g[e]), rel(zed['t']), zed['y']),
        speed_zed=d_zed / WIN_S, d_zed=d_zed, d_wheel=d_wh, zed_ok=zed_ok.astype(int),
        cmd_v=cmd_vm, cmd_w_abs=cmd_wm, cmd_v_range=cmd_rng, wheel_v=wh_vm,
        vib=vib, rock=rock, wheel_cv=wheel_cv))
    out['E1c'] = np.where(zed_ok & (d_wh >= .3), np.clip(d_zed / np.maximum(d_wh, 1e-6), 0, 1), np.nan)
    out['E1c_raw'] = np.where(zed_ok & (d_wh >= .3), d_zed / np.maximum(d_wh, 1e-6), np.nan)
    steady = (cmd_rng / WIN_S < .05) & (cmd_vm > .2)
    out['E6'] = np.where(steady, 1 - np.clip((cmd_vm - wh_vm) / np.maximum(cmd_vm, 1e-6), 0, 1), np.nan)
    out['E6b'] = np.where((cmd_wm < .05) & (wh_vm > .2), 1 - np.clip(wheel_cv, 0, 1), np.nan)

    # E1/E2 RHE variants.
    z_odom, f_odom, w_odom = as_rhe_odom(zed), as_rhe_odom(d['fused']), as_rhe_odom(wh)
    wheel_cmd = [rp.Command(o.t_ns, float(o.measured[0]), float(o.measured[1]), 'wheels') for o in w_odom]
    lag_cz, corr_cz = rp.estimate_command_delay(z_odom, cmd)
    lag_wz, corr_wz = rp.estimate_command_delay(z_odom, wheel_cmd)
    variants = {'E1a': (z_odom, cmd, 0.), 'E1a_lag': (z_odom, cmd, lag_cz), 'E1b': (z_odom, wheel_cmd, 0.),
                'E1b_lag': (z_odom, wheel_cmd, lag_wz), 'E1d': (f_odom, cmd, 0.)}
    out = out.sort_values('t_ns')
    for v, (o, c, lag) in variants.items():
        r = rhe(o, c, lag).sort_values('timestamp_ns').rename(columns=lambda k: f'{v}_{k}')
        out = pd.merge_asof(out, r, left_on='t_ns', right_on=f'{v}_timestamp_ns', direction='nearest',
                            tolerance=int(.11e9)).drop(columns=f'{v}_timestamp_ns')
    (HERE / 'windows').mkdir(exist_ok=True)
    out.to_csv(HERE / 'windows' / f'{name}.csv', index=False)
    lags = dict(bag=name, session=meta['session'], terrain=meta['terrain'], split=meta['split'],
                lag_cmd_zed_s=lag_cz, corr_cmd_zed=corr_cz, lag_wheel_zed_s=lag_wz, corr_wheel_zed=corr_wz,
                lag_cmd_wheel_s=lag_cw, imu_hz=float(len(imu) / ((imu[-1, 0] - imu[0, 0]) / 1e9)),
                rgb_t0_minus_grid_t0_s=(t_rgb - g[0]) / 1e9)
    print(f"{name}: {len(out)} windows, E1a_lag mu_valid {int(out['E1a_lag_mu_valid'].sum())}, "
          f"E1b {int(out['E1b_mu_valid'].sum())}, E1c {int(out['E1c'].notna().sum())}, "
          f"E6 {int(out['E6'].notna().sum())}, lag cmd->zed {lag_cz:.2f} s", flush=True)
    return lags


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--jobs', type=int, default=4)
    p.add_argument('--bag', help='run one bag only (smoke check)')
    a = p.parse_args()
    bags = [m for m in manifest_rows() if not a.bag or m['bag'] == a.bag]
    with ProcessPoolExecutor(a.jobs) as ex:
        lags = list(ex.map(run, bags))
    if not a.bag:
        with (HERE / 'lags.csv').open('w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(lags[0]))
            w.writeheader()
            w.writerows(lags)
