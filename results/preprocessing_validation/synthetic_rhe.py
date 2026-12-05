#!/usr/bin/env python3
"""Synthetic check of the unchanged RHE code: simulate known mu/nu (with a slip segment),
feed it through produce_samples + estimate_rows, compare. Writes out/synthetic_rhe.png/.json.
Cases: clean, noisy (1 cm / 0.5 deg), 0.3 s command latency (true mu=nu=1), and
'wheel-like' odometry that reports commanded motion while the ground truth slips."""
import json
import numpy as np
from load_sources import Odom
from odometry_sources import OUT
from src.labels import rhe_pipeline as rp
from src.labels.rhe_pipeline import Command

DT, T = 0.05, 90.0
t = np.arange(0, T, DT)
v_cmd = np.full_like(t, 0.6)
w_cmd = 0.4 * np.sin(2 * np.pi * t / 8)            # constant turning excitation
slip = (t >= 30) & (t < 50)
mu_true = np.where(slip, 0.45, 0.95)
nu_true = np.where(slip, 0.55, 0.90)


def simulate(mu, nu, delay_s=0.0):
    k = int(round(delay_s / DT))
    v = np.r_[np.zeros(k), v_cmd[:len(t) - k]] * mu
    w = np.r_[np.zeros(k), w_cmd[:len(t) - k]] * nu
    yaw = np.r_[0, np.cumsum(w[:-1] * DT)]
    x = np.r_[0, np.cumsum(v[:-1] * np.cos(yaw[:-1]) * DT)]
    y = np.r_[0, np.cumsum(v[:-1] * np.sin(yaw[:-1]) * DT)]
    return x, y, yaw, v, w


def run(x, y, yaw, v, w, noise=(0, 0), seed=0):
    rng = np.random.default_rng(seed)
    t0 = 1_790_000_000_000_000_000
    odom = []
    for i in range(len(t)):
        ns = t0 + int(round(t[i] * 1e9))
        yy = yaw[i] + rng.normal(0, noise[1])
        odom.append(Odom(ns, ns + 5_000_000, 'odom', 'base_footprint',
                         np.array([x[i] + rng.normal(0, noise[0]), y[i] + rng.normal(0, noise[0]), 0.]),
                         np.array([np.cos(yy / 2), 0, 0, np.sin(yy / 2)]), np.array([v[i], w[i]]), False))
    # Command published 10 ms before each odom sample (bag receive time).
    cmds = [Command(t0 + int(round(t[i] * 1e9)) - 10_000_000, float(v_cmd[i]), float(w_cmd[i]), 'receive')
            for i in range(len(t))]
    rows = rp.produce_samples(odom, cmds, 0.15, 0.2)
    est = rp.estimate_rows(rows, 3.0, stride=5)
    te = np.array([(e['timestamp_ns'] - t0) / 1e9 for e in est])
    return te, np.array([e['mu'] for e in est]), np.array([e['nu'] for e in est])


def window_truth(te, truth):
    # Constant-parameter fit over the preceding 3 s: compare with the window mean.
    return np.array([truth[(t > a - 3) & (t <= a)].mean() if a >= 3 else np.nan for a in te])


cases = {
    'clean': run(*simulate(mu_true, nu_true)),
    'noisy_1cm_0.5deg': run(*simulate(mu_true, nu_true), noise=(0.01, np.radians(0.5))),
    'latency_0.3s_true_1': run(*simulate(np.ones_like(t), np.ones_like(t), 0.3)),
}
gx, gy, gyaw, _, _ = simulate(mu_true, nu_true)
wx, wy, wyaw, wv, ww = simulate(np.ones_like(t), np.ones_like(t))   # wheel encoders: no slip seen
cases['wheel_like_odom_truth_slips'] = run(wx, wy, wyaw, wv, ww)

report = {}
for name, (te, mu, nu) in cases.items():
    tm, tn = window_truth(te, mu_true), window_truth(te, nu_true)
    if name.startswith('latency'):
        tm = tn = np.ones_like(te)
    pure = np.isfinite(mu) & (np.abs(tm - np.round(tm, 2)) < 1e-9)  # windows fully inside one regime
    report[name] = dict(accepted_frac=float(np.isfinite(mu).mean()),
                        mu_mae_pure=float(np.nanmean(np.abs(mu - tm)[pure])),
                        nu_mae_pure=float(np.nanmean(np.abs(nu - tn)[pure])),
                        mu_median_in_slip=float(np.nanmedian(mu[(te >= 33) & (te < 50)])),
                        nu_median_in_slip=float(np.nanmedian(nu[(te >= 33) & (te < 50)])),
                        mu_median_outside=float(np.nanmedian(mu[(te >= 3) & ((te < 30) | (te >= 53))])))
(OUT / 'synthetic_rhe.json').write_text(json.dumps(report, indent=2))
print(json.dumps(report, indent=2))

c = report['clean']
assert c['mu_mae_pure'] < 0.02 and c['nu_mae_pure'] < 0.02, 'RHE does not recover known coefficients'
assert abs(c['mu_median_in_slip'] - 0.45) < 0.05 and abs(c['nu_median_in_slip'] - 0.55) < 0.05

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
fig, ax = plt.subplots(2, 1, figsize=(11, 6), sharex=True)
for i, (key, truth) in enumerate([('mu', mu_true), ('nu', nu_true)]):
    ax[i].plot(t, truth, 'k', lw=2, label='true')
    for name, (te, mu, nu) in cases.items():
        ax[i].plot(te, mu if key == 'mu' else nu, '.', ms=3, label=name)
    ax[i].set(ylabel=key, ylim=(-0.05, 1.05))
    ax[i].grid(alpha=.3)
ax[0].legend(fontsize=7, ncol=3)
ax[1].set_xlabel('t (s); slip segment 30-50 s')
fig.tight_layout()
fig.savefig(OUT / 'synthetic_rhe.png', dpi=110)
