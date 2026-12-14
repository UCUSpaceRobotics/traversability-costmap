#!/usr/bin/env python3
"""Two checks of the trained vibration label (config/vibration_cost.yaml) on the cinema recordings.

1. Repeatability: the rover passes the same rubble piles many times. Label samples at the same place
   (ZED odometry, same recording, < R apart) from different passes (> MIN_GAP_S apart) at a similar
   speed should agree. If two passes measure one true value with independent noise of variance s²,
   E[(a - b)²] = 2 s², and s² is the lowest mean squared error any model can reach (noise floor).
2. Resolution: how long an isolated bump looks in the label along the path: full width at half
   height above the local background, in metres of path, per commanded speed (0.3 / 0.5 / 0.8 m/s).

  <venv>/bin/python results/label_checks/label_checks.py   (from the repo root, ~5 min, needs data/raw)
Writes results/label_checks/{results.json, repeatability.png, resolution.png, peaks.csv}.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import find_peaks, peak_widths
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / 'results' / 'preprocessing_validation'))
from load_sources import bag_path, load  # noqa: E402
from src.labels.e8_vibration import at  # noqa: E402
from src.labels.vibration_cost import CONSTANTS, vibration_labels  # noqa: E402

R, MIN_GAP_S, MAX_DV = 0.15, 20., 0.1  # same place, different pass, similar speed
DT = 0.1  # one label per 0.1 s, as WayFASTER's path points
PROM, ISOLATION_M = 0.15, 1.5  # a peak rises >= 0.15 above its surroundings, no other such peak within 1.5 m
WHEELBASE = 0.797  # m, scripts/clamp_cmd_vel.py
RNG = np.random.default_rng(0)


def bag_series(session, bag):
    """Label, ZED position, speed and path distance every DT seconds; label NaN when slow or IMU gap."""
    path = bag_path(session, bag)
    zed = load(path)['zed']  # /rover/odom jumps in the 10-17 session (its session.yaml); ZED is continuous
    t_lab, cost = vibration_labels(path)
    t = np.arange(max(zed['t'][0], t_lab[0]), min(zed['t'][-1], t_lab[-1]), int(DT * 1e9)).astype(np.int64)
    rel = lambda x: (x - t[0]) / 1e9  # noqa: E731
    x, y = (np.interp(rel(t), rel(zed['t']), zed[k]) for k in ('x', 'y'))
    s = np.r_[0., np.cumsum(np.hypot(np.diff(x), np.diff(y)))]
    v = np.gradient(s, DT)
    yaw = np.interp(rel(t), rel(zed['t']), np.unwrap(zed['yaw']))
    c = at(t, (t_lab, cost))
    c[v <= CONSTANTS['min_speed_mps']] = np.nan
    return pd.DataFrame(dict(bag=bag, t=rel(t), x=x, y=y, s=s, v=v, yaw=yaw, cost=c))


def repeat_pairs(d):
    ok = d[np.isfinite(d.cost)].reset_index(drop=True)
    i, j = cKDTree(ok[['x', 'y']].to_numpy()).query_pairs(R, output_type='ndarray').T
    keep = (np.abs(ok.t[i].to_numpy() - ok.t[j].to_numpy()) > MIN_GAP_S) & (np.abs(ok.v[i].to_numpy() - ok.v[j].to_numpy()) < MAX_DV)
    i, j = i[keep], j[keep]
    dyaw = np.abs((ok.yaw[i].to_numpy() - ok.yaw[j].to_numpy() + np.pi) % (2 * np.pi) - np.pi)
    return pd.DataFrame(dict(bag=d.bag.iloc[0], a=ok.cost[i].to_numpy(), b=ok.cost[j].to_numpy(), same_dir=dyaw < np.pi / 4))


def noise_var(p):
    return float(((p.a - p.b) ** 2).mean() / 2)


def bag_ci(p, n=2000):
    """95% CI of noise_var, resampling whole recordings."""
    bags = p.bag.unique()
    g = {b: x for b, x in p.groupby('bag')}
    vals = [noise_var(pd.concat([g[b] for b in RNG.choice(bags, len(bags))])) for _ in range(n)]
    return [float(q) for q in np.percentile(vals, [2.5, 97.5])]


def isolated_peaks(d):
    """FWHM in metres of path of isolated label peaks, on stretches without NaN."""
    rows = []
    for _, run in d.groupby(np.isnan(d.cost).cumsum()):
        run = run[np.isfinite(run.cost)]
        if len(run) < 50:
            continue
        c, s = run.cost.to_numpy(), run.s.to_numpy()
        pk, props = find_peaks(c, prominence=PROM)
        # Isolation counts only peaks as large as the rule's own (>= PROM): label noise (SD ~0.12) makes
        # smaller bumps everywhere, so a stricter rule leaves no peaks at low speed.
        for k, p in enumerate(pk):
            near = pk[(np.abs(s[pk] - s[p]) < ISOLATION_M) & (pk != p)]
            if len(near) or s[p] - s[0] < ISOLATION_M or s[-1] - s[p] < ISOLATION_M:
                continue
            w, _, lo, hi = peak_widths(c, [p], rel_height=.5, prominence_data=(props['prominences'][[k]], props['left_bases'][[k]], props['right_bases'][[k]]))
            width = np.interp(hi[0], np.arange(len(s)), s) - np.interp(lo[0], np.arange(len(s)), s)
            rows.append(dict(bag=run.bag.iloc[0], t=run.t.iloc[p], s=s[p], v=run.v.iloc[p], peak=c[p],
                             prominence=props['prominences'][k], width_m=width, width_s=w[0] * DT))
    return rows


def correlation_length(d, max_lag_m=3., step=.05):
    """Path distance at which the label's autocorrelation drops to 0.5 (no peak picking needed).
    Label resampled on a path-distance grid per NaN-free stretch; mean removed per stretch."""
    lags = np.arange(0, max_lag_m + step, step)
    num, den = np.zeros(len(lags)), np.zeros(len(lags))
    for _, run in d.groupby(np.isnan(d.cost).cumsum()):
        run = run[np.isfinite(run.cost)]
        s, ok = run.s.to_numpy(), None
        if len(run) < 50 or s[-1] - s[0] < 2 * max_lag_m:
            continue
        ok = np.r_[True, np.diff(s) > 1e-4]
        g = np.arange(s[0], s[-1], step)
        c = np.interp(g, s[ok], run.cost.to_numpy()[ok])
        c -= c.mean()
        for k in range(len(lags)):
            num[k] += (c[:len(c) - k] * c[k:]).sum()
            den[k] += len(c) - k
    if den[0] == 0:
        return np.nan, None
    ac = (num / den) / (num[0] / den[0])
    return float(np.interp(-.5, -ac, lags)), ac


def main():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    man = pd.read_csv(REPO / 'data' / 'manifest.csv').drop_duplicates('bag')
    bags = man[man.session.str.contains('cinema') & man.max_speed_ms.notna()]
    series, pairs, peaks = {}, [], []
    for r in bags.itertuples():
        d = bag_series(r.session, r.bag)
        d['cmd'] = r.max_speed_ms
        series[r.bag] = d
        pairs.append(repeat_pairs(d))
        peaks += [dict(p, cmd=r.max_speed_ms) for p in isolated_peaks(d)]
        print(f'{r.bag}: {np.isfinite(d.cost).sum()} labels, {len(pairs[-1])} repeat pairs, {len(peaks)} peaks so far', flush=True)
    p = pd.concat(pairs, ignore_index=True)
    pk = pd.DataFrame(peaks)
    pk.to_csv(HERE / 'peaks.csv', index=False)
    corr = {v: correlation_length(pd.concat([series[b] for b in bags.bag[bags.max_speed_ms == v]]).assign(
        cost=lambda x: x.cost.where(~x.bag.ne(x.bag.shift()), np.nan)))[0] for v in sorted(bags.max_speed_ms.unique())}
    all_lab = pd.concat(series.values()).cost.dropna()

    same = p[p.same_dir]
    res = dict(
        repeatability=dict(
            radius_m=R, min_gap_s=MIN_GAP_S, max_speed_diff_mps=MAX_DV, n_bags=int(p.bag.nunique()),
            n_pairs=len(p), n_pairs_same_direction=len(same),
            noise_floor_mse=noise_var(p), noise_floor_ci=bag_ci(p),
            noise_floor_mse_same_direction=noise_var(same), noise_floor_same_direction_ci=bag_ci(same),
            label_variance=float(all_lab.var()), pearson_r_between_passes=float(np.corrcoef(p.a, p.b)[0, 1]),
            per_bag={b: dict(n=len(x), noise=noise_var(x)) for b, x in p.groupby('bag')}),
        resolution=dict(
            prominence_min=PROM, isolation_m=ISOLATION_M, wheelbase_m=WHEELBASE, window_s=1.0,
            correlation_length_m={str(v): c for v, c in corr.items()},
            per_speed={str(v): dict(n=len(x), median_width_m=float(x.width_m.median()),
                                    iqr_m=[float(q) for q in x.width_m.quantile([.25, .75])],
                                    median_width_s=float(x.width_s.median()), median_speed=float(x.v.median()),
                                    window_only_m=float(x.v.median()) * 1.0,
                                    share_wider_than_0p5m=float((x.width_m > .5).mean()))
                       for v, x in pk.groupby('cmd')}))
    (HERE / 'results.json').write_text(json.dumps(res, indent=2))
    print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk != 'per_bag'} for k, v in res.items()}, indent=1))

    # Repeatability: pass A vs pass B at the same place.
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.3))
    ax[0].hexbin(p.a, p.b, gridsize=40, extent=(0, 1, 0, 1), mincnt=1, bins='log', cmap='Blues')
    ax[0].plot([0, 1], [0, 1], color='#666', lw=1)
    ax[0].set(xlabel='label, one pass', ylabel='label, another pass (same place, < 0.15 m)',
              title=f"r = {res['repeatability']['pearson_r_between_passes']:.2f}, {len(p):,} pairs, {p.bag.nunique()} recordings")
    rr = res['repeatability']
    names = ['label noise floor\n(all pairs)', 'noise floor\n(same direction)']
    vals = [rr['noise_floor_mse'], rr['noise_floor_mse_same_direction']]
    cis = [rr['noise_floor_ci'], rr['noise_floor_same_direction_ci']]
    ax[1].bar(names, vals, color='#257de0', width=.5)
    for k, (v, ci) in enumerate(zip(vals, cis)):
        ax[1].plot([k, k], ci, color='k', lw=1.5)
        ax[1].text(k, ci[1], f' {v:.4f}', ha='center', va='bottom', fontsize=9)
    ax[1].axhline(.016, color='#f47230', lw=1.5, ls='--')
    ax[1].text(1.45, .016, 'model validation\nerror ≈ 0.016', color='#f47230', va='center', fontsize=8)
    ax[1].set(ylabel='mean squared error', title='Noise floor (black: 95% CI over recordings)')
    fig.tight_layout()
    fig.savefig(HERE / 'repeatability.png', dpi=110)

    # Resolution: widths per speed + example profiles.
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.3))
    speeds = sorted(pk.cmd.unique())
    ax[0].boxplot([pk[pk.cmd == v].width_m for v in speeds], tick_labels=[f'{v} m/s\n(n={len(pk[pk.cmd == v])})' for v in speeds])
    ax[0].axhline(.5, color='#f47230', ls='--', lw=1.5)
    ax[0].text(.55, .52, '0.5 m', color='#f47230', fontsize=8)
    ax[0].axhline(WHEELBASE, color='#666', ls=':', lw=1)
    ax[0].text(.55, WHEELBASE + .02, 'wheelbase 0.8 m', color='#666', fontsize=8)
    ax[0].set_ylim(0, 3)  # a few merged-bump outliers reach 13 m; all values in peaks.csv
    ax[0].set(ylabel='bump width in the label, m of path',
              title='Label resolution per commanded speed')
    for v, col in zip(speeds, ('#257de0', '#00b894', '#f47230')):
        x = pk[pk.cmd == v].sort_values('prominence', ascending=False).head(3)
        for k, r in enumerate(x.itertuples()):
            d = series[r.bag]
            w = d[(d.s > r.s - 2) & (d.s < r.s + 2)]
            ax[1].plot(w.s - r.s, w.cost, color=col, lw=1.5, alpha=.8, label=f'{v} m/s' if k == 0 else None)
    ax[1].set(xlabel='path distance from the peak, m', ylabel='label', title='Strongest isolated peaks, 3 per speed')
    ax[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(HERE / 'resolution.png', dpi=110)


if __name__ == '__main__':
    main()
