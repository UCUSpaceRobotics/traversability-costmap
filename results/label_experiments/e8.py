#!/usr/bin/env python3
"""E8 (PLAN.md §6): max safe speed from vibration, vib = k * v^alpha.

  python e8.py features   10-17 windows (E5a vib + ZED speed) -> windows/<bag>.csv;
                          ZED/PnP pairs for every cinema bag -> e4/pairs_<bag>.csv (reuses e4_scale.run)
  python e8.py analyse    alpha/a_lim fit on training bags, checks 1-3, plots -> e8/
Check 3 is computed only once 2026-10-17 rows exist in terrain_segments.csv; otherwise 'pending'.
"""
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import butter, sosfiltfilt
from scipy.spatial.transform import Rotation
from scipy.stats import spearmanr

import analyse as A
import e4_scale
from experiments import HZ, W, S, WIN_S, read_extra
from load_sources import REPO, bag_path, load

HERE = Path(__file__).resolve().parent
OUT = HERE / 'e8'
HELD = '2026-10-17_ucu-cinema'
TERRAINS = ['ground', 'asphalt', 'leaves', 'grass', 'stones']
RNG = np.random.default_rng(0)


def held_out_bags():
    m = pd.read_csv(REPO / 'data' / 'manifest.csv')
    return m[(m.session == HELD) & m.terrain.str.contains(';')]


def imu_windows(session, bag):
    """E5a vib and ZED speed per 3 s window, same definitions as experiments.run (no wheels/joints needed)."""
    path = bag_path(session, bag)
    zed = load(path)['zed']
    imu, _, t_rgb = read_extra(path)
    g = np.arange(max(zed['t'][0], imu[0, 0]), min(zed['t'][-1], imu[-1, 0]), 1e9 / HZ).astype(np.int64)
    rel = lambda t: (t - g[0]) / 1e9  # noqa: E731
    ends = np.arange(W, len(g) + 1, S)
    step = np.r_[0., np.hypot(np.diff(zed['x']), np.diff(zed['y']))]
    zc = np.interp(rel(g), rel(zed['t']), np.cumsum(step))
    acc_z = np.interp(rel(g), rel(imu[:, 0]), Rotation.from_quat(imu[:, 1:5]).apply(imu[:, 5:8])[:, 2])
    hp = sosfiltfilt(butter(4, 2., 'highpass', fs=HZ, output='sos'), acc_z) ** 2
    c = np.r_[0., np.cumsum(hp)]
    out = pd.DataFrame(dict(t_ns=g[ends - 1], t_s=(g[ends - 1] - t_rgb) / 1e9,
                            speed_zed=(zc[ends - 1] - zc[ends - W]) / WIN_S, vib=np.sqrt((c[ends] - c[ends - W]) / W)))
    out.to_csv(HERE / 'windows' / f'{bag}.csv', index=False)
    print(f'{bag}: {len(out)} windows, median speed {out.speed_zed.median():.2f} m/s', flush=True)


def pnp(args):
    bag, session = args
    if not (HERE / 'e4' / f'pairs_{bag}.csv').exists():
        e4_scale.BAGS[bag] = (session, '')
        e4_scale.run(bag)


def features():
    held = held_out_bags()
    for r in held.itertuples():
        imu_windows(r.session, r.bag)
    m = pd.read_csv(REPO / 'data' / 'manifest.csv')
    cinema = m[(m.session == '2026-10-19_ucu-cinema') & m.split.isin(['train', 'val'])]
    jobs = [(b, s) for b, s in zip(pd.concat([cinema, held]).bag, pd.concat([cinema, held]).session)]
    with ProcessPoolExecutor(4) as ex:
        list(ex.map(pnp, jobs))


# ---------- analysis ----------
def held_windows(segs):
    frames = []
    for r in held_out_bags().itertuples():
        d = pd.read_csv(HERE / 'windows' / f'{r.bag}.csv').assign(bag=r.bag, terrain=None, session='2026-10-17')
        for s in segs[segs.bag == r.bag].itertuples():  # same >= 80% coverage rule as analyse.load_all
            cover = (np.minimum(d.t_s, s.t_end) - np.maximum(d.t_s - WIN_S, s.t_start)).clip(lower=0)
            d.loc[cover >= .8 * WIN_S, 'terrain'] = s.terrain
        frames.append(d)
    return pd.concat(frames, ignore_index=True)


def fit_alpha(d):
    """OLS log vib = sum_t c_t 1[terrain=t] + alpha log v. Returns alpha, intercepts."""
    X = np.column_stack([(d.terrain == t).to_numpy(float) for t in TERRAINS] + [np.log(d.speed_zed)])
    coef = np.linalg.lstsq(X, np.log(d.vib), rcond=None)[0]
    return float(coef[-1]), dict(zip(TERRAINS, coef[:-1]))


def checks_1_2(d):
    """Check 1: |Spearman(k, v)| per terrain; check 2: AUC P(k_stones > k_ground) with bag CI (analyse.auc_block)."""
    rho = {t: float(spearmanr(x.k, x.speed_zed).statistic) for t, x in d[d.terrain.isin(['ground', 'stones'])].groupby('terrain')}
    a = A.auc_block(d.assign(group=d.terrain.map({'stones': 'flat', 'ground': 'veg'})), 'k')  # 'flat' slot = stones
    ok1 = bool(all(abs(r) < .3 for r in rho.values()) and len(rho) == 2)
    ok2 = bool(a['auc'] >= .70 and a['ci_lo'] > .55)
    return dict(spearman=rho, check1_pass=ok1, auc=a, check2_pass=ok2,
                n_windows={t: int((d.terrain == t).sum()) for t in ('ground', 'stones')})


def analyse():
    import matplotlib.pyplot as plt
    OUT.mkdir(exist_ok=True)
    A.PLOTS = OUT  # analyse.save writes PNG + CSV into PLOTS
    segs = pd.read_csv(HERE / 'terrain_segments.csv')
    train = A.load_all()[0]
    train = train[train.terrain.isin(TERRAINS) & (train.speed_zed > .2) & (train.vib > 0)].copy()
    alpha, icpt = fit_alpha(train)
    bags = train.bag.unique()
    boot = []
    for _ in range(2000):
        pick = RNG.choice(bags, len(bags))
        boot.append(fit_alpha(pd.concat([train[train.bag == b] for b in pick]))[0])
    ci = [float(x) for x in np.percentile(boot, [2.5, 97.5])]
    train['k'] = train.vib / train.speed_zed ** alpha
    a_lim = float(np.percentile(train[train.terrain == 'asphalt'].k, 95))
    label = lambda k: np.clip((a_lim / k) ** (1 / alpha), 0, 1)  # noqa: E731 - v_max / 1.0 m/s
    train['label'] = label(train.k)

    held = held_windows(segs)
    held = held[(held.speed_zed > .2) & (held.vib > 0)].copy()
    held['k'] = held.vib / held.speed_zed ** alpha
    held['label'] = label(held.k)
    cinema = train[train.session == '2026-10-19']
    res = dict(alpha=alpha, alpha_ci=ci, intercepts=icpt, a_lim=a_lim, n_train_windows=len(train), n_train_bags=len(bags),
               saturated_frac={t: float((x.label >= 1).mean()) for t, x in train.groupby('terrain')},
               check_10_19=checks_1_2(cinema))
    annotated = held.terrain.notna().any()
    res['check_10_17'] = checks_1_2(held) if annotated else 'pending: no 2026-10-17 rows in terrain_segments.csv'
    res['check3_pass'] = (res['check_10_17']['check1_pass'] and res['check_10_17']['check2_pass']) if annotated else None
    res['e8_pass'] = bool(res['check_10_19']['check1_pass'] and res['check_10_19']['check2_pass'] and res['check3_pass'])
    (OUT / 'results.json').write_text(json.dumps(res, indent=2, default=float))
    print(json.dumps({k: res[k] for k in ('alpha', 'alpha_ci', 'a_lim', 'check3_pass', 'e8_pass')}, default=float))
    print('10-19:', json.dumps(res['check_10_19'], default=float))
    print('10-17:', json.dumps(res['check_10_17'], default=float))

    # Plot: alpha fit.
    fig, ax = plt.subplots(figsize=(7, 4.5))
    sub = train.sample(frac=1, random_state=0)
    for t in TERRAINS:
        x = sub[sub.terrain == t].head(2000)
        ax.scatter(x.speed_zed, x.vib, s=3, alpha=.25, color=A.tcolor(t), label=t)
        vv = np.linspace(.2, 1.3, 20)
        ax.plot(vv, np.exp(icpt[t]) * vv ** alpha, color=A.tcolor(t), lw=2)
    ax.set_xscale('log'), ax.set_yscale('log')
    ax.set_xlabel('ZED speed v, m/s'), ax.set_ylabel('vib (vertical accel RMS, >2 Hz), m/s²')
    ax.set_title(f'E8 α fit (training bags, n_bags={len(bags)}): α = {alpha:.2f} [{ci[0]:.2f}, {ci[1]:.2f}]', fontsize=10)
    ax.legend(fontsize=8, markerscale=4)
    A.save(fig, 'alpha_fit', pd.DataFrame(dict(terrain=list(icpt), log_k=list(icpt.values()), alpha=alpha, alpha_lo=ci[0], alpha_hi=ci[1])))

    # Plot: k vs v per terrain (cinema 10-19 and 10-17), box per commanded max speed of the bag.
    man = pd.read_csv(REPO / 'data' / 'manifest.csv').drop_duplicates('bag').set_index('bag')
    both = pd.concat([cinema.assign(set='10-19'), held.assign(set='10-17')])
    both['cmd_speed'] = both.bag.map(man.max_speed_ms)
    fig, axes = plt.subplots(2, 2, figsize=(11, 7), sharey=True)
    for i, s in enumerate(['10-19', '10-17']):
        for j, t in enumerate(['ground', 'stones']):
            ax, x = axes[i, j], both[(both.set == s) & (both.terrain == t)]
            ax.scatter(x.speed_zed, x.k, s=3, alpha=.25, color=A.tcolor(t))
            for cs, y in x.groupby('cmd_speed'):
                ax.boxplot(y.k, positions=[cs], widths=.06, showfliers=False)
            r = res[f'check_{s.replace("-", "_")}']
            rho = r['spearman'].get(t, np.nan) if isinstance(r, dict) else np.nan
            ax.set_title(f'{s} {t}: Spearman(k, v) = {rho:.2f}  (n_bags={x.bag.nunique()})', fontsize=9)
            ax.set_xlim(.15, 1.0), ax.set_yscale('log')
            ax.set_xlabel('v, m/s (boxes at the bag\'s commanded speed)'), ax.set_ylabel('k')
    fig.tight_layout()
    A.save(fig, 'k_vs_v', both[['set', 'bag', 'terrain', 'cmd_speed', 'speed_zed', 'k']])

    # Plot: AUC stones > ground with CI and LOBO, plus per-bag median k.
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 3))
    rows = []
    for i, (s, x) in enumerate((('10-19', cinema), ('10-17', held))):
        r = res[f'check_{s.replace("-", "_")}']
        if isinstance(r, dict):
            au = r['auc']
            a1.plot([au['ci_lo'], au['ci_hi']], [i, i], color='#257de0', lw=2)
            a1.plot([au['lobo_min'], au['lobo_max']], [i, i], color='#257de0', lw=6, alpha=.3)
            a1.scatter(au['auc'], i, color='#257de0', s=40, zorder=3, edgecolor='white')
            a1.text(1.01, i, f"bags {au['n_bags_flat']} stones / {au['n_bags_veg']} ground", fontsize=7, va='center', transform=a1.get_yaxis_transform())
        for t in ('ground', 'stones'):
            m = x[x.terrain == t].groupby('bag').k.agg(['median', 'size'])
            m = m[m['size'] >= A.MIN_BAG_WINDOWS]
            a2.scatter(m['median'], i + (-.1 if t == 'ground' else .1) + np.zeros(len(m)), color=A.tcolor(t), s=24, edgecolor='white', label=t if i == 0 else None)
            rows += [dict(set=s, terrain=t, bag=b, median_k=v) for b, v in m['median'].items()]
    for ax in (a1, a2):
        ax.set_yticks([0, 1], ['10-19 (dev)', '10-17 (held-out)']), ax.invert_yaxis(), ax.grid(axis='x', alpha=.3)
    a1.axvline(.5, color='#666', lw=1), a1.axvline(.7, color='#666', lw=1, ls='--')
    a1.set_xlabel('AUC P(k_stones > k_ground): dot, 95% bag CI line, LOBO band')
    a2.set_xscale('log'), a2.set_xlabel('per-bag median k (≥25 windows)'), a2.legend(fontsize=8)
    A.save(fig, 'auc', pd.DataFrame(rows))

    # Plot: ZED/PnP ratio vs per-bag median k (amendment), cinema bags.
    rr = []
    for b in both.bag.unique():
        f = HERE / 'e4' / f'pairs_{b}.csv'
        if f.exists():
            p = e4_scale.straight(pd.read_csv(f))
            for t in ('ground', 'stones'):
                y = both[(both.bag == b) & (both.terrain == t)].k
                if len(y) >= A.MIN_BAG_WINDOWS:
                    rr.append(dict(bag=b, set=both[both.bag == b].set.iloc[0], terrain=t, zed_over_pnp=p.zed_m.sum() / p.pnp_m.sum(),
                                   straight_pairs=len(p), median_k=float(y.median())))
    rr = pd.DataFrame(rr)
    fig, ax = plt.subplots(figsize=(6.5, 4))
    for t in ('ground', 'stones'):
        for s, mk in (('10-19', 'o'), ('10-17', 's')):
            x = rr[(rr.terrain == t) & (rr.set == s)]
            ax.scatter(x.zed_over_pnp, x.median_k, color=A.tcolor(t), marker=mk, s=40, edgecolor='white', label=f'{t} {s}')
    ax.set_xlabel('ZED / PnP distance ratio (straight moving pairs)'), ax.set_ylabel('per-bag median k'), ax.set_yscale('log')
    ax.set_title('ZED speed bias vs roughness per bag (descriptive)', fontsize=10), ax.legend(fontsize=7), ax.grid(alpha=.3)
    A.save(fig, 'zed_bias_vs_k', rr)
    res['zed_bias_spearman'] = {t: float(spearmanr(x.zed_over_pnp, x.median_k).statistic) for t, x in rr.groupby('terrain') if len(x) >= 4}

    # Plot: v_max label timelines for one 10-19 and one 10-17 bag.
    for bag, x in (('20261019_171040_v0p5', cinema), ('20261017_164442_v0p5', held)):
        y = pd.concat([x[x.bag == bag]]).sort_values('t_s')
        allw = pd.read_csv(HERE / 'windows' / f'{bag}.csv')
        fig, axes = plt.subplots(2, 1, figsize=(12, 4), sharex=True)
        axes[0].plot(allw.t_s, allw.speed_zed, color='#191919', lw=1), axes[0].set_ylabel('v, m/s')
        axes[1].plot(y.t_s, y.label, '.', ms=2, color='#191919'), axes[1].set_ylabel('label = v_max / 1 m/s'), axes[1].set_ylim(-.05, 1.05)
        for ax in axes:
            for _, g in y.groupby((y.terrain != y.terrain.shift()).cumsum()):
                ax.axvspan(g.t_s.min(), g.t_s.max(), color=A.tcolor(g.terrain.iloc[0]) if g.terrain.iloc[0] else '#ffffff', alpha=.2, lw=0)
        axes[0].set_title(f'{bag}: E8 label (blue = ground, pink = stones, grey = other; windows with v ≤ 0.2 m/s have no label)', fontsize=10)
        axes[1].set_xlabel('t, s since first RGB frame')
        A.save(fig, f'timeline_{bag}', y[['t_s', 'terrain', 'speed_zed', 'vib', 'k', 'label']])
    (OUT / 'results.json').write_text(json.dumps(res, indent=2, default=float))
    print('zed bias spearman:', res['zed_bias_spearman'])


if __name__ == '__main__':
    {'features': features, 'analyse': analyse}[sys.argv[1]]()
