#!/usr/bin/env python3
"""Terrain assignment, metrics, pass/fail and plots for the label experiments (PLAN.md §1-§5).

Reads windows/<bag>.csv (experiments.py), terrain_segments.csv, data/manifest.csv and,
if present, e4_scale.csv. Writes summary.csv, e2.csv, e3.csv, metrics.json, plots/*.png + *.csv.
Usage: python analyse.py
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import mannwhitneyu, spearmanr  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'preprocessing_validation'))
from load_sources import REPO  # noqa: E402

PLOTS = HERE / 'plots'
FLAT, VEG = {'ground', 'asphalt'}, {'leaves', 'grass'}
TERRAINS = ['ground', 'asphalt', 'leaves', 'grass', 'stones']
COLORS = dict(ground='#257de0', asphalt='#f47230', leaves='#00b894', grass='#f2a600', stones='#ee7fac')
OTHER = '#999999'
WIN_S, MIN_BAG_WINDOWS, MIN_SPEARMAN_N, N_BOOT = 3.0, 25, 50, 2000
RNG = np.random.default_rng(0)
# Label columns (higher = more traversable); NaN = no label for that window.
VARIANTS = {
    'E1a': 'RHE μ cmd→ZED (no lag)', 'E1a_lag': 'RHE μ cmd→ZED, lag-compensated',
    'E1b': 'RHE μ wheel→ZED', 'E1c': 'd_ZED / d_wheel', 'E1d': 'RHE μ cmd→fused, no lag (pipeline source)',
    'E1a_lag_nu': 'RHE ν cmd→ZED, lag (turning)', 'E1b_nu': 'RHE ν wheel→ZED (turning)',
    'E5a': 'IMU vertical vibration, speed-normalized', 'E5b': 'IMU roll/pitch rate, speed-normalized',
    'E6': 'speed-tracking 1 − (v_cmd − v_wheel)/v_cmd', 'E6b': 'wheel-speed spread 1 − CV (straight)',
}
MU_VARIANTS = ['E1a', 'E1a_lag', 'E1b', 'E1c', 'E1d']


# ---------- data ----------
def load_all():
    man = pd.read_csv(REPO / 'data' / 'manifest.csv')
    man = man[man.split.isin(['train', 'val'])].drop_duplicates('bag')
    segs = pd.read_csv(HERE / 'terrain_segments.csv')
    frames = []
    for _, m in man.iterrows():
        f = HERE / 'windows' / f'{m.bag}.csv'
        if not f.exists():
            continue
        d = pd.read_csv(f)
        d['bag'], d['park'] = m.bag, 'park' in m.session
        d['session'] = m.session.split('_')[0]
        if ';' not in m.terrain:  # amendment 4: single-tag bags take the manifest terrain
            d['terrain'] = m.terrain
        else:
            d['terrain'] = None
            s = segs[segs.bag == m.bag]
            for _, r in s.iterrows():
                cover = (np.minimum(d.t_s, r.t_end) - np.maximum(d.t_s - WIN_S, r.t_start)).clip(lower=0)
                d.loc[cover >= .8 * WIN_S, 'terrain'] = r.terrain
        frames.append(d)
    d = pd.concat(frames, ignore_index=True)
    d['group'] = np.where(d.terrain.isin(FLAT), 'flat', np.where(d.terrain.isin(VEG), 'veg', None))
    for v in ['E1a', 'E1a_lag', 'E1b', 'E1d']:
        d[v] = d[f'{v}_mu']
    d['E1a_lag_nu'], d['E1b_nu'] = d['E1a_lag_nu'], d['E1b_nu']
    # E5: one global log-log speed fit over all bags; label = 1 - empirical CDF of the residual.
    fits = {}
    for v, raw in (('E5a', 'vib'), ('E5b', 'rock')):
        ok = (d.speed_zed > .2) & (d[raw] > 0)
        b, a = np.polyfit(np.log(d.speed_zed[ok]), np.log(d[raw][ok]), 1)
        r = np.log(d[raw][ok]) - (a + b * np.log(d.speed_zed[ok]))
        d[v] = np.nan
        d.loc[ok, v] = 1 - r.rank(pct=True)
        d.loc[ok, f'{v}_resid'] = r
        fits[v] = dict(a=float(a), b=float(b), n=int(ok.sum()))
    return d, segs, man, fits


# ---------- metrics ----------
def auc(f, g):
    if len(f) == 0 or len(g) == 0:
        return np.nan
    return float(mannwhitneyu(f, g).statistic / (len(f) * len(g)))


def by_bag(d, col, group):
    x = d[(d.group == group) & d[col].notna()]
    return {b: v[col].to_numpy() for b, v in x.groupby('bag')}


def auc_block(d, col):
    fb, vb = by_bag(d, col, 'flat'), by_bag(d, col, 'veg')
    out = dict(n_bags_flat=len(fb), n_bags_veg=len(vb),
               n_win_flat=int(sum(map(len, fb.values()))), n_win_veg=int(sum(map(len, vb.values()))))
    if not fb or not vb:
        return {**out, 'auc': np.nan, 'ci_lo': np.nan, 'ci_hi': np.nan, 'lobo_min': np.nan, 'lobo_max': np.nan}
    out['auc'] = auc(np.concatenate(list(fb.values())), np.concatenate(list(vb.values())))
    fk, vk = list(fb), list(vb)
    boots = [auc(np.concatenate([fb[k] for k in RNG.choice(fk, len(fk))]),
                 np.concatenate([vb[k] for k in RNG.choice(vk, len(vk))])) for _ in range(N_BOOT)]
    out['ci_lo'], out['ci_hi'] = map(float, np.percentile(boots, [2.5, 97.5]))
    lobo = []
    for b in set(fk) | set(vk):
        f = [v for k, v in fb.items() if k != b]
        g = [v for k, v in vb.items() if k != b]
        if f and g:
            lobo.append(auc(np.concatenate(f), np.concatenate(g)))
    out['lobo_min'], out['lobo_max'] = (min(lobo), max(lobo)) if lobo else (np.nan, np.nan)
    return out


def bag_medians(d, col):
    x = d[d[col].notna() & d.terrain.notna()]
    m = x.groupby(['bag', 'terrain', 'park'])[col].agg(['median', 'size']).reset_index()
    return m[m['size'] >= MIN_BAG_WINDOWS]


def repeat_block(d, col):
    m = bag_medians(d, col)
    ranges = {t: float(g['median'].max() - g['median'].min()) for t, g in m.groupby('terrain')
              if t in FLAT | VEG and len(g) >= 2}
    x = d[d[col].notna()]
    gap = abs(x[x.group == 'flat'][col].median() - x[x.group == 'veg'][col].median())
    worst = max(ranges.values()) if ranges else np.nan
    return dict(sep_gap=float(gap), max_within_range=worst,
                sep_ratio=float(gap / worst) if worst and worst > 0 else np.nan,
                **{f'range_{t}': r for t, r in ranges.items()})


def speed_block(d, col):
    rho = {}
    for t in FLAT | VEG:
        x = d[(d.terrain == t) & d[col].notna() & d.speed_zed.notna()]
        if len(x) >= MIN_SPEARMAN_N and x[col].nunique() > 1:
            rho[t] = float(spearmanr(x[col], x.speed_zed).statistic)
    return dict(max_abs_spearman=max(map(abs, rho.values())) if rho else np.nan,
                **{f'spearman_{t}': r for t, r in rho.items()})


def noise(d, segs, col, man):
    """Median over constant-terrain segments >= 10 s of the label std (windows fully inside)."""
    stds = []
    single = man[~man.terrain.str.contains(';')]
    spans = [(r.bag, r.t_start, r.t_end) for r in segs.itertuples() if r.t_end - r.t_start >= 10]
    spans += [(b, -np.inf, np.inf) for b in single.bag]
    for bag, a, b in spans:
        x = d[(d.bag == bag) & (d.t_s - WIN_S >= a) & (d.t_s <= b)][col].dropna()
        if len(x) >= 10:
            stds.append(x.std())
    return float(np.median(stds)) if stds else np.nan


def runs(t, ok, future):
    """Seconds in runs of consecutive valid windows spanning >= future (gap > 0.5 s breaks a run)."""
    total, start, prev = 0., None, None
    for ti, oi in zip(list(t) + [np.inf], list(ok) + [False]):
        if oi and start is not None and ti - prev <= .5:
            prev = ti
            continue
        if start is not None and prev - start >= future:
            total += prev - start
        start, prev = (ti, ti) if oi else (None, None)
    return total


def yield_block(d, col):
    out = []
    for b, x in d.groupby('bag'):
        x = x[x[col].notna()] if col not in RHE_VALID else x[x[RHE_VALID[col]].notna()]
        ok = x[col].notna().to_numpy()
        dt = np.median(np.diff(x.t_s)) if len(x) > 1 else .2
        out.append(dict(valid_s=float(ok.sum() * dt), clip15_s=runs(x.t_s, ok, 15.)))
    o = pd.DataFrame(out)
    return dict(valid_s_per_bag=float(o.valid_s.median()), clip15_s_per_bag=float(o.clip15_s.median()))


RHE_VALID = {v: f'{v}_mu_valid' for v in ['E1a', 'E1a_lag', 'E1b', 'E1d']}
RHE_VALID.update({'E1a_lag_nu': 'E1a_lag_nu_valid', 'E1b_nu': 'E1b_nu_valid'})


def passes(m):
    return bool(m['auc'] >= .70 and m['ci_lo'] > .55 and m['sep_ratio'] >= 2 and m['max_abs_spearman'] < .3)


def evaluate(d, segs, man, cols):
    rows = []
    for v in cols:
        r = dict(variant=v, description=VARIANTS.get(v, v))
        for scope, x in (('all', d), ('park', d[d.park])):
            m = {**auc_block(x, v), **repeat_block(x, v), **speed_block(x, v)}
            m['pass'] = passes(m) if np.isfinite([m['auc'], m['ci_lo'], m['sep_ratio'], m['max_abs_spearman']]).all() else False
            r.update({f'{scope}_{k}': val for k, val in m.items()})
        r['pass_global_rule'] = r['all_pass'] and r['park_pass']
        r['noise_std'] = noise(d, segs, v, man)
        r.update(yield_block(d, v))
        # Post-hoc, added after the annotation showed stones: cinema ground ("flat") vs stones ("veg" slot). Descriptive only.
        x = d[d.bag.str.startswith('20261019')].assign(group=lambda z: z.terrain.map({'ground': 'flat', 'stones': 'veg'}))
        r.update({f'posthoc_ground_vs_stones_{k}': val for k, val in auc_block(x, v).items()})
        rows.append(r)
        print(f"{v:12s} AUC all {r['all_auc']:.2f} [{r['all_ci_lo']:.2f},{r['all_ci_hi']:.2f}] "
              f"park {r['park_auc']:.2f} [{r['park_ci_lo']:.2f},{r['park_ci_hi']:.2f}] "
              f"sep {r['all_sep_ratio']:.2f}/{r['park_sep_ratio']:.2f} |rho| {r['all_max_abs_spearman']:.2f} "
              f"pass {r['pass_global_rule']}", flush=True)
    return pd.DataFrame(rows)


# ---------- E2, E3 ----------
def e2(d, segs, man):
    out = {}
    for v in ['E1a', 'E1a_lag', 'E1b', 'E1b_lag']:
        steps = d[(d.cmd_v_range > .1) & d[f'{v}_mu'].notna()][f'{v}_mu']
        out[v] = dict(median_rms_xy_m=float(d[f'{v}_rms_xy_m'].median()),
                      noise_std=noise(d, segs, f'{v}_mu', man),
                      mu_median_at_speed_steps=float(steps.median()), n_step_windows=int(len(steps)),
                      mu_median_steady=float(d[(d.cmd_v_range <= .1)][f'{v}_mu'].median()))
    a, b = out['E1a'], out['E1a_lag']
    out['rms_drop'] = 1 - b['median_rms_xy_m'] / a['median_rms_xy_m']
    out['noise_drop'] = 1 - b['noise_std'] / a['noise_std']
    out['pass'] = bool(out['rms_drop'] >= .2 and out['noise_drop'] >= .2)
    return out


def e3(d, variants):
    rows = []
    for v in variants:
        rhe = v in RHE_VALID
        for rule in ('joint', 'mu_only') if rhe else ('mu_only',):  # non-RHE labels have no ν
            for fut in (30, 15, 10):
                tot, mus = 0., []
                for b, x in d.groupby('bag'):
                    if rhe:
                        x = x[x[f'{v}_mu_valid'].notna()]
                        ok = (x[f'{v}_mu_valid'] == 1) & ((x[f'{v}_nu_valid'] == 1) if rule == 'joint' else True)
                    else:
                        ok = x[v].notna()
                    tot += runs(x.t_s, ok.to_numpy(), fut)
                    mus.append(x[ok][v])
                rows.append(dict(variant=v, rule=rule, future_s=fut, clip_s=tot,
                                 mu_median_valid=float(pd.concat(mus).median())))
    return pd.DataFrame(rows)


# ---------- plots ----------
def save(fig, name, data):
    PLOTS.mkdir(exist_ok=True)
    fig.savefig(PLOTS / f'{name}.png', dpi=110, bbox_inches='tight')
    plt.close(fig)
    data.to_csv(PLOTS / f'{name}.csv', index=False)


def tcolor(t):
    return COLORS.get(t, OTHER)


def plot_violins(d, cols, name):
    fig, axes = plt.subplots(len(cols), 1, figsize=(10, 2.6 * len(cols)), squeeze=False)
    fig.subplots_adjust(hspace=.65)
    med = []
    for ax, v in zip(axes[:, 0], cols):
        for i, t in enumerate(TERRAINS):
            x = d[(d.terrain == t) & d[v].notna()][v]
            if len(x) > 5:
                p = ax.violinplot(x, [i], widths=.8, showextrema=False)
                for b in p['bodies']:
                    b.set_facecolor(tcolor(t)), b.set_alpha(.35)
            m = bag_medians(d[d.terrain == t], v)
            ax.scatter(i + RNG.uniform(-.15, .15, len(m)), m['median'], s=22, color=tcolor(t),
                       edgecolor='white', linewidth=1, zorder=3, marker=['o', 's'][0])
            med += [dict(variant=v, terrain=t, bag=r.bag, median=r['median'], n=r['size']) for _, r in m.iterrows()]
        ax.set_ylabel(v, fontsize=9)
        ax.set_xticks(range(len(TERRAINS)), [f'{t}\n(n_bags={d[(d.terrain == t) & d[v].notna()].bag.nunique()})' for t in TERRAINS], fontsize=8)
        ax.set_ylim(-.02, 1.02)
        ax.grid(axis='y', alpha=.3)
    axes[0, 0].set_title('Label per terrain: violin = all windows, dots = per-bag medians (≥25 windows)')
    save(fig, name, pd.DataFrame(med))


def plot_auc(s, d, cols, name, title):
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, .55 * len(cols) + 1.5), gridspec_kw=dict(width_ratios=[1.2, 1]))
    rows = []
    for i, v in enumerate(cols):
        r = s[s.variant == v].iloc[0]
        for k, (scope, off, c) in enumerate((('all', -.15, '#257de0'), ('park', .15, '#f47230'))):
            y = i + off
            a1.plot([r[f'{scope}_ci_lo'], r[f'{scope}_ci_hi']], [y, y], color=c, lw=2)
            a1.plot([r[f'{scope}_lobo_min'], r[f'{scope}_lobo_max']], [y, y], color=c, lw=6, alpha=.3)
            a1.scatter(r[f'{scope}_auc'], y, color=c, s=40, zorder=3, edgecolor='white',
                       label=['overall', 'park-only'][k] if i == 0 else None)
            a1.text(1.01, y, f"{r[f'{scope}_n_bags_flat']}/{r[f'{scope}_n_bags_veg']}", fontsize=7, va='center',
                    transform=a1.get_yaxis_transform())
        for g, c in (('flat', '#257de0'), ('veg', '#00b894')):
            m = d[(d.group == g) & d[v].notna()].groupby('bag')[v].agg(['median', 'size'])
            m = m[m['size'] >= MIN_BAG_WINDOWS]
            a2.scatter(m['median'], i + (-.12 if g == 'flat' else .12) + RNG.uniform(-.05, .05, len(m)), color=c, s=20,
                       edgecolor='white', linewidth=1, label=g if i == 0 else None)
            rows += [dict(variant=v, group=g, bag=b, median=mm) for b, mm in m['median'].items()]
    for ax in (a1, a2):
        ax.set_yticks(range(len(cols)), cols)
        ax.invert_yaxis()
        ax.grid(axis='x', alpha=.3)
        ax.legend(fontsize=8, loc='lower right')
    a1.axvline(.5, color='#666', lw=1)
    a1.axvline(.7, color='#666', lw=1, ls='--')
    a1.set_xlabel('AUC flat > vegetation (dot), 95% bag-bootstrap CI (line), leave-one-bag-out range (band)\n'
                  'right-hand numbers: n_bags flat/veg')
    a2.set_xlabel('per-bag median label (flat vs vegetation)')
    a1.set_title(title, fontsize=10)
    save(fig, name, s[s.variant.isin(cols)].merge(pd.DataFrame(rows), on='variant', how='left'))


def plot_speed(d, cols, name):
    fig, axes = plt.subplots(1, len(cols), figsize=(3.2 * len(cols), 3), sharey=True)
    sub = d[d.terrain.isin(FLAT | VEG)].sample(frac=1, random_state=0)
    out = []
    for ax, v in zip(np.atleast_1d(axes), cols):
        for t in ['ground', 'asphalt', 'leaves', 'grass']:
            x = sub[(sub.terrain == t) & sub[v].notna()].head(1500)
            ax.scatter(x.speed_zed, x[v], s=4, alpha=.35, color=tcolor(t), label=t)
            out.append(x[['bag', 'terrain', 'speed_zed', v]].rename(columns={v: 'label'}).assign(variant=v))
        ax.set_title(v, fontsize=9)
        ax.set_xlabel('ZED speed, m/s')
        ax.grid(alpha=.3)
    np.atleast_1d(axes)[0].legend(fontsize=7, markerscale=3)
    np.atleast_1d(axes)[0].set_ylabel('label')
    save(fig, name, pd.concat(out))


def plot_timelines(d, cols):
    for bag, x in d.groupby('bag'):
        fig, axes = plt.subplots(len(cols) + 2, 1, figsize=(12, 1.2 * len(cols) + 3.5), sharex=True,
                                 gridspec_kw=dict(height_ratios=[2.2, 1] + [1] * len(cols)))
        sheet = HERE / 'contact_sheets' / f'{bag}.jpg'
        if sheet.exists():  # thumbnails every 2 s, 8 per row, 240x135 px; show one every 20 s
            img = plt.imread(sheet)
            tiles = [(k * 2, img[(k // 8) * 135:(k // 8 + 1) * 135, (k % 8) * 240:(k % 8 + 1) * 240]) for k in range(0, (img.shape[0] // 135) * 8, 10)]
            for t, tile in tiles:
                if t <= x.t_s.max():
                    axes[0].imshow(tile, extent=(t, t + 18, 0, 1), aspect='auto')
        axes[0].set_ylim(0, 1)
        axes[0].set_yticks([])
        axes[0].set_title(f'{bag}  (t = s since first RGB frame; background = terrain)', fontsize=10)
        axes[1].plot(x.t_s, x.speed_zed, lw=1, color='#191919', label='ZED speed')
        axes[1].plot(x.t_s, x.cmd_v, lw=1, color='#666', ls='--', label='cmd v (lagged to wheels)')
        axes[1].legend(fontsize=7, loc='upper right')
        axes[1].set_ylabel('m/s', fontsize=8)
        for ax, v in zip(axes[2:], cols):
            ax.plot(x.t_s, x[v], '.', ms=2, color='#191919')
            ax.set_ylim(-.05, 1.05)
            ax.set_ylabel(v, fontsize=8)
        for ax in axes[1:]:
            for t, g in x.groupby((x.terrain != x.terrain.shift()).cumsum()):
                ax.axvspan(g.t_s.min(), g.t_s.max(), color=tcolor(g.terrain.iloc[0]) if g.terrain.iloc[0] else '#ffffff', alpha=.15, lw=0)
        axes[-1].set_xlabel('t, s')
        save(fig, f'timeline_{bag}', x[['t_s', 'terrain', 'speed_zed', 'cmd_v', *cols]])


def plot_trajectories(d, col, name):
    bags = sorted(d.bag.unique())
    n = int(np.ceil(len(bags) / 5))
    fig, axes = plt.subplots(n, 5, figsize=(17, 3.4 * n))
    for ax, bag in zip(axes.ravel(), bags):
        x = d[d.bag == bag]
        ax.plot(x.x, x.y, color='#ddd', lw=1)
        y = x[x[col].notna()]
        sc = ax.scatter(y.x, y.y, c=y[col], cmap='Blues', vmin=0, vmax=1, s=4)
        ax.set_title(f'{bag}\n{", ".join(sorted(x.terrain.dropna().unique()))}', fontsize=7)
        ax.set_aspect('equal')
        ax.tick_params(labelsize=6)
    for ax in axes.ravel()[len(bags):]:
        ax.axis('off')
    fig.colorbar(sc, ax=axes, shrink=.5, label=f'{col} (grey = no label)')
    save(fig, name, d[['bag', 't_s', 'x', 'y', 'terrain', col]])


def main():
    d, segs, man, fits = load_all()
    cols = list(VARIANTS)
    e4 = HERE / 'e4_scale.csv'
    if e4.exists():  # E4: ZED distance divided by the per-bag ZED/PnP scale, only where it was measured
        sc = pd.read_csv(e4).set_index('bag')
        if not json.loads((HERE / 'e4_summary.json').read_text())['artefact_test_inconclusive']:  # amendment 2
            s = d.bag.map(sc['zed_over_pnp'])
            d['E1c_scaled'] = np.where(s.notna(), np.clip(d.E1c_raw / s, 0, 1), np.nan)
            d['E1b_scaled'] = np.where(s.notna(), np.clip(d.E1b / s, 0, 1), np.nan)
            d['E1c_e4bags'] = np.where(s.notna(), d.E1c, np.nan)
            d['E1b_e4bags'] = np.where(s.notna(), d.E1b, np.nan)
            cols += ['E1b_e4bags', 'E1b_scaled', 'E1c_e4bags', 'E1c_scaled']
    s = evaluate(d, segs, man, cols)
    s.to_csv(HERE / 'summary.csv', index=False)
    best_mu = s[s.variant.isin(MU_VARIANTS)].sort_values('park_auc', ascending=False).variant.iloc[0]
    r2 = e2(d, segs, man)
    r3 = e3(d, ['E1a_lag'] + ([best_mu] if best_mu != 'E1a_lag' else []))
    r3.to_csv(HERE / 'e3.csv', index=False)
    (HERE / 'metrics.json').write_text(json.dumps(dict(e5_fits=fits, e2=r2, best_mu=best_mu,
                                                       windows=len(d), bags=int(d.bag.nunique())), indent=2, default=float))
    print('best mu variant (highest park-only AUC):', best_mu, '| E2 pass', r2['pass'])

    plot_violins(d, cols[:11], 'violins')
    plot_auc(s, d, MU_VARIANTS, 'auc_e1', 'E1/E2: μ variants')
    plot_auc(s, d, ['E1a_lag_nu', 'E1b_nu', 'E5a', 'E5b', 'E6', 'E6b'], 'auc_other', 'E3 ν on turns, E5, E6')
    if e4.exists():  # plot 7 for E4: ZED/PnP and PnP/wheel per bag with ~10 s block-bootstrap CI
        sc = pd.read_csv(e4)
        fig, axes = plt.subplots(1, 2, figsize=(12, 3), sharey=True)
        for ax, k in zip(axes, ('zed_over_pnp', 'pnp_over_wheel')):
            for i, r in sc.iterrows():
                c = tcolor(r.terrain.split(';')[0])
                ax.plot([r[f'{k}_lo'], r[f'{k}_hi']], [i, i], color=c, lw=2)
                ax.scatter(r[k], i, color=c, s=40, edgecolor='white', zorder=3)
            ax.axvline(1, color='#666', lw=1)
            ax.set_title(k.replace('_over_', ' / '), fontsize=9)
            ax.grid(axis='x', alpha=.3)
        axes[1].axvspan(.97, 1.03, color='#999', alpha=.2, lw=0)
        axes[0].set_yticks(range(len(sc)), [f'{b} ({t})' for b, t in zip(sc.bag, sc.terrain)], fontsize=8)
        fig.suptitle('E4: distance ratios on straight moving frame pairs (grey band = ±3% validation tolerance)', fontsize=10)
        save(fig, 'e4_scale', sc)
    if 'E1c_scaled' in cols:
        plot_auc(s, d, ['E1b_e4bags', 'E1b_scaled', 'E1c_e4bags', 'E1c_scaled'], 'auc_e4', 'E4: 6 bags, before/after ZED scale correction')
    plot_speed(d, ['E1a_lag', 'E1b', 'E1c', 'E5a', 'E6'], 'speed')
    plot_timelines(d, ['E1a_lag', 'E1c', 'E5a', 'E6'])
    plot_trajectories(d, best_mu, f'trajectory_{best_mu}')

    # Plot 7 panels.
    t = pd.DataFrame(r2).T.loc[['E1a', 'E1a_lag', 'E1b', 'E1b_lag'], ['median_rms_xy_m', 'noise_std', 'mu_median_at_speed_steps', 'mu_median_steady']].astype(float)
    fig, axes = plt.subplots(1, 4, figsize=(14, 3))
    for ax, c in zip(axes, t.columns):
        ax.bar(t.index, t[c], color=['#257de0', '#f47230', '#00b894', '#f2a600'])
        ax.set_title(c, fontsize=9)
        ax.tick_params(labelsize=7)
    fig.suptitle('E2 before/after lag compensation', fontsize=10)
    save(fig, 'e2_before_after', t.reset_index(names='variant'))

    fig, ax = plt.subplots(figsize=(9, 3))
    p = r3.pivot_table(index=['variant', 'rule'], columns='future_s', values='clip_s')
    p.plot.barh(ax=ax, color=['#257de0', '#f47230', '#00b894'])
    ax.set_xlabel('exportable clip seconds, all 19 bags')
    ax.set_title('E3 yield: joint vs μ-only validity × future horizon', fontsize=10)
    save(fig, 'e3_yield', r3)

    fig, axes = plt.subplots(1, 2, figsize=(11, 3.5))
    for ax, (v, raw) in zip(axes, (('E5a', 'vib'), ('E5b', 'rock'))):
        x = d[d.terrain.isin(FLAT | VEG) & (d.speed_zed > .2)].sample(frac=1, random_state=0)
        for tt in ['ground', 'asphalt', 'leaves', 'grass']:
            y = x[x.terrain == tt].head(1500)
            ax.scatter(y.speed_zed, y[raw], s=3, alpha=.3, color=tcolor(tt), label=tt)
        vv = np.linspace(.2, 1.4, 50)
        ax.plot(vv, np.exp(fits[v]['a']) * vv ** fits[v]['b'], color='#191919', lw=2, label='global fit')
        ax.set_xscale('log'), ax.set_yscale('log')
        ax.set_xlabel('ZED speed, m/s'), ax.set_ylabel(raw), ax.set_title(f'{v}: raw vs speed (before normalization)', fontsize=9)
    axes[0].legend(fontsize=7, markerscale=3)
    save(fig, 'e5_speed_fit', pd.DataFrame(fits).T.reset_index(names='variant'))


if __name__ == '__main__':
    main()
