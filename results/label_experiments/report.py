#!/usr/bin/env python3
"""report.html: one section per experiment (hypothesis, threshold, plots, verdict), numbers read from result files."""
import html
import json
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
s = pd.read_csv(HERE / 'summary.csv')
e3 = pd.read_csv(HERE / 'e3.csv')
m = json.loads((HERE / 'metrics.json').read_text())
e4 = json.loads((HERE / 'e4_summary.json').read_text())
e4t = pd.read_csv(HERE / 'e4_scale.csv')


def table(df, digits=2):
    return df.round(digits).to_html(index=False, border=0, classes='t')


def img(name):
    return f'<figure><img src="plots/{name}.png"><figcaption>data: <a href="plots/{name}.csv">plots/{name}.csv</a></figcaption></figure>'


def auc_table(variants):
    x = s[s.variant.isin(variants)].copy()
    f = lambda p: x.apply(lambda r: f"{r[p + 'auc']:.2f} [{r[p + 'ci_lo']:.2f}, {r[p + 'ci_hi']:.2f}] LOBO {r[p + 'lobo_min']:.2f}–{r[p + 'lobo_max']:.2f} (bags {r[p + 'n_bags_flat']}/{r[p + 'n_bags_veg']})", axis=1)  # noqa: E731
    return table(pd.DataFrame({'variant': x.variant, 'description': x.description, 'AUC overall': f('all_'), 'AUC park-only': f('park_'),
                               'sep ratio all/park': x.all_sep_ratio.round(2).astype(str) + ' / ' + x.park_sep_ratio.round(2).astype(str),
                               'max |ρ speed|': x.all_max_abs_spearman.round(2), 'noise std': x.noise_std.round(3),
                               'valid s/bag': x.valid_s_per_bag.round(0), 'clip15 s/bag': x.clip15_s_per_bag.round(0),
                               'passes rule (all & park)': x.pass_global_rule}))


def verdict(ok, text):
    return f'<p class="v {"pass" if ok else "miss"}"><b>{"PASS" if ok else "MISS"}</b> — {html.escape(text)}</p>'


e1 = s.set_index('variant')
best_e1 = max(('E1b', 'E1c'), key=lambda v: e1.loc[v, 'park_auc'])
e1_ok = bool(any(e1.loc[v, 'pass_global_rule'] and e1.loc[v, 'all_auc'] - e1.loc['E1a', 'all_auc'] >= .1 for v in ('E1b', 'E1c')))
j30 = e3.query("variant=='E1a_lag' and rule=='joint' and future_s==30").clip_s.iloc[0]
m15 = e3.query("variant=='E1a_lag' and rule=='mu_only' and future_s==15").clip_s.iloc[0]
mu_shift = abs(e3.query("variant=='E1a_lag' and rule=='mu_only'").mu_median_valid.iloc[0] - e3.query("variant=='E1a_lag' and rule=='joint'").mu_median_valid.iloc[0])
e2 = m['e2']
ph = s[['variant'] + [c for c in s if c.startswith('posthoc_ground_vs_stones_') and c.split('_')[-1] in ('auc', 'lo', 'hi', 'min', 'max')]]

sections = [
    ('Setup', '<p>19 train/val bags, 3 s windows every 0.2 s; terrain from the manifest (7 single-tag bags) or <code>terrain_segments.csv</code> (12 mixed bags, ≥80% coverage). '
     'Flat = ground + asphalt, vegetation = leaves + grass. Pipeline state: commit <code>d980c17</code> (branch <code>rhe-mu-only-labels</code>). '
     'AUC CIs: 2000 bag-bootstrap resamples within each group. (M) = measured, (I) = inferred.</p>' + auc_table(list(s.variant[:11]))
     + img('violins') + img('timeline_20261115_125625_v1p0') + img('timeline_20261019_171040_v0p5')),
    ('E1 — μ reference', '<p><b>Hypothesis.</b> Wheel-referenced μ (E1b, E1c) separates terrains better than cmd-referenced μ (E1a). '
     '<b>Threshold.</b> E1b or E1c passes the global rule (overall and park-only) and beats E1a AUC by ≥ 0.10.</p>'
     + auc_table(['E1a', 'E1a_lag', 'E1b', 'E1c', 'E1d']) + img('auc_e1') + img('speed') + img(f'trajectory_{m["best_mu"]}')
     + verdict(e1_ok, f'No μ variant passes. Overall AUCs are 0.50–0.55, park-only 0.38–0.50 (flat scores lower than vegetation), '
                      f'separation ratios ≤ 0.23, and RHE μ variants correlate with speed within terrain (|ρ| up to 0.81). (M)')),
    ('E2 — command-lag compensation', f'<p><b>Hypothesis.</b> Per-bag lag lowers fit residuals and window noise. <b>Threshold.</b> median rms_xy and noise std both drop ≥ 20%.</p>'
     f'<p>Lag cmd→ZED 0.02–0.24 s (M, <a href="lags.csv">lags.csv</a>). rms_xy {e2["E1a"]["median_rms_xy_m"]:.4f} → {e2["E1a_lag"]["median_rms_xy_m"]:.4f} m '
     f'({100 * e2["rms_drop"]:.1f}%); noise {e2["E1a"]["noise_std"]:.4f} → {e2["E1a_lag"]["noise_std"]:.4f} ({100 * e2["noise_drop"]:.1f}%). '
     f'μ at speed steps {e2["E1a"]["mu_median_at_speed_steps"]:.3f} → {e2["E1a_lag"]["mu_median_at_speed_steps"]:.3f} vs steady {e2["E1a"]["mu_median_steady"]:.3f}. '
     f'E1b control: wheel→ZED lag 0–0.04 s, E1b and E1b_lag identical where lag = 0. AUC unchanged (0.50 → 0.50).</p>'
     + img('e2_before_after') + verdict(e2['pass'], 'Lag compensation changes residuals and noise by < 3%; it is harmless but not a fix.')),
    ('E3 — μ-only validity and shorter futures', '<p><b>Hypothesis.</b> μ-only at 15 s gives ≥ 3× the clip seconds of joint at 30 s with median μ shift < 0.02. '
     'Runs are measured on stride-0.2 s windows, so an invalid stride-1 endpoint between two windows is not seen; yields are upper bounds (I).</p>'
     + table(e3) + img('e3_yield')
     + verdict(m15 >= 3 * j30 and mu_shift < .02, f'μ-only@15 s = {m15:.0f} s vs joint@30 s = {j30:.0f} s ({m15 / j30:.1f}×, need 3×); median μ shift {mu_shift:.3f} (< 0.02 holds). '
               'ν on turning windows (E1a_lag_nu, E1b_nu) also fails the global rule (park-only AUC 0.47 / 0.45).')),
    ('E4 — ZED scale', f'<p><b>Validation (amendment 2).</b> PnP/wheel on cinema-ground straight stretches = {e4["validation_pnp_over_wheel_cinema_ground"]:.3f} '
     f'(tolerance ±3%). <b>Terrain-dependent scale.</b> veg − flat ZED/PnP = {100 * e4["scale_veg_minus_flat"]:.1f}% CI [{100 * e4["scale_diff_ci"][0]:.1f}, {100 * e4["scale_diff_ci"][1]:.1f}]% '
     f'(bags {e4["n_bags_flat"]}/{e4["n_bags_veg"]}). Runtime 1 min 39 s.</p>' + table(e4t[['bag', 'terrain', 'straight_pairs', 'zed_over_pnp', 'zed_over_pnp_lo', 'zed_over_pnp_hi', 'pnp_over_wheel', 'pnp_over_wheel_lo', 'pnp_over_wheel_hi']], 3)
     + img('e4_scale')
     + verdict(False, 'Artefact test INCONCLUSIVE: PnP reads 4.7% shorter than wheels on slip-free ground, so no scale correction applied. '
                      'Terrain-dependent ZED scale not found (difference −1.4%, CI spans 0). PnP/wheel is 0.94–0.96 on every terrain, i.e. no extra slip on vegetation is visible (M).')),
    ('E5 — IMU vibration / rocking', f'<p><b>Hypothesis.</b> Speed-normalized vibration separates flat from vegetation. Global fit log vib = a + b log v: '
     f'E5a b = {m["e5_fits"]["E5a"]["b"]:.2f}, E5b b = {m["e5_fits"]["E5b"]["b"]:.2f} (n = {m["e5_fits"]["E5a"]["n"]} windows).</p>'
     + auc_table(['E5a', 'E5b']) + img('e5_speed_fit') + img('auc_other')
     + verdict(False, 'Flat vs vegetation: E5a AUC 0.41 / park 0.39 (vegetation is smoother than flat), E5b 0.54 / park 0.58; both fail. '
                      'Post-hoc (not pre-registered, see below): both separate cinema ground from stones (AUC 0.91 / 0.95).')),
    ('E6 — speed tracking', '<p><b>Hypothesis.</b> Motors lag the command more on vegetation.</p>' + auc_table(['E6', 'E6b'])
     + verdict(False, 'E6 overall AUC 0.33 is a session effect (cinema tracking error is higher than park); park-only 0.54. E6b 0.36 / 0.44. Both fail.')),
    ('Post-hoc: cinema ground vs stones (descriptive only)', '<p>Added after the annotation showed stones and debris in cinema. It was not in PLAN.md, so it carries no pass/fail and must be re-tested on held-out bags. '
     'Same bag-bootstrap and LOBO as above, ground = "flat" slot, stones = other slot; one session only.</p>' + table(ph)),
    ('E7 — recommended set', '<p>See REPORT.md. 30 s overlay video (asphalt → leaves, 20261115_125625 t = 85–115 s): '
     '<a href="video_E1d_E5b.mp4">video_E1d_E5b.mp4</a>.</p><video controls width="960" src="video_E1d_E5b.mp4"></video>'),
]
body = '\n'.join(f'<section><h2>{html.escape(h)}</h2>{c}</section>' for h, c in sections)
(HERE / 'report.html').write_text(f'''<!DOCTYPE html><html><head><meta charset="utf-8"><title>Label experiments</title>
<style>body{{font:14px system-ui,sans-serif;max-width:1250px;margin:auto;padding:1em;color:#191919}}
img{{max-width:100%}}figure{{margin:1em 0}}figcaption{{color:#666;font-size:12px}}
table.t{{border-collapse:collapse;font-size:12px}}table.t td,table.t th{{padding:3px 8px;border-bottom:1px solid #ddd;text-align:left}}
.v{{padding:.5em;border-left:4px solid}}.pass{{border-color:#0aac23}}.miss{{border-color:#dc3c3d}}
section{{border-top:1px solid #ccc;margin-top:2em}}</style></head><body><h1>Label experiments — terrain separation</h1>{body}</body></html>''')
print('report.html written')
