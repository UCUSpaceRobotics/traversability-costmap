#!/usr/bin/env python3
"""Per-label error of the rover_e8 fine-tune on the validation set vs a "know-nothing" constant baseline.

The run logged only the summed traversability loss and kept only the epoch-5 weights, so per-label
curves over epochs can't be rebuilt; this compares the saved models instead, from the evaluate.py
path points. Run from the repo root (needs the venv with scipy):
  <venv>/bin/python results/train_e8/plot_label_losses.py
Writes results/train_e8/label_losses.csv and label_losses.png.
"""
from glob import glob
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

HERE = Path(__file__).resolve().parent
TRAIN = HERE.parents[1] / 'wayfaster/dataset/rover_e8/train'
LABELS = {'ch1': 'Channel 1: safe speed (E8, vibration)', 'ch2': 'Channel 2: μ (RHE friction)'}


def smooth_l1(p, t, beta=.1):  # the training loss per point, without the train-set bin weights
    d = np.abs(p - t)
    return np.where(d < beta, .5 * d * d / beta, d - .5 * beta)


st = pd.concat([pd.read_csv(f) for f in glob(str(TRAIN / '*/states.csv'))])
trav = np.array([np.fromstring(s.strip('[]'), sep=' ') for s in st.traversability])
train_mean = dict(ch1=float(np.nanmean(trav[:, 0])), ch2=float(np.nanmean(trav[:, 1])))

models = {m: pd.read_csv(HERE / f'eval_{m}' / 'path_points.csv') for m in ('finetuned', 'pretrained')}
rows = []
for ch in LABELS:
    for m, d in models.items():
        d = d[d[f'target_{ch}'].notna()]
        p, t = d[f'pred_{ch}'].to_numpy(), d[f'target_{ch}'].to_numpy()
        rows.append(dict(label=ch, model=m, smooth_l1=smooth_l1(p, t).mean(), mae=np.abs(p - t).mean(),
                         spearman=spearmanr(p, t)[0], pred_mean=p.mean(), pred_sd=p.std(),
                         target_mean=t.mean(), target_sd=t.std(), n_points=len(t)))
    rows.append(dict(label=ch, model='constant_train_mean', smooth_l1=smooth_l1(train_mean[ch], t).mean(),
                     mae=np.abs(train_mean[ch] - t).mean(), spearman=np.nan, pred_mean=train_mean[ch], pred_sd=0.,
                     target_mean=t.mean(), target_sd=t.std(), n_points=len(t)))
res = pd.DataFrame(rows)
res.to_csv(HERE / 'label_losses.csv', index=False)
print(res.round(4).to_string(index=False))

BLUE, ORANGE, INK, INK2, GRID = '#257de0', '#f47230', '#1f1f1f', '#6b6b6b', '#e6e6e6'
fig, axes = plt.subplots(2, 3, figsize=(14, 7.6), gridspec_kw=dict(width_ratios=[1, 1.4, 1.4]))
F = models['finetuned']
for r, ch in enumerate(LABELS):
    R = res[res.label == ch].set_index('model')
    d = F[F[f'target_{ch}'].notna()]
    t, p = d[f'target_{ch}'].to_numpy(), d[f'pred_{ch}'].to_numpy()

    # 1. loss: fine-tuned vs constant (pretrained is off-scale, given in text)
    ax = axes[r, 0]
    vals = [R.loc['finetuned', 'smooth_l1'], R.loc['constant_train_mean', 'smooth_l1']]
    ax.bar([0, 1], vals, width=.55, color=[BLUE, ORANGE])
    for x, v in enumerate(vals):
        ax.text(x, v, f'{v:.4f}', ha='center', va='bottom', fontsize=9, color=INK)
    ax.set_xticks([0, 1], ['fine-tuned\n(epoch 5)', f'constant\n{train_mean[ch]:.3f}'])
    ax.set_title(f'{LABELS[ch]}\nerror per point (lower = better)', fontsize=10, color=INK, loc='left')
    ax.text(.02, .97, f"pretrained: {R.loc['pretrained', 'smooth_l1']:.3f}\n(off-scale)", transform=ax.transAxes,
            va='top', fontsize=8, color=INK2)
    ax.set_ylim(0, max(vals) * 1.25)

    # 2. distributions: label vs fine-tuned prediction
    ax = axes[r, 1]
    bins = np.linspace(min(t.min(), p.min()), 1.0001, 41)
    ax.hist(t, bins=bins, color=ORANGE, alpha=.55, label='label (target)', density=True)
    ax.hist(p, bins=bins, color=BLUE, alpha=.55, label='fine-tuned prediction', density=True)
    ax.set_title(f'Value distribution on validation (label sd {t.std():.3f}, prediction sd {p.std():.3f})',
                 fontsize=10, color=INK, loc='left')
    ax.set_yticks([])
    ax.legend(frameon=False, fontsize=8, loc='upper left')

    # 3. does the prediction follow the label? mean prediction per label bin
    ax = axes[r, 2]
    q = pd.cut(t, np.unique(np.quantile(t, np.linspace(0, 1, 16))), include_lowest=True)
    g = pd.DataFrame(dict(t=t, p=p, q=q)).groupby('q', observed=True).agg(t=('t', 'mean'), p=('p', 'mean'))
    lo, hi = g.t.min() - .02, 1.01
    ax.plot([lo, hi], [lo, hi], color=INK2, lw=1, ls='--')
    ax.text(hi, hi, ' perfect', fontsize=8, color=INK2, va='center')
    ax.axhline(train_mean[ch], color=ORANGE, lw=2)
    ax.plot(g.t, g.p, color=BLUE, lw=2, marker='o', ms=5)
    ax.text(lo, train_mean[ch], ' constant baseline', fontsize=8, color=INK, va='bottom')
    ax.set_title(f"Mean prediction per label bin (Spearman {R.loc['finetuned', 'spearman']:.2f})",
                 fontsize=10, color=INK, loc='left')
    ax.set_xlabel('label value (bin mean)', color=INK2)
    ax.set_ylabel('fine-tuned prediction', color=INK2)
    ax.set_xlim(lo, hi + .03)
for ax in axes.flat:
    ax.grid(axis='y', color=GRID, lw=.8)
    ax.set_axisbelow(True)
    ax.tick_params(colors=INK2, labelsize=8)
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
fig.suptitle('rover_e8 fine-tune, per label, validation path points (EXPLORATORY label). '
             'Constant = training-set mean of that label.', fontsize=11, x=.01, ha='left', color=INK)
fig.tight_layout()
fig.savefig(HERE / 'label_losses.png', dpi=120)
