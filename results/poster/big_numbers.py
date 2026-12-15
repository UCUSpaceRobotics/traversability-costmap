#!/usr/bin/env python3
"""Item 5, big numbers: computed from the data, each with its source; writes big_numbers.md.
Run from wayfaster/ (the dataloader needs it; CPU only, ~1 min): ../../.venv/bin/python ../results/poster/big_numbers.py"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, 'wayfaster')
from data import DT, driving_windows, manifest  # noqa: E402
from style import REPO  # noqa: E402

CFG = 'configs/finetune_rover_vib_cal.yaml'
m_all = pd.read_csv(REPO / 'data/manifest.csv')
m = manifest()
d = driving_windows()
rows = []


def add(name, value, source):
    rows.append((name, value, source))


rec_sessions = sorted({s.replace('-raw', '') for s in m_all.session})
add('Recording sessions (days)', f'{len(rec_sessions)} ({", ".join(s[:10] for s in rec_sessions)})',
    'data/manifest.csv, distinct sessions (park "-raw" is a re-export of 2026-11-15)')
add('Sessions used for training / validation', str(m.session.nunique()),
    'data/manifest.csv, split train|val (2026-10-17 cinema is excluded: used only for label checks)')
add('Sites', f'{m.site.nunique()} (UCU cinema construction site, Stryiskyi park)', 'data/manifest.csv sessions')
add('Recordings in training / validation', f'{(m.split == "train").sum()} / {(m.split == "val").sum()}',
    'data/manifest.csv')
mins = d.groupby('split').size() * DT / 60
add('Minutes of driving (speed > 0.2 m/s), train + val', f'{mins.sum():.1f} ({mins["train"]:.1f} + {mins["val"]:.1f})',
    'results/label_experiments/windows/*.csv, ZED speed, one window per 0.2 s (data.py)')
add('Minutes recorded, train + val', f'{m.duration_s.sum() / 60:.0f}', 'data/manifest.csv duration_s')
add('Commanded top speeds', f'{m.max_speed_ms.min():.1f}–{m.max_speed_ms.max():.1f} m/s ({", ".join(f"{v:.1f}" for v in sorted(m.max_speed_ms.unique()))})',
    'data/manifest.csv max_speed_ms (cmd_vel cap per recording)')
q = np.percentile(d.speed_zed, [5, 50, 95])
add('Measured driving speed (5th / median / 95th percentile)', f'{q[0]:.2f} / {q[1]:.2f} / {q[2]:.2f} m/s',
    'windows/*.csv speed_zed while driving')
tm = d[d.terrain != 'unannotated'].groupby('terrain').size() * DT / 60
main = tm[tm >= 2].sort_values(ascending=False)
add('Terrains', f'{len(main)} main ({", ".join(main.index)}) + {len(tm) - len(main)} minor < 1.1 min each ({", ".join(tm[tm < 2].index)})',
    'manifest terrain tags + results/label_experiments/terrain_segments.csv, driving minutes per terrain')
add('Annotated driving share', f'{tm.sum() / (len(d) * DT / 60):.0%}', 'same; the rest is in no annotated segment')
ds_root = REPO / 'wayfaster/dataset/rover_vib_cal'
clips = {s: sum(p.is_dir() for p in (ds_root / s).iterdir()) for s in ('train', 'val')}
add('Clips train / val', f'{clips["train"]} / {clips["val"]}', 'wayfaster/dataset/rover_vib_cal/{train,val}/ clip folders')
from train.dataloader import Dataset  # noqa: E402
from train.train_configs import get_cfg  # noqa: E402
c = get_cfg(CFG)
n = {s: len(Dataset(c, getattr(c.DATASET, f'{s.upper()}_DATA'))) for s in ('train', 'valid')}
add('Training samples train / val (6-frame inputs with a labelled path)', f'{n["train"]:,} / {n["valid"]:,}'.replace(',', ' '),
    f'len(Dataset) for {CFG} (WayFASTER dataloader, samples without a labelled path point skipped)')
ev = json.loads((REPO / 'results/evaluation/vib_cal_epoch2/metrics.json').read_text())
add('Validation path points scored', f'{ev["all"]["n_points"]:,}'.replace(',', ' '), 'results/evaluation/vib_cal_epoch2/metrics.json all.n_points')
lc = json.loads((REPO / 'results/label_checks/results.json').read_text())['repeatability']
add('Label noise floor / pass-to-pass correlation', f'{lc["noise_floor_mse"]:.3f} / {lc["pearson_r_between_passes"]:.2f}',
    f'results/label_checks/results.json ({lc["n_pairs"]} repeat pairs, {lc["n_bags"]} cinema recordings)')
add('Model error / stones-vs-ground AUC', f'{ev["all"]["model"]["mse"]:.4f} / {ev["auc_stones_vs_ground"]["model"]:.2f}',
    'results/evaluation/vib_cal_epoch2/metrics.json (validation = test, same sites as training)')

md = ['# Big numbers for the poster', '',
      'Computed by `big_numbers.py` (run from `wayfaster/`). Validation doubles as the test set and shares sites with training.', '',
      '| number | value | source |', '|---|---|---|'] + [f'| {a} | {b} | {c} |' for a, b, c in rows]
(HERE / 'big_numbers.md').write_text('\n'.join(md) + '\n')
print('\n'.join(md))
