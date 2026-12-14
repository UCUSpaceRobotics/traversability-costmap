#!/usr/bin/env python3
"""Per-epoch train/val loss of a fine-tune, read from its local wandb run file(s).

wandb 0.31 has no Python reader for .wandb files, so the block-record log is parsed directly.
Several files = one run resumed into a new wandb run; their epochs are joined. Run from the repo root:
  <venv>/bin/python results/train_e8/plot_loss_curves.py results/train_e8 'rover_e8 fine-tune (EXPLORATORY label)' \
      wayfaster/wandb/offline-run-20261203_223857-uycg6y0n/run-uycg6y0n.wandb
Writes <out_dir>/loss_per_epoch.csv and loss_curves.png.
"""
import json
import struct
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from wandb.proto import wandb_internal_pb2 as pb  # noqa: E402

OUT, TITLE, FILES = Path(sys.argv[1]), sys.argv[2], sys.argv[3:]
BLOCK = 32768


def records(path):
    b = Path(path).read_bytes()
    assert b[:4] == b':W&B', 'not a wandb run file'
    pos, buf = 7, b''
    while pos + 7 <= len(b):
        left = BLOCK - pos % BLOCK
        if left < 7:
            pos += left
            continue
        _, n, kind = struct.unpack('<IHB', b[pos:pos + 7])
        data = b[pos + 7:pos + 7 + n]
        pos += 7 + n
        if kind == 1:
            yield data
        elif kind in (2, 3):  # first/middle fragment
            buf = data if kind == 2 else buf + data
        elif kind == 4:
            yield buf + data


rows = []
for d in (d for f in FILES for d in records(f)):
    r = pb.Record()
    r.ParseFromString(d)
    if r.WhichOneof('record_type') == 'history':
        rows.append({i.key or '/'.join(i.nested_key): json.loads(i.value_json) for i in r.history.item})

cols = ['train_loss', 'valid_loss', 'train_trav_loss', 'valid_trav_loss', 'train_depth_loss', 'valid_depth_loss']
ep = pd.DataFrame([r for r in rows if any(c in r for c in cols)])
ep = ep.groupby('epoch')[cols].first().reset_index()
ep.to_csv(OUT / 'loss_per_epoch.csv', index=False)
print(ep.round(4).to_string(index=False))

BLUE, ORANGE, INK, INK2 = '#257de0', '#f47230', '#1f1f1f', '#6b6b6b'
best = int(ep.valid_loss.idxmin())
fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
for ax, (key, title) in zip(axes, [('loss', 'Total loss (what training minimises)'),
                                   ('trav_loss', 'Traversability part'),
                                   ('depth_loss', 'Depth part')]):
    for split, c, name in [('train', BLUE, 'train'), ('valid', ORANGE, 'validation')]:
        y = ep[f'{split}_{key}']
        ax.plot(ep.epoch, y, color=c, lw=2, marker='o', ms=5, label=name)
        ax.annotate(name, (ep.epoch.iloc[-1], y.iloc[-1]), xytext=(6, 0), textcoords='offset points',
                    va='center', color=INK, fontsize=9)
    ax.axvline(best, color=INK2, lw=1, ls=':')
    ax.set_title(title, fontsize=10, color=INK, loc='left')
    ax.set_xticks(ep.epoch)
    ax.set_xlim(-0.3, ep.epoch.max() + 1.6)
    ax.set_xlabel('epoch', color=INK2)
    ax.grid(axis='y', color='#e6e6e6', lw=0.8)
    ax.tick_params(colors=INK2, labelsize=8)
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
axes[0].text(best, axes[0].get_ylim()[1], f' best val (epoch {best}) = saved checkpoint',
             va='top', fontsize=8, color=INK2)
best_trav = int(ep.valid_trav_loss.idxmin())
if best_trav != best:
    axes[1].axvline(best_trav, color=ORANGE, lw=1, ls=':')
    axes[1].text(best_trav, axes[1].get_ylim()[1], f' lowest val (epoch {best_trav})', va='top', fontsize=8, color=INK2)
axes[0].legend(frameon=False, fontsize=9, loc='center right')
fig.suptitle(f'{TITLE}: loss per epoch', fontsize=11, x=0.01, ha='left', color=INK)
fig.tight_layout()
fig.savefig(OUT / 'loss_curves.png', dpi=130)
