#!/usr/bin/env python3
"""Cache for figures 4 and 12 (CPU, ~5 min, needs data/raw): label series and repeat-pass pairs of the 14 cinema
recordings with a commanded speed, computed with results/label_checks/label_checks.py's own functions (same rules:
< 0.15 m apart, > 20 s apart, speeds within 0.1 m/s). Writes cache/repeat_pairs.csv and cache/series_<bag>.csv.
Run from the repo root: ../.venv/bin/python results/poster/repeat_pairs.py"""
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'label_checks'))
from label_checks import REPO, bag_series, repeat_pairs  # noqa: E402

man = pd.read_csv(REPO / 'data' / 'manifest.csv').drop_duplicates('bag')
bags = man[man.session.str.contains('cinema') & man.max_speed_ms.notna()]
(HERE / 'cache').mkdir(exist_ok=True)
pairs = []
for r in bags.itertuples():
    d = bag_series(r.session, r.bag)
    d.to_csv(HERE / 'cache' / f'series_{r.bag}.csv', index=False)
    pairs.append(repeat_pairs(d))
    print(r.bag, len(pairs[-1]), flush=True)
pd.concat(pairs, ignore_index=True).to_csv(HERE / 'cache' / 'repeat_pairs.csv', index=False)
