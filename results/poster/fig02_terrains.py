#!/usr/bin/env python3
"""Figure 2, terrain examples: one camera frame each for ground, stones, leaves, grass, asphalt, taken at a chosen
time inside an annotated segment (results/label_experiments/terrain_segments.csv; single-terrain recordings use
the manifest tag). Ground and stones: cinema validation recording 20261019_160254; leaves and grass: park
validation recording 20261119_135047; asphalt: training recording 20261119_135544 (no validation recording has
asphalt; its manifest tag is asphalt only, but 60-85 s are leaves/grass, so t = 45 s was checked by eye).
Frames from wayfaster/dataset/rover_vib_cal clips (the images the model sees), nearest to the time."""
import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from style import COL_W, INK2, REPO, TERRAIN_UA, note, save

DS = REPO / 'wayfaster/dataset/rover_vib_cal'
PICKS = [('ground', '20261019_160254_v0p5', 30), ('stones', '20261019_160254_v0p5', 76),
         ('asphalt', '20261119_135544_v0p8', 45), ('leaves', '20261119_135047_v0p5', 60),
         ('grass', '20261119_135047_v0p5', 141)]  # (terrain, recording, seconds on the annotation clock)


def frame(bag, t):
    w = pd.read_csv(REPO / 'results/label_experiments/windows' / f'{bag}.csv', usecols=['t_ns', 't_s'])
    target = t + float(np.median(w.t_ns / 1e9 - w.t_s))
    best = None
    for clip in sorted(DS.glob(f'*/*{bag}__clip*')):
        im = pd.read_csv(clip / 'images.csv')
        i = int(np.argmin(np.abs(im.timestamp - target)))
        dt = abs(im.timestamp[i] - target)
        if best is None or dt < best[0]:
            best = (dt, clip / im.image[i], clip.parent.name)
    assert best[0] < 1, f'{bag}: no frame within 1 s of {t} s'
    return cv2.cvtColor(cv2.imread(str(best[1])), cv2.COLOR_BGR2RGB), best[2]


def split_site(bag):
    return 'cinema' if bag.startswith('2026101') else 'park'


fig = plt.figure(figsize=(COL_W, COL_W * .5), layout='constrained')
gs = fig.add_gridspec(2, 6)
for i, (ter, bag, t) in enumerate(PICKS):
    img, split = frame(bag, t)
    ax = fig.add_subplot(gs[0, 2 * i:2 * i + 2] if i < 3 else gs[1, 2 * (i - 3) + 1:2 * (i - 3) + 3])
    ax.imshow((img / 255) ** (.7 if 'cinema' in split_site(bag) else 1))  # cinema frames brightened for print
    ax.set_axis_off()
    ax.set_title(TERRAIN_UA[ter] + (' *' if split == 'train' else ''), loc='left', pad=3)
note(fig, '* асфальт — з навчального запису (у валідації асфальту немає).\nКінотеатр: ґрунт, каміння; Стрийський парк: асфальт, листя, трава.', caveat=False)
save(fig, 'fig02_terrains')
