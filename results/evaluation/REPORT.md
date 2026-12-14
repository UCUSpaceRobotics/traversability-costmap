# Step 3: vibration-cost model vs simple baselines (validation)

**Validation bags double as the test set and share sites with training.** Every number here means
"new drives in seen places". Two recordings: cinema 20261019_160254 (ground, stones) and park
20261119_135047 (leaves, grass); no asphalt. Both driven at about 0.43 m/s (median).

Command (from `wayfaster/`, ~30 min on the GPU):
`python ../results/evaluation/evaluate.py` → `vib_epoch3/` (model: the published epoch 3).
`--reuse-points` recomputes the metrics from `path_points.csv` in under a minute; `--weights/--name` for another checkpoint.

## Rows

| row | what it is |
|---|---|
| model | vibration-cost model, epoch 3, queried at the speed actually driven |
| speed only | training-set mean label for that speed (0.05 m/s bins): no image at all |
| constant | the most common training label value, 0.645 |
| geometry only | step height in a 30 × 30 cm cell from the six depth frames, no learning; other units: rank metrics only |
| old fine-tune | E8 model (epoch 5), 1 − safe speed; trained on another label: rank metrics only |
| label itself | the measured label; upper reference |

## Error vs label (mean squared, lower = better; 95% CI from resampling ~10 s blocks)

| terrain | points | model | speed only | constant |
|---|---|---|---|---|
| all | 415,782 | **0.017** (0.014–0.019) | 0.029 (0.022–0.034) | 0.107 (0.085–0.131) |
| ground | 181,743 | 0.015 (0.012–0.018) | **0.012** (0.010–0.014) | 0.089 |
| stones | 66,594 | **0.017** (0.011–0.026) | 0.060 | 0.018 (0.014–0.023) |
| leaves | 123,412 | **0.019** (0.015–0.024) | 0.036 | 0.198 |
| grass | 1,587 | **0.017** | 0.089 | 0.322 |

Label noise floor (`results/label_checks`): **0.014** (0.009–0.022). No model can go far below it.

## Ranking (Spearman with the label within each terrain: 0 = no relation, 1 = same order)

| terrain | model | speed only | geometry | old fine-tune |
|---|---|---|---|---|
| all | 0.66 | 0.08 | 0.49 | 0.55 |
| ground | 0.21 | 0.12 | 0.01 | 0.16 |
| stones | 0.30 | 0.13 | 0.10 | 0.20 |
| leaves | 0.16 | 0.09 | 0.09 | 0.00 |

## Stones vs ground AUC (chance a stones point scores higher than a ground point; 0.5 = random, 1 = perfect)

| model | speed only | constant | geometry | old fine-tune | label itself |
|---|---|---|---|---|---|
| 0.91 (0.84–0.96) | 0.57 | 0.50 | 0.62 (0.54–0.69) | **0.97** (0.96–0.99) | 0.91 (0.87–0.95) |

## Cost vs speed per terrain

![speed check](vib_epoch3/speed_check.png)

## What it means

- **Overall, the model beats both baselines**, and its error (0.017) is inside the label's noise-floor
  range: on this label there is little left to gain.
- **Most of that gain is knowing which kind of place it is**, not where the bumps are. Within one
  terrain its ranking is weak (Spearman 0.16–0.30). On ground it is no better than "speed only"
  (0.015 vs 0.012). On stones it barely beats the constant (0.017 vs 0.018), because the constant
  0.645 happens to be the stones level.
- **Stones vs ground: model 0.91 = the label's own 0.91.** It separates the two classes as well as
  the label does. The old fine-tune ranks them even better (0.97): both learned "this cinema rubble = rough".
- **Speed:** the model's cost rises with speed on every terrain (0.3 → 0.8 m/s: +0.14 to +0.26). On
  leaves and grass it rises much more than the labels do. Validation has few points above 0.6 m/s, so
  this is weakly tested.
- **The geometry-only score is weak as built** (AUC 0.62; covers only 50% of path points: the depth
  frames don't reach the rest). It is a crude per-sample step height with a known 13–18 cm camera-height
  offset. It is not yet the elevation map Change 2 plans, so it does not show what geometry can do.

Not in git: `vib_epoch3/path_points.csv` (70 MB; rewritten by the command above).
