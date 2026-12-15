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

## 2026-12-15: calibrated camera (epoch 2) vs uncalibrated (epoch 3), and the new geometry layer

`vib_cal_epoch2/`: the same model retrained on data with per-session camera calibration
(`configs/finetune_rover_vib_cal.yaml`), epoch 2 (lowest validation vibration loss, 0.0151).
**Validation bags double as the test set and share sites with training**, and epoch 2 was chosen on
them, so these numbers are slightly optimistic. Command (from `wayfaster/`, ~14 min):
`python ../results/evaluation/evaluate.py --weights 'checkpoints/finetune_rover_vib_cal/checkpoint_epoch=2-valid_trav_loss=0.0151.ckpt' --cfg configs/finetune_rover_vib_cal.yaml --name vib_cal_epoch2`

**Error vs label** (mean squared, lower = better; noise floor of the label 0.014):

| terrain | uncalibrated | calibrated (95% CI) | speed only | constant |
|---|---|---|---|---|
| all | 0.0166 | **0.0156** (0.0137–0.0176) | 0.029 | 0.107 |
| ground | 0.0145 | 0.0133 (0.0115–0.0158) | **0.0120** | 0.089 |
| stones | **0.0169** | 0.0186 (0.0132–0.0262) | 0.060 | 0.0177 |
| leaves | 0.0186 | **0.0163** (0.0135–0.0195) | 0.036 | 0.198 |
| grass (few points) | 0.0170 | **0.0081** | 0.089 | 0.322 |

**Ranking within a terrain** (Spearman with the label; 0 = no relation, 1 = same order):
uncalibrated → calibrated: ground 0.21 → 0.25, stones 0.30 → 0.25, leaves 0.16 → 0.16, all terrains 0.66 → 0.69.

**Stones vs ground AUC** (0.5 = random, 1 = perfect): model 0.907 → **0.915** (0.87–0.95); label itself 0.913.

**Cost vs speed** (`vib_cal_epoch2/speed_check.png`): unchanged in shape. Cost rises from 0.3 to 0.8 m/s on every
terrain (+0.12 to +0.26), more than the labels do on leaves and grass.

What it means: calibration changed the scores by about as much as the confidence ranges allow, i.e.
no clear gain or loss. All differences are inside the CIs except grass (1,587 points only). The model
already sat at the label's noise floor, so this was expected; the calibration matters for the geometry layer.

### Geometry layer (replaces the crude geometry row)

`scripts/geometry_layer.py`: height map (10 cm cells, median height, "no data" below 3 depth points)
from the sample's 6 depth frames, then per cell step height (max − min in 30 cm), slope and roughness
(plane fit over 50 cm). No learning. Rank metrics only (other units than the label).

| | step height | slope | roughness | model | old crude geometry |
|---|---|---|---|---|---|
| stones-vs-ground AUC, all distances | 0.71 (0.64–0.78) | 0.65 (0.58–0.73) | **0.73** (0.66–0.79) | 0.915 | 0.62 |
| AUC, path points 0–2 m ahead | 0.81 | 0.73 | **0.87** | 0.97 | – |
| AUC, 2–4 m | 0.70 | 0.63 | 0.72 | 0.92 | – |
| AUC, 4–8 m | 0.68 | 0.54 | 0.72 | 0.80 | – |
| coverage (path points with data): 0–2 / 2–4 / 4–8 m | 70% / 83% / 27% | | | 100% | 50% overall |

Overall coverage 60%. Spearman with the label is weak (0.24–0.27 overall, ≤ 0.14 within ground/stones/leaves).
