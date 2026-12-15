# Geometry layer thresholds: proposal (ROADMAP Change 2, before step e)

**Validation bags double as the test set and share sites with training.**
Source: `results/evaluation/vib_cal_epoch2/path_points.csv` (calibrated data). Regenerate:
`python results/geometry/thresholds.py` (repo root, seconds) → `thresholds.json`, `thresholds.png`.

Every point on the driven path was passable (the rover drove over it). So the distribution of each
feature on the path, 0–4 m ahead (beyond 4 m the depth gets noisy and coverage drops to 27%), shows what is
"seen and survived" plus measurement noise:

| feature on the driven path | ground p50 / p99 | stones p50 / p99 | leaves p99 | all p99 |
|---|---|---|---|---|
| step height (max − min in 30 cm) | 2 cm / 15 cm | 4 cm / 29 cm | 13 cm | **19 cm** |
| slope (plane over 50 cm) | 2.7° / 11.7° | 4.3° / 18.6° | 15.9° | **14.8°** |
| roughness (std. dev. around the plane) | 0.4 cm / 4.9 cm | 1.2 cm / 10 cm | 4.4 cm | 6.3 cm |

(p50 = median, p99 = 99% of path points are below this value.)

![thresholds](thresholds.png)

**What these numbers are not.** The flat cinema floor reaching a 15 cm "step" and 12° "slope" on 1% of
points is depth noise and edges of rubble next to the path, not real steps. So the data gives a
**noise floor**, not a rover limit: a threshold below ~15 cm / ~12° would flag about 1% of plain floor as an
obstacle.

**Proposal.**
- Too high a step: **0.19 m** (all-terrain p99), and never above the rover's own limit once known.
- Too steep: **15°** (all-terrain p99), same rule.
- If the rover's limits come out *below* these (for example 10 cm ground clearance), the height map
  needs less noise first: more frames, a lower percentile per cell, or ignoring cells seen only from > 3 m.
- Slope is measured relative to the rover base, not gravity (the dataloader keeps only heading), so
  a rover standing on a slope sees it as flat. Fine for the cinema and park; needs IMU gravity for real hills.

**Needed from the rover team:** ground clearance, wheel diameter, maximum climbable step and slope
(spec or tested), wheelbase and track width (for the 30/50 cm neighbourhood sizes).
