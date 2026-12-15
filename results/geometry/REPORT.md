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

## Step e: combination rule and its checks (fixed 2026-12-15 before running)

Rover specs (from the rover team): climbs a 20 cm step and 50° uphill on firm ground.

- Geometry only for cells within 3 m of the rover (distance of the cell centre from the rover origin);
  beyond that the geometry is "no data".
- Geometry cost = max(step cost, slope cost). Step cost is 0 below 8 cm and rises linearly to 1 at 20 cm.
  Slope cost is 0 below 20° and rises linearly to 1 at 40° (margin for loose sand and side tilt; the
  side-tilt limit is to be confirmed). Roughness is not used.
- Final cost = max(learned cost, geometry cost); "no data" cells use the learned cost only.

**Checks, computed from `results/evaluation/vib_cal_epoch2/path_points.csv`** (calibrated model, validation):

1. **Floor check.** "Plain cinema floor cells" = path points annotated `ground` in the cinema validation
   recording (20261019_160254), 0–3 m ahead, with geometry data. These are map cells the rover then
   drove on and that the annotation calls plain floor. Pass if **under 0.5%** of them have geometry cost 1
   (step ≥ 20 cm or slope ≥ 40°).
2. **AUC check.** Stones-vs-ground AUC on path points 0–2 m ahead. Pass if the combined cost's AUC is
   **≥ the learned model's AUC** on the same points. The learned model is queried at the speed actually
   driven, as in the evaluation.

If check 1 fails: clean the height map first (more frames, or drop cells seen only from far away), then
re-run both checks unchanged.

### Result (`combined_check.py` → `combined_check.json`; showcase `results/showcase/2e_combined.png`)

| check | result | limit | verdict |
|---|---|---|---|
| 1. floor: share of plain cinema-floor path points 0–3 m with geometry cost 1 | **0.06%** (77,264 points; 0.32% above cost 0.5) | < 0.5% | pass |
| 2. stones-vs-ground AUC 0–2 m: combined vs learned | 0.97444 vs 0.97442 | combined ≥ learned | pass (equal) |

So no height-map cleaning was needed for the floor. But geometry barely changes anything on the validation drives:
within 0–3 m it raises the cost on 1.9% of stones points, 1.0% of leaves and 0.3% of ground. The stones driven
here are mostly below the 8 cm start of the step ramp, which fits: the rover drove over them.

**Found in the showcase, not covered by the checks:** in the smooth-ground and leaves frames, geometry blocks a
small spot ~0.5 m front-left of the rover. That is where the rover's own wheel appears in the camera image, so
the depth sees the rover body as an obstacle. Path points never fall there, so check 1 cannot see it. Fix:
drop depth points inside the rover's footprint before the height map. That needs the rover's length and width
and the camera's position on it.
