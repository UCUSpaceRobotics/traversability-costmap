# Vibration label checks: repeatability and resolution

Script `label_checks.py` (repo root, ~25 s, needs `data/raw`). Label = the trained vibration cost
(`config/vibration_cost.yaml`: log band power, 1 s window centred on the pose, NaN at ≤ 0.2 m/s).
Data: the 14 cinema recordings with a commanded speed (10-17 and 10-19), positions from ZED odometry
(`/rover/odom` jumps in the 10-17 session).

## 1. Repeatability → noise floor

The cinema drives pass the same rubble piles many times. Pairs of label samples from the same recording,
< 0.15 m apart, > 20 s apart (another pass), speeds within 0.1 m/s.
If two passes measure the same true value with independent noise of variance s², their mean squared
difference is 2 s², and s² is the lowest mean squared error any model can reach on this label.

![repeatability](repeatability.png)

| | value |
|---|---|
| pairs | 3,780 from 14 recordings (867 driving the same direction) |
| correlation between passes | 0.62 (1 = identical) |
| **noise floor** (mean squared error) | **0.014** (95% CI 0.009–0.022, resampling recordings) |
| same direction only | 0.013 (0.004–0.025) |
| label variance (for scale) | 0.039 |
| model validation error (epoch 3) | 0.016 |

- **The model's validation error is already inside the label's noise-floor range.** On this label it
  cannot improve much, whatever the training changes.
- Per recording the floor ranges from 0.002 to 0.072. The highest is the single-stones recording
  (20261017_164442): with single stones, a 15 cm sideways shift decides whether a wheel hits the stone.
- Two things make 0.014 approximate. Odometry drift makes "same place" less exact, which raises it.
  The speed matching is only within 0.1 m/s.

## 2. Resolution: how wide one bump looks in the label

Isolated label peaks (rising ≥ 0.15 above their surroundings, no other such peak within 1.5 m of path);
width at half height, in metres of path.

![resolution](resolution.png)

| commanded speed | peaks | median width | middle half | wider than 0.5 m |
|---|---|---|---|---|
| 0.3 m/s | 1 | 0.42 m | — | 0 of 1 |
| 0.5 m/s | 93 | **0.59 m** | 0.40–0.82 m | 58% |
| 0.8 m/s | 87 | **0.81 m** | 0.60–1.37 m | 90% |

- In time the width is nearly constant: median 1.3–1.5 s at every speed. That is the 1 s window plus
  the front and rear wheels hitting the same rock 0.8 m (one wheelbase) apart. So the blur in metres
  grows with speed: about 1.4 s × speed.
- At 0.3 m/s almost no peak is isolated: the label's noise (SD ≈ 0.12) makes peaks every few
  decimetres. By the time scaling, the expected width is about 0.4 m.
- At the speeds we drive (0.5–0.8 m/s) **a single rock is smeared over 0.6–0.8 m of path**, wider
  than the rock and wider than the 0.5 m threshold.
- The label's correlation length along the path is 0.21 / 0.82 / 0.59 m at 0.3 / 0.5 / 0.8 m/s
  (`results.json`). It mixes blur with real terrain structure (rubble piles are metres wide), so it is
  only an upper bound.

## What it means

- The label is good enough to say "this stretch is rough at this speed", but not where a rock is to
  within 10 cm.
- A model trained on it cannot draw a single rock as a small red spot. It can at most learn a blurred
  patch, and its validation error is already near the label's noise floor.
- Rocks are shape, and shape is visible in depth at 10 cm resolution. Following the agreed rule
  (blur > ~0.5 m → geometry layer next), Change 2 comes before the training tweaks.

Files: `results.json` (all numbers, per-recording noise), `peaks.csv` (every isolated peak),
`repeatability.png`, `resolution.png`.
