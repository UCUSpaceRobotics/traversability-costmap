# Results (2026-12-15)

One-page summary. Full reports, plots and the scripts that made them: git tag `archive/experiments`
(`git checkout archive/experiments -- results/`). How we got here: [history.md](history.md).

**Test set caveat.** Validation = two whole recordings (20261019_160254 cinema, 20261119_135047 park). They are also
the test set and share sites with training, so every number below means "new drives in seen places", not a new location.

## Label
Vibration cost = log band power (1–30 Hz) of the IMU's vertical acceleration over 1 s, scaled to 0 (smooth) … 0.9
(1st/99th percentile of training drives), constants in `config/vibration_cost.yaml`. It depends on speed, so the model
predicts it for a speed you choose. Slip labels (μ/ν from RHE, as in WayFASTER) were dropped: μ ≈ 0.85 everywhere, and odometry scale error is as large as the slip.
The 1 s window smears a rock over 0.6–0.8 m of path.

## Model vs baselines (`scripts/evaluate.py`, poses on the validation drives)
MSE = mean squared error of the predicted cost along the driven path (lower is better; 95% block-bootstrap interval in brackets).

| Predictor | MSE |
|---|---|
| Fine-tuned model, calibrated camera, epoch 2 (current) | 0.0156 (0.0137–0.0176) |
| Same, uncalibrated camera | 0.0166 |
| Speed only (mean training cost per 0.05 m/s speed bin, no image) | 0.029 |
| Constant (most common training label) | 0.107 |
| Label noise floor (two passes over the same spot disagree by this much) | 0.014 (0.009–0.022) |

- The model is close to the noise floor: little is left to learn from these labels.
- Stones vs ground: AUC 0.915 (chance a stone point gets a higher cost than a ground point; 0.5 = random, 1 = perfect).
  The label itself scores 0.913, so the model separates them as well as the label does.
- Within one terrain it does not beat the simple baselines: ground 0.0133 vs speed-only 0.0120; stones 0.0186 vs constant 0.0177.
  Spearman (rank correlation; 0 = no relation, 1 = same order) within a terrain is only 0.16–0.30.
  The model mainly knows "which terrain and how fast", not which exact spot shakes more.

## Camera calibration (`scripts/calibrate_camera.py`, `config/camera_calibration/`)
The recorded camera transform was 20° off in the cinema session. Per-session floor-plane fits give camera height / downward tilt
cinema 0.496 m / 16.9°, park 0.475 m / 20.5°. Retraining with them moved MSE from 0.0166 to 0.0156 (AUC 0.907 → 0.915), within the confidence intervals: not a proven gain.

## Geometry layer (`scripts/geometry_layer.py`)
Step / slope / roughness cost from the depth height map, combined as "worse of the two" with the learned cost.
Alone it separates stones from ground with AUC 0.71–0.73 (0.81–0.87 within 2 m of the camera); it has data for 60% of the
path points. In the combination it changes the cost on fewer than 2% of points.

## Weights
Hugging Face `ucu-space-robotics/traversability-costmap-model`, file `wayfaster_vib_cal_epoch2.pt`
(see [model_card.md](model_card.md)); train with `wayfaster/configs/finetune_rover_vib_cal.yaml`.
Open items: [ROADMAP.md](../ROADMAP.md).
