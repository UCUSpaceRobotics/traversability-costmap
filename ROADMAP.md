# Traversability costmap — architecture changes & progress

Started 2026-12-05 · owner: Yagodanr

> **This file is the single source of truth for the plan.** Whoever finishes a step (person or Claude Code) updates the Status column in "Plan at a glance" and adds a row at the top of "Progress log" in the same commit as the work. Keep entries short and in plain language.

## Where we are

Changes 1–3 are done (status 2026-12-15). The model now predicts one vibration cost per cell at a chosen speed, and is combined with a depth-based geometry layer. It is at the label's noise floor and still does not single out individual rocks. What blocks further progress is data: taller obstacles, sand, and a new site for a real test set.

**Goal.** Predict a top-down traversability costmap for the UCU Space Robotics rover from ZED 2i RGB-D frames, for use at the European Rover Challenge (ERC). Planned deployment: Jetson Nano.

**Current design (WayFASTER fine-tune).** Camera frames go through an image encoder into a top-down (BEV) map that is fused over time. Two heads read the map: a depth head and a cost head that gives one vibration cost per cell for a given speed and turn rate (Change 1). Labels (IMU vibration) are generated automatically along the path the rover drove. Within 3 m, a geometry cost from depth (step height, slope) can only raise the cost (Change 2). The original design had two slip numbers per cell (μ, ν); the findings below are why it was replaced.

**What we learned before Changes 1–3** (μ/ν and the E8 safe-speed label)

- **Slip labels (μ, ν) carry no signal on our terrain.** μ is about 0.85 everywhere. Visual-odometry scale error (2–10%) is as large as the slip we tried to measure, and wheel odometry hides slip.
- **IMU vibration separates rubble from smooth ground** on held-out recordings (AUC 0.91). The label failed a pre-registered speed-independence check (−0.33 vs a 0.30 limit) and is exactly 1.0 for 85–95% of non-stone terrain.
- **Fine-tuning learned "stones → lower speed" and nothing else.** Stones-vs-ground AUC 0.97 on validation. μ predictions were no better than a constant. On smooth ground the model was worse than always guessing 1.0.
- **Most of the validation-loss gain came from the depth head** (depth loss 1.05 → 0.90; traversability loss 0.014 → 0.013).
- **Validation is not a fair test yet.** The validation bags come from the same sites and days as training, and they also picked the best epoch. Scores describe "new drives in seen places". A recording from a new location will become the real test set.
- **Not covered by any label:** soft sand, which is smooth and flat yet is where a rover gets stuck. Needs motor current or slip on soft ground.

Details: `results/label_experiments/REPORT.md`, `results/train_e8/REPORT.md`. Results of Changes 1–3: `results/train_vib/REPORT.md`, `results/evaluation/REPORT.md`, `results/geometry/REPORT.md`. Branch summary: `docs/branch_rhe-mu-only-labels.md`.

**Next:** new recordings with obstacles taller than 8 cm, sand, and a new site to serve as the real test set. Then Changes 4 and 5. Before that, two small fixes to the geometry layer (rover-body mask, side-tilt limit) and a hand measurement of today's camera mount.

## Plan at a glance

Order (as agreed 2026-12-05): commit the current code, then Changes 1 and 3 together, then Change 2 once 1 and 3 are tested. Steps 0–3 are done; Changes 4 and 5 wait for a new recording campaign.

Status values: Not started · In progress · Testing · Done

| Step | Change | What it does | Effort | Depends on | Status |
| --- | --- | --- | --- | --- | --- |
| 0 | Commit current code | Every existing change explained and committed, so we know what the code does | hours | — | Done |
| 1 | Vibration cost conditioned on speed | Replace μ/ν with "how bumpy at speed v"; speed and turn rate become inputs | days | 0 | Done (at the label's noise ceiling) |
| 3 | Evaluation against baselines | Constant guess, geometry-only and label reported next to the model, per terrain | days | 0 | Done |
| 2 | Geometry layer + worst-wins combination | Step height, slope, roughness from ZED depth; final cost = the worse of learned and geometry | 1–3 weeks | 1, 3 | Done (open: rover-body mask, side-tilt limit) |
| 4 | Frozen pretrained image features | DINOv2-style encoder kept frozen to reduce site memorization | weeks | new data | Not started |
| 5 | Uncertainty output | Unfamiliar terrain gets a cautious cost | weeks | 4 | Not started |

WayFASTER's controller reads channel 1 as μ; switching to a vibration cost or speed limit also needs a controller change (not scheduled yet).

## Change 1 — Vibration cost conditioned on speed

The model predicts how much the rover will shake in each cell at a given speed, instead of slip. Speed is an input, so the speed dependence that failed our check becomes something the model learns.

**What changes**

- Remove the μ/ν outputs; one output: vibration cost per cell.
- The rover's speed and turn rate enter the cost head through Fourier features (the number expanded into sine/cosine waves, so the network does not ignore it).
- The cost head is applied per cell to the BEV features plus the speed features. Training uses the speed at which that cell was actually driven.
- Maximum safe speed is derived, not predicted: query the cost at 0.3 / 0.5 / 0.8 m/s and take the fastest speed whose cost stays under a limit.
- Rough examples are oversampled (about 2 rough : 1 smooth), because 85–95% of current labels are "no shaking".

**Label candidates, compared before conversion**

| Label | Definition | Source |
| --- | --- | --- |
| Band-power | Energy of vertical acceleration in 1–30 Hz, Welch method, 1 s window, normalized | HDIF (Castro et al., 2023) |
| Risk level (VaR) | Vertical acceleration fitted as a half-normal distribution, mapped to a [0,1] risk level | Zhu et al. (2024) |

**Why.** Shaking really depends on speed; conditioning on speed is what HDIF does instead of forcing a speed-free label. In Zhu et al.'s ablation, dropping turn rate worsened test loss from 6.25 to 7.42 (×10⁻²).

**Done when**

- [x] Both labels computed on existing recordings; the winner chosen by rules fixed in advance (spread of values, stones-vs-ground AUC).
- [x] Model change and partial loading of pretrained weights (everything except the new head) tested on a few batches.
- [x] Full conversion and training run by Yagodanr from commands Claude Code hands over (2026-12-14; retrained on calibrated data 2026-12-15).
- [x] Results reported with the Change 3 baselines (`results/evaluation/REPORT.md`).

**As built (step 1b).**

- Label: log of HDIF band power (1–30 Hz, Welch, 1 s window centred on the pose). The 1st and 99th
  percentiles of the training recordings map to 0 and 0.9, capped at 1. Constants are fixed in
  `config/vibration_cost.yaml`. Zhu's risk label was dropped: Spearman 0.983 with band power, same information.
- Head: the pretrained 3×3 layer, then per cell [BEV features, 3-layer MLP of Fourier features of |v| and |ω|]
  → small MLP → sigmoid. m = 16, σ = 1. Loss: MSE (HDIF). Sampling: 2 rough : 1 smooth, where a sample is
  rough if its path's mean label is in the top quarter.
- Converter flag `--vib-label`. Training config `wayfaster/configs/finetune_rover_vib_cal.yaml` (calibrated camera, 4 epochs; `finetune_rover_vib.yaml` is the first, uncalibrated run). Best checkpoint chosen by the vibration loss (`valid_trav_loss`).
- Clips: cut only where `/rover/odom` is faulty (gap, speed spike, pose jump), no longer by RHE/μ validity.
  Slow stretches stay inside clips: the label is masked (no loss) at ≤ 0.2 m/s (`min_speed_mps`) or across
  an IMU gap, rather than cut. Samples with no labelled path point are skipped (about 1%). Gives 34% more
  sample-start time than the RHE clips (2,376 → 3,174 s); details in `results/label_experiments/REPORT.md` §7.
- `train.py` resumes an interrupted run from the newest full `last-{epoch}.ckpt` of the same TAG.
- `results/train_e8/evaluate.py` and `timing_test.py` no longer run on the new code (they need commit `fa6748c`); step 3 replaced them with `results/evaluation/evaluate.py`.

**What a controller would need (not changed).** WayFASTER's MPC reads two maps (μ, ν) once per plan.
With this head it would instead:

- call `TravNet.cost(features, v, ω)` for the speeds it considers (e.g. 0.3 / 0.5 / 0.8 m/s);
- turn cost into a speed limit per cell (fastest speed whose cost stays under a chosen limit), or add cost
  × weight to its objective;
- drop its slip model, which used μ and ν to scale the commanded motion.

**Known limits.** Captures rocks and bumps, not soft sand. Labels are blurred over about one rover
length: a 1 s window covers 0.3–1 m of path, and the IMU feels all four wheels. The speed range in our data is 0.3–1.0 m/s.

## Change 3 — Evaluation against baselines

Every result is reported next to simple baselines, per terrain, so we can see whether learning adds anything. Our last model was worse than a constant guess on smooth ground, and nobody noticed until the comparison was made.

**What every evaluation reports**

| Row | What it is | Why it is there |
| --- | --- | --- |
| Constant guess | Always predict the most common label value | Beat our model on smooth ground |
| Geometry only | A height-variation (step/roughness) score from the depth point cloud, no learning | HDIF's "must beat" baseline; rocks are shape |
| Model | The trained network | The thing under test |
| Label | The self-supervised label itself | Upper reference: how well the label separates terrains |

**Metrics, per terrain (ground, stones, leaves, grass, asphalt)**

- Error between prediction and label along the driven path.
- Stones-vs-ground AUC (0.5 = random, 1 = perfect separation).
- Predicted cost vs speed per terrain (model queried at several speeds on the driven cells). It must rise
  with speed; a flat curve means the model ignored the speed input.
- Always the caveat line: until the new-location recording exists, the validation bags double as the test set and share sites with training.

**Done when**

- [x] One script produces the table and plots for any checkpoint (`results/evaluation/evaluate.py`).
- [x] Epoch-5 E8 model included as a row (rank metrics only: it was trained on another label).
- [x] Re-run on the Change 1 model (`results/evaluation/REPORT.md`).

In Zhu et al., the hand-made rule (TNS) had lower error on one scene and slightly higher AUC on the other, so simple baselines can be hard to beat.

## Change 2 — Geometry layer and worst-wins combination

A geometry map computed from ZED depth, with no training, finds rocks on any site from day one. It is combined with the learned cost by taking the worse of the two. Done 2026-12-15, after Changes 1 and 3.

**What changes**

- Build an elevation map (ground height per 10 × 10 cm cell) from the ZED point cloud and odometry.
- Per cell: step height (largest nearby height jump), slope, roughness (unevenness), as in Zhu et al.'s slope / flatness / height-difference grid.
- Final cost = the worse of the learned cost and the geometry cost.
- Cells with no depth (behind rocks, beyond range) keep the learned cost; they are never marked "free" by geometry (decided 2026-12-15; a cautious cost was the first plan).

**Why.** The one thing our vibration label learned, stones, is shape, and shape is visible in depth. A Mars-rover study (Xie et al., 2025) found that its vibration-trained model mostly learned geometry too. A geometry layer does not memorize a site.

**Next (decided 2026-12-14).** The label checks showed that a single rock is smeared over 0.6–0.8 m
of path at 0.5–0.8 m/s, and that the model's validation error (0.017) already sits inside the label's
noise floor (0.014, CI 0.009–0.022). More training on this label cannot draw rocks; depth can. So
Change 2 comes before the training tweaks (checkpoint by vibration loss and 4 epochs: done 2026-12-15; confidence ranges: not started).

1. *Done 2026-12-15:* Fix the camera height/tilt first. `scripts/calibrate_camera.py` (floor-plane fit vs
   hand measurement, 3 cm / 1°). The fit found cinema data tilted by **20°** (TF says 37° down, the
   floor says 17°) and park by 3–4°; heights 5–9 cm off (`results/camera_calibration/REPORT.md`).
   Mount test (surfaces, swap, slope-vs-heading): no single calibration levels both sites (3.6° apart,
   floor not raked), so the mount probably changed; per-session fits in `config/camera_calibration/`.
   Data re-converted to `rover_vib_cal` (one run per session), model retrained (epoch 2), evaluation in
   `results/evaluation/REPORT.md` (no clear change in scores; all within CIs). The hand measurement is still
   to do; it checks today's mount, not the recorded data.
2. *Done (`scripts/geometry_layer.py`, tests):* Elevation map per 10 cm cell from the ZED depth of several frames (odometry-aligned), with a
   per-cell point count, so "no data" is explicit.
3. *Done:* Per cell: step height, slope, roughness (Zhu et al. Sec. 2.3 eq. 2–4).
4. *Done:* stones-vs-ground AUC step 0.71, roughness 0.73 (0.81 / 0.87 within 2 m); coverage 60%
   (27% beyond 4 m). Threshold proposal in `results/geometry/REPORT.md`. The height map replaced the crude
   per-sample "geometry" row in `results/evaluation/evaluate.py` (that one reached AUC 0.62, 50% coverage).
5. *Done 2026-12-15 (checks fixed before running, both pass; `results/geometry/REPORT.md`):* Worst-wins combination with the learned cost. As decided: geometry only within 3 m, step cost 8→20 cm, slope cost 20→40°; cells without depth keep the learned cost (not a cautious cost). Open: the rover's own wheel shows up as an obstacle 0.5 m front-left.

**Open items**

- Rover-body mask: the rover's own wheel shows up in depth as an obstacle ~0.5 m front-left. Drop depth points
  inside the rover body (needs rover length, width and camera position) before the height map.
- Side-tilt limit: the slope ramp (20° → 40°) has a margin for side tilt; the real limit is to be confirmed.
- Hand measurement of the camera mount (`results/camera_calibration/REPORT.md`, "Hand measurement").

**Open questions**

- Thresholds: set from the rover specs (step 8→20 cm, slope 20→40°); to be checked on obstacles taller than 8 cm, which current data lacks.
- Whether the GPU elevation mapping code runs on the original Jetson Nano, or needs a simpler re-implementation.
- Mount: per-session fits differ by 3.6° in tilt (cinema 16.9°, park 20.5°); treated as a mount change.

## Showcase — the same three validation frames after every change

`results/showcase/showcase.py <step> [--weights W]` (from `wayfaster/`) renders fixed validation frames:
rocks 2–4 m ahead (sample 1329), smooth cinema ground (119), leaves (2700).
Per frame: camera image with the driven path, top-down costmap (at 0.5 m/s if speed-conditioned), and
label vs costmap along the path. Validation bags double as the test set and share sites with training.

| change | image | what it shows |
|---|---|---|
| before (old fine-tune, E8 epoch 5) | `results/showcase/0_before_old_finetune.png` | Different scale (1 − safe speed): almost all green, rocks invisible; path correlation 0.23 / 0.06 / −0.06 |
| 1 — vibration cost | `results/showcase/1_vibration_cost.png` | Rubble yellow–orange but no single rocks; leaves match the label (mean error 0.06); on smooth ground cost rises toward the walls. The red path climbing the walls in the camera image is the 20° calibration error |
| 2a — camera calibration | `results/showcase/2a_camera_calibration.png` | Path now lies on the floor in every camera image (compare row 1). Mean abs. error along the path 0.13 / 0.11 / 0.04 (row 1: 0.15 / 0.19 / 0.06); rocks still not singled out |
| 2 — geometry layer (b–d) | `results/showcase/2_geometry_layer.png` | Step / slope / roughness maps next to the costmap; rubble shows up within ~3 m, beyond that depth noise gives striped false steps; grey = no depth |
| 2e — combined | `results/showcase/2e_combined.png` | Combined map ≈ learned map: no false blocks on the floor, rocks here are below the 8 cm ramp start; one false spot from the rover's own wheel 0.5 m front-left |

## Later — Changes 4 and 5

Both aim at generalizing to new places and wait for the new recording campaign.

**Label option: average across passes instead of in time.** The cinema drives pass the same places many
times (3,780 repeat pairs within 0.15 m, `results/label_checks`). Averaging the vibration label over passes
at the same map cell would cut its noise (pass-to-pass correlation only 0.62) without the 1 s time window that
smears a rock over 0.6–0.8 m. Needs good odometry (ZED drifts) and works only where the rover repeated its path.

**Change 4: frozen pretrained image features.** Replace the trained image encoder with features from a large pretrained network (DINOv2) kept frozen, and train only small heads. A frozen encoder describes texture in general terms ("rocky", "sandy") instead of memorizing one site's rubble piles. It is heavy for the original Jetson Nano: either upgrade to a Jetson Orin Nano or use a small distilled backbone. Sources: WVN, FLINT, Learning to Drive on Mars.

**Change 5: uncertainty output.** The model also reports how unfamiliar a place looks, and unfamiliar terrain gets a cautious cost. The ERC terrain will be new, and a confident wrong guess is worse than a cautious one. Sources: WVN (novelty detection), Learning to Drive on Mars (predicts a range, not one number).

## Progress log

Newest first.

| Date | Step | What happened |
| --- | --- | --- |
| 2026-12-15 | Review | Branch reviewed against `main` (`docs/branch_rhe-mu-only-labels.md`): code correct as read, 60 tests pass. Docs brought in line with the code (AGENTS, README, this file, preprocessing README with `--vib-label`); E8 scripts marked historical (need `fa6748c`). Open: a test for vibration-label timing. |
| 2026-12-15 | Poster | 13 poster items in `results/poster/` (one script each, `make_all.sh`, README with sources): hero, terrains, dataset minutes, label timeline, big numbers, pipeline text, results table, AUC by distance, cost vs speed, progression, calibration, repeatability, failures. Ukrainian, 12.5 cm column, 14 pt, 300 dpi PNG + PDF. Accent colour is a placeholder until the faculty hex is known. Found: recording 20261119_135544 (tagged asphalt) has ~25 s of leaves/grass. |
| 2026-12-15 | 1, 2, 3 | Changes 1, 3 and 2 marked Done (Change 1 at the label's noise ceiling; Change 2 with open items rover-body mask and side-tilt limit). Next: recordings with obstacles > 8 cm, sand, and a new-site test set. |
| 2026-12-15 | 2e | Worst-wins combination with the rover specs (step 8→20 cm, slope 20→40°, geometry within 3 m). Checks fixed before running: floor cells at cost 1 0.06% (limit 0.5%), AUC within 2 m 0.9744 = learned. Geometry changes the cost on < 2% of points. The rover's own wheel shows as a false obstacle; needs a footprint filter. |
| 2026-12-15 | 2a–2d | Calibrated model (epoch 2) evaluated: error 0.0156 vs 0.0166 uncalibrated, AUC 0.915 vs 0.907, all within CIs. Geometry layer (height map with no-data state; step, slope, roughness; tests): stones-vs-ground AUC 0.71–0.73 (0.81–0.87 within 2 m), coverage 60%. Thresholds proposed from the driven path: step 0.19 m, slope 15° (noise floor; rover limits needed). Calibrated model on HF as `wayfaster_vib_cal_epoch2.pt`. Night run lost 6 h to a GPU reset at 02:54. |
| 2026-12-15 | 2a | Re-converted to `rover_vib_cal` with the per-session calibration (same 62 train / 3 val clips). New config `finetune_rover_vib_cal.yaml`: 4 epochs; best checkpoint now chosen by `valid_trav_loss` for every config. Showcase takes `--cfg`, so each model sees the data it was trained on. |
| 2026-12-14 | 2a | Mount test (`results/camera_calibration/surface_check.py`): hard-surface fits are cinema floor 0.496 m / 16.9° and park asphalt 0.475 m / 20.5°. The swap test leaves the other site sloping 3.6°, with no heading dependence (floor not raked), so the mount probably changed. Per-session calibration files written; 60-frame smoke conversion puts the floor at +1.3–1.7 cm (was +9.6–14.7). |
| 2026-12-14 | 2a, showcase | Showcase script and images for the old fine-tune and Change 1 (`results/showcase`). Camera calibration script with test; the floor fit shows the cinema data's point cloud tilted 20° and heights 5–9 cm off in every session (`results/camera_calibration/REPORT.md`); waiting for the hand measurement. Added the pass-averaged label as a later option. |
| 2026-12-14 | 3, 2 | Step 3 done (`results/evaluation/REPORT.md`): model error 0.017 vs speed-only 0.029 and constant 0.107, but on ground no better than speed only, and weak ranking within a terrain (Spearman 0.16–0.30); stones-vs-ground AUC 0.91 = the label's own. Label checks (`results/label_checks/REPORT.md`): noise floor 0.014 (0.009–0.022); one rock smeared over 0.59 m at 0.5 m/s, 0.81 m at 0.8 m/s. Rule (blur > 0.5 m) → Change 2 next, training tweaks after. |
| 2026-12-14 | 1 | Vibration-cost model trained (10 epochs, resumed after a power cut). Validation vibration loss flat at 0.016–0.019 from epoch 0 while training loss fell: mostly fitting the training drives. On a frame with rocks 2–4 m ahead the map rises with speed but does not single out the rocks. Epoch 3 published: huggingface.co/ucu-space-robotics/traversability-costmap-model. Report: `results/train_vib/REPORT.md`. |
| 2026-12-14 | 1 | Clips for the vibration label no longer depend on RHE: cut only at odometry faults; slow stretches kept with masked labels (≤ 0.2 m/s), samples with no labelled point skipped (1%). Sample-start time 2,376 → 3,174 s (+34%) on 19 recordings; 20261119_142319 0 → 48 s of clips. Training resumes from the latest checkpoint after an interruption. `windows/` CSVs ignored, regeneration command in the label REPORT (~7 min). Step 3 gains a cost-vs-speed plot. Tested on one/two recordings; full conversion and training handed to Yagodanr. |
| 2026-12-05 | 1 | Step 1b: one vibration-cost output conditioned on speed and turn rate. Label = log band power, 1 s window centred on the pose (centring changed AUCs by ≤ 0.001), constants fixed in `config/vibration_cost.yaml`. Tested on one recording: conversion works, pretrained weights load except the new head, loss falls 0.0225 → 0.0032 in 30 steps on 2 batches. Full conversion and training handed to Yagodanr. |
| 2026-12-05 | 1 | Spearman between the two candidate labels 0.983 overall (asphalt 0.86): same information, so band power only. |
| 2026-12-05 | 1 | Step 1a: both vibration labels computed on 25 recordings. Stones-vs-ground AUC tied (0.72 HDIF, 0.71 Zhu, pooled over speeds); Zhu's risk-level label wins on the saturation tie-break (0% vs 10%). At one speed both reach 0.90–0.92: speed, not terrain, is the main confound. Waiting for OK before step 1b. |
| 2026-12-05 | 0 | Current state committed (ignore rules, val split, AGENTS.md, odometry comparison, preprocessing validation, label-experiment outputs, per-label loss logging, pretrained example, this file). Git holds only files under 1 MB; large generated outputs are ignored, and each REPORT.md says how to regenerate them. |
| 2026-12-05 | 0, 1, 3 | Plan agreed: commit current code, then Changes 1 and 3; Change 2 after they are tested. Prompt sent to Claude Code. |
| 2026-12-05 | Baseline | Fine-tuned WayFASTER (epoch 5) evaluated: safe-speed channel about 2× better than a constant guess, μ no better than a constant, stones-vs-ground AUC 0.97 on a same-site validation bag. |
| 2026-12-03 | Label | Safe-speed vibration label (E8): stones-vs-ground AUC 0.91 on the held-out 10-17 session; failed the speed-independence check (−0.33 vs 0.30). Trained on it as exploratory. |
| 2026-12-02 | Label | Slip labels (μ/ν) tested against terrain: no label variant separated flat ground from vegetation. |

## Glossary

| Term | Meaning |
| --- | --- |
| AUC | Chance that a random point of one class scores higher than a random point of the other; 0.5 = random, 1 = perfect separation |
| Baseline | A simple method the model must beat to show learning adds value |
| BEV (bird's-eye view) | Top-down grid map around the rover; here 10 × 10 cm cells |
| Elevation map | Grid storing ground height per cell |
| Fourier features | A single number (like speed) expanded into sine/cosine waves so a network uses it |
| Frozen encoder | A pretrained network used as is, not retrained |
| Head | Small final part of a network that outputs one kind of prediction |
| IMU | Motion sensor (accelerations, rotation rates); here inside the ZED 2i |
| Label | The "correct answer" the model is trained on; ours are generated from the rover's sensors |
| μ, ν | WayFASTER's slip coefficients for driving forward and turning |
| Test set | Data touched once, after every choice, never used to change anything |
| Validation set | Data used during development to make choices, such as picking the best epoch |
| VaR (Value at Risk) | A "how bad can it get" level; used by Zhu et al. to turn shaking into a [0,1] score |

## Reading list

In suggested reading order.

| # | Paper | Used for |
| --- | --- | --- |
| 1 | [How Does It Feel? (Castro et al., ICRA 2023)](https://arxiv.org/abs/2209.10788) | Change 1: vibration cost + speed input |
| 2 | [Learning-based Traversability Costmap (Zhu et al., 2024)](https://arxiv.org/abs/2406.08187) | Change 1: risk label, turn rate; Change 2: geometric features |
| 3 | [Elevation Mapping CuPy (Miki et al., IROS 2022)](https://arxiv.org/abs/2204.12876) | Change 2: elevation map |
| 4 | [Mars Traversability Prediction (Xie et al., 2025)](https://arxiv.org/abs/2509.11082) | Why vibration labels mostly learn geometry |
| 5 | [TerraPN (Sathyamoorthy et al., IROS 2022)](https://arxiv.org/abs/2202.12873) | Turning a cost into speed limits |
| 6 | [Wild Visual Navigation (Frey et al., RSS 2023)](https://arxiv.org/abs/2305.08510) | Changes 4–5 |
| 7 | [FLINT (Bonilla et al., 2026 preprint)](https://arxiv.org/abs/2609.26857) | Running on weak hardware |
| 8 | [STEP (Fan et al., RSS 2021)](https://arxiv.org/abs/2103.02828) | Change 2: combining risks, unknown cells |
| 9 | [Learning to Drive on Mars (Chiu et al., 2026)](https://arxiv.org/abs/2609.24952) | Ranking terrain, uncertainty |
| — | [WayFASTER (Gasparino et al., ICRA 2024)](https://arxiv.org/abs/2402.00683) | Our base model |
