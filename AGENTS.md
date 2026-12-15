# Repository guidance

## What this is
AI Traversability Costmap: a UCU "Artificial Intelligence" course project (2026) for the Indomitus Mars rover (UCU Space Robotics, European Rover Challenge). A WayFASTER fine-tune predicts a top-down (bird's-eye-view) traversability costmap in front of the rover from ZED 2i RGB-D, meant for a custom Nav2 costmap plugin. Self-supervised, no manual labeling: the label comes from proprioception recorded while driving, here the IMU vibration cost at the driven speed (slip labels were tried and dropped). A depth-based geometry layer is combined with it ("worse of the two"). The model runs on the rover's Jetson Orin Nano 8 GB (Ubuntu 22.04, ROS 2 Humble, in Docker). 

Status and open items: `ROADMAP.md`. Results: `docs/results.md`. History of earlier experiments: `docs/history.md`.

## Repos
- This repo (AI part): github.com/UCUSpaceRobotics/traversability-costmap
- Rover stack: github.com/UCUSpaceRobotics/indomitus-rover-core.
Packages that matter here: `rover_sensors` (ZED 2i launch/configs), `rover_localization` (EKF, `tilt_broadcaster_node`), `rover_controller`(`odometry_controller` -> `/wheels/odom`), `rover_bringup` (`rover.launch.py`, controllers, twist_mux), `rover_costmap_plugins`. TF ownership rules: `docs/software/tf_ownership.md` in the rover repo; the ZED node must not publish odom/map TF. You may read also other packages if you need them.

## Live code (read only what the task needs)
- `preprocessing/preprocess_wayfaster.py` + `preprocessing/src/`: ROS 2 bags → WayFASTER dataset (images, `states.csv`).
  Vibration label: `src/labels/vibration_cost.py`, constants in `config/vibration_cost.yaml` (fixed, don't refit).
  Clip cutting on clean odometry: `src/clips.py`. Old slip/E8 label code and experiments: git tag `archive/experiments`.
- `config/camera_calibration/<session>.json`: per-session camera transform, made by `scripts/calibrate_camera.py`.
- `wayfaster/wayfaster/`: forked WayFASTER model and training. Current run: `wayfaster/configs/finetune_rover_vib_cal.yaml`
  (conversion and training commands are in its header).
- `ros2/rover_traversability/` (README there) and `scripts/deploy_traversability.sh`: live map node on the rover's Jetson, deploy/run/`video` (records picture + metrics to `recordings/`, git-ignored).
- `scripts/geometry_layer.py`: height map, step/slope/roughness cost, worst-wins combination.
- `scripts/evaluate.py`: model vs baselines (writes `results/<name>/`). `scripts/showcase.py`: per-frame figure.
- `data/terrain_segments.csv` holds the hand annotations: never regenerate or edit it. `data/first_rgb_frame.csv`
  maps its times to bag time. Summary of results: `docs/results.md`.
- Data and weights: `scripts/sync_data.py`, `scripts/download_weights.sh`. Splits: `data/manifest.csv`.
  Validation = two whole recordings (20261019_160254 cinema, 20261119_135047 park). They are also the test set
  and share sites with training.

## Don't read unless the task is about them
`data/`, `wayfaster/dataset/`, `wayfaster/checkpoints/`, `wandb/`, `results/` (generated, git-ignored),
`REPORT.md`/`PLAN.md` files and `docs/history.md` (history, not instructions), `papers/`.
Rover recording tools (only for recording on the rover): `scripts/record_bag.sh`, `scripts/rover/`,
`scripts/generate_bags_report.py`, `scripts/lib/`, `config/recording.yaml`.

## Checks
- Unit tests, no data needed, about 1 s: `python -m unittest discover -s tests`
- Python is `../.venv/bin/python` (the venv sits next to the repo).

## Rules
- Code: load the `ponytail` skill and follow it. Smallest diff; no new abstractions; leave unrelated code alone.
- Long jobs: don't run full preprocessing, conversion, training or evaluation yourself. Test runs on one bag or a few
  batches are fine. For full runs, give me the exact command, expected runtime, output location and what to report back, then stop.
- One GPU job at a time. Two at once has crashed the AMD GPU.
- Commits: no `Co-Authored-By` trailer and no "Generated with Claude Code" line. Never push without asking.
- Session log: append to `notes/session_log.md` (git-ignored): date and time, my message word for word, then one line
  on what you did plus commit hashes. Never edit earlier entries.

## How to report to me
I read your messages without having read the plan or code.
1. What I did (1–2 sentences). 2. What I found, in plain words. 3. What it means for the project.
4. What I need from you, or "nothing".
Explain each term the first time (AUC, Spearman...). Give every number its meaning ("AUC 0.91; 0.5 = random, 1 = perfect").
If something failed or is uncertain, say it first. Usually 10–20 lines. The ponytail "brief reply" applies to code, not to reports.
