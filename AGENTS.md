# Repository guidance

## What this is
A WayFASTER fine-tune that predicts a top-down traversability costmap for the UCU Space Robotics rover from ZED 2i RGB-D.
Label: IMU vibration cost at the driven speed. A depth-based geometry layer is combined with it ("worse of the two").
Status and open items: `ROADMAP.md`. History of earlier experiments: `docs/history.md`.

## Live code (read only what the task needs)
- `preprocessing/preprocess_wayfaster.py` + `preprocessing/src/`: ROS 2 bags → WayFASTER dataset (images, `states.csv`).
  Vibration label: `src/labels/vibration_cost.py`, constants in `config/vibration_cost.yaml` (fixed, don't refit).
  `src/labels/rhe_pipeline.py` and `e8_vibration.py` are mostly old slip-label code. Conversion uses only
  `clean_odometry_segments` (clip cutting) and `at` from them; some analysis scripts import a few more helpers.
  The `--rhe`, `--labels-dir` and `--e8-label` options are old paths; don't use them.
- `config/camera_calibration/<session>.json`: per-session camera transform, made by `scripts/calibrate_camera.py`.
- `wayfaster/wayfaster/`: forked WayFASTER model and training. Current run: `wayfaster/configs/finetune_rover_vib_cal.yaml`
  (conversion and training commands are in its header).
- `scripts/geometry_layer.py`: height map, step/slope/roughness cost, worst-wins combination.
- `results/evaluation/evaluate.py`: model vs baselines. It imports helpers from `results/train_e8/evaluate.py`
  and `results/train_vib/compare_frame.py`.
- `results/label_checks/label_checks.py` (label noise floor), `results/showcase/showcase.py`, `results/poster/make_all.sh`.
- `results/label_experiments/experiments.py` still writes `windows/*.csv`, which the poster reads.
  `results/label_experiments/terrain_segments.csv` holds the hand annotations: never regenerate or edit it.
- Data and weights: `scripts/sync_data.py`, `scripts/download_weights.sh`. Splits: `data/manifest.csv`.
  Validation = two whole recordings (20261019_160254 cinema, 20261119_135047 park). They are also the test set
  and share sites with training.

## Don't read unless the task is about them
`data/`, `wayfaster/dataset/`, `wayfaster/checkpoints/`, `wandb/`, generated files under `results/` (csv, png, log, json),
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
