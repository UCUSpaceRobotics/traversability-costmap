# Branch `rhe-mu-only-labels`: passport and PR review

Compared with `main` on 2026-12-15. 39 commits (2026-12-02 → 2026-12-15), 310 files, about 5,600 new lines
of Python/shell; the rest is reports, plots, CSVs and poster figures under `results/`.
Review clean-ups are on branch `review/rhe-mu-only-labels-cleanup` (one commit on top of `3d7f67e`).

## 1. Passport: what this branch built

### Why the branch exists

`main` fine-tunes WayFASTER (a camera-to-top-down-map network) to predict two slip numbers per map cell,
μ (forward slip) and ν (turning slip), with labels from RHE (receding horizon estimation: fitting a
motion model to odometry). On our terrain those slip labels carried no signal. The branch tests that,
finds a label that works (IMU vibration), retrains the model on it, and adds a depth-based geometry layer.

### What was developed, by area

| Area | What it does | Where |
|---|---|---|
| RHE fixes | A window counts as labelled when μ can be estimated; ν may be NaN (straight driving cannot measure turning slip). Delay between command and motion estimated per recording by cross-correlation. 15 s future (was 30 s), 2 m/s speed cap (was 1). | `preprocessing/src/labels/rhe_pipeline.py` |
| Label experiments E1–E8 | Pre-registered tests of slip and vibration labels against hand-annotated terrain. Result: slip labels do not separate terrains; vibration does (stones vs ground AUC 0.91, where 0.5 = random and 1 = perfect separation). | `results/label_experiments/` (PLAN, REPORT) |
| Vibration-cost label | Log band power (1–30 Hz) of vertical IMU acceleration, 1 s window centred on each pose, scaled by fixed constants. NaN (no loss) below 0.2 m/s or across an IMU gap. Clips = clean-odometry runs, independent of RHE. | `preprocessing/src/labels/vibration_cost.py`, `config/vibration_cost.yaml`, `--vib-label` |
| E8 safe-speed label | Exploratory, superseded. Kept to reproduce `results/train_e8`. | `preprocessing/src/labels/e8_vibration.py`, `--e8-label` |
| Model: speed-conditioned cost head | The μ/ν output is replaced by one cost per cell, computed from map features plus speed and turn rate (Fourier features, as in the HDIF paper). The old head stays available (`vibration_cost=False`) to load old checkpoints. | `wayfaster/wayfaster/models/traversability_net.py` |
| Training | Mean-squared-error loss at driven path points with the speed driven there. Samples with no labelled point skipped. Rough samples oversampled 2:1. Pretrained weights load except the new head. Best checkpoint by the cost loss (not total loss). Interrupted runs resume. One checkpoint folder per config `TAG`. | `wayfaster/wayfaster/train.py`, `train/trainer.py`, `train/dataloader.py`, `wayfaster/configs/finetune_rover*.yaml` |
| Camera calibration | Floor-plane fit in depth vs hand measurement. Found the cinema data tilted 20° wrong; per-session calibration files. | `scripts/calibrate_camera.py`, `config/camera_calibration/`, `results/camera_calibration/` |
| Geometry layer | Height map per 10 cm cell with explicit "no data"; step height, slope, roughness; "worst wins" combination with the learned cost within 3 m. | `scripts/geometry_layer.py`, `results/geometry/` |
| Evaluation | Model vs constant guess, speed-only guess, geometry-only, old model and the label itself, per terrain, with block-bootstrap confidence intervals. | `results/evaluation/` |
| Other tools | `/rover/odom` vs wheel-odometry comparison near pose jumps; preprocessing validation; showcase frames; poster figures. | `scripts/compare_rover_odometry.py`, `results/preprocessing_validation/`, `results/showcase/`, `results/poster/` |
| Docs | `ROADMAP.md` (plan, status, dated log), `AGENTS.md`, one `REPORT.md` per results folder, Hugging Face model card. | — |

### Key results (validation = 2 held-out recordings from training sites)

- Calibrated model (epoch 2, published on Hugging Face as `wayfaster_vib_cal_epoch2.pt`): mean squared error
  0.0156 vs label (lower = better). Uncalibrated model 0.0166, speed-only guess 0.029, constant guess 0.107.
  The label's own noise floor is 0.014, so the model is about as good as this label allows.
- Stones vs ground AUC 0.915; the label itself reaches 0.913.
- Weak points: on smooth ground the model is no better than a speed-only guess. Ranking inside one
  terrain is weak (Spearman rank correlation 0.16–0.30, where 0 = no relation, 1 = same order). Single rocks
  are not singled out, because a 1 s window smears a rock over 0.6–0.8 m of path.
- Geometry layer: stones-vs-ground AUC 0.71–0.73 (0.81–0.87 within 2 m); covers 60% of path points.
  Combining it with the learned cost changes fewer than 2% of points.
- Caveat on every number: the validation recordings share sites and days with training ("new drives in
  seen places"). A recording from a new site is needed for a real test.

### Open items (from `ROADMAP.md`)

- Rover-body mask: the rover's own wheel appears as an obstacle 0.5 m front-left.
- Side-tilt limit for the slope ramp not confirmed.
- New recordings: obstacles taller than 8 cm, sand, a new site as the test set.
- WayFASTER's controller still reads channel 1 as μ; using the vibration cost needs a controller change.

### How to check it

```bash
python -m unittest discover -s tests       # 60 tests, ~1 s, no data needed
python -m compileall -q scripts preprocessing results wayfaster/wayfaster
```

Full conversion and training commands are in the comments at the top of `wayfaster/configs/finetune_rover_vib_cal.yaml`
and in `preprocessing/PREPROCESS_WAYFASTER_README.md` ("Vibration-cost labels").

## 2. PR review

What this change does: it replaces the μ/ν slip target with a speed-conditioned vibration cost, end to end
(label, clip selection, model head, loss, training loop). It also adds camera calibration, a geometry layer and an
evaluation against baselines. Load assumed: one person running offline scripts and one GPU training run at a time.

Checked: the full diff of every changed or new code file, callers of changed functions (`Dataset`, `TravNet`,
`convert_bag`, `solve_window`), tests (60 pass), and docs against code defaults. Report numbers were spot-checked
against each other, not recomputed.

### Must fix

1. **Two E8 scripts crash on this branch** (`results/train_e8/evaluate.py:L79`, `results/train_e8/timing_test.py:L39`)
   - **What this is:** They evaluate and time the older E8 model.
   - **Problem:** They call `Dataset(..., weights=train.weights)`, an argument this branch removed. `TrainingModule` now always
     builds the vibration head, so E8 checkpoints no longer load either. Running them raises `TypeError`.
   - **Fix (done in the clean-up):** Docstring marks them HISTORICAL with the commit to check out (`fa6748c`). No
     compatibility code: their results are frozen in `results/train_e8/REPORT.md`.
   - **If we skip it:** Someone reruns them for the poster or a comparison and loses time on a crash.

### Should fix

2. **Docs contradict the code** (`AGENTS.md`, `README.md`, `ROADMAP.md`, `preprocessing/PREPROCESS_WAYFASTER_README.md`)
   - **What this is:** Guidance that people and coding agents follow.
   - **Problem:** AGENTS.md said there are no tests (there are 60), that `wayfaster/` has no model code, that SciPy is
     missing from requirements (it is there), that RGB/depth pairing defaults to 30 ms (it is 0 ms), that
     `wayfaster/dataset/` is not ignored (it is), and that camera poses come from `/tf_static` only (dynamic edges are
     used; `--tf-policy` decides). ROADMAP's "Where we are" still described the μ/ν head as current. README said
     "2-channel map". The preprocessing README did not mention `--vib-label`, the flag behind the current model.
   - **Fix (done):** Corrected those lines; added a short `--vib-label` section with the exact command from the config.
   - **If we skip it:** An agent following AGENTS.md skips the tests and trusts wrong defaults.

3. **The code that chooses the training data has no test** (`preprocessing/src/labels/vibration_cost.py:L67-86`,
   `rhe_pipeline.py:clean_odometry_segments`, `wayfaster/wayfaster/train/dataloader.py:L74-88`)
   - **What this is:** Window centring and the IMU-gap mask of the vibration label; clean-odometry clip cutting;
     skipping unlabelled samples.
   - **Problem:** These decide which label lands on which pose. An off-by-one in the centring shifts every label by
     0.5 s (about 25 cm at 0.5 m/s) and no test would fail. I read them and found them correct today.
   - **Fix (not done):** One synthetic test: IMU with a vibration burst at a known time and a 0.1 s gap; assert the
     label peaks at that time and is NaN for windows across the gap. About 25 lines.
   - **If we skip it:** A later edit can misalign labels silently, and training still "works".

### Nice to have

4. **Calibration script used `assert` for a user error** (`scripts/calibrate_camera.py:L103`)
   - **What this is:** The check that enough depth frames show flat floor.
   - **Problem:** It exited with code 1, the code documented as "hand and fit disagree", and `python -O` removes it.
   - **Fix (done):** Message on stderr, exit code 3, documented in the docstring.
   - **If we skip it:** A wrapper script reads "disagree" when the recording was simply unsuitable.

5. **One committed file breaks the "under 1 MB" rule** (`results/label_experiments/e8/k_vs_v.csv`, 1.15 MB)
   - **Problem:** ROADMAP says git holds only files under 1 MB. Deleting it now would not shrink the history.
   - **Fix:** Leave it; add it to `.gitignore` only if it is regenerated.

Decisions, not findings: the trainer always builds the vibration head (old configs are marked HISTORICAL); a finished
run "resumes" and does nothing if its `TAG` is reused (documented in `train.py`); `trainer.fit(weights_only=False)` loads
only our own checkpoints (Lightning 2.6.6 installed, which supports it).

Verdict: ship after the clean-up commit (1, 2 and 4 are fixed there). Finding 3 is worth one test before the next
change to the label code.

Not checked: GPU training and evaluation were not rerun (long jobs); report numbers were not recomputed from data.
The per-recording command delay (`estimate_command_delay`) is applied even when its correlation is weak. The current
model does not use RHE labels, so this was not traced further.
