# Repository guidance

## Scope and setup
- Not a ROS/colcon package: recording/data scripts, the preprocessing CLI, and a modified WayFASTER copy in `wayfaster/` (model `wayfaster/wayfaster/models/`, training `wayfaster/wayfaster/train.py`, configs `wayfaster/configs/`). Plan, status and progress log live in `ROADMAP.md`; analysis scripts and reports live in `results/<topic>/`.
- Install the offline tooling with `python -m pip install -r requirements.txt`. Training needs PyTorch and Lightning on top (`wayfaster/requirements*.txt`).
- Offline bag reading uses `rosbags` and needs no ROS installation. Only the live recorder needs a sourced ROS 2 environment and access to the rover graph.

## Data and focused commands
Run these examples from the repository root:

```bash
# Preview selection without downloading; defaults exclude setup/test bags.
python scripts/sync_data.py download --dry-run
# Fetch just one recording (omit --dry-run to actually download).
python scripts/sync_data.py download --bag 20261019_152249_v0p5 --dry-run
# Generate a focused quality report after downloading the bag.
python scripts/generate_bags_report.py --bag 20261019_152249_v0p5
# Inspect calibration/TF before conversion.
python preprocessing/preprocess_wayfaster.py inspect --input data/raw/2026-10-19_ucu-cinema/20261019_152249_v0p5
# Small conversion smoke check; writes RGB/depth and CSV outputs.
python preprocessing/preprocess_wayfaster.py convert --input data/raw/2026-10-19_ucu-cinema/20261019_152249_v0p5 --output /tmp/opencode/traversability-smoke --split inference --max-frames 30
```

- Prefer `scripts/sync_data.py download` over a full `hf download --local-dir data`: it downloads only MCAP files, preserving Git-managed metadata and local documentation edits. It uses `data/manifest.csv`; explicit `--bag` can select an excluded bag.
- The manifest has `train`, `val` and `exclude`. `val` is two whole reserved recordings (20261019_160254 cinema, 20261119_135047 park), never frames of a training recording; they also serve as the test set until a new-location recording exists.
- Raw MCAPs and `reports/` are ignored; metadata/session YAML and the manifest are versioned. Converted `wayfaster/dataset/`, checkpoints and large generated outputs are ignored; git holds only files under 1 MB, and each `results/*/REPORT.md` says how to regenerate what is not committed.
- Reports are offline, headless HTML plus `summary.json` under `reports/<session>/<bag>/`. `--skip-existing --jobs 4` supports incremental parallel reporting; omit `--skip-existing` when checking changes to report logic.

## Preprocessing invariants
- Entrypoint `preprocessing/preprocess_wayfaster.py`; flags and label options are documented in `preprocessing/PREPROCESS_WAYFASTER_README.md`. The ROCm/CUDA PyTorch environment and the pretrained weights (`scripts/download_weights.sh`) are not in git.
- Never fabricate targets. Without `--vib-label` (current training label, constants fixed in `config/vibration_cost.yaml`), `--rhe`, or per-bag `<bagname>.csv` labels (`timestamp,mu,nu`, values in `[0,1]`), conversion writes `states_unlabeled.csv`, not training-ready `states.csv`. Use `--require-labels` for supervised exports. NaN in a label = no loss.
- Camera extrinsics come from the TF chain to base frame `base_footprint`; where an edge is both static and dynamic, the default `--tf-policy require-explicit` refuses until you choose `prefer-static` or `prefer-dynamic`. The camera mount is calibrated per session (`config/camera_calibration/<session>.json`, `scripts/calibrate_camera.py`); pass it as `--cam2base-json`. Never substitute identity.
- RGB/depth pairing uses header timestamps (receive-time fallback), with default tolerance 0 ms (`--sync-tolerance-ms`; exact stamps). Exported depth is uint16 millimetres, zero invalid; source `compressedDepth` decoding handles both `16UC1` and `32FC1` quantization.
- For training exports set `--future-seconds` to the model config's `TRAINING.HORIZON * TRAINING.DT` (15 s in `wayfaster/configs/finetune_rover_vib*.yaml`); it defaults to 15 s with `--rhe`/`--vib-label`, otherwise zero. `make-npz` needs the external model YAML; `--pixel-step 1` preserves dense voxelization, larger strides are approximate.

## Live recording and verification
- `scripts/record_bag.sh` copies the local recorder/config into an already-running Docker container. It defaults to the real rover (`rover_prod`) and may switch Wi-Fi; it is not an offline smoke test. For a local ROS playback setup use `bash scripts/record_bag.sh check --local` (default container `rover_dev`).
- `config/recording.yaml` drives live topics, rates, and storage. Reports and preprocessing also hard-code topic expectations; inspect all three when changing topic names. Keep `/opt/ws/bags` volume-mounted to preserve recordings across container recreation.
- Recorder exit code `2` means recording completed but quality checks found problems; the wrapper still fetches the bag when `--copy-to` is set.
- Tests: `python -m unittest discover -s tests` (about 1 s, no data needed; pytest is not installed). No CI or lint config. Syntax checks: `python -m compileall -q scripts preprocessing` and `bash -n scripts/record_bag.sh scripts/lib/net.sh`. Use the single-bag report/conversion commands above for data-dependent verification.

## How to report to me
I read your messages without having read the plan or code. Write for that reader.
- Plain language. Explain every term or abbreviation the first time (AUC, LOBO, Spearman, PnP...). Refer to experiments by what they test, not only by ID ("E5a, vertical-vibration label").
- Every number gets its meaning: "AUC 0.91 (0.5 = random, 1 = perfect separation)".
- Structure every report like this:
  1. What I did (1–2 sentences)
  2. What I found (the result, in plain words)
  3. What it means for the project
  4. What I need from you (a decision or action), or "nothing"
- Length: as long as needed to be understood, usually 10–20 lines. Clear beats short.
- Don't use internal tags like (M)/(I). Say "measured" or "my guess" in the sentence instead.
- If something failed or is uncertain, say it first, plainly.
- The ponytail skill's "brief reply" applies to code changes only, not to reports and explanations

## Long-running jobs
Don't run full preprocessing, conversion or training yourself. Test runs on one bag or a few batches are fine.
For full runs: give me the exact command, the expected runtime, the output location and what to report back, then stop.

## Session log
Keep `notes/session_log.md` (ignored by git). For every message I send you, append: the date and time, my message word for word, and after you finish, one line on what you did plus any commit hashes. Never edit earlier entries.
