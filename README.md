# Traversability Costmap

Self-supervised terrain traversability prediction and ROS 2 Nav2 costmap generation for the Indomitus rover.


## Demo

![Showcase: camera image, learned costmap, geometry layer and combined cost on three validation frames](results/showcase/2e_combined.png)

Three fixed validation frames (rocks ahead, smooth floor, leaves): camera image with the driven path, the learned vibration cost at 0.5 m/s, the geometry layer, and the combined cost. More in [results/showcase/](results/showcase/).

## Team

| Name | GitHub |
|---|---|
| Bohdan Zasymovych | [@BohdanZasymovych](https://github.com/BohdanZasymovych) |
| Mykyta Yagoda | [@yagodanr](https://github.com/yagodanr) |
| Olena Yakovenko | [@OlenaYakovenk0](https://github.com/OlenaYakovenk0) |



## Problem and motivation

Autonomous off-road navigation typically relies on geometric occupancy grids, which fail to capture the physical properties of the terrain—visually flat sand might cause severe wheel slip, while safe, tall grass is often falsely flagged as an impassable obstacle.This project asks a practical question: can we predict terrain traversability (how much the rover will shake at a given speed) directly from RGB-D images using self-supervised learning? Developed for the Indomitus rover to compete in the European Rover Challenge (ERC), the model learns from the rover's own IMU and odometry data, eliminating the need for manual labeling. The end goal is a costmap that integrates into the ROS 2 Nav2 stack, allowing the rover to proactively avoid treacherous terrain and minimizing the need for manual operator intervention.



## Data

The dataset is a set of ROS 2 bags (`.mcap`) recorded by teleoperating the Indomitus rover over different terrain: flat ground with bumps, single stones and a stony area. The rides were driven at several speeds. Each bag contains:

- ZED 2i RGB and depth images
- IMU readings
- odometry from the ZED, the wheels and the fused estimate
- wheel joint states
- velocity commands

The camera images are the model input. The IMU provides the self-supervised label (vibration); odometry places it on the driven path. Slip labels from odometry were tested first and carried no signal on our terrain ([label experiments](results/label_experiments/REPORT.md)).

The bags are hosted on Hugging Face at [ucu-space-robotics/traversability-costmap](https://huggingface.co/datasets/ucu-space-robotics/traversability-costmap). [data/manifest.csv](data/manifest.csv) lists each bag and its train/val split. See [data/README.md](data/README.md) for how to download the data, the directory layout, bag naming, and how to generate per-bag quality reports.


## Approach

The model is [WayFASTER](https://github.com/matval/wayfaster) ([paper](https://arxiv.org/abs/2402.00683); a copy of the code lives in [wayfaster/](wayfaster/)), a temporal network that takes a short sequence of RGB-D frames and predicts a traversability map on a 100×100 grid (10 cm cells) in front of the rover. Our fine-tune replaces WayFASTER's two slip outputs (μ, ν) with one vibration cost per cell, queried at a chosen speed and turn rate ([ROADMAP.md](ROADMAP.md), Change 1). Input per clip: 6 RGB images (180×320), a depth-derived voxel cloud, camera intrinsics and camera-to-base extrinsics.

Pipeline:

1. **Record** ROS 2 bags on the rover ([scripts/record_bag.sh](scripts/record_bag.sh), [config/recording.yaml](config/recording.yaml)).
2. **Preprocess** the bags ([preprocessing/](preprocessing/)): synchronize images with odometry, resolve the TF chain, and export WayFASTER-style `rosbags.csv` / `images.csv` / `states.csv` plus per-clip `.npz` tensors.
3. **Self-supervised labels**: receding horizon estimation (RHE, as in WayFASTER) compares commanded motion (`/rover/cmd_vel`) with measured odometry over 3-second windows to estimate per-window slip factors (`mu`, `nu`), giving labels without manual annotation. See [RHE setup and limitations](preprocessing/src/labels/RHE_SETUP_AND_VALIDATION.md). These labels are experimental and still need physical validation. On our terrain they carried no signal, so the trained model now uses a **vibration cost** instead: log band power (1–30 Hz) of the IMU's vertical acceleration over 1 s around each pose (`--vib-label`, [config/vibration_cost.yaml](config/vibration_cost.yaml)).
4. **Inference / fine-tuning**: run the pretrained WayFASTER checkpoint with [scripts/infer_wayfaster.py](scripts/infer_wayfaster.py), then fine-tune on rover data (`wayfaster/configs/finetune_rover_vib_cal.yaml`).
5. **Geometry layer**: step height, slope and roughness per cell from ZED depth ([scripts/geometry_layer.py](scripts/geometry_layer.py)); final cost = the worse of learned and geometry cost within 3 m.
6. **Costmap**: publish the predicted map as a ROS 2 Nav2 costmap layer (planned, not implemented yet).

Details of the preprocessing CLI are in [preprocessing/PREPROCESS_WAYFASTER_README.md](preprocessing/PREPROCESS_WAYFASTER_README.md).


## Results

Validation = two whole held-out recordings (cinema: ground and stones; park: leaves and grass). They share sites with training, so every score means "new drives in seen places"; a recording from a new site is still needed for a real test.

| What | Result | Meaning |
|---|---|---|
| Error vs label, all terrains (mean squared) | model **0.0156**; speed-only guess 0.029; constant guess 0.107 | Lower is better. The label's own noise floor is 0.014, so the model is about as good as this label allows |
| Stones vs ground AUC | model **0.915**; the label itself 0.913 | 0.5 = random, 1 = perfect separation |
| Within one terrain | ground: model 0.0133 vs speed-only 0.0120; stones: model 0.0186 vs constant 0.0177 | No better than simple guesses inside a terrain: the model learned "rubble vs smooth", not finer differences |
| Geometry layer, stones vs ground AUC | 0.71–0.73 (0.81–0.87 within 2 m), 60% coverage | No learning; changes the combined cost on < 2% of points |

The published model is [ucu-space-robotics/traversability-costmap-model](https://huggingface.co/ucu-space-robotics/traversability-costmap-model) (`wayfaster_vib_cal_epoch2.pt`, calibrated camera). Known limits: single rocks are smeared over 0.6–0.8 m of path, soft sand is not covered by any label, and the rover's own wheel shows up as an obstacle in the geometry layer.

Plan, status and a dated progress log: [ROADMAP.md](ROADMAP.md). Main reports: [label experiments](results/label_experiments/REPORT.md), [vibration-cost training](results/train_vib/REPORT.md), [evaluation vs baselines](results/evaluation/REPORT.md), [camera calibration](results/camera_calibration/REPORT.md), [geometry layer](results/geometry/REPORT.md). Validation recordings share sites with training, so scores mean "new drives in seen places".


## Quick start

```bash
# 1. Environment
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt          # preprocessing deps; install PyTorch separately (CUDA/ROCm)

# 2. Data and pretrained weights
python scripts/sync_data.py download          # see data/README.md for options
scripts/download_weights.sh              # -> pretrained/wayfaster_best.ckpt

# 3. Convert one bag to a 6-frame inference clip
python preprocessing/preprocess_wayfaster.py convert \
  --input data/raw/2026-10-19_ucu-cinema/20261019_152249_v0p5 \
  --output wayfaster/dataset/rover --split inference --tf-policy prefer-dynamic
python preprocessing/preprocess_wayfaster.py make-npz \
  --recording wayfaster/dataset/rover/inference/2026-10-19_ucu-cinema__20261019_152249_v0p5 \
  --config wayfaster/configs/temporal_model.yaml --index 0 \
  --output wayfaster/prepared/20261019_152249_v0p5_clip0.npz

# 4. Predict with the original pretrained WayFASTER (μ, ν outputs)
python scripts/infer_wayfaster.py \
  --input-npz wayfaster/prepared/20261019_152249_v0p5_clip0.npz --output-dir out/20261019_152249_v0p5
```

Train and inspect our vibration-cost model (GPU; the conversion command per session is in the comments of the config and in the [preprocessing README](preprocessing/PREPROCESS_WAYFASTER_README.md)):

```bash
cd wayfaster
python wayfaster/train.py --cfg_file configs/finetune_rover_vib_cal.yaml           # checkpoints/<TAG>/
python ../results/evaluation/evaluate.py --cfg configs/finetune_rover_vib_cal.yaml --weights <ckpt> --name <name>
python ../results/showcase/showcase.py <name> --cfg configs/finetune_rover_vib_cal.yaml --weights <ckpt>
```

`infer_wayfaster.py` expects weights-only checkpoint `wayfaster/pretrained/wayfaster_weights_only.pt` by default; pass `--checkpoint` to override. The TF policy is an explicit choice, see the preprocessing README before picking one.


## Repository structure

```text
config/          recording config, vibration-label constants, per-session camera calibration
data/            manifest, data docs, raw bag metadata (.mcap files are git-ignored)
docs/            branch summaries and PR reviews
preprocessing/   MCAP -> WayFASTER converter; labels: vibration cost, RHE (mu, nu), E8 (exploratory)
results/         one folder per experiment: script(s), REPORT.md, small outputs; poster figures
scripts/         data/weights download, recording, bag reports, inference, camera calibration, geometry layer
tests/           unit tests (preprocessing, labels, calibration, geometry layer)
wayfaster/       vendored WayFASTER with our speed-conditioned cost head, training code and configs
ROADMAP.md       plan, status and progress log
AGENTS.md        guidance for coding agents
```


## Reproducibility

- Dependencies are pinned in [requirements.txt](requirements.txt); the PyTorch build (CUDA or ROCm) is installed separately.
- Data is versioned on Hugging Face, with the train/val split fixed in [data/manifest.csv](data/manifest.csv). Splits are per recording, never per clip.
- The converter never overwrites outputs and fails instead of fabricating missing data, so use a new output directory per experiment.
- Training: seed 42 (`SEED` in `wayfaster/wayfaster/train/train_configs.py`); fine-tuning configs in [wayfaster/configs/](wayfaster/configs/) (`finetune_rover_vib_cal.yaml` is the current one). Vibration-label constants are fixed in [config/vibration_cost.yaml](config/vibration_cost.yaml).
- Each `results/*/REPORT.md` gives the command that produced it and how to regenerate outputs too large for git.


## Development

```bash
python -m unittest discover -s tests   # ~1 s, no data needed
```

Per-bag quality reports: `python scripts/generate_bags_report.py` (output in the git-ignored `reports/`). Work happens on feature branches merged through pull requests.


## AI usage

AI tools were used for the following tasks:

- **Code generation:** AI-generated code was reviewed manually and tested before being merged.
- **Documentation:** AI helped draft and edit the README and other docs.
- **Theory consultations:** AI was used to explain concepts and methods relevant to the project.

## Contribution statement

| Member | Responsible for |
| --- | --- |
| Bohdan Zasymovych | Dataset gathering, ROS 2  |
| Mykyta Yagoda | Dataset preprocessing |
| Olena Yakovenko | Model training |

All members agree with the above distribution.



## License and citation

|  | License | Notes |
| --- | --- | --- |
| Code (this repo) | MIT — see [`LICENSE`](LICENSE) | Free to reuse, including commercially |
| Original WayFASTER repo | MIT — see [`wayfaster/LICENSE`](https://github.com/matval/wayfaster) | Free to reuse, including commercially |