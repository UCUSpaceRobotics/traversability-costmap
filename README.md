# Traversability Costmap

Self-supervised terrain traversability prediction and ROS 2 Nav2 costmap generation for the Indomitus rover.


## Demo

![Camera frame with driven path, and the predicted top-down cost map](docs/images/showcase.png)


## Team

| Name | GitHub |
|---|---|
| Bohdan Zasymovych | [@BohdanZasymovych](https://github.com/BohdanZasymovych) |
| Mykyta Yagoda | [@yagodanr](https://github.com/yagodanr) |
| Olena Yakovenko | [@OlenaYakovenk0](https://github.com/OlenaYakovenk0) |



## Problem and motivation

Autonomous off-road navigation typically relies on geometric occupancy grids, which fail to capture the physical properties of the terrain—visually flat sand might cause severe wheel slip, while safe, tall grass is often falsely flagged as an impassable obstacle. This project asks a practical question: can we predict terrain traversability (how hard the chassis will shake at a given speed) directly from RGB-D images using self-supervised learning? Developed for the Indomitus rover to compete in the European Rover Challenge (ERC), the model learns from the rover's own IMU and odometry data, eliminating the need for manual labeling. The end goal is to generate a dynamic costmap that integrates seamlessly into the ROS 2 Nav2 stack, allowing the rover to proactively avoid treacherous terrain and minimizing the need for manual operator intervention.



## Data

The dataset is a set of ROS 2 bags (`.mcap`) recorded by teleoperating the Indomitus rover over different terrain: flat ground with bumps, single stones and a stony area. The rides were driven at several speeds. Each bag contains:

- ZED 2i RGB and depth images
- IMU readings
- odometry from the ZED, the wheels and the fused estimate
- wheel joint states
- velocity commands

The camera images are the model input. The IMU provides the self-supervised label (vibration cost); odometry gives the driven speed and the clean clips.

The bags are hosted on Hugging Face at [ucu-space-robotics/traversability-costmap](https://huggingface.co/datasets/ucu-space-robotics/traversability-costmap). [data/manifest.csv](data/manifest.csv) lists each bag and its train/val split. See [data/README.md](data/README.md) for how to download the data, the directory layout, bag naming, and how to generate per-bag quality reports.


## Approach

The model is [WayFASTER](https://github.com/matval/wayfaster) ([paper](https://arxiv.org/abs/2402.00683); a copy of the code lives in [wayfaster/](wayfaster/)), a temporal network that takes a short sequence of RGB-D frames and predicts a traversability map on a 100×100 grid in front of the rover. Our fine-tune replaces its two slip outputs (μ, ν) with one vibration cost for a speed and turn rate you choose. Input per clip: 6 RGB images (180×320), a depth-derived voxel cloud, camera intrinsics and camera-to-base extrinsics.

Pipeline:

1. **Record** ROS 2 bags on the rover ([scripts/record_bag.sh](scripts/record_bag.sh), [config/recording.yaml](config/recording.yaml)).
2. **Preprocess** the bags ([preprocessing/](preprocessing/)): synchronize images with odometry, resolve the TF chain, and export WayFASTER-style `rosbags.csv` / `images.csv` / `states.csv` plus per-clip `.npz` tensors.
3. **Self-supervised labels** (`--vib-label`): the vibration cost, log band power of the IMU's vertical acceleration at the driven speed ([preprocessing/src/labels/vibration_cost.py](preprocessing/src/labels/vibration_cost.py)), on clips of clean odometry. No manual annotation. Earlier slip labels (RHE) were dropped; see [docs/history.md](docs/history.md).
4. **Inference / fine-tuning**: run the pretrained WayFASTER checkpoint with [scripts/infer_wayfaster.py](scripts/infer_wayfaster.py); fine-tune with [wayfaster/configs/finetune_rover_vib_cal.yaml](wayfaster/configs/finetune_rover_vib_cal.yaml) (conversion and training commands in its header); compare with baselines with [scripts/evaluate.py](scripts/evaluate.py).
5. **Costmap**: the rover node [ros2/rover_traversability](ros2/rover_traversability/README.md) publishes the predicted map live as a ROS 2 topic; it is not integrated into Nav2 as a costmap layer yet.

Details of the preprocessing CLI are in [preprocessing/PREPROCESS_WAYFASTER_README.md](preprocessing/PREPROCESS_WAYFASTER_README.md).


## Results

Summary with all numbers and what they mean: [docs/results.md](docs/results.md). Model card: [docs/model_card.md](docs/model_card.md).

Trained model on Hugging Face: [ucu-space-robotics/traversability-costmap-model](https://huggingface.co/ucu-space-robotics/traversability-costmap-model) (use `wayfaster_vib_cal_epoch2.pt` with [wayfaster/configs/finetune_rover_vib_cal.yaml](wayfaster/configs/finetune_rover_vib_cal.yaml)).


## Quick start

```bash
# 1. Environment
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt          # preprocessing deps; install PyTorch separately (CUDA/ROCm)

# 2. Data and pretrained weights
python scripts/sync_data.py download          # see data/README.md for options
scripts/download_weights.sh wayfaster/pretrained   # -> wayfaster/pretrained/wayfaster_best.ckpt
(cd wayfaster && python run_pretrained.py)         # -> pretrained/wayfaster_weights_only.pt (tensors only)

# 3. Convert one bag to a 6-frame inference clip
python preprocessing/preprocess_wayfaster.py convert \
  --input data/raw/2026-10-19_ucu-cinema/20261019_152249_v0p5 \
  --output wayfaster/dataset/rover --split inference --tf-policy prefer-dynamic
python preprocessing/preprocess_wayfaster.py make-npz \
  --recording wayfaster/dataset/rover/inference/2026-10-19_ucu-cinema__20261019_152249_v0p5 \
  --config wayfaster/configs/temporal_model.yaml --index 0 \
  --output wayfaster/prepared/20261019_152249_v0p5_clip0.npz

# 4. Predict
python scripts/infer_wayfaster.py \
  --input-npz wayfaster/prepared/20261019_152249_v0p5_clip0.npz --output-dir out/20261019_152249_v0p5
```

`infer_wayfaster.py` and fine-tuning load the weights-only file `wayfaster/pretrained/wayfaster_weights_only.pt` made in step 2; pass `--checkpoint` to override. The TF policy is an explicit choice, see the preprocessing README before picking one.


## Repository structure

```text
config/          rover recording config, vibration-label constants, per-session camera calibration
data/            manifest, terrain annotations, data docs, raw bag metadata (.mcap files are git-ignored)
preprocessing/   MCAP -> WayFASTER converter, vibration label, clip cutting
ros2/            rover_traversability: ROS 2 package for the live map on the rover (see its README)
scripts/         data/weights download, bag recording, bag reports, inference, evaluation, geometry layer, deploy to the rover
tests/           unit tests for preprocessing and labels
wayfaster/       vendored WayFASTER model, training code and configs
docs/            results summary, model card, history of experiments
results/         generated outputs (git-ignored)
```


## Reproducibility

- Dependencies are pinned in [requirements.txt](requirements.txt); the PyTorch build (CUDA or ROCm) is installed separately.
- Data is versioned on Hugging Face, with the train/val split fixed in [data/manifest.csv](data/manifest.csv). Splits are per recording, never per clip.
- The converter never overwrites outputs and fails instead of fabricating missing data, so use a new output directory per experiment.
- Fine-tuning config: [wayfaster/configs/finetune_rover_vib_cal.yaml](wayfaster/configs/finetune_rover_vib_cal.yaml); seed 42 (`SEED` in `wayfaster/wayfaster/train/train_configs.py`).


## Development

```bash
pip install pytest
pytest tests/
```

Per-bag quality reports: `python scripts/generate_bags_report.py` (output in the git-ignored `reports/`). Work happens on feature branches merged through pull requests.


## AI usage

AI tools were used for the following tasks:

- **Code generation:** AI-generated code was reviewed manually and tested before being merged.
- **Automation of the routine tasks:** AI ran and helped write scripts for deploying to the rover, checking its setup, recording and summarizing performance runs, and for Git work (commits, merge conflicts, cleanup).
- **Documentation:** AI helped draft and edit the README and other docs.
- **Theory consultations:** AI was used to explain concepts and methods relevant to the project.

## Contribution statement

| Member | Responsible for |
| --- | --- |
| Bohdan Zasymovych | Dataset gathering, ROS 2 traversability node and rover deployment |
| Mykyta Yagoda | Dataset preprocessing |
| Olena Yakovenko | Model training |

All members agree with the above distribution.



## License and citation

|  | License | Notes |
| --- | --- | --- |
| Code (this repo) | MIT — see [`LICENSE`](LICENSE) | Free to reuse, including commercially |
| Original WayFASTER repo | MIT — see [`wayfaster/LICENSE`](https://github.com/matval/wayfaster) | Free to reuse, including commercially |