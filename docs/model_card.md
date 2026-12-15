---
license: mit
tags:
  - robotics
  - traversability
  - bev
  - rgb-d
datasets:
  - ucu-space-robotics/traversability-costmap
---

# Traversability costmap: vibration cost conditioned on speed (WayFASTER fine-tune)

**Files.** Use `wayfaster_vib_cal_epoch2.pt` (recommended, 2026-12-15) with `finetune_rover_vib_cal.yaml`:
the same model retrained on data with a per-session camera calibration (`camera_calibration/*.json`;
the original camera transform tilted the cinema point cloud by 20°). `wayfaster_vib_epoch3.pt`
(`finetune_rover_vib.yaml`, at git tag `archive/experiments`) is the first, uncalibrated version, kept for comparison. Both load with the code below.
Showcase frames: `showcase_calibrated.png` vs `showcase_uncalibrated.png`.

Top-down (bird's-eye-view) cost map for the UCU Space Robotics rover, from six ZED 2i RGB-D frames.
Each 10 × 10 cm cell gets a **vibration cost** (0 = smooth, 1 = rough) **at a speed and turn rate you choose**,
e.g. "how hard will the rover shake here at 0.5 m/s?".

**Status: experimental.** Validation recordings double as the test set and share sites with training,
so the scores below mean "new drives in seen places", not performance in a new location.

## What it is

- Base: [WayFASTER](https://arxiv.org/abs/2402.00683) (Gasparino et al., ICRA 2024; MIT licence),
  pretrained weights fine-tuned for 10 epochs; this file is **epoch 3** (lowest total validation loss).
- WayFASTER's two slip outputs (μ, ν) are replaced by one cost head:
  BEV features + a 3-layer MLP over Fourier features of |v| and |ω| (16 frequencies, σ = 1)
  → small per-cell MLP → sigmoid. Idea from [HDIF](https://arxiv.org/abs/2209.10788) and
  [Zhu et al. 2024](https://arxiv.org/abs/2406.08187).
- **Label** (self-supervised, from the rover's IMU): power of vertical acceleration in 1–30 Hz
  (Welch method), 1 s window centred on each pose, log-scaled so the 1st / 99th percentile of the
  training recordings map to 0 / 0.9, capped at 1 (`vibration_cost.yaml`). The label is blurred over
  about one rover length.
- Training data: 17 recordings (UCU cinema construction site, Stryiskiy park), 0.3–1.0 m/s, from
  [ucu-space-robotics/traversability-costmap](https://huggingface.co/datasets/ucu-space-robotics/traversability-costmap).
  Validation: 2 whole held-out recordings (about 7 minutes) from the same sites.

## Results vs simple baselines (validation, calibrated model, epoch 2)

Mean squared error against the measured label (lower = better; the label's own noise floor is about 0.014):

| terrain | this model | uncalibrated epoch 3 | speed only (no image) | constant guess |
|---|---|---|---|---|
| all | 0.0156 | 0.0166 | 0.029 | 0.107 |
| ground | 0.0133 | 0.0145 | 0.0120 | 0.089 |
| stones | 0.0186 | 0.0169 | 0.060 | 0.0177 |
| leaves | 0.0163 | 0.0186 | 0.036 | 0.198 |

Stones vs ground AUC (0.5 = random, 1 = perfect): 0.915 (the label itself: 0.913). Ranking within one
terrain is weak (Spearman 0.16–0.25): the model knows *which kind of place* it is, not where single rocks are.
Differences between the two versions are within the confidence ranges. Epoch 2 was chosen on the validation
recordings, which are also the test set.

## Results of the first version (validation, epoch 3)

| | value |
|---|---|
| vibration-cost loss (mean squared error) | 0.0161 (training: 0.0069) |
| depth loss | 0.816 |

The validation vibration loss stayed at 0.016–0.019 for all 10 epochs while training loss kept
falling: the model mostly fits the training drives. `compare_stones.png` shows one validation frame
with rocks 2–4 m ahead: the predicted cost rises with speed everywhere, but the rocks are not singled
out (correlation with the measured label along the driven path: 0.21 at 0.3 m/s, 0.48 at 0.8 m/s).
Training curves: `loss_curves.png`.

## Use

Code: [UCUSpaceRobotics/traversability-costmap](https://github.com/UCUSpaceRobotics/traversability-costmap),
branch `rhe-mu-only-labels`, `wayfaster/wayfaster/models/traversability_net.py`
(the model was trained at commit `0b2dbec`).

```python
import torch, yaml
from models.traversability_net import TravNet

m = yaml.safe_load(open('finetune_rover_vib_cal.yaml'))['MODEL']
net = TravNet(m['GRID_BOUNDS'], m['INPUT_SIZE'], downsample=m['DOWNSAMPLE'], image_dim=m['LATENT_DIM'],
              temporal_length=m['TIME_LENGTH'], predict_depth=m['PREDICT_DEPTH'],
              fuse_pcloud=m['FUSE_PCLOUD'], vibration_cost=True)
sd = torch.load('wayfaster_vib_cal_epoch2.pt', weights_only=True)['state_dict']
net.load_state_dict({k.removeprefix('model.'): v for k, v in sd.items()}, strict=True)
net.eval()

features, depth_logits, _ = net(color_img, pcloud, intrinsics, extrinsics)  # same inputs as WayFASTER
cost = net.cost(features, 0.5, 0.0)   # (B, 1, 100, 100) at 0.5 m/s, 0 rad/s
```

Map layout: row 0 is 8 m ahead, the last row 2 m behind; column 0 is 5 m to the left.

## Limits

- Captures rocks and bumps, not soft sand (smooth but where a rover gets stuck).
- Speeds outside 0.3–1.0 m/s were never seen.
- WayFASTER's controller reads μ/ν and cannot use this output without changes.

Training runs: [epochs 0–7](https://forge.coreweave.com/wandb/yagodanr-ucu/WayFASTER/runs/8qfrku4h)
(interrupted by a power cut), [epochs 8–9](https://forge.coreweave.com/wandb/yagodanr-ucu/WayFASTER/runs/7mtbl8wx).
