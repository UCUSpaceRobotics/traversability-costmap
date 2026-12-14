# Vibration-cost fine-tune (ROADMAP step 1b) — report

Pretrained WayFASTER fine-tuned with one output: vibration cost (log band power, 0 = smooth, 1 = rough)
at a chosen speed and turn rate. Config `wayfaster/configs/finetune_rover_vib.yaml`, code at commit
`0b2dbec`, 10 epochs. A power cut stopped it after epoch 7; it resumed from `last-epoch=7.ckpt`.
**Validation recordings double as the test set and share sites with training**, so every number
here means "new drives in seen places".

- Published: https://huggingface.co/ucu-space-robotics/traversability-costmap-model (epoch 3, public)
- wandb: [epochs 0–7](https://forge.coreweave.com/wandb/yagodanr-ucu/WayFASTER/runs/8qfrku4h) (marked
  "crashed" by the power cut), [epochs 8–9](https://forge.coreweave.com/wandb/yagodanr-ucu/WayFASTER/runs/7mtbl8wx)

## 1. Training curves

![loss per epoch](loss_curves.png)

Numbers: `loss_per_epoch.csv`. Regenerate (repo root, venv with wandb):
`python results/train_e8/plot_loss_curves.py results/train_vib 'Vibration-cost fine-tune (step 1b)' wayfaster/wandb/run-20261214_010334-8qfrku4h/run-8qfrku4h.wandb wayfaster/wandb/run-20261214_140454-7mtbl8wx/run-7mtbl8wx.wandb`

- Training vibration loss falls every epoch (0.0128 → 0.0052); validation stays at 0.016–0.019 with no
  trend, lowest at epoch 2 (0.0159). The model mostly fits the training drives.
- The saved "best" checkpoint is epoch 3 (lowest total loss, 84% of which is depth). Epoch 2 was never saved.

## 2. One frame with rocks ahead (`compare_stones.png`)

![comparison](compare_stones.png)

Validation cinema recording, sample 1329: separate rocks 2–4 m ahead on smooth ground. Chosen by eye
from the 8 strongest "rough ahead, smooth under the wheels" samples (`candidates.jpg`); the top-scoring
one (1200) showed mostly gravel. `compare_frame.py 1329` from `wayfaster/` regenerates it.

| map | correlation with the measured label along the driven path |
|---|---|
| new model, 0.3 m/s | 0.21 |
| new model, 0.5 m/s | 0.28 |
| new model, 0.8 m/s | 0.48 |
| old fine-tune (E8 safe speed, epoch 5) | 0.23 |
| original WayFASTER (1 − μ) | −0.50 |

(1 = the map rises and falls with the label along the path; 0 = no relation; one frame only, so these
are examples, not scores.)

- **The new model does not single out the rocks.** Its map is smooth and nearly uniform; the rocks at
  2–4 m are not visibly higher than the ground around them.
- **It did learn speed**: the whole map gets more expensive from 0.3 to 0.8 m/s.
- The old E8 model says "safe" almost everywhere; the original WayFASTER marks the area right in front
  of the rover, which has nothing to do with this terrain.
- Step 3 (all validation frames, per terrain, against a constant guess and a geometry-only score)
  decides whether the vibration head learned anything that carries over.

## 3. Files

| file | content |
|---|---|
| `loss_curves.png`, `loss_per_epoch.csv` | per-epoch loss, both wandb runs joined |
| `compare_frame.py`, `compare_stones.png`, `compare_stones.json`, `candidates.jpg` | the frame comparison |
| `hf_model_card.md` | README.md of the Hugging Face repo |
| `train.log` | console output, including the resume |

Not in git: the checkpoints (`wayfaster/checkpoints/finetune_rover_vib/`); the published epoch-3 weights
are on Hugging Face (`wayfaster_vib_epoch3.pt`, SHA-256 254afb3a…6b11d50).
