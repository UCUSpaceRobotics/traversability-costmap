# rover_e8 fine-tune — report (EXPLORATORY label)

Pretrained WayFASTER fine-tuned on the rover data with the exploratory labels:
channel 1 = E8 safe speed from vibration, channel 2 = RHE μ (friction estimate).
Config `wayfaster/configs/finetune_rover.yaml` (10 epochs, LR 3e-5, HORIZON 150 × DT 0.1 = 15 s).
Offline wandb run: `wayfaster/wandb/offline-run-20261203_223857-uycg6y0n`.

## 1. Training curves

![loss per epoch](loss_curves.png)

Numbers: `loss_per_epoch.csv`; regenerate with `plot_loss_curves.py` (needs the venv with wandb).

- Training loss falls every epoch (0.109 → 0.049).
- Validation loss drops to epoch 2 (0.119 → 0.103), is flat to epoch 5 (best, 0.102), then rises
  slightly (0.106 at epoch 9): mild overfitting after epoch 5.
- The traversability part of the validation loss barely moves after epoch 0 (0.0141 → 0.0125).
- Kept checkpoint: `checkpoints/finetune_rover_e8/checkpoint_epoch=5-valid_loss=0.1020.ckpt`.
  `last.ckpt` in that folder is the same epoch-5 file, not epoch 9: Lightning only rewrote it when a
  new best was saved. Epoch-9 weights were never saved. Fixed in `train.py` for later runs (best
  epoch + latest epoch, `last-{epoch}.ckpt`, overwritten every epoch).

## 2. Validation results (`eval_finetuned/`, `eval_pretrained/`)

1,724 samples from the validation recordings. Lower loss is better.

| | fine-tuned (epoch 5) | pretrained |
|---|---|---|
| validation loss (as in training) | 0.102 | 0.494 |
| safe-speed loss (channel 1) | 0.020 | 0.157 |
| μ loss (channel 2) | 0.005 | 0.308 |
| depth loss | 0.90 | 2.61 |
| stones-vs-ground AUC on 160254 | **0.97** (95% CI 0.95–0.99) | 0.62 (0.51–0.73) |

AUC = chance that a random ground path point gets a higher predicted safe speed than a random stones
point (0.5 = random, 1 = perfect separation); CI from a block bootstrap (~10 s blocks).
The label itself reaches AUC 0.93 on the same points. Mean predicted safe speed: stones 0.85,
ground 0.98 (label: 0.82, 0.99).

The pretrained model was trained on a different label definition, so part of its higher loss is that
mismatch, not poor perception.

## 3. What these validation scores mean — not generalization

- **The validation set is also the test set for now.** It is two whole recordings:
  `20261019_160254_v0p5` (UCU cinema) and `20261119_135047_v0p5` (Stryiskiy park).
- **It picked the best epoch**, so its scores are slightly optimistic by construction.
- **It comes from the same sites and days as the training recordings.** The cinema recordings drive
  past the same rubble piles, so the model has seen these exact stones in training.
- So every score above, and especially the stones AUC 0.97, describes **"new drives in seen
  places"**, not performance in a new location.
- **A recording from a new location will be the real test set later.** It must not be used for any
  choice (epoch, label, hyperparameters) before the final evaluation.

## 4. Files

| file | content |
|---|---|
| `loss_curves.png`, `loss_per_epoch.csv` | per-epoch train/validation loss (total, traversability, depth) |
| `plot_loss_curves.py` | reads the offline wandb run file and writes the two files above |
| `eval_finetuned/`, `eval_pretrained/` | `metrics.json`, `path_points.csv`, `examples.png` from `evaluate.py` |
| `train.log` | training console output |
