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
- The traversability part of the validation loss barely moves after epoch 0 (0.0141 → 0.0125); the
  validation drop is almost all depth. Per label: section 3.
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

## 3. Per label: what the model actually learned

The run logged only the sum of the two labels' losses and kept only the epoch-5 weights, so
**per-label curves over epochs can't be rebuilt for this run**. `train.py` now logs `*_ch1_loss`
and `*_ch2_loss` every epoch, so the next run will have them. Here, instead, each label's error on
the validation path points is compared for the saved models and a **"know-nothing" baseline that
predicts the training-set mean of that label everywhere**. If the model can't beat that constant,
it has learned nothing about the label from the images.

![per-label losses](label_losses.png)

Numbers: `label_losses.csv`; regenerate with `plot_label_losses.py`. Error = the training loss per
point (smooth-L1), without the training bin weights, so values differ slightly from the logged loss.

| label | fine-tuned | constant baseline | pretrained | Spearman (fine-tuned) |
|---|---|---|---|---|
| ch1 safe speed (E8) | **0.026** | 0.038 (0.974) | 0.286 | 0.62 |
| ch2 μ (RHE) | 0.0078 | **0.0073** (0.841) | 0.552 | 0.32 |

Spearman = rank correlation between prediction and label (0 = no relation, 1 = same order).

- **Almost all of the drop in validation loss came from depth, not from the labels.** Validation
  loss fell 0.119 → 0.102 from epoch 0 to epoch 5. Of that 0.017, 0.015 is the depth term
  (0.1 × depth loss) and only 0.0016 is the two labels together.
- **μ (channel 2) learned nothing useful.** The fine-tuned model is slightly *worse* than predicting
  0.841 everywhere. The μ label hardly varies (sd 0.038 on validation, 0.043 on training), and the
  model mostly predicts values near the mean. Its 0.31 → 0.005 improvement over the pretrained
  model is just learning that mean.
- **Safe speed (channel 1) learned something real.** It is 32% below the constant baseline, its
  predictions rank with the label (Spearman 0.62), and it separates stones from ground (AUC 0.97,
  section 2). It is compressed: low labels (0.67) are predicted around 0.82. On the 160254 cinema
  recording the label varies (sd 0.10), but on the 135047 park recording it is 1.0 everywhere, so
  only 160254 tests channel 1.
- So the problem is μ, not the vibration label: channel 2 carries almost no signal, and it is half
  of the traversability loss.

## 4. What these validation scores mean — not generalization

- **The validation set is also the test set for now.** It is two whole recordings:
  `20261019_160254_v0p5` (UCU cinema) and `20261119_135047_v0p5` (Stryiskiy park).
- **It picked the best epoch**, so its scores are slightly optimistic by construction.
- **It comes from the same sites and days as the training recordings.** The cinema recordings drive
  past the same rubble piles, so the model has seen these exact stones in training.
- So every score above, and especially the stones AUC 0.97, describes **"new drives in seen
  places"**, not performance in a new location.
- **A recording from a new location will be the real test set later.** It must not be used for any
  choice (epoch, label, hyperparameters) before the final evaluation.

## 5. Files

| file | content |
|---|---|
| `loss_curves.png`, `loss_per_epoch.csv` | per-epoch train/validation loss (total, traversability, depth) |
| `plot_loss_curves.py` | reads the offline wandb run file and writes the two files above |
| `label_losses.png`, `label_losses.csv`, `plot_label_losses.py` | per-label error vs constant baseline (section 3) |
| `eval_finetuned/`, `eval_pretrained/` | `metrics.json`, `path_points.csv`, `examples.png` from `evaluate.py` |

**Not in git (generated, over 1 MB):**
- `train.log` (6.5 MB of progress bars): console output of the training run; the per-epoch numbers are in `loss_per_epoch.csv`, and rerunning training rewrites it.
- `eval_*/path_points.csv` (24 MB each): `python ../results/train_e8/evaluate.py configs/finetune_rover.yaml <weights> <name>` from `wayfaster/` (see the top of `evaluate.py`).
