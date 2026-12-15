# Traversability costmap — architecture changes & progress

## Where we are

Done: vibration cost conditioned on speed (Change 1), evaluation against baselines (Change 3), geometry layer with worst-wins combination (Change 2). The calibrated model (wayfaster_vib_cal_epoch2.pt on Hugging Face, ucu-space-robotics/traversability-costmap-model) is at the label's noise ceiling: error 0.0156 vs noise floor 0.014; stones-vs-ground AUC 0.915. Geometry is stronger within 2 m, the learned model further out. Validation doubles as the test set and shares sites with training.

Open: rover-body mask (needs rover length, width, camera position), side-tilt limit, hand measurement of the camera mount.

Next: new recordings: a new site as the test set, obstacles taller than 8 cm, sand, motor current, 30 s parked on flat ground per session.

How we got here: docs/history.md.

## Plan at a glance

Order: commit the current code, then Changes 1 and 3 together, then Change 2 once 1 and 3 are tested. Changes 4 and 5 come after a new recording campaign.

Status values: Not started · In progress · Testing · Done

| Step | Change | What it does | Effort | Depends on | Status |
| --- | --- | --- | --- | --- | --- |
| 0 | Commit current code | Every existing change explained and committed, so we know what the code does | hours | — | Done |
| 1 | Vibration cost conditioned on speed | Replace μ/ν with "how bumpy at speed v"; speed and turn rate become inputs | days | 0 | Done (at the label's noise ceiling) |
| 3 | Evaluation against baselines | Constant guess, geometry-only and label reported next to the model, per terrain | days | 0 | Done |
| 2 | Geometry layer + worst-wins combination | Step height, slope, roughness from ZED depth; final cost = the worse of learned and geometry | 1–3 weeks | 1, 3 | Done (open: rover-body mask, side-tilt limit) |
| 4 | Frozen pretrained image features | DINOv2-style encoder kept frozen to reduce site memorization | weeks | new data | Not started |
| 5 | Uncertainty output | Unfamiliar terrain gets a cautious cost | weeks | 4 | Not started |

WayFASTER's controller reads channel 1 as μ; switching to a vibration cost or speed limit also needs a controller change (not scheduled yet).

## Later — Changes 4 and 5

Both aim at generalizing to new places and wait for the new recording campaign.

**Label option: average across passes instead of in time.** The cinema drives pass the same places many
times (3,780 repeat pairs within 0.15 m, label checks at tag `archive/experiments`). Averaging the vibration label over passes
at the same map cell would cut its noise (pass-to-pass correlation only 0.62) without the 1 s time window that
smears a rock over 0.6–0.8 m. Needs good odometry (ZED drifts) and works only where the rover repeated its path.

**Change 4: frozen pretrained image features.** Replace the trained image encoder with features from a large pretrained network (DINOv2) kept frozen, and train only small heads. A frozen encoder describes texture in general terms ("rocky", "sandy") instead of memorizing one site's rubble piles. It is heavy for the original Jetson Nano: either upgrade to a Jetson Orin Nano or use a small distilled backbone. Sources: WVN, FLINT, Learning to Drive on Mars.

**Change 5: uncertainty output.** The model also reports how unfamiliar a place looks, and unfamiliar terrain gets a cautious cost. The ERC terrain will be new, and a confident wrong guess is worse than a cautious one. Sources: WVN (novelty detection), Learning to Drive on Mars (predicts a range, not one number).
