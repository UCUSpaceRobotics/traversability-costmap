# Label experiments — report (Phase 2)

**Verdict: no label variant separates flat (ground, asphalt) from vegetation (leaves, grass).** All 11 pre-registered variants miss the global rule, both overall and park-only. This is a negative result, reported as is: no variant or threshold was changed after seeing results.

Context:
- Thresholds, plots and amendments are as fixed in `PLAN.md` before the runs.
- Pipeline state is commit `d980c17` (branch `rhe-mu-only-labels`). The experiment code in this directory is uncommitted.
- (M) marks a measured value, (I) an inference.
- Full detail with plots is in `report.html`.

## 1. Variant table

| Variant | What it is | AUC overall [95% bag-CI] | AUC park-only [CI] | Repeatability: sep ratio all / park (need ≥ 2) | max \|ρ speed\| (need < 0.3) | Yield: valid s / clip≥15 s s per bag (median) | Model change needed |
|---|---|---|---|---|---|---|---|
| E1a | RHE μ, cmd → ZED | 0.50 [0.34, 0.62] | 0.44 [0.28, 0.60] | 0.02 / 0.11 | 0.79 | 206 / 190 | none |
| E1a_lag | E1a + per-bag lag | 0.50 [0.32, 0.62] | 0.44 [0.28, 0.60] | 0.02 / 0.10 | 0.81 | 205 / 190 | none |
| E1b | RHE μ, wheel twist → ZED | 0.54 [0.38, 0.67] | 0.42 [0.27, 0.57] | 0.04 / 0.15 | 0.64 | 212 / 190 | none |
| E1c | d_ZED / d_wheel | 0.55 [0.38, 0.70] | 0.38 [0.21, 0.57] | 0.01 / 0.23 | 0.63 | 261 / 215 | none |
| E1d | RHE μ, cmd → fused `/rover/odom` | 0.50 [0.42, 0.56] | 0.50 [0.37, 0.60] | 0.03 / 0.01 | 0.29 | 226 / 134 | none |
| E1a_lag_nu | RHE ν, turning windows | 0.52 [0.48, 0.55] | 0.47 [0.43, 0.53] | 0.00 / 0.04 | 0.17 | 161 / 91 | none |
| E1b_nu | RHE ν wheel → ZED, turning | 0.59 [0.52, 0.68] | 0.45 [0.36, 0.54] | 0.18 / 0.15 | 0.28 | 212 / 190 | none |
| E5a | IMU vertical vibration, speed-normalized | 0.41 [0.22, 0.58] | 0.39 [0.20, 0.54] | 0.12 / 0.16 | 0.40 | 283 / 283 | yes, as channel 2 (*) |
| E5b | IMU roll/pitch rate, speed-normalized | 0.54 [0.34, 0.71] | 0.58 [0.32, 0.75] | 0.14 / 0.17 | 0.34 | 283 / 283 | yes, as channel 2 (*) |
| E6 | speed tracking 1 − (v_cmd − v_wheel)/v_cmd | 0.33 [0.23, 0.44] | 0.54 [0.42, 0.61] | 0.40 / 0.05 | 0.28 | 279 / 279 | yes, as channel 2 (*) |
| E6b | wheel-speed spread, straight | 0.36 [0.26, 0.45] | 0.44 [0.33, 0.53] | 0.17 / 0.11 | 0.33 | 130 / 69 | yes, as channel 2 (*) |

How to read the table:
- **Bags per AUC group.** Overall is 14 flat vs 8 vegetation bags; park-only is 6 vs 8. Leave-one-bag-out ranges stay within ±0.08 of each point estimate (`summary.csv`, `plots/auc_*.png`).
- **AUC direction.** AUC < 0.5 means flat scores *lower* than vegetation. No sign was flipped.
- **(\*) Model change.** WayFASTER needs no architecture change for any of these, because every label is two [0,1] channels with NaN masking already in the dataloader. But putting a non-kinematic label in channel 2 changes what the MPC's ν means in Eq. 3, so the controller would need a change. Adding it as a 3rd channel instead changes the model's output count and loss config.

## 2. Per-experiment verdicts (all MISS)

- **E1: μ reference.** E1b and E1c do not beat E1a (best: E1c overall 0.55, +0.05). Park-only, every μ variant is ≤ 0.50 (M).
  - Per-terrain medians sit within 0.79–0.88 for all μ variants. For ZED-based μ, the spread between bags of the same terrain (0.21) is 5–20× the flat–vegetation gap (0.01–0.04) (M).
  - ZED-based μ rises with speed inside each terrain, ρ = +0.41 to +0.81 (M). A model trained on E1a/E1b/E1c would learn driving speed, not terrain (I).
- **E2: lag compensation.** The cmd → ZED lag is 0.02–0.24 s (M). Compensating it lowers rms_xy by 0.2% and noise by 2.8%, against the ≥ 20% needed. AUC is unchanged. Wheel → ZED lag is 0–0.04 s, so the control (E1b vs E1b_lag) behaved as expected.
- **E3: μ-only validity and shorter futures.**
  - μ-only at 15 s gives 4048 s of clips; joint μ+ν at 30 s gives 1608 s. That is 2.5×, short of the 3× threshold (M).
  - The median-μ shift is 0.004, under the 0.02 limit (M).
  - These yields are upper bounds, because runs were measured on 0.2 s windows (I).
  - ν on turning windows fails the global rule (park-only AUC 0.45–0.47).
- **E4: ZED scale.**
  - **Artefact test inconclusive.** The validation check failed: PnP / wheel on slip-free cinema ground is 0.953, outside the 3% tolerance, so no scale correction was applied.
  - **Terrain-dependent scale not found.** Vegetation − flat ZED/PnP = −1.4%, CI [−8.7, +5.7]%, on 4 flat vs 2 vegetation bags (M).
  - PnP / wheel is 0.94–0.96 on **every** terrain, so no extra wheel slip on leaves or grass is visible at ≤ 1 m/s (M). Either the wheel radius is about 5% high or the depth scale about 5% low (I).
- **E5: IMU vibration and rocking.** Vegetation vibrates *less* than flat (E5a AUC 0.41), as the plan's risk note anticipated. E5b rocking is 0.54 overall / 0.58 park-only. Both fail.
- **E6: speed tracking.** E6's overall 0.33 is a session effect: cinema tracking error is higher than in the park (I). Park-only it is 0.54. Fail.

**Post-hoc, not pre-registered, descriptive only.** The annotation added stones and debris to the cinema bags, which made one extra comparison possible: cinema ground vs stones, 8 vs 5 bags, one session.
- E5b rocking: AUC **0.95** [0.91, 0.98], LOBO 0.94–0.96.
- E5a vibration: 0.91 [0.86, 0.96].
- Every μ variant: 0.52–0.65.

This is the only strong terrain signal found. It is roughness, not slip. Because it was chosen after seeing the data, it is a hypothesis for the next test, not a result.

## 3. Recommended label set and main risk

**Recommended now:**
- **Channel 1, μ:** RHE μ from cmd → `/rover/odom`, i.e. E1d, which is what the pipeline at `d980c17` already uses. It is the only μ variant inside the speed-confound limit (|ρ| 0.29).
- **Channel 2, ν:** keep as is. It is NaN on straight windows (μ-only validity, already in `d980c17`) and masked in the loss.
- **Not to adopt:** ZED-based μ (E1a/E1b/E1c), despite the previous report recommending ZED for labels. It fails on speed confound (ρ up to 0.81), which outweighs its better scale (I).

**Main risk:** neither channel carries terrain information for these terrains (E1d is 0.85 ± 0.01 on every terrain). WayFASTER will learn a nearly constant traversability over ground, asphalt, leaves and grass. That may be physically right for this rover at ≤ 1 m/s (E4 shows no extra slip on vegetation) (I). But it means the costmap will not distinguish these terrains.

**Next candidate (needs a pre-registered held-out test before use):** E5b rocking as a roughness channel, targeting stones and debris. A ready test set exists: the 2026-10-17 cinema bags (`ground;stones`, currently `exclude`) need only annotation.

## 4. Pipeline changes needed

- **To adopt the recommended set now: none.**
  - `preprocess_wayfaster.py --rhe` already uses `/rover/odom`, μ-only validity, the per-bag lag, a 15 s future and the 2 m/s cap (`d980c17`).
  - The lag is harmless but adds nothing (E2).
  - The fused source's own issues from the previous report, stamp lag and pose jumps, still apply.
- **To adopt E5b later, if it passes the held-out test:**
  1. A label generator in `preprocessing/src/labels/`:
     - world-frame horizontal gyro from `/rover/zed2i/imu/data`, 0.1 Hz high-pass, 3 s RMS;
     - log-log speed normalization and the empirical CDF, both fitted on **training bags only** and saved as parameters;
     - output written as a label column.
  2. A decision on the channel: replace ν, which needs an MPC Eq. 3 change, or add a 3rd channel, which needs a WayFASTER output/loss config change.
  3. Fix its speed confound (|ρ| 0.34 > 0.3) before it can pass.
- **Calibration check, independent of labels:** wheel radius vs RGB-D distance (PnP / wheel 0.953 everywhere, E4).

## 5. Files

Scripts:
- `experiments.py`: per-window E1/E2/E5/E6 → `windows/<bag>.csv`, `lags.csv`
- `analyse.py`: terrain, metrics, plots → `summary.csv`, `e3.csv`, `metrics.json`, `plots/`
- `e4_scale.py` → `e4/`, `e4_scale.csv`, `e4_summary.json`
- `video.py` → `video_E1d_E5b.mp4` (asphalt → leaves, 20261115_125625, t = 85–115 s)
- `report.py` → `report.html`

Runtimes: 5 min (E1–E6), 1 min 39 s (E4), about 1 min (analysis). Plot 6 (vs `mu_true`) was skipped because there is no `ground_truth.csv`.

**Implementation choices not spelled out in PLAN.md (I):**
- A per-bag median needs ≥ 25 windows, and a Spearman ρ needs ≥ 50 windows per terrain.
- E4 uses only straight moving frame pairs, because PnP measures camera translation.
- E6's "steady" test is (max − min of commanded v) / 3 s < 0.05 m/s².
- E5b's roll/pitch rate is high-passed at 0.1 Hz to remove gyro bias.
