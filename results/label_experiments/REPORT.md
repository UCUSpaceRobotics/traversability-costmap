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

**Not in git (generated, over 1 MB; regenerate from this directory with the bags in `data/raw`):**
- `windows/<bag>.csv` (25 files, 20 MB; read by `analyse.py`, `e8.py analyse`, `results/train_e8/*.py`):
  `python experiments.py --jobs 4` writes the 19 bags of 10-19, 11-15 and 11-19 (5 min), and
  `python e8.py features` writes the six 10-17 bags (2 min 9 s; it also rewrites `e4/pairs_<bag>.csv`).
  About 7 min in total. Checked 2026-12-14: `python experiments.py --bag 20261119_142319_v1p0` rewrote
  that bag's file byte-identical.
- `contact_sheets/<bag>.jpg`: `python contact_sheets.py` (`analyse.py` draws them into the timelines only if they exist).
- `plots/speed.csv`, `plots/trajectory_E1d.csv`: `python analyse.py` (needs `windows/`).
- `video_E1d_E5b.mp4`: `python video.py 2026-11-15_stryiskiy-park 20261115_125625_v1p0 85 E1d E5b`.

Runtimes: 5 min (E1–E6), 1 min 39 s (E4), about 1 min (analysis). Plot 6 (vs `mu_true`) was skipped because there is no `ground_truth.csv`.

**Implementation choices not spelled out in PLAN.md (I):**
- A per-bag median needs ≥ 25 windows, and a Spearman ρ needs ≥ 50 windows per terrain.
- E4 uses only straight moving frame pairs, because PnP measures camera translation.
- E6's "steady" test is (max − min of commanded v) / 3 s < 0.05 m/s².
- E5b's roll/pitch rate is high-passed at 0.1 Hz to remove gyro bias.

## 6. E8 — Max safe speed from vibration (PLAN.md §6, pre-registered)

**Verdict: MISS.** Check 3 (held-out 2026-10-17) fails on speed independence by a small margin: |Spearman| 0.33 against a limit of 0.30. Stones vs ground separation does hold on held-out data (AUC 0.91). Nothing was retuned after seeing 10-17.

Setup:
- Script `e8.py`; plots and CSVs in `e8/`, numbers in `e8/results.json`.
- Commits: pre-registration `8548412`, results committed with this section.
- 10-17 annotation: 29 segments, ground 762 s, stones 286 s.

### Fit (training bags only: 19 bags, 22,650 windows with v > 0.2 m/s)

| Quantity | Value |
|---|---|
| Feature | E5a: vertical acceleration RMS, > 2 Hz, 3 s windows |
| α (pooled, one intercept per terrain) | **1.71**, 95% bag-bootstrap CI [1.19, 1.94] (M) |
| a_lim (asphalt k, 95th percentile) | 7.60 m/s² at 1 m/s (M) |
| Windows saturated at label 1 | asphalt 95%, grass 99.6%, leaves 92%, ground 83%, stones 6.5% (M) |

The label is close to binary: about 1.0 on everything except stones, where it is about 0.75–0.9. With stones median k ≈ 11, v_max = (7.6 / 11)^(1/1.71) ≈ 0.81 m/s (M, `e8/timeline_*.png`). How far the label ranges depends entirely on the a_lim placeholder.

### Checks

| # | Check | 10-19 (dev) | 10-17 (held-out) |
|---|---|---|---|
| 1 | \|Spearman(k, v)\| < 0.3 per terrain | ground −0.17, stones −0.28: **PASS** | ground **−0.33**, stones −0.22: **MISS** |
| 2 | AUC P(k_stones > k_ground) ≥ 0.70, CI lower bound > 0.55 | 0.94 [0.89, 0.96], LOBO 0.93–0.94, bags 5 stones / 8 ground: **PASS** | 0.91 [0.87, 0.94], LOBO 0.90–0.93, bags 5 / 6: **PASS** |
| 3 | Checks 1 and 2 on 10-17 | — | **MISS** (check 1) |

What the numbers show:
- **Separation holds on unseen data (M).** The post-hoc stones signal replicates on a session never used for fitting, at nearly the same strength (0.94 dev vs 0.91 held-out).
- **Speed dependence is within a bag, not across bags (M).** Per-bag median k is almost flat across commanded speed (`e8/k_vs_v.csv`):
  - ground: 5.4 / 5.4 / 5.9 at 0.3 / 0.5 / 0.8 m/s;
  - stones: 10.1–11.3.
- **Why the miss, likely (I).** Windows where the rover slows down inside a bag get a higher k: the rover slows *because* it hits bumps, and the dips appear in the timelines. This would make the negative ρ a cause-and-effect artefact of the window-level check, not a wrong α. It was not tested, and the threshold is window-level as registered, so it stays a miss.
- **ZED bias does not drive the separation (M, amendment).**
  - ZED/PnP is 0.88–0.93 on all 12 cinema bags, and every stones bag also contains ground under the same ratio.
  - Within each bag, stones k is about 2× ground k.
  - Spearman(ratio, median k): ground −0.02, stones −0.16 (`e8/zed_bias_vs_k.png`).

### Outputs (`e8/`, PNG + CSV each)

- `alpha_fit`: log vib vs log v per terrain, with fitted lines and the α CI
- `k_vs_v`: per terrain and session, boxes at the commanded speed
- `auc`: CI, LOBO and per-bag median k for dev and held-out
- `zed_bias_vs_k`
- `timeline_20261019_171040_v0p5`, `timeline_20261017_164442_v0p5`

### Consequence

Per the plan, the label is **not adopted** and no pipeline changes are made. If you want to retest, that needs a new pre-registration before any run. The options are yours:
- (a) speed independence checked on per-bag medians instead of windows;
- (b) windows where the rover is slowing down excluded.

Either would be a new check, not a rescue of this one.

## 7. Vibration cost labels: HDIF band power vs Zhu VaR (ROADMAP step 1a)

Script `vib_labels.py`, label functions `preprocessing/src/labels/vibration_cost.py` (each paper
choice cited there), tests `tests/test_vibration_cost.py`. Output `vib_labels/`.

- **Labels.** HDIF: power of vertical acceleration in 1–30 Hz (Welch), last 1 s, divided by the 99th
  percentile of the training bags and clipped to [0, 1]. Zhu: each sample's deviation from the
  steady-motion mean, as a half-normal tail probability (risk level), averaged over the window;
  reported as 1 − risk level so both are costs (0 = smooth). Zhu over 1 s and over 5 IMU samples (50 ms).
- **Data.** 25 bags (training + annotated); 35,859 annotated windows of 1 s while moving (> 0.2 m/s),
  one every 0.1 s. Normalisation statistics from training bags only.
- **Rule (fixed before computing).** Higher stones-vs-ground AUC on pooled cinema 10-19 + 10-17
  wins; if the two differ by < 0.03, less saturation (share of values ≤ 0.01 or ≥ 0.99) wins.

| label | AUC cinema pooled [95% CI] | AUC 0.5 m/s bags only [CI] | saturated |
|---|---|---|---|
| HDIF band power, 1 s | 0.72 [0.52, 0.90] | 0.90 [0.86, 0.94] | 9.6% |
| **Zhu VaR, 1 s (winner)** | 0.71 [0.50, 0.91] | 0.92 [0.87, 0.96] | 0.0% |
| Zhu VaR, 5 samples | 0.66 [0.50, 0.80] | 0.75 [0.72, 0.78] | 0.05% |

AUC = chance a random stones window has a higher cost than a random ground window (0.5 = random,
1 = perfect); CI from resampling whole bags. The 0.5 m/s column is not part of the rule.

- **Winner: Zhu VaR, 1 s, by the saturation tie-break** (AUCs 0.717 vs 0.715).
- **The pooled AUC is low for both because of speed, not terrain.** Within each bag stones band
  power is 2–4× ground, but ground at 0.8 m/s (7.9 (m/s²)²) shakes more than stones at
  0.5 m/s (3.3–5.5). At one speed both labels separate stones well (0.90 / 0.92).
  Speed as a model input (step 1b) is meant to absorb exactly this.
- **Zhu's 0% saturation is partly by construction**: averaging tail probabilities squeezes the cost
  into about 0.06–0.84; typical terrain sits near 0.5 (asphalt median 0.56), not 0.
- **5-sample window is worse** (0.75 vs 0.92 at 0.5 m/s): 50 ms holds too few samples at 100 Hz.
  Zhu do not state their IMU rate, so their "five frames" may span more time.
- Steady-motion fit: mean 9.81 m/s², SD 2.62 m/s² (481k samples, moving > 0.2 m/s and speed change
  < 0.1 m/s within the window, training bags).
- Asphalt (park, 0.82 m/s median) and part of leaves score higher than stones (0.40 m/s) for both
  labels: again speed.

### Update: centred window and the trained label (step 1b)

- **Window centred on the pose** (±0.5 s, as E8) instead of HDIF's trailing second, so a label
  describes where the rover is, not the 0.3–1 m it drove before. Re-run with the centred window:
  every AUC moved by ≤ 0.001, saturation unchanged, Spearman between the two labels still 0.983
  (asphalt 0.861). Terrain segments last tens of seconds, so a 0.5 s shift only touches their edges.
  The percentile constants did not change (same set of windows, only their timestamps move).
- **Labels are still blurred over about one rover length.** A 1 s window at 0.3–1 m/s covers
  0.3–1 m of ground, and the IMU in the ZED feels all four wheels: the shaking at a pose comes from
  wheels up to roughly a rover length ahead of or behind the pose point. A single stone shows up as
  cost along about a metre of path, not in the one 10 cm cell it lies in.
- **Trained label** (Spearman 0.983 ≥ 0.9, so band power only): log band power, 1st percentile of the
  training recordings → 0, 99th → 0.9, capped at 1 (`log_cost`). The constants are fixed in
  `config/vibration_cost.yaml` (1st percentile 0.152, 99th 30.8 (m/s²)², from 17 training
  recordings, 49,516 windows while moving) and are reused for all future data.

### Update: which driving becomes training data (step 1b, revised 2026-12-14)

- **Clips no longer come from RHE.** `convert --vib-label` cuts a recording only where `/rover/odom` is
  faulty: a gap over 0.2 s, a timestamp fault, a speed or turn-rate spike (over 2 m/s or 1.5 rad/s), or a
  pose jump (pose step more than 5 cm or 0.1 rad away from what the measured velocity predicts). μ/ν
  validity no longer plays any role. A clip still needs 15 s of clean odometry after its last image (the
  model's 15 s future path).
- **Slow stretches stay inside clips; their labels are masked instead of cut.** The label is NaN (no
  loss) where the pose's speed is ≤ 0.2 m/s (`min_speed_mps` in `config/vibration_cost.yaml`) or
  its 1 s window has an IMU gap. Cutting at every stop would throw away the images and the path
  around it. A training sample whose whole path has no labelled point is skipped
  (`Dataset.keep`).
- **Measured on the 19 train + val recordings (5,626 s of driving):** clips 3,318 s with RHE, 4,195 s now
  (75% of the recording time); time that can start a sample (clip minus the 15 s future) 2,376 s → 3,174 s
  (+34%). 3,930 s of the new clips carry a label. 20261119_142319 went from 0 to 48 s of clips.
  Skipped samples (no labelled path point): 318 of 31,779 (1.0%; sample starts approximated every 0.1 s).
- **Still lost:** the five 1.0 m/s park recordings keep only 22–44% of their time: they hold 286 of the
  450 pose jumps and 70 of the 75 speed spikes counted over all 19 recordings. The cinema recordings
  keep 68–100%.

Not in git: `vib_labels/distributions.csv` (3 MB, one row per window); `python vib_labels.py` from
this folder rewrites it (~1 min, needs `data/raw`).
