# Label experiments — plan (Phase 1, awaiting approval)

Goal: find a μ/ν-style label that measurably separates terrains. Thresholds and plots are fixed here **before** any run. Misses will be reported as misses, and no variant will be tuned after seeing its results.

## 0. Signals actually in the bags (M, checked on 3 bags: cinema 10-19, park 11-15, park 11-19)

| Signal | Status | Use |
|---|---|---|
| `/rover/cmd_vel` v, ω | present; some park bags hold a constant v (1–3 unique values) | μ reference A |
| `/rover/wheels/odom`, `joint_states` wheel velocity (4 wheels, ~10.2 rad/s at 0.8 m/s) | present | μ reference B, tracking error |
| `joint_states` steering (mount) angles | present (p95 6–20°) | turn detection only |
| `joint_states` **effort** | **all zero/NaN** | wheel-effort label **dropped** |
| `joint_states` rocker angles | **constant 0** | suspension label **dropped** |
| `/rover/zed2i/odom` | present; wheel-free; scale −2…−10% vs RGB-D PnP | motion measurement |
| `/rover/zed2i/imu/data` acceleration, gyro, orientation, 100 Hz | present | vibration / rocking labels |
| `/rover/odom` (fused) | ~25% wheel velocity content | baseline only |
| `results/label_experiments/ground_truth.csv` | **absent** | MAE/Spearman vs μ_true and plot 6 skipped unless it appears |

## 1. Common setup

- **Data.** The 19 downloaded train/val bags in `data/manifest.csv` (8 cinema 10-19, 3+2 park 11-15, 6 park 11-19). Telemetry comes through `../preprocessing_validation/load_sources.py`; RHE fits use the unchanged `rhe_pipeline` functions (`produce_samples`, `estimate_rows`, `continuous_label_segments`).
- **Unit of labeling.** A 3 s window ending every 0.2 s (`estimate_rows(stride=4)` at 20 Hz). One CSV row per window and variant: `results/label_experiments/windows/<bag>.csv`.
- **Terrain.** Phase 2 starts by generating a contact sheet per bag (thumbnail every 2 s, timestamped). I then **stop and ask you** to fill `terrain_segments.csv` (`bag,t_start,t_end,terrain`).
  - A window's terrain is taken from your segments only if one segment covers ≥80% of the window; otherwise the window is excluded from terrain metrics.
  - Groups: **flat** = ground, asphalt; **vegetation** = leaves, grass. Other tags (e.g. stones) are reported but stay out of the AUC.
- **Orientation.** Every label is oriented so that higher = more traversable, in [0,1].
- **Pipeline state.** Last session's uncommitted pipeline changes are in the working tree: per-bag command delay, μ-only validity, 15 s future, 2 m/s cap. The experiments reproduce both the old and the new behaviour explicitly (columns `mu_valid`/`nu_valid`, commands shifted in the experiment script), so no pipeline code is touched.

### Metrics (per label variant)

| Metric | Definition |
|---|---|
| **AUC** | P(label_flat > label_veg) over windows, with a 95% CI bootstrapped over bags (2,000 resamples of bags within each group). |
| **Repeatability** | Range of per-bag medians within each terrain; plus a separation ratio = \|median_flat − median_veg\| / max within-terrain range of bag medians. |
| **Speed confound** | Spearman(label, measured ZED speed) within each terrain. |
| **Noise** | Std of the label inside annotated constant-terrain segments ≥10 s long. |
| **Yield** | Seconds of valid labels per bag, and seconds of exportable clips under the 15 s future rule. |
| **WayFASTER fit** | Does the label fit 2 channels in [0,1] unchanged? Does it change what the MPC's μ/ν mean (Eq. 3)? |

**Global success rule for "separates terrains"** (fixed now): AUC ≥ 0.70, CI lower bound > 0.55, separation ratio ≥ 2, and \|Spearman with speed\| < 0.3 in each terrain.

### Repeatability limitation (I)

Ground windows come from cinema 10-19 (plus annotated ground in park 11-15), asphalt only from 11-19, and vegetation from both 11-15 and 11-19. So session and terrain are partly confounded. Cross-session agreement is testable only for vegetation, and for ground (cinema vs park).

## 2. Experiments

### E1 — μ reference: commanded vs wheel-encoder speed, each vs ZED

- **Hypothesis.** The commanded reference mixes controller behaviour (ramps, clamp, constant-command bags) with slip. Wheel-encoder speed isolates longitudinal slip (ZED/wheel ≈ 1 − slip), so it separates terrains better.
- **Variants.**
  - E1a: RHE(cmd → ZED), the current method.
  - E1b: RHE(wheel twist used as the "command" → ZED).
  - E1c: plain ratio d_ZED / d_wheel per window (straight and turning).
  - E1d: RHE(cmd → fused), the baseline as in the previous report.
- **Data.** All 19 bags.
- **Threshold.** E1b or E1c meets the global rule and beats E1a's AUC by ≥ 0.10.
- **Plots.** 3 (violins), 4 (AUC), 5 (label vs speed), 7 (E1a vs best).
- **Runtime.** ~4 min (4 variants × 19 bags, 6 processes).

### E2 — Command-lag compensation

- **Hypothesis.** Shifting commands by the per-bag cross-correlation lag (measured 0.02–0.52 s) reduces fit residuals and window noise. It removes the low-μ bias at speed changes, but adds little terrain separation.
- **Variants.** E1a without lag vs with per-bag lag (and E1b, whose wheel reference has ~0 lag, as a control).
- **Data.** All 19 bags.
- **Threshold.** Median `rms_xy_m` and noise std both drop by ≥ 20%. AUC change is reported, with no threshold.
- **Plots.** 7 (before/after: residuals, noise, μ around speed steps), 1 (timelines).
- **Runtime.** ~2 min.

### E3 — Decoupled μ/ν validity and shorter future horizons

- **Hypothesis.** Requiring both μ and ν, plus 30 s continuity, is what kills yield. μ-only validity with a 10–15 s future gives ≥ 3× the clip seconds without shifting μ values.
- **Variants.** {joint, μ-only} × future {30, 15, 10} s, for the best μ variant from E1 and for E1a.
- **Data.** All 19 bags.
- **Threshold.** μ-only at 15 s gives ≥ 3× the clip seconds of joint at 30 s, and the median μ shifts by < 0.02. ν is reported only on turning windows: its AUC under the global rule.
- **Plots.** 7 (yield bars per bag, before/after), 3 (ν violins on turns).
- **Runtime.** <1 min (reuses E1 window CSVs).

### E4 — ZED scale effects

- **Hypothesis.** ZED's distance under-read depends on terrain (≈ −2% ground, ≈ −10% vegetation from the 40 s samples). That alone can make ZED-based μ look terrain-dependent.
- **Method.** Frame-to-frame RGB-D PnP (`../preprocessing_validation/rgbd_scale_check.py` logic, decoding images in memory rather than converting) over full single-terrain stretches. Compute per-bag scale = d_ZED / d_PnP, then recompute E1b/E1c with ZED scale-corrected.
- **Data.** 6 bags: 2 ground (cinema 152249, 170619), 2 asphalt (135544, 142319), 2 vegetation (140803, 134414).
- **Threshold.**
  - Terrain-dependent scale: the vegetation–flat scale difference is ≥ 5% with a bag-bootstrap CI excluding 0.
  - Artefact test: if scale-correcting lowers E1's best AUC by ≥ 0.10, that μ separation is called an artefact.
- **Plots.** 4 (AUC before/after correction), 7 (scale per bag with CI), 2 (ZED trajectory coloured by label).
- **Runtime.** ~15 min (≈2.5 min per bag). Above that I'll stop and ask.

### E5 — IMU vibration normalized by speed

- **Hypothesis.** Rough or soft terrain produces more body vibration per unit speed. A speed-normalized vibration label separates flat from vegetation with no ZED scale or command dependence.
- **Method.** Per window:
  - E5a vib: RMS of the gravity-axis acceleration (accelerometer rotated by the IMU orientation), high-passed at 2 Hz. Remove speed dependence with one fit over **all** bags, log vib = a + b·log v, and take the residual r.
  - E5a label = 1 − F(r), where F is the empirical CDF of r over all bags. This is a fixed rank mapping into [0,1], not tuned per terrain.
  - E5b: roll/pitch-rate RMS (rocking), same normalization.
- **Data.** All 19 bags; windows with v > 0.2 m/s only.
- **Threshold.** Global rule.
- **Plots.** 1 (vibration track on the timeline), 3, 4, 5.
- **Runtime.** ~2 min.
- **Risk (I).** Leaves on soft ground may vibrate *less* than asphalt, giving AUC < 0.5. If so it will be reported as is.

### E6 — Speed-tracking error

- **Hypothesis.** On soft vegetation the motors lag the command under load. Tracking error e = (v_cmd − v_wheel) / v_cmd, measured on lag-compensated steady-command stretches (\|dv_cmd/dt\| < 0.05 m/s² over the window), is higher on vegetation.
- **Labels.** E6 = 1 − clip(e, 0, 1). E6b: spread across the 4 wheel speeds (std / mean), straight windows only.
- **Data.** All 19 bags. Constant-command bags are fine here, since they are steady by construction.
- **Threshold.** Global rule.
- **Plots.** 3, 4, 5.
- **Runtime.** ~1 min.

### E7 — Recommended 2-channel set (synthesis, no new fitting)

- **Method.** From E1–E6 pick the best μ-type channel and the best second channel: ν on turns if it passes, otherwise a vibration/tracking label. State WayFASTER impact:
  - two [0,1] channels need **no architecture change**;
  - replacing ν with a non-kinematic label **changes the MPC's meaning** of channel 2 (Eq. 3) and must be flagged;
  - NaN masking already exists in the dataloader (last session).
- **Threshold.** None; this is a decision summary.
- **Video.** One 30 s MP4 (H.264, `-preset veryfast`) of RGB with the best label overlaid, from a bag crossing flat → vegetation if your annotation shows one.
- **Runtime.** ~2 min.

## 3. Outputs

`results/label_experiments/`:

| File | Content |
|---|---|
| `contact_sheets/<bag>.jpg` | Thumbnails every 2 s, timestamped, for your annotation |
| `windows/<bag>.csv` | All variants per window |
| `summary.csv` | Variant × metrics |
| `plots/` | Plots 1–5 and 7, PNG plus the CSV behind each (6 only if ground truth appears) |
| `video_<variant>.mp4` | The 30 s overlay video |
| `report.html` | One section per experiment: hypothesis, threshold, plots, verdict |
| `REPORT.md` | Variant table (AUC, repeatability, yield, model change), recommended set and its main risk, pipeline changes |

Console output: one summary line per bag; large outputs are opened only if a check fails.

## 4. Execution order and total runtime

1. Contact sheets (~2 min), then **STOP** for `terrain_segments.csv`.
2. E1, E2, E3, E5, E6 (~10 min).
3. E4 (~15 min).
4. E7, plots, video, report (~5 min).

Total ≈ 30 min, in separate runs each < 20 min.

## 5. Amendments (approved 2026-12-02, before any run)

1. **Park-only AUC.** Every variant gets a park-only AUC: park asphalt + park ground vs park vegetation, with its own bag-bootstrap CI, reported next to the overall AUC. A variant passes the global rule only if it passes it **both** overall and park-only. Cinema vs park alone does not count as terrain evidence.
2. **E4 validation first.** Before E4, compare PnP distance with wheel distance on cinema-ground straight stretches (\|ω_cmd\| < 0.05, v > 0.2 m/s; slip ≈ 0). If \|PnP/wheel − 1\| > 3%, E4's artefact test is marked **inconclusive** and the scale correction is not applied.
3. **AUC reporting.** Every AUC plot shows per-bag medians as dots next to the bag-bootstrap CI, reports leave-one-bag-out AUC (min–max), and states n_bags per group.
4. **Terrain source.**
   - The single-tag bags take their terrain from the manifest, with no annotation needed: 135839, 140803 (leaves); 135544, 142319, 144212 (asphalt); 152249, 170619 (ground).
   - Only the mixed-tag bags get contact sheets and annotation.
   - `terrain_segments.csv` times are seconds since the bag's first RGB frame, as printed on the contact sheets.

## 6. E8 — Max safe speed from vibration (pre-registered 2026-12-03, before any E8 run)

**Idea.** Per 3 s window, vib = k · v^α, where k is the terrain roughness. Then v_max = (a_lim / k)^(1/α), and the label is clip(v_max / 1.0 m/s, 0, 1).
- WayFASTER channel 1 = this label; channel 2 = μ (the unchanged pipeline RHE μ).
- (I) The MPC reads channel 1 as μ in Eq. 3, so the swap changes what the controller does. Adopting it needs a controller change, not an architecture change.

**Code base.** `experiments.py`/`analyse.py` at commit `c4915e8`, reused as they are. The E8 script only adds the k, α and a_lim steps, plus a reader for bags without `joint_states`.

### 6.1 Vibration feature: E5a, vertical acceleration

The feature is RMS over the window of the gravity-axis acceleration, high-passed at 2 Hz. Inputs are `/rover/zed2i/imu/data` and the IMU orientation, exactly as in E5. v is the ZED path speed over the same window. Only windows with v > 0.2 m/s are used.

Why E5a rather than E5b (roll/pitch rate):
1. **Units.** a_lim is an acceleration limit, so the feature must be an acceleration for "vib ≤ a_lim" to mean something physical (payload, camera, IMU). E5b is an angular rate.
2. **Speed scaling.** E5a's pooled speed exponent was 1.38 (M, E5 fit, `metrics.json`), which fits the vertical response of a wheel over bumps. E5b's exponent was 0.86 (M), less than linear, so v_max would barely respond to k.
3. **Not chosen by the result.** E5b had the higher post-hoc stones AUC (0.95 vs 0.91). The choice is made on 1–2, not on that number. E5b is not tested in E8.

### 6.2 Fits: training bags only, never 2026-10-17

- **α.** One pooled OLS over all training windows of log vib = log k_terrain + α · log v, with one intercept per terrain (ground, asphalt, leaves, grass, stones; other tags and unannotated windows are left out).
  - α therefore comes from speed variation *within* a terrain, mostly the cinema ground bags at 0.3/0.5/0.8 m/s. It is not driven by which terrain was driven at which speed.
  - 95% CI: 2,000 bag-bootstrap resamples, refitting the whole model each time.
- **k per window.** k = vib / v^α with the point estimate of α.
- **a_lim placeholder.** The 95th percentile of k over asphalt windows, i.e. vibration normalized to 1 m/s: when v = 1, k = vib. Asphalt windows come from the 3 single-tag asphalt bags plus annotated asphalt in the 11-15 bags.
  - Consequence (I): most asphalt windows will get v_max > 1 m/s and saturate at label 1. The report gives the saturated fraction per terrain.

### 6.3 Pass/fail checks (all three must hold)

| # | Check | Data | Pass |
|---|---|---|---|
| 1 | Speed independence of k | Cinema 2026-10-19: ground and stones windows. The ground bags span 0.3, 0.5 and 0.8 m/s | \|Spearman(k, v)\| < 0.3 within each terrain, on windows |
| 2 | Roughness separation | Cinema 2026-10-19: stones vs ground | AUC = P(k_stones > k_ground) ≥ 0.70 **and** 95% bag-bootstrap CI lower bound > 0.55. LOBO range and n_bags per group are reported (amendment 3) |
| 3 | Held-out | Session 2026-10-17, terrain from your annotation, α / a_lim / k frozen from 6.2 | Checks 1 **and** 2 both pass on 10-17 |

**Not independent (I).** On 2026-10-19, checks 1 and 2 are weak evidence:
- Check 2 ranks windows by k, and k is a monotone function of the E5a speed residual that already gave the post-hoc 0.91.
- α is fitted on the same windows check 1 tests, so check 1 passes partly by construction.
- **Only check 3 is a real test.** E8 passes only if check 3 passes.

**Held-out data (M, 2026-12-03).** The manifest lists 6 driving bags for 10-17 (`ground;stones`, split `exclude`), plus the 29 s setup bag `20261017_162047`, which is not used.
- `20261017_162915_v0p5`: complete (metadata.yaml + mcap).
- Were missing their mcap; restored 2026-12-03 with `scripts/sync_data.py download --include-excluded` (sha256 check, exit 0):
  - `20261017_163716_v0p5`
  - `20261017_164442_v0p5`
  - `20261017_164938_v0p5`
  - `20261017_170424_v0p3`
  - `20261017_171002_v0p8`
- Old-named copies (`mixed_05ms_1_…`, `singlestones_05ms_…`, etc.) exist locally without metadata.yaml. They are not used: the Hub files named in metadata.yaml are the reference.

**Annotation.** Contact sheets go in `contact_sheets/`. You add the 10-17 rows to `terrain_segments.csv`, using the same time base. Before then, no E8 number is computed on 10-17.

**Known risks (I):**
- The session notes say `/rover/odom` jumps in 10-17; E8 uses ZED speed, not `/rover/odom`.
- `20261017_170424_v0p3` has no `joint_states`, which E8 does not need.
- ZED distance reads 7–17% short of PnP per bag (E4), which biases k per bag by up to about (0.83/0.93)^1.38 ≈ 15%.

### 6.4 Phase 2 outputs

All under `e8/`, PNG plus the CSV behind each:
- the α fit with its CI, with the log vib vs log v scatter per terrain;
- k vs v per terrain (box per commanded speed 0.3/0.5/0.8, plus window scatter);
- AUC stones vs ground with CI, LOBO and per-bag median dots, for 10-19 and 10-17;
- a v_max-label timeline for 2 bags: one 10-19 mixed bag and one 10-17 held-out bag;
- a REPORT.md section with checks 1–3 as pass/fail.

Runtime is about 5 min (IMU + ZED only, 14 bags). Misses are reported as misses. α, a_lim and the thresholds are not changed after seeing 10-17.

**Amendment (approved 2026-12-03, before any E8 run).** One extra output, to show the ZED speed bias does not drive the separation:
- A per-bag plot of the ZED/PnP distance ratio vs the per-bag median k, split by terrain.
- Cinema bags only, 10-19 and 10-17. The ratio comes from `e4_scale.py`'s straight moving frame pairs.
- Descriptive; no pass/fail.
- (I) ZED under-reading speed (ratio < 1) inflates k = vib / v^α, so a bias-driven separation would show stones bags at lower ratios.
