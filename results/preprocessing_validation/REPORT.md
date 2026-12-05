# Preprocessing + RHE label pipeline validation

Date: 2026-12-02. No pipeline code was changed and `data/raw` was not modified. All outputs are in this directory.
Data: the 19 downloaded `train`/`val` bags in `data/manifest.csv` (8 cinema, 11 park) were used for the telemetry and RHE checks. The image checks used the cinema bag `20261019_152249_v0p5` (ground) and the park bag `20261119_134414_v0p5` (leaves;grass).
**M** = measured in this data. **I** = inferred, not verified.

## 1. Verdict

| # | Check | Result | Evidence | Severity |
|---|---|---|---|---|
| 1 | Existing tests | **pass** | 41/41 OK via `python -m unittest discover -s tests` (`out/tests_summary.log`). `pytest` is not installed in `../.venv`; the tests are unittest-compatible. | – |
| 2 | Synthetic RHE recovers known μ/ν | **pass** | Clean case: MAE μ 0.0003, ν 0.005. Slip segment recovered as 0.450 / 0.551 (true 0.45 / 0.55). See `out/synthetic_rhe.{png,json}`. | – |
| 2b | Synthetic RHE: robustness | **fail** | With 1 cm / 0.5° white pose noise, 7% of 50 ms intervals trip `position_discontinuity`, and only 9% of windows are accepted (they are accurate). A 0.3 s command delay biases ν by 0.10 MAE. | medium |
| 2c | Synthetic: wheel-like odometry during real slip | **fail (by design)** | μ = ν = 1.00 through the 0.45/0.55 slip segment. The labels cannot see slip. | high (motivates source choice) |
| 3 | What `/rover/odom` contains | **verified (M)** | Lag-compensated regression: fused vx ≈ 0.13–0.37·wheels + 0.6–1.05·ZED. ZED-only R² is higher than wheels-only in 19/19 bags. Fused wz ≈ 0.5–0.8·gyro + 0.03–0.38·wheels. Pose is 2D (z, roll, pitch ≡ 0). XY covariance grows (5→10 m², 117→130 m²), so there is no absolute aiding. It also publishes TF `odom→base_footprint`. See `out/fusion_check.csv`. EKF configuration not seen (**I**). | – |
| 4 | Odometry sources agree (path, yaw, jumps) | **fail** | Path length relative to wheels: ZED 0.73–0.89, fused 0.86–0.92 (`out/odometry_metrics.csv`). Heading drift vs gyro, \|median\| per bag: ZED 5.6°, fused 9.4°, wheels 16° (max 112°). Steps faster than 2.5 m/s in the 1.0 m/s bags: fused 16–43, ZED 5–19, wheels 0–5. Plots: `out/odometry/<bag>/paths_and_heading.png`. | high |
| 5 | Independent distance reference (RGB-D PnP, ~40 s) | **mixed** | Measured / PnP distance. Cinema ground: wheels 1.05, ZED 0.98, fused 0.94. Park leaves/grass: wheels 1.04, ZED 0.90, fused 0.91. See `out/scale_*.json`. Frame-to-frame PnP over-estimates distance by a few % (**I**). | high |
| 6 | Timing | **fail (partial)** | RGB/depth: identical stamps in 300/300 pairs. Image→nearest odometry: median 10 ms, max 34 ms. The fused stamps lag the IMU gyro by **0.10–0.22 s** (wheels ≈0, ZED 0.02–0.06 s). Command→wheel-speed lag is 0.02–0.52 s and is unmodeled in RHE. See `out/lags_and_fusion.csv`, `out/geometry_*.json`. | high |
| 7 | Clip yield of the real pipeline (`convert --rhe`, `/rover/odom`) | **fail** | Both bags exported 0 clips. Longest accepted run: 21.8 s (cinema), 19.6 s (park); 30 s is required. Main reason: `unidentifiable_nu` on straight driving (1132 and 2934 windows). Across all 19 bags: fused 16 clips (707 s of ~5,500 s), ZED 27 (1,496 s). The 1.0 m/s bags have ≈0 acceptance because of the 1 m/s `--rhe-max-speed`. See `convert/rhe/*/summary.json`, `out/rhe_summary.csv`. | **critical** |
| 8 | Labels make physical sense per terrain | **fail** | μ medians, ZED: ground 0.79, asphalt 0.78, leaves 0.80, leaves;grass 0.80. Fused: 0.83–0.85 on every terrain. Wheels: ground 0.94, leaves 0.98 (wrong direction). Flat ground is not ≈1 and vegetation is not lower. See `out/label_distributions.{png,csv}`. | **critical** |
| 9 | Future path lies on the driven ground | **pass (qualitative) / fail (height)** | In the overlays (`out/geometry_*.png`) the path runs along the drivable floor, and left/right and BEV index order agree. But the depth ground plane in `base_footprint` sits at **+0.13–0.18 m** with a −2…−3° slope, instead of z≈0. | medium |
| 10 | TF authority | **fail** | Dynamic body pitch on the flat cinema floor has median **−20°** (100% of samples >10°); park ≈ −4° (`out/body_tilt.txt`). It lifts the camera from 0.546 to 0.647 m. With `prefer-dynamic`, the park bag fails conversion because the dynamic ZED-internal edge has gaps >0.2 s. | high |
| 11 | Frames / units / conventions end to end | **pass** | Details in §2.3. | nit |

## 2. Theory: our method vs the paper (Eq. 1–2, §II-A, §II-C)

### 2.1 Deviations and their consequences

| Paper | Ours | Consequence for the labels |
|---|---|---|
| Measurements are GNSS position + IMU compass heading. Both are independent of the wheels and have no scale error. | `/rover/odom`, which is ~70% ZED VIO + ~25% wheel velocity, with gyro-dominated yaw. | μ_est ≈ (source scale) × μ_true, and partially pulled toward 1 by the wheel share. Measured: fused μ is 0.83–0.85 on every terrain, i.e. scale-dominated. |
| Estimates a compass offset Δθ. | No offset. | Harmless: relative heading only (initial yaw is free). |
| Jointly estimates the trajectory; the RHE poses are also the training states. | RHE only for μ/ν; states come from raw `/rover/odom`. | States inherit the fused 0.14 s lag and pose jumps. |
| Robot follows commands through its own controller; v, ω are the applied controls. | Swerve controller with accel/jerk limits and steering alignment (`scripts/clamp_cmd_vel.py`). Commands are stamped at bag receive time. | 0.1–0.5 s lag inflates residuals and biases μ low at speed changes. In several park bags `cmd_vel.x` is a constant 0.8 or 0.5 (1–3 unique values), so μ there is just measured speed / constant. |
| A label is valid wherever the estimator runs. | A window is valid only if **both** μ and ν are identifiable. Clips need ≥30 s of contiguous valid windows. | Straight driving makes ν unobservable and breaks every run, so almost no clips are produced (check 7). |
| 70/30 split of all data. | Whole-recording val split (manifest now has 2 val bags). | Better practice; keep it. |
| Body attitude for the extrinsics comes from the IMU. | Dynamic `base_footprint→base_link` (source unknown) or the static mount. | The dynamic edge is −20° on a flat floor, so the extrinsics are wrong under `prefer-dynamic` (check 10). |

### 2.2 Answers to the questions

**Can μ/ν be identified from odometry over 3 s windows, and does relative drift matter?** Yes, in principle. The initial x/y/yaw are free parameters, so only displacement *inside* the window matters. Absolute position adds nothing. Drift at 3 s is negligible: heading drift of ZED and fused vs gyro is ≤30° over 115–540 s (**M**; wheels reach 112°), i.e. ≤0.2–0.8° per 3 s. What does matter at that horizon is the **scale** and **lag** of the source. A source with scale s yields μ ≈ s·μ_true; with s = 0.90 on vegetation (check 5), "slip" appears where there may be none. μ needs forward motion and ν needs turning (synthetic check and `unidentifiable_nu` counts).

**Why did the paper need GNSS?** Not for absolute position as such. It needed a ground-displacement measurement that is **independent of the wheels**, plus a heading. GNSS is that, with zero scale error; relative odometry is acceptable only if it is wheel-independent and scale-correct.

**Does wheel content hide slip?** Yes. In synthetic data, wheel-like odometry gives μ=ν=1.00 during true 0.45/0.55 slip. On real data, per source:

| Source | Wheel content | Real-data μ |
|---|---|---|
| Wheels | 100% | Median 0.94–0.98; 6–31% of windows ≥0.99; leaves higher than ground. Also loses heading (median 16°/bag). |
| Fused | ~15–37% wheel velocity weight (**M**); yaw mostly gyro | Median 0.83–0.85 everywhere; slip is partly hidden and scale-biased. |
| ZED | 0 (stereo + its own IMU; **I**, not confirmed from the ZED config) | Median 0.71–0.90. The only source that can show slip, but it is confounded by its own scale error. |

**ZED failure modes in this data:**
- Scale under-read vs PnP: −2% on the cinema floor, −10% on leaves/grass; −13…−27% vs wheels across all bags.
- Pose jumps and twist spikes in the 1.0 m/s bags: up to 19 steps faster than 2.5 m/s; twist up to 6.6 m/s. Bag 142032 was already excluded for 78 jumps.
- Message rate drops to 10–15 Hz in some bags (configured 30 Hz).
- Low-texture / repetitive vegetation is the likely cause of the under-read (**I**).

**Are frames, units and conventions consistent end to end?**
- **base_footprint:** the converter requires `odom→base_footprint`; fused and wheels match, ZED (`→zed2i_camera_link`) does not.
- **Yaw:** RHE `atan2(R10,R00)` equals the dataloader's `as_euler('zyx')[0]`.
- **Axes:** x-forward / y-left confirmed in the overlays.
- **Map index order:** row 0 = x +8 m and column 0 = y +5 m, consistently in `read_pcloud`, `path_to_map` and `trav_criterion` (`grid_sample(-v,-u)`). Rounding vs `align_corners` leaves a sub-cell (~0.8-cell) offset; this is upstream WayFASTER code (nit).
- **Depth:** uint16 mm in the export, multiplied by 1e-3 in the loader. RGB/depth stamps are exact.
- **Horizon:** 300 × 0.1 = 30 s matches `--future-seconds 30`. The loader starts the future path at the **first** of the 6 frames (~0.67 s earlier), as in upstream WayFASTER.
- **Not consistent:** fused timestamps lag ~0.14 s; the ground height is offset by +0.13–0.18 m (check 9).

## 3. Odometry-source recommendation

**Answer to the teammate.** Relative odometry instead of GPS is acceptable for 3 s RHE windows; the paper needed GPS for wheel-independent displacement, not for absolute coordinates. The earlier suggestion to use the stereo odometry is **partly confirmed**. ZED is the only wheel-independent source. `/rover/odom` is mostly ZED anyway (~70%), but it mixes in ~25% wheel velocity, lags 0.14 s, and has the most pose jumps. However, ZED is **not** a drop-in ground truth: its scale changes with terrain (−2% to −10% vs PnP), which looks exactly like slip on vegetation. With any source, the current labels do not separate terrains (check 8).

**(a) RHE labels: use ZED odometry re-expressed at `base_footprint`** (as `load_sources.py` does), conditional on fixes 1–3.
- Numbers: 0 wheel weight; best clip yield (27 clips vs 16 fused); smallest heading drift (5.6° median).
- Risks:
  - terrain-dependent scale bias of up to −10%, the same size as the signal;
  - jumps at 1 m/s;
  - no confirmation from the ZED config that it uses no wheel input;
  - labels still unvalidated against a physical reference.
- Do not use wheels: μ saturates and leaves score higher than ground.

**(b) States/extrinsics: keep `/rover/odom` for now, after fixing its 0.14 s stamp lag and jump detection; evaluate ZED next.**
- Why fused: 2D pose with zero roll/pitch fits the converter's design (tilt from TF only, no double counting). Its path scale (0.91–0.94 of PnP) is close to ZED's.
- Risks:
  - 0.14 s lag means ~0.14 m and ~4° error at 1 m/s and 0.5 rad/s;
  - 16–43 jumps per 1.0 m/s bag pass the converter, because `--max-position-step 0.5` m does not catch 0.13–0.5 m steps at 20 Hz.
- If switching states to ZED: its pose already contains body tilt, so pair it with `--tf-policy prefer-static` or tilt is applied twice.

**Converter support for switching sources.** The converter cannot switch sources cleanly today: `convert --rhe` rejects `--odom-topic`, and `read_metadata` and `generate_rhe` require child `base_footprint`. Changes needed:
- wheels: only the parser guard needs lifting (frames already match);
- ZED: re-express pose and twist at `base_footprint` through the static TF (~20 lines, already done here in `load_sources.py`).

This diagnostic ran the unchanged RHE functions on all three sources instead.

## 4. Fixes, in order

1. **Decouple μ and ν validity, and stop requiring 30 s of unbroken labels.** Today 0 clips come from the checked bags. Export μ whenever it is identifiable. Mask ν per-coefficient in the loss: this needs a trainer change (weight 0 where the label is NaN), not filling. The loader already pads and masks short futures, so a horizon tied to the 10 m grid (~10–20 s) suffices. Expected impact: clip yield roughly 3–5× (**I**).
2. **Model command latency.** Estimate it per bag (0.02–0.52 s measured) and shift commands before integrating, or fit it as a parameter. Use bags with real speed variation: constant-command bags only give the measured speed over a constant. Expected impact: removes the low-μ bias at speed changes (synthetic: ν error 0.10 → ~0).
3. **Calibrate the ZED scale per terrain against an independent reference** (PnP over full bags, or a measured course) before trusting μ on vegetation. Expected impact: separates a 10% sensor bias from real slip.
4. **Fix the extrinsics.** Find who publishes dynamic `base_footprint→base_link` (−20° on a flat floor). Measure the real camera height and pitch: the ground currently sits at +0.13–0.18 m. Choose a TF policy per session, or supply `--cam2base-json`. Expected impact: voxels land in the right z bins.
5. **Fix `/rover/odom` timing** (0.10–0.22 s behind gyro/ZED), or shift its stamps. Add a speed-based jump check to the converter. Expected impact: up to ~0.14 m / 4° per-frame pose error removed; jump-corrupted clips dropped.
6. **Revisit the `--rhe-max-speed 1.0` cap** for the 1.0 m/s bags (measured p99 speed 1.3–1.5 m/s, not a relaxation for convenience) and the white-noise sensitivity of the per-interval checks. Expected impact: 1.0 m/s bags become usable, if their jumps are handled by fix 5.
7. **Housekeeping:** install `pytest` or document unittest. `AGENTS.md` is stale: it says there are no tests, gives a 30 ms sync default (code default is 0 = exact), names `scripts/download_data.py` (missing), and says the manifest has no val bags.

## Files

Scripts (run from this directory with `../../../.venv/bin/python`):

| File | Purpose |
|---|---|
| `load_sources.py` | Loader for the three sources, gyro and commands |
| `odometry_sources.py` | Source comparison and per-source RHE |
| `fusion_check.py` | Lag-compensated regression of fused twist; cmd_vel summary |
| `synthetic_rhe.py` | Synthetic μ/ν recovery check |
| `geometry_check.py` | Path-on-ground and sync check using the dataloader |
| `rgbd_scale_check.py` | Independent RGB-D PnP distance reference |
| `label_distributions.py` | μ/ν per terrain and source |

Outputs: `out/`, `convert/` (real `--rhe` run, 0 clips) and `convert_unlabeled*/`. The image directories under `convert*/` are large; don't commit them.

**Not in git (generated, over 1 MB or bulky; regenerate from this directory with the bags in `data/raw`):**
- `out/odometry/<bag>/rhe_{fused,wheels,zed}.csv`: `python odometry_sources.py --jobs 6` (the per-bag PNGs and summary CSVs it writes are committed).
- `out/geometry_<recording>.png`: `python geometry_check.py <converted recording dir>` (the JSON/CSV next to them are committed).
- `convert/rhe/<recording>/{estimates,observations}.csv`: the `preprocess_wayfaster.py convert --rhe` run whose command is at the top of `out/convert_<bag>.log` (`summary.json` is committed).
- `convert_unlabeled*/`, `convert_v2/`: converted image datasets, from the commands at the top of `out/convert_unlabeled_*.log` and `out/convert_v2_*.log`.
