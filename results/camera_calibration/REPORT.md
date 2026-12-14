# Camera calibration (Change 2, step a)

Script: `scripts/calibrate_camera.py <converted recording> --height-m H --pitch-deg P [--out JSON]`,
test `tests/test_camera_calibration.py`. Rerun whenever the camera mount changes.
It fits the floor plane in the depth images and compares it with a hand measurement. If they agree
within 3 cm and 1°, it writes the 4×4 camera→`base_footprint` matrix for `convert --cam2base-json`.

## Floor-plane fit on the recorded data (no hand values yet)

100 frames per recording; the floor was the dominant plane in all of them (`fit_*.txt`).

| session (recording) | fitted height | fitted tilt down | roll | current TF height | current TF tilt |
|---|---|---|---|---|---|
| cinema 10-19 (160254, val) | 0.497 m | 16.9° | −0.1° | 0.547 m | **37.0°** |
| cinema 10-19 (152249) | 0.489 m | 16.6° | −0.2° | 0.547 m | **37.0°** |
| park 11-19 (135047, val) | 0.456 m | 20.1° | −0.7° | 0.546 m | 23.0° |
| park 11-15 (134339) | 0.458 m | 20.4° | −1.3° | 0.546 m | 24.5° |

Frame-to-frame spread (10th–90th percentile): ±2.5 cm in height and ±3° in tilt, because the body moves
on its suspension while driving. The medians of two recordings from the same session agree within
0.8 cm and 0.4°.

- **Cinema data is tilted by 20°.** In the current transform the flat cinema floor slopes 20° downhill
  and sits 15 cm above zero under the rover; in the park the slope is 3.3°. The tilt stored in TF
  differs per session (37°, 23°, 24.5°), so it was set by hand per session and is wrong in the cinema.
- `path_current_vs_fitted.jpg` shows smooth ground, rocks and leaves. The driven path is drawn on
  the floor with the current transform (red) and the fitted one (green). Red climbs the walls in the
  cinema; green stays on the floor.
- The fit and the TF also disagree on height (≈ 5 cm cinema, 9 cm park). Some of the park gap may be
  the leaf layer: the depth camera sees the top of the leaves, not the soil.

## Did the mount change? Surfaces, swap test, slope test (2026-12-14)

Script `surface_check.py` (repo root, ~10 min) fits the floor on every 10th frame, and every asphalt frame, of
every `rover_vib` clip. It keeps only frames whose view is one annotated surface (same terrain at t, t+1.5 s and
t+3 s). Outputs: `surfaces.csv`, `swap.json`, `swap_paths.jpg` and `config/camera_calibration/<session>.json`.

**1. Which surfaces the fits used** (medians; tilt = how far the camera looks down)

| site | session | surface | frames | height | tilt | roll |
|---|---|---|---|---|---|---|
| cinema | 10-19 | **floor (hard)** | 730 | 0.496 m | **16.9°** | −0.1° |
| cinema | 10-19 | stones | 146 | 0.503 m | 17.0° | −0.1° |
| cinema | 10-19 | debris | 36 | 0.506 m | 17.4° | −0.5° |
| park | 11-15 | **asphalt (hard)** | 96 | 0.475 m | **20.5°** | 0.1° |
| park | 11-15 | leaves | 63 | 0.461 m | 20.8° | −0.2° |
| park | 11-19 | leaves | 172 | 0.455 m | 20.0° | −0.6° |
| park | 11-19 | grass | 121 | 0.440 m | 20.4° | −0.2° |

The earlier whole-recording fits mixed surfaces. Only cinema floor and park asphalt count now.
Vegetation sits 1.5–3.5 cm higher than asphalt, as expected (the depth camera sees the top of the leaves).
The tilt depends on the site, not the surface. Park 11-19 has no asphalt, so it uses the 11-15 asphalt fit.
Its leaves and grass tilt (20.0–20.4°) agrees with that.

**2. Swap test** (ground under the rover after applying a calibration; level = within 3 cm and 1°)

| ground | calibration | height | slope ahead (10th–90th pct.) | slope sideways | level |
|---|---|---|---|---|---|
| cinema floor | current TF | +14.7 cm | −20.1° (−22.8…−17.6) | 0.1° | no |
| cinema floor | cinema fit | −0.1 cm | 0.0° (−2.7…2.6) | 0.0° | yes |
| cinema floor | **park asphalt fit** | −0.2 cm | **−3.6°** (−6.3…−1.0) | 0.2° | **no** |
| park asphalt | current TF | +9.6 cm | −4.0° (−4.8…−3.6) | −0.1° | no |
| park asphalt | park fit | 0.0 cm | 0.0° (−0.8…0.4) | 0.0° | yes |
| park asphalt | **cinema fit** | −0.1 cm | **+3.6°** (2.8…4.0) | −0.2° | **no** |

Heights agree (the fits differ by 2.2 cm). The tilt differs by 3.6°, and no single calibration keeps flat
ground level at both sites. `swap_paths.jpg` draws the driven path with all three; green and blue part
ahead of the rover.

**3. Could a sloped floor explain the 3.6° instead?** On a slope, the fitted tilt changes with the
direction the rover faces. Per recording I fit tilt = constant + amplitude × cos/sin(heading):

- In the cinema, six recordings were driven in all directions (heading span 490–990°). The amplitude is
  0.1–1.0°, heading explains 0–6% of the variation, and the constant is 16.6–17.3° in every recording.
  The floor is not raked.
- In the park (spans 106–319°): constants 18.9–23.0°, amplitudes 0.2–3.5°, heading explains 0–23%.
  This is noisier, but there is no heading pattern that would add 3.6°.

**Decision (your rule): the mount probably changed between October and November, so each session uses
its own fit.** The stored TF also changed between sessions (37° cinema, 24.5° and 23° park), so someone
edited it, perhaps when the camera was remounted.

| session | calibration file | from | height | tilt |
|---|---|---|---|---|
| 2026-10-19_ucu-cinema | `config/camera_calibration/2026-10-19_ucu-cinema.json` | cinema floor | 0.496 m | 16.9° |
| 2026-11-15_stryiskiy-park | `config/camera_calibration/2026-11-15_stryiskiy-park.json` | park asphalt | 0.475 m | 20.5° |
| 2026-11-19_stryiskiy-park | `config/camera_calibration/2026-11-19_stryiskiy-park.json` | park asphalt | 0.475 m | 20.5° |

x, y and heading of the camera come from each session's TF, because a floor fit cannot measure them.

Smoke test: I converted 60 frames per session with `--cam2base-json`. The floor under the camera moved from
+9.6/+14.7 cm to +1.3/+1.7 cm, and its tilt agrees with the fit within 0.5° (cinema) and 1.3° (park, partly leaves).

## Hand measurement

The hand measurement now checks today's mount. If the mount has not changed since November, it should
match the park fit: about 0.475 m and 20.5°. If it matches neither fit, the mount has changed again, and
new recordings need a new fit. Measure with the rover on flat hard floor, and record ~30 s there:

```bash
python preprocessing/preprocess_wayfaster.py convert --input <new bag> --output /tmp/calib --split inference --max-frames 60
python scripts/calibrate_camera.py /tmp/calib/inference/<recording> --height-m H --pitch-deg P --out config/camera_calibration/<date>.json
```
