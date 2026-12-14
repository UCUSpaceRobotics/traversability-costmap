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

## What is still needed

The hand measurement: lens-centre height above the floor, and tilt (e.g. a phone inclinometer on the
camera's top face). Measure it with the rover on flat hard floor. Also record ~30 s parked or driving
slowly on that floor, then convert a few frames:

```bash
python preprocessing/preprocess_wayfaster.py convert --input <new bag> --output /tmp/calib --split inference --max-frames 60
python scripts/calibrate_camera.py /tmp/calib/<recording> --height-m H --pitch-deg P --out config/camera_calibration/<date>.json
```

This checks the method on today's mount. The old sessions can be checked against it only if the mount
did not change since then. Cinema (16.8°) and park (20.2°) differ by 3.5°, so it may have.
