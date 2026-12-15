# Poster figures (A2, Ukrainian)

All figures are built from existing results; nothing is retrained or re-converted. One GPU job (`poster_maps.py`, ~10 s).
Rebuild everything: `bash results/poster/make_all.sh` (~2 min). Output: `figures/<name>.png` (300 dpi) + `.pdf`.

**Style** (`style.py`, used by every script): 12.5 cm column width, all text 14 pt (`save()` refuses a figure wider
than the column, so text is never shrunk), Ukrainian labels with decimal commas, "↓ краще" / "↑ краще" on every
quality metric, one accent (faculty dark red) for our model and greys for baselines, every costmap on the same scale
(`RdYlGn_r`, 0 = green = smooth, 1 = red = impassable). Evaluation figures carry
"Валідація = тест; ті самі локації, що й у навчанні". Colour check: `check_palette.py` (all pairs pass;
the light tints carry direct labels).
**`ACCENT = '#8B1C2C'` is a placeholder** until the faculty's exact hex is known: change it in `style.py`, run `make_all.sh`.

| # | figure | file | data source | script |
|---|---|---|---|---|
| 1 | Hero: frame 1329, camera + driven path (dots = measured vibration label) \| combined costmap | `fig01_hero` | showcase frame 1329, calibrated model epoch 2 + geometry (`cache/frame_1329.npz`) | `fig01_hero.py` |
| 2 | Terrain thumbnails: ground, stones, asphalt*, leaves, grass | `fig02_terrains` (> 1 MB, not in git) | `wayfaster/dataset/rover_vib_cal` frames inside annotated segments; validation recordings 160254 and 135047; *asphalt from training recording 135544 | `fig02_terrains.py` |
| 3 | Dataset: minutes of driving per site × terrain, train \| validation | `fig03_dataset` (+ `.csv`) | `results/label_experiments/windows/`, `terrain_segments.csv`, `data/manifest.csv` (`data.py`) | `fig03_dataset.py` |
| 4 | Label timeline, 45–105 s of cinema validation recording 160254: vertical acceleration, label, speed, stones shading | `fig04_label_timeline` | raw MCAP (IMU), `vibration_cost.py`, windows, `terrain_segments.csv` | `fig04_label_timeline.py` |
| 5 | Big numbers | `big_numbers.md` | manifest, windows, dataset folders, WayFASTER dataloader, metrics | `big_numbers.py` |
| 6 | Pipeline diagram text (boxes, arrows, ours vs WayFASTER) | `pipeline_diagram.md` | model and preprocessing code | — |
| 7 | Results table: error per terrain + stones-vs-ground AUC; noise floor | `fig07_results_table` (+ `.csv`) | `results/evaluation/vib_cal_epoch2/metrics.json`, `results/label_checks/results.json` | `fig07_results_table.py` |
| 8 | AUC by distance (0–2 / 2–4 / 4–8 m), model vs geometry step / roughness, with depth coverage | `fig08_auc_by_distance` | `metrics.json` → `by_distance` | `fig08_auc_by_distance.py` |
| 9 | Cost vs speed per terrain (restyled `speed_check.png`) | `fig09_cost_vs_speed` | `metrics.json` → `speed_check`; point counts from `path_points.csv` | `fig09_cost_vs_speed.py` |
| 10 | Progression on frame 1329: old fine-tune → vibration → calibrated → + geometry | `fig10_progression` | E8 epoch 5, vib epoch 3, vib_cal epoch 2, combined (`cache/frame_1329.npz`) | `fig10_progression.py` |
| 11 | Calibration: path on the image, old TF vs fitted floor plane (cinema) | `fig11_calibration` (> 1 MB, not in git) | same frame as the cinema-stones tile of `results/camera_calibration/swap_paths.jpg`; `config/camera_calibration/2026-10-19_ucu-cinema.json` | `fig11_calibration.py` |
| 12 | Label repeatability: pass A vs pass B, r = 0.62, noise floor 0.014 | `fig12_repeatability` | `label_checks.py` functions → `cache/repeat_pairs.csv`; asserted equal to `results/label_checks/results.json` | `fig12_repeatability.py` |
| 13 | Failures on frame 119: rover wheel → false obstacle; depth stripes beyond 3 m | `fig13_failures` | `cache/frame_119.npz` (combined map, step-height map) | `fig13_failures.py` |

Helpers: `style.py` (palette, sizes, costmap panel), `data.py` (driving windows), `poster_maps.py` (GPU cache),
`repeat_pairs.py` (CPU cache), `check_palette.py`. `cache/` is not in git.

Known caveats:
- Recording 20261119_135544 is tagged asphalt only in the manifest, but about 60–85 s of it is leaves and grass,
  so figure 3 slightly overstates asphalt (the thumbnail uses t = 45 s, checked by eye).
- Figure 10, panel 1 (old fine-tune) is on another label (1 − safe speed), so its colours are not comparable in units.
- Table: geometry has other units (no error), its AUC is roughness (step 0.71, slope 0.65); grass has only 1,587 points.
