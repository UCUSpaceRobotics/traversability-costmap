# Big numbers for the poster

Computed by `big_numbers.py` (run from `wayfaster/`). Validation doubles as the test set and shares sites with training.

| number | value | source |
|---|---|---|
| Recording sessions (days) | 4 (2026-10-17, 2026-10-19, 2026-11-15, 2026-11-19) | data/manifest.csv, distinct sessions (park "-raw" is a re-export of 2026-11-15) |
| Sessions used for training / validation | 3 | data/manifest.csv, split train|val (2026-10-17 cinema is excluded: used only for label checks) |
| Sites | 2 (UCU cinema construction site, Stryiskyi park) | data/manifest.csv sessions |
| Recordings in training / validation | 17 / 2 | data/manifest.csv |
| Minutes of driving (speed > 0.2 m/s), train + val | 89.6 (82.5 + 7.1) | results/label_experiments/windows/*.csv, ZED speed, one window per 0.2 s (data.py) |
| Minutes recorded, train + val | 94 | data/manifest.csv duration_s |
| Commanded top speeds | 0.3–1.0 m/s (0.3, 0.5, 0.8, 1.0) | data/manifest.csv max_speed_ms (cmd_vel cap per recording) |
| Measured driving speed (5th / median / 95th percentile) | 0.33 / 0.59 / 0.88 m/s | windows/*.csv speed_zed while driving |
| Terrains | 5 main (leaves, ground, asphalt, stones, grass) + 4 minor < 1.1 min each (cobbles, debris, ground_leaves, pavers) | manifest terrain tags + results/label_experiments/terrain_segments.csv, driving minutes per terrain |
| Annotated driving share | 89% | same; the rest is in no annotated segment |
| Clips train / val | 62 / 3 | wayfaster/dataset/rover_vib_cal/{train,val}/ clip folders |
| Training samples train / val (6-frame inputs with a labelled path) | 18 724 / 2 860 | len(Dataset) for configs/finetune_rover_vib_cal.yaml (WayFASTER dataloader, samples without a labelled path point skipped) |
| Validation path points scored | 415 782 | results/evaluation/vib_cal_epoch2/metrics.json all.n_points |
| Label noise floor / pass-to-pass correlation | 0.014 / 0.62 | results/label_checks/results.json (3780 repeat pairs, 14 cinema recordings) |
| Model error / stones-vs-ground AUC | 0.0156 / 0.91 | results/evaluation/vib_cal_epoch2/metrics.json (validation = test, same sites as training) |
