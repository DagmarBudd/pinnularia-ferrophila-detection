# Logs of the detector training, active learning, cropping and verification

Small text records of the final run. Weights (`best.pt`), photographs and crop images are in the Zenodo data. Paths inside the files refer to the original Google Drive layout (`/content/drive/MyDrive/pinnularia_ferrophila_project/`).

## Dataset and training

| File | Content |
|---|---|
| `dataset/dataset.yaml` | YOLOv8 dataset definition: class order (0 `pinnularia_ferrophila`, 1 `pinnularia_ferrophila_girdle`, 2 `diatoms_other`), train/val folders |
| `dataset/split_assignment.csv` | permanent train/val assignment of every annotated image |
| `metrics_log.csv` | evaluation of every model on the validation set of every round: `model`, `eval_on` (e.g. `r5_val79` = round 5, 79 boxes of *P. ferrophila*), `n_val` (images), `mAP50`, `mAP50_95`, `precision`, `recall`, `F1`, `ferro_AP50` (AP50 of the target class), `date` |
| `runs/<model>/args.yaml` | all training settings (Ultralytics) |
| `runs/<model>/environment.json` | Python, torch, OpenCV and Ultralytics versions, GPU |
| `runs/<model>/results.csv` | metrics per epoch |

Models: `pinnularia_ferrophila_r{round}_v{version}`; rounds 1–4 = one training each, round 5 = six final trainings (`v1`–`v6`, YOLOv8n/s × seeds 42, 1, 2). Final model: `r5_v3`.

## Active learning

| File | Content |
|---|---|
| `active_learning/round_N/selection_log.csv` | images selected for annotation in round N (2–5): `image`, `locality`, `why` (uncertain / random), `score`, `n_det`, `mid_conf`, `overlaps`, `huge`, `model` used for the selection, `round` |

Round 1 has no selection log: its images were annotated manually from scratch.

## Cropping (final model `r5_v3`)

| File | Content |
|---|---|
| `crops/auto/pinnularia_ferrophila_r5_v3/crop_meta.json` | settings of the cropping run (model, crop 384 × 1088 px, `conf` 0.25, `imgsz` 1024, CLAHE, edge, overlap and duplicate thresholds, methods, software versions) and one record per crop |
| `crops/auto/pinnularia_ferrophila_r5_v3/measurements.csv` | one row per automatic crop (1,097): source image, locality, detector confidence, edge and overlap flags, sharpness, duplicate score, length, angle, mask measurements, quality |

## Verification and selection

| File | Content |
|---|---|
| `crops/verified/pinnularia_ferrophila_r5_v3/verification.csv` | manual verification of every crop: `status` (accepted / rejected), `reason`, duplicates, deformation, raphe side, apex and width points, manual adjustments |
| `crops/verified/pinnularia_ferrophila_r5_v3/verification_log.csv` | time-stamped log of every verification action |
| `crops/verified/pinnularia_ferrophila_r5_v3/summary_by_locality.csv` | reviewed, accepted and rejected crops per sample with rejection reasons (total 958 reviewed, 622 accepted) |
| `crops/verified/pinnularia_ferrophila_r5_v3/lengths_by_locality.csv` | accepted valves per sample, median length, valves longer than the crop or without apex |
| `crops/verified_expert/selection.csv` | expert selection of 30 valves per sample (240) with apex and width points, length and width in µm |
| `crops/verified_random_seed2026_n30/selection.csv` | control random selection of 30 valves per sample (seed 2026, 240), same columns |
