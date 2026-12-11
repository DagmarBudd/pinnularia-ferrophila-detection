# Reproducibility: detection and crops

| Item | Value |
|---|---|
| Environment | Google Colab, GPU T4 (notebooks 02–04) |
| Versions | Python 3.13.16, torch 2.14.1, OpenCV 4.14.0, `ultralytics==8.4.61` (pinned in every notebook that uses YOLO); every training writes `environment.json` |
| Seeds | train/val split 42; active learning 42 (scoring batch drawn with `SEED + ROUND`, so every round has a different but reproducible batch); trainings of rounds 1–5 seed 42; final model `r5_v3` seed 2; random selection of valves 2026 |
| Determinism | training ran with `deterministic: true` (`args.yaml`), but GPU training is not guaranteed bit-for-bit identical across hardware and drivers; re-training gives close, not identical metrics; the weights of `r5_v3` (Zenodo) are the reference |
| Split | permanent (`split_assignment.csv`), stratified by locality, `VAL_RATIO=0.2`; near-duplicate images (dHash, Hamming ≤ 4) never across the split |
| Training | from COCO weights in every round; 300 epochs, patience 50, imgsz 1024, batch 8, optimiser auto, lr0 0.01; augmentation: rotation ±180°, flips, `hsv_v`, mosaic, mixup |
| Final dataset | 200 annotated images after 5 rounds (80 + 4 × 30); val 48 images (79 boxes of the target class, `r5_val79`), the rest in train |
| Final trainings | `r5_v1`–`r5_v6`: YOLOv8n and YOLOv8s × seeds 42, 1, 2, otherwise identical; selected `r5_v3` (YOLOv8n, seed 2); selection on the same validation set is slightly optimistic |
| Cropping | `CONF=0.25`, angle from the YOLO box (`ANGLE_METHOD='box'`), rotation around the valve centre, fixed window 384 × 1088 px without resizing |
| Scale | 0.0642 µm/px (stage micrometer, Olympus BX51, 100×, 155.7 px per 10 µm) |
| Frozen | verification table from 10 Nov 2026 |

Training logs (`args.yaml`, `environment.json`, `results.csv`), `metrics_log.csv`, `split_assignment.csv`, `verification.csv` and `selection.csv` are in `logs/` of this repository; the weights of `r5_v3`, the photographs and the crops are in the Zenodo data.

## Known gaps

| # | Gap | Consequence |
|---|---|---|
| G1 | Parameter cells of the notebooks keep the **last edited** values, not always those of the final run (notebooks 01–03 were run once per round) | the final settings are in this file, in `logs/runs/*/args.yaml` and in `logs/metrics_log.csv` |
| G2 | The final model was chosen as the best of 6 runs **on the same validation set**; there is no separate test set | the reported mAP is slightly optimistic and is not a test performance |
| G6 | All paths are Google Colab / Drive (`/content/drive/MyDrive/...`) | set `DRIVE` in the first cell; all other paths come from `config.get_paths()` |

Full documentation of the whole workflow: [pinnularia-ferrophila-analyses/docs](https://github.com/DagmarBudd/pinnularia-ferrophila-analyses/tree/main/docs).
