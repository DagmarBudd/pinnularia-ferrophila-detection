# Detection, cropping and verification of *Pinnularia ferrophila* valves

Part 1 of the workflow of the Master's thesis **Phenotypic Plasticity of the Diatom *Pinnularia ferrophila* in Iron-Rich Mineral Springs** (Dagmar Marguerite Budd, Faculty of Science, Charles University, Prague, 2026).

| Part | Repository |
|---|---|
| 1. Detection and crops | **this repository** |
| 2. Outlines and landmarks | [thelandmarkmaker](https://github.com/DagmarBudd/thelandmarkmaker) |
| 3. Shape analyses and statistics | [pinnularia-ferrophila-analyses](https://github.com/DagmarBudd/pinnularia-ferrophila-analyses) |
| Data (photographs, labels, model weights, crops) | Zenodo: [10.5281/zenodo.25075548](https://doi.org/10.5281/zenodo.25075548) |

## What it does

A YOLOv8 detector finds *P. ferrophila* valves in light-microscope photographs (Olympus BX51, 100× objective, Canon EOS 700D, 3456 × 2304 px, 0.0642 µm/px). Each detected valve is cut out as a rotated crop of fixed size **384 × 1088 px** (apical axis vertical, no resizing). Crops are then verified by hand (accept / reject with reason, clicks on the apices, raphe turned to the right by 180° rotation), and an expert selection of 30 valves per sample is exported for landmarking (`selection.csv`).

Classes: 0 = *P. ferrophila* valve suitable for cropping (target), 1 = *P. ferrophila* girdle view, 2 = other diatoms, including *P. ferrophila* valves at the photograph edge or strongly overlapping. Detailed description: `docs/workflow.md`.
Grey + CLAHE images (clip 2.0, grid 8) are used **only by the detector**; crops are taken from the original colour photographs.

## Notebooks (Google Colab, `notebooks/`)

| Notebook | What it does | Key parameters |
|---|---|---|
| `DET_00_Preprocessing` | rotates photographs to portrait (with labels), reports near-duplicate images (dHash) | `TARGET='portrait'`, `DUP_HAMMING=4` |
| `DET_01_dataset_preparation_run_5` | grey + CLAHE, permanent train/val split stratified by locality (`split_assignment.csv`) | `VAL_RATIO=0.2`, `SEED=42` |
| `DET_02_training_run_5_ver_6` | YOLOv8 from COCO weights; `environment.json`, row in `metrics_log.csv` | `IMGSZ=1024`, `EPOCHS=300`, `PATIENCE=50`, `BATCH=8` |
| `DET_03_active_learning_run_4` | scores the unlabelled pool; 20 most uncertain (max 4 per locality) + 10 random images for annotation in makesense.ai | `N_SELECT=30`, `N_RANDOM=10`, `MAX_PER_LOC=4`, `CONF=0.25` |
| `DET_04_crop` | final model on the whole pool; angle from the box, rotation around the valve centre, fixed crop | `RUN_NAME=pinnularia_ferrophila_r5_v3`, `CROP_SIZE=(384,1088)` |
| `DET_05_verification` | manual verification, expert and random selection, `selection.csv` | `UM_PER_PX=0.0642`, `N_EXPERT_PER_LOC=30`, `SEED=2026` |

Notebooks 01–03 were run repeatedly, once per active-learning round (and 02 once per training); only the settings changed (round number, model size, seed). The repository contains the last run of each step; the suffix gives the round (`run_5`) and training version (`ver_6`). Results of all rounds and trainings (`metrics_log.csv`, `selection_log.csv` of each round, `args.yaml` and `environment.json` of each training) are in the Zenodo data.

Active learning: in each round the model scores a random batch of 15 unannotated images per locality and selects 20 uncertain + 10 random images. Cycle: 03 → correction in makesense.ai → copy to `raw_images/` + `yolo_labels/` → 01 → 02 → 03. Every round is trained **again from COCO weights** on all annotated images. Final model: `r5_v3` (YOLOv8n, seed 2), selected from six trainings `r5_v1`–`r5_v6` that differ only in model size and seed.

## Modules (`code/`)

| Module | Content |
|---|---|
| `config.py` | classes, colours, CLAHE settings, paths (`get_paths()`, `ensure_structure()`) |
| `image_utils.py` | grey + CLAHE (one function for training and inference), orientation |
| `label_utils.py` | reading, writing, rotating and drawing YOLO labels |
| `dataset_utils.py` | permanent split, near-duplicate groups (dHash), evaluation, `metrics_log` |
| `crop_utils.py` | angle from the YOLO box, rotation, fixed crop |
| `verif_utils.py` | verification table and window, expert and random selection, `selection.csv` |

## How to run

1. Copy `code/` to `MyDrive/pinnularia_ferrophila_project/code/` and put the photographs into `pool/<sample>/` (Zenodo data).
2. Open the notebooks in Google Colab (GPU for 02–04) and run them in the order 00 → 05; repeat 01 → 02 → 03 for every active-learning round.
3. Versions: `environment/requirements.txt` (Python 3.13.16, torch 2.14.1, OpenCV 4.14.0, ultralytics 8.4.61, GPU T4). Seeds: split 42, active learning 42, final model 2, random selection 2026 (details in `docs/reproducibility.md`).

The manual steps (annotation, verification, expert selection) cannot be replayed automatically; their results (`split_assignment.csv`, `verification.csv`, `selection.csv`) are in `logs/`, the images in the Zenodo data.

## Documentation and logs

| Folder | Content |
|---|---|
| `docs/workflow.md` | detailed description of every step, annotation rules, choice of the final model, limitations |
| `docs/reproducibility.md` | versions, seeds, training settings, known gaps |
| `docs/deviations_from_plan.md` | where the final workflow differs from the original project plan |
| `makesense/` | class list for makesense.ai and annotation notes |
| `logs/` | dataset split, settings and metrics of every training, active-learning selections, crop measurements, verification and expert/random selection (see `logs/README.md`) |
| `environment/requirements.txt` | Python packages |

Documentation of the whole thesis workflow: [pinnularia-ferrophila-analyses/docs](https://github.com/DagmarBudd/pinnularia-ferrophila-analyses/tree/main/docs).

## Licence

MIT (`LICENSE`).
