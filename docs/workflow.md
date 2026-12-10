# Detailed workflow: from photographs to the selected valves

This document describes step by step how the detector was built and how the 240 valves for landmarking were obtained. Parameters are in the notebooks and in `reproducibility.md`; all numbers below come from `logs/metrics_log.csv` and the verification tables.

## 1. Material and photographs

Cleaned valves (H2O2 or HNO3, see the sample names) from 8 samples of 6 iron-rich mineral springs were mounted and photographed with an Olympus BX51 microscope (100× objective) and a Canon EOS 700D camera (3456 × 2304 px). A stage micrometer photographed with the same set-up gives **0.0642 µm/px** (155.7 px per 10 µm, one scale for all samples). The photographs of each sample form a *pool* (`pool/<sample>/`); the final pool had 547 photographs.

## 2. Preprocessing (`DET_00`)

All photographs are rotated to portrait once (labels are rotated with them) and backed up. Near-duplicate photographs (the same field photographed twice) are found with a perceptual hash (dHash, Hamming distance ≤ 4) and reported, so that they never end up on both sides of the train/val split.

## 3. Annotation and dataset (`DET_01`, makesense.ai)

Three classes were annotated with bounding boxes in makesense.ai (`makesense/`): 0 = *P. ferrophila* valve view (target), 1 = *P. ferrophila* girdle view, 2 = other diatoms. The target class was given **only to good valves suitable for cropping**; *P. ferrophila* valves at the photograph edge or strongly overlapping with other objects were annotated as class 2 (`diatoms_other`). The detector therefore learnt to find usable valves, not all *P. ferrophila* valves. The 80 images of the first round were annotated manually from scratch by the author. For the detector the images are converted to grey and contrast-enhanced with CLAHE (clip limit 2.0, 8 × 8 tiles); the same function is used in training and inference. CLAHE images are used **only by the detector**.

The train/val split is permanent (`logs/dataset/split_assignment.csv`): an image keeps its side in all later rounds, the split is stratified by locality (`VAL_RATIO = 0.2`, seed 42) and groups of near-duplicates stay together.

## 4. Training (`DET_02`)

YOLOv8 (Ultralytics 8.4.61) was trained from COCO weights at 1024 px for up to 300 epochs with early stopping (patience 50), batch 8, default optimiser and learning rate. Augmentation: rotation ±180°, horizontal and vertical flips, brightness (`hsv_v`), mosaic and mixup, because valves lie in any orientation. Every training writes its settings (`args.yaml`), versions (`environment.json`) and a row into `metrics_log.csv`.

## 5. Active learning (`DET_03`)

Annotation was done in rounds. In each round the current model scored a random batch of 15 unannotated images per locality (`PER_LOCALITY = 15`, batch drawn with seed `42 + round`) and from it selected **30 images**: 20 on which the model was most uncertain (at most 4 per locality, so that no locality dominates) and 10 at random (to avoid a biased dataset). Predictions for these images were exported to makesense.ai, corrected by hand and added to the dataset (`DET_03 → makesense.ai → DET_01 → DET_02`).

Each round was trained **again from COCO weights** on all annotated images (not fine-tuned from the previous model). After 5 rounds the dataset had **200 annotated images** (80 + 4 × 30; val 48 images, the remaining 152 in train). The validation set grew with every round (`r1_val20` … `r5_val79`, the number = boxes of the target class), so metrics of different rounds are only comparable on the same validation set:

| Model | Evaluated on `r5_val79` (48 images): mAP50 | mAP50–95 | AP50 *P. ferrophila* |
|---|---|---|---|
| `r1_v1` | 0.7464 | 0.5338 | 0.8693 |
| `r2_v1` | 0.8043 | 0.5806 | 0.9344 |
| `r3_v1` | 0.778 | 0.5455 | 0.941 |
| `r4_v1` | 0.7909 | 0.5435 | 0.9428 |
| `r5_v1` | 0.8011 | 0.5458 | 0.9151 |

The main benefit of active learning was faster annotation (the model pre-labelled the images); the table does not show a steady improvement with every round, and no claim of improvement is made.

## 6. Final model

On the final dataset six models were trained that differ only in size and seed (YOLOv8n and YOLOv8s × seeds 42, 1, 2):

| Training | Model | Seed | mAP50 | mAP50–95 | AP50 *P. ferrophila* |
|---|---|---|---|---|---|
| `r5_v1` | YOLOv8n | 42 | 0.8011 | 0.5458 | 0.9151 |
| `r5_v2` | YOLOv8n | 1 | 0.781 | 0.5358 | 0.9057 |
| **`r5_v3`** | **YOLOv8n** | **2** | **0.8286** | **0.586** | **0.9289** |
| `r5_v4` | YOLOv8s | 42 | 0.8013 | 0.5638 | 0.9155 |
| `r5_v5` | YOLOv8s | 1 | 0.8138 | 0.5627 | 0.9211 |
| `r5_v6` | YOLOv8s | 2 | 0.7729 | 0.538 | 0.8925 |

The larger model was not better and differences between seeds were as large as between sizes. `r5_v3` (highest mAP50) was used; because it was selected on the same validation set, its metrics are slightly optimistic. The detector was validated only on the localities of this study.

## 7. Crops (`DET_04`)

The final model was run on the whole pool (`CONF = 0.25`). For every detected valve the angle of the apical axis was taken from the box, the photograph was rotated around the valve centre and a fixed window of **384 × 1088 px** was cut **without resizing** (apical axis vertical), from the original colour photograph. Automatic flags (valve at the photograph edge, overlap with another object, class conflict, sharpness, possible duplicates) were stored only as hints for the verification. Geometry of every crop: `crop_meta.json`.

## 8. Verification and selection (`DET_05`)

Every crop was checked by hand in an interactive window: accept or reject with a reason (out of focus, duplicate, overlap, girdle view, photograph edge, other species, broken), click on both apices (recomputes axis, centre and length) and on the width, set the raphe side (the crop is rotated by 180° so that the raphe is on the right; never mirrored), and flag deformation (only gross teratologies were flagged; none were found).

Of 958 checked crops, 622 were accepted (515 photographs had at least one candidate crop, 439 at least one accepted valve). From the accepted valves an **expert selection of 30 valves per sample** (240) was made by the author according to the cleanliness of the valve and the quality and sharpness of the image. A random selection of 30 per sample (seed 2026) was drawn as a check: the two selections share 112 of 240 valves, and the length distributions of the selected and all accepted valves are compared in part 3 (notebook A9).

The output `selection.csv` (identity, apex and width clicks in crop pixels, length and width in µm, angle, detector confidence) is the input of [The Landmark Maker](https://github.com/DagmarBudd/thelandmarkmaker).

## 9. Limitations and possible improvements

- The target class mixes two decisions: species identity and suitability for morphometry. A two-step approach would be cleaner: first detect all *P. ferrophila* valves, then filter the usable ones (by a second classifier or by hand).
- The detector was validated only on the localities of this study and on a validation set that was also used to select the final model.
- Annotation was done by one person; inter-annotator agreement was not assessed.
