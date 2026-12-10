# Deviations from the original project plan (detection part)

| Original plan | What was done |
|---|---|
| Grey + CLAHE images for the whole workflow | CLAHE only for the detector; crops, outlines and landmarks come from the original colour photographs |
| Active learning: fine-tune the previous model after each correction | every round was trained **again from COCO weights** on all annotated images; selection per round = 20 most uncertain + 10 random images; final model `r5_v3` |
| Apical axis horizontal | apical axis **vertical** (crop 384 × 1088 px); polarity from the apex clicks, raphe turned to the right by 180° rotation (never mirroring) |
| Measurement and outline by classical computer vision (adaptive threshold, saturation mask, morphology) | the classical routine is kept in `crop_utils.measure_shell`, but the angle is taken from the YOLO box and length / width from manual clicks; the outline for landmarks is made by SAM in part 2 |
| ~80 annotated images | 80 images only in round 1; 200 after 5 rounds; crops from the whole pool |
| Measurements in µm | applies from the clean run (0.0642 µm/px); an earlier test version worked in pixels |
