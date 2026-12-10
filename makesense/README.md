# Annotation in makesense.ai

Images were annotated and predictions corrected in the free browser tool [makesense.ai](https://www.makesense.ai) (no installation, data stay in the browser).

1. Open makesense.ai → *Get started* → drop the images of the round (`active_learning/round_N/images/`).
2. Choose *Object detection* → *Load labels from file* → `labels.txt` (this folder). The order of the lines gives the YOLO class index: 0 = `pinnularia_ferrophila` (valve, target), 1 = `pinnularia_ferrophila_girdle` (girdle view), 2 = `diatoms_other`.
3. *Actions → Import annotations → YOLO*: load the predictions exported by `DET_03_active_learning` (rounds 2–5) and correct them; the 80 images of round 1 were annotated manually from scratch.
4. *Actions → Export annotations → YOLO* (zip with one `.txt` per image) → copy the images to `raw_images/` and the labels to `yolo_labels/` → `DET_01` → `DET_02` → `DET_03`.

**Annotation rule:** only good *P. ferrophila* valves suitable for cropping were labelled as class 0; valves at the photograph edge or strongly overlapping with other objects were labelled as class 2 (`diatoms_other`).
