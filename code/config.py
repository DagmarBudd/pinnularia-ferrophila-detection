"""
config.py
=========
Fixed constants and paths of the Pinnularia ferrophila project.

Only things that do NOT change between runs belong here (class names, image
formats, default CLAHE, folder structure). Parameters you tune per run
(CURRENT_ROUND, MODEL, VAL_RATIO, ...) belong in the CONFIG cell of each
notebook, NOT here.
"""

from pathlib import Path
from types import SimpleNamespace


# ============================================================
# CLASSES
# ============================================================
# Order MUST match dataset.yaml and classes.txt in makesense.ai.
# YOLO label files store only the index, so renaming a class here does not
# require re-annotation; changing the ORDER does.
CLASS_NAMES = {
    0: 'pinnularia_ferrophila',
    1: 'pinnularia_ferrophila_girdle',
    2: 'diatoms_other',   # renamed from 'diatoms-bad' (2026-11); index unchanged
}

# Box colours for visualisation, in BGR order (OpenCV convention, not RGB).
CLASS_COLORS = {
    0: (0, 255, 0),      # valve view - green
    1: (255, 0, 0),      # girdle view - blue
    2: (0, 0, 255),      # other diatoms / debris - red
}


# ============================================================
# IMAGE FORMATS
# ============================================================
# Matched case-insensitively against the file suffix.
IMG_EXTENSIONS = ('.jpg', '.jpeg', '.png', '.tif', '.tiff', '.bmp', '.webp')


# ============================================================
# PREPROCESSING - default CLAHE (rarely changed)
# ============================================================
DEFAULT_CLAHE_CLIP = 2.0   # contrast limit
DEFAULT_CLAHE_GRID = 8     # tile grid size (GRID x GRID tiles)


# ============================================================
# VISUALISATION - default box style (can be overridden per call)
# ============================================================
DEFAULT_BOX_THICKNESS = 3
DEFAULT_FONT_SCALE = 0.7


# Index of the target class (valve view of P. ferrophila). Fixed by index, not by
# name, so renaming classes in CLASS_NAMES cannot break crop selection.
TARGET_CLASS_INDEX = 0


def ferrophila_index():
    """Return the index of the target class (valve view)."""
    return TARGET_CLASS_INDEX


# ============================================================
# PATHS
# ============================================================
def get_paths(drive_root=None, project_name='pinnularia_ferrophila_project'):
    """Return all project paths as a namespace (dot access: P.raw_images).

    Args:
        drive_root: root folder, e.g. Path('/content/drive/MyDrive'). If None,
                    autodetect: Google Drive if /content/drive exists,
                    otherwise the current working directory.
        project_name: name of the project folder under drive_root.

    Returns:
        SimpleNamespace with: project, code, raw_images, yolo_labels, dataset,
        runs, pool, crops, archive, cache, active_learning, dataset_yaml,
        dhash_cache,
        split_assignment, metrics_log
    """
    if drive_root is None:
        drive_root = Path('/content/drive/MyDrive') if Path('/content/drive').exists() else Path('.')
    drive_root = Path(drive_root)
    base = drive_root / project_name

    return SimpleNamespace(
        # folders
        project=base,
        code=base / 'code',                        # these .py modules
        raw_images=base / 'raw_images',            # annotated images (flat)
        yolo_labels=base / 'yolo_labels',          # YOLO .txt labels, same stem as image
        dataset=base / 'dataset',                  # preprocessed train/val for YOLO
        runs=base / 'runs',                        # training outputs (weights, metrics)
        pool=base / 'pool',                        # all images, one subfolder per locality
        crops=base / 'crops',                      # valve crops
        archive=base / '_archive',                 # backups before destructive steps
        cache=base / '_cache',                     # recomputable caches (e.g. pool dHash), safe to delete
        active_learning=base / 'active_learning',  # per-round selections for correction
        # specific files
        dataset_yaml=base / 'dataset' / 'dataset.yaml',
        dhash_cache=base / '_cache' / 'pool_dhash.csv',  # near-duplicate hashes (03)
        split_assignment=base / 'dataset' / 'split_assignment.csv',  # persistent split
        metrics_log=base / 'metrics_log.csv',
    )


def ensure_structure(P):
    """Create all project folders that do not exist yet. Returns P unchanged."""
    for d in [P.project, P.code, P.raw_images, P.yolo_labels, P.dataset,
              P.runs, P.pool, P.crops, P.archive, P.cache, P.active_learning]:
        d.mkdir(parents=True, exist_ok=True)
    return P


def info():
    """One-line summary of the loaded configuration (printed in notebook init)."""
    return (f'config: {len(CLASS_NAMES)} classes, '
            f'CLAHE default clip={DEFAULT_CLAHE_CLIP}, '
            f'{len(IMG_EXTENSIONS)} supported formats')
