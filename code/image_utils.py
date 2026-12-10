"""
image_utils.py
==============
Image helpers: finding files, preprocessing, orientation normalisation, unzip.

preprocess_grayscale_clahe() is the core function. It MUST be identical for
training and inference, which is why it lives in one shared place and both
dataset preparation (01) and prediction (03, 04) import it from here.
"""

from pathlib import Path
import cv2
import numpy as np

from config import IMG_EXTENSIONS, DEFAULT_CLAHE_CLIP, DEFAULT_CLAHE_GRID


def list_images(folder):
    """Sorted list of image files directly in `folder` (not recursive).

    Suffix match is case-insensitive and uses config.IMG_EXTENSIONS.
    Sorting makes the order deterministic across runs and platforms.

    Returns: list[Path] (empty if the folder does not exist)
    """
    folder = Path(folder)
    if not folder.exists():
        return []
    return sorted(
        p for p in folder.iterdir()
        if p.is_file() and p.suffix.lower() in IMG_EXTENSIONS
    )


def preprocess_grayscale_clahe(img, clahe_clip=DEFAULT_CLAHE_CLIP,
                               clahe_grid=DEFAULT_CLAHE_GRID):
    """BGR -> grayscale -> CLAHE -> 3-channel BGR.

    Grayscale removes colour differences between slides/lightings; CLAHE
    (local histogram equalisation) evens out contrast across the field.

    Args:
        img: BGR image from cv2.imread (a grayscale image is also accepted)
        clahe_clip: CLAHE contrast limit
        clahe_grid: tile size (grid x grid)
    Returns:
        3-channel BGR image with grayscale content (YOLO expects 3 channels)
    """
    if len(img.shape) == 3:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    else:
        gray = img.copy()

    clahe = cv2.createCLAHE(clipLimit=clahe_clip, tileGridSize=(clahe_grid, clahe_grid))
    enhanced = clahe.apply(gray)
    return cv2.cvtColor(enhanced, cv2.COLOR_GRAY2BGR)


def normalize_orientation(img, target='portrait'):
    """Unify image orientation by rotating 90 degrees clockwise if needed.

    Some images are portrait (e.g. 2304x3456), some landscape (3456x2304).
    This brings them all to the same orientation.

    WARNING: if you rotate an image, you must rotate its YOLO labels too
    (label_utils.rotate_yolo_boxes). That is why the function also returns
    whether the image was rotated.

    Args:
        img: BGR image
        target: 'landscape' (width >= height) or 'portrait' (height >= width)
    Returns:
        (out_img, rotated): possibly rotated image + bool (True = rotated 90 deg CW)
    """
    h, w = img.shape[:2]
    is_landscape = w >= h   # a square image counts as landscape

    if target == 'landscape' and not is_landscape:
        return cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE), True
    if target == 'portrait' and is_landscape:
        return cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE), True
    return img, False


def orient_for_display(img, target='portrait'):
    """Return only the re-oriented image, for plots and contact sheets.

    Does not touch files on disk and does not rotate labels, so use it only
    right before imshow / plotting.
    """
    out, _ = normalize_orientation(img, target=target)
    return out


def unzip_to(zip_path, dest_dir, flatten=True):
    """Extract a ZIP archive into dest_dir.

    Args:
        zip_path: path to the .zip
        dest_dir: target folder (created if missing)
        flatten: if True, ignore folders inside the ZIP and put every file
                 directly into dest_dir. Files with the same name in
                 different ZIP subfolders then overwrite each other.
    Returns:
        True if at least one file was extracted, otherwise False
        (also False when the ZIP does not exist - the step is skipped).
    """
    import zipfile
    zip_path = Path(zip_path)
    dest_dir = Path(dest_dir)
    if not zip_path.exists():
        print(f'⏭️  {zip_path.name} does not exist - skipping')
        return False
    dest_dir.mkdir(parents=True, exist_ok=True)
    count = 0
    with zipfile.ZipFile(zip_path) as zf:
        for member in zf.namelist():
            if member.endswith('/'):   # directory entry, nothing to write
                continue
            name = Path(member).name if flatten else member
            if not name:
                continue
            with zf.open(member) as src, open(dest_dir / name, 'wb') as out:
                out.write(src.read())
            count += 1
    print(f'✅ {zip_path.name}: extracted {count} files into {dest_dir.name}/')
    return count > 0


def info():
    """One-line list of the public functions in this module."""
    return ('image_utils: list_images, preprocess_grayscale_clahe, '
            'normalize_orientation, orient_for_display, unzip_to')
