"""
label_utils.py
==============
YOLO annotation helpers: read/write .txt, box conversion and rotation,
drawing, conversion of model predictions, classes.txt for makesense.ai.

YOLO line format: <class> <x_center> <y_center> <width> <height>
(all coordinates normalised to 0-1 relative to image width/height)
"""

from pathlib import Path
import cv2

from config import (CLASS_NAMES, CLASS_COLORS,
                    DEFAULT_BOX_THICKNESS, DEFAULT_FONT_SCALE)


def read_yolo_label(label_path):
    """Read a YOLO .txt into a list of (cls, x, y, w, h) in normalised coordinates.

    Invalid lines are skipped silently: wrong number of values, zero size,
    or centre/size outside 0-1. Returns [] if the file does not exist.
    """
    out = []
    label_path = Path(label_path)
    if not label_path.exists():
        return out
    for line in open(label_path):
        parts = line.split()
        if len(parts) != 5:
            continue
        cls = int(parts[0])
        x, y, w, h = map(float, parts[1:])
        if not (0 <= x <= 1 and 0 <= y <= 1 and 0 < w <= 1 and 0 < h <= 1):
            continue
        out.append((cls, x, y, w, h))
    return out


def write_yolo_label(label_path, boxes):
    """Write a list of (cls, x, y, w, h) to a YOLO .txt (6 decimals, overwrites)."""
    lines = [f'{int(c)} {x:.6f} {y:.6f} {w:.6f} {h:.6f}' for c, x, y, w, h in boxes]
    Path(label_path).write_text('\n'.join(lines))


def rotate_yolo_boxes(boxes, k=1):
    """Rotate YOLO boxes by k*90 degrees clockwise (to follow a rotated image).

    For normalised coordinates, one 90 degree CW rotation is:
        x' = 1 - y,  y' = x,  w' = h,  h' = w

    Works for 5-element (cls, x, y, w, h) and 6-element (with conf) boxes;
    any extra elements such as conf are kept unchanged.
    """
    out = list(boxes)
    for _ in range(k % 4):
        rotated = []
        for box in out:
            cls, x, y, w, h, *extra = box
            rotated.append((cls, 1.0 - y, x, h, w, *extra))
        out = rotated
    return out


def yolo_to_xyxy(box_data, img_w, img_h):
    """Convert (cls, x, y, w, h, [conf]) to pixel corners (cls, x1, y1, x2, y2).

    Accepts 5- or 6-element boxes (conf is ignored). Corners are truncated
    to int and are not clipped to the image border.
    """
    cls, x, y, w, h, *extra = box_data
    x1 = int((x - w / 2) * img_w)
    y1 = int((y - h / 2) * img_h)
    x2 = int((x + w / 2) * img_w)
    y2 = int((y + h / 2) * img_h)
    return cls, x1, y1, x2, y2


def draw_boxes(img, boxes_norm, names=None, colors=None,
               thickness=None, font_scale=None):
    """Draw YOLO boxes on a copy of the image.

    Handles BOTH box formats:
      - 5 elements (cls, x, y, w, h)        -> label shows the class name
      - 6 elements (cls, x, y, w, h, conf)  -> label shows "name 0.87"

    Colours and names default to config (CLASS_COLORS, CLASS_NAMES);
    thickness and font_scale default to DEFAULT_BOX_THICKNESS / DEFAULT_FONT_SCALE.

    Args:
        img: BGR image
        boxes_norm: list of boxes (5 or 6 elements, normalised)
        names: dict {cls: name}
        colors: dict {cls: (B, G, R)}
        thickness: box line thickness in px
        font_scale: label font size
    Returns:
        copy of the image with boxes drawn (input is not modified)
    """
    names = names or CLASS_NAMES
    colors = colors or CLASS_COLORS
    thickness = DEFAULT_BOX_THICKNESS if thickness is None else thickness
    font_scale = DEFAULT_FONT_SCALE if font_scale is None else font_scale

    out = img.copy()
    H, W = out.shape[:2]
    for box in boxes_norm:
        cls, x1, y1, x2, y2 = yolo_to_xyxy(box, W, H)
        cls = int(cls)
        color = colors.get(cls, (255, 255, 255))   # unknown class -> white
        cv2.rectangle(out, (x1, y1), (x2, y2), color, thickness)

        # label text: class name, plus confidence if present (6th element)
        label = names.get(cls, str(cls))
        if len(box) >= 6:
            label = f'{label} {float(box[5]):.2f}'

        # text thickness scales with font_scale (minimum 1 px);
        # y is kept >= 20 so labels of boxes at the top edge stay visible
        text_th = max(1, int(round(font_scale * 2)))
        cv2.putText(out, label, (x1, max(20, y1 - 5)),
                    cv2.FONT_HERSHEY_SIMPLEX, font_scale, color, text_th)
    return out


def yolo_results_to_boxes(results_boxes):
    """Convert an Ultralytics Boxes object to a list of normalised
    (cls, x, y, w, h, conf) tuples - the same format as read_yolo_label + conf."""
    boxes_norm = []
    for box in results_boxes:
        coords = box.xywhn[0].tolist()       # x, y, w, h (normalised)
        cls = int(box.cls[0].item())
        conf = float(box.conf[0].item())
        boxes_norm.append((cls, *coords, conf))
    return boxes_norm


def write_classes_txt(path, names=None):
    """Write classes.txt for makesense.ai: one class name per line, ordered by
    index, so that imported annotations map to the right class.
    Returns the ordered list of names."""
    names = names or CLASS_NAMES
    ordered = [names[i] for i in sorted(names)]
    Path(path).write_text('\n'.join(ordered))
    return ordered


def info():
    """One-line list of the public functions in this module."""
    return ('label_utils: read/write YOLO, rotate_yolo_boxes, yolo_to_xyxy, '
            'draw_boxes (optional conf), yolo_results_to_boxes, write_classes_txt')
