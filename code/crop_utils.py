"""
crop_utils.py
=============
Geometry for the final valve crop (notebook 04_crop, also used by 05/05b):
- finding the angle of the valve's long (apical) axis
- rotating the valve to vertical
- measuring length / width
- computing a fixed crop size (percentile of all valves)
- cutting a fixed-size crop without resizing (scale is preserved)

Classical CV inside the YOLO box (hybrid approach): adaptive threshold +
saturation mask against coloured debris + morphology -> mask -> PCA.
"""

import cv2
import numpy as np


def long_axis_angle(contour):
    """Return the long-axis angle of a contour (degrees) via minAreaRect.

    Returns:
        (angle_deg, (length, width)) - raw minAreaRect angle and (length, width)
    """
    rect = cv2.minAreaRect(contour)
    (cx, cy), (w, h), angle = rect
    length, width = max(w, h), min(w, h)
    return angle, (length, width)


def angle_to_vertical(rect):
    """From a minAreaRect, return the angle by which the image must be rotated
    so that the long axis stands VERTICAL. Works across OpenCV versions
    (tested on angles 0-180 degrees).

    Args:
        rect: output of cv2.minAreaRect (((cx, cy), (w, h), angle))
    Returns:
        angle in degrees for cv2.getRotationMatrix2D
    """
    (cx, cy), (w, h), angle = rect
    if w < h:
        return angle          # long axis is already closer to vertical
    else:
        return angle - 90     # long axis is horizontal -> add 90 degrees


def measure_from_box(img_bin, box_xyxy):
    """Measure length/width/angle of the object in a box (largest contour + minAreaRect).

    Args:
        img_bin: binary image (object = white)
        box_xyxy: (x1, y1, x2, y2) region of interest
    Returns:
        dict {length, width, angle_vertical, center_global} or None
        - angle_vertical: rotation angle that makes the long axis vertical
        - center_global: object centre in coordinates of the WHOLE image
    """
    x1, y1, x2, y2 = box_xyxy
    roi = img_bin[y1:y2, x1:x2]
    if roi.size == 0:
        return None
    contours, _ = cv2.findContours(roi, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    c = max(contours, key=cv2.contourArea)
    rect = cv2.minAreaRect(c)
    (cx, cy), (w, h), _ = rect
    length, width = max(w, h), min(w, h)
    angle_v = angle_to_vertical(rect)
    # centre in global coordinates (add the box offset)
    center_global = (cx + x1, cy + y1)
    return {'length': length, 'width': width,
            'angle_vertical': angle_v, 'center_global': center_global}


def saturation_keep_mask(roi_bgr, dilate_iter=2):
    """Mask of LOW-saturation regions (the V1 trick against debris).

    Debris (yellow-brown iron particles) has high saturation; diatom valves
    (glassy, transparent) have low saturation. Otsu on the HSV S channel keeps
    only low-saturation regions (valves) and removes coloured debris.
    The mask is dilated so valve edges are not cut off.

    Returns: mask (255 = keep, 0 = debris), or None if the input is not colour
    """
    if roi_bgr is None or len(roi_bgr.shape) != 3:
        return None
    hsv = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2HSV)
    s = hsv[:, :, 1]
    _, sat_bin = cv2.threshold(s, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    keep = cv2.bitwise_not(sat_bin)   # low saturation = valve
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    keep = cv2.dilate(keep, k, iterations=dilate_iter)
    return keep


def clean_mask(roi_gray, roi_bgr=None, morph_kernel=5, close_iter=2, open_iter=1,
               use_adaptive=True, adapt_block=51, adapt_C=5, erode_iter=0,
               normalize_contrast=True):
    """Build a clean binary mask of the valve (V1 style).

    Steps: (optional contrast normalisation) -> (adaptive) threshold ->
    saturation mask against debris (if BGR given) -> close (fills gaps) ->
    open (removes noise) -> optional erosion (splits thinly touching valves).

    Args:
        roi_gray: grayscale ROI (used for thresholding)
        roi_bgr: BGR ROI (for the saturation mask against coloured debris); optional
        morph_kernel: size of the elliptical structuring element (px)
        close_iter, open_iter: iterations of morphological close / open
        use_adaptive: True = adaptive Gaussian threshold, False = Otsu
        adapt_block: block size of the adaptive threshold (forced odd)
        adapt_C: constant subtracted in the adaptive threshold
        erode_iter: erosion iterations (0 = off; >0 separates touching valves)
        normalize_contrast: CLAHE before thresholding - helps PALE valves
                            (weak contrast to background) without hurting clear ones
    Returns: binary mask (uint8, object = 255)
    """
    # contrast normalisation helps pale valves (boosts a weak signal).
    # Note: this local CLAHE (clip 3.0) is separate from the YOLO preprocessing
    # in image_utils.preprocess_grayscale_clahe (clip 2.0).
    src = roi_gray
    if normalize_contrast:
        clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
        src = clahe.apply(roi_gray)

    if use_adaptive:
        block = adapt_block if adapt_block % 2 == 1 else adapt_block + 1
        b = cv2.adaptiveThreshold(src, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                  cv2.THRESH_BINARY_INV, blockSize=block, C=adapt_C)
    else:
        _, b = cv2.threshold(src, 0, 255,
                             cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    if roi_bgr is not None:
        sat = saturation_keep_mask(roi_bgr)
        if sat is not None:
            b = cv2.bitwise_and(b, sat)

    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (morph_kernel, morph_kernel))
    b = cv2.morphologyEx(b, cv2.MORPH_CLOSE, k, iterations=close_iter)
    b = cv2.morphologyEx(b, cv2.MORPH_OPEN, k, iterations=open_iter)
    if erode_iter > 0:
        b = cv2.erode(b, k, iterations=erode_iter)
    return b


def _score_contour(cnt, roi_center, min_area, ref_area=None):
    """Score a contour when choosing the target valve.

    Combines: ellipticity (a valve is roughly an ellipse), closeness to the ROI
    centre (YOLO centres the target), and a penalty for a too large contour
    (a cluster of several valves).

    Args:
        cnt: OpenCV contour
        roi_center: (x, y) centre of the ROI
        min_area: contours smaller than this are ignored
        ref_area: reference area of one valve (median). A contour much larger
                  than this (a cluster) is penalised.
    Returns (score, ellipticity), or (None, 0) if the contour is too small.
    """
    area = cv2.contourArea(cnt)
    if area < min_area:
        return None, 0.0
    M = cv2.moments(cnt)
    if M['m00'] == 0:
        return None, 0.0
    ccx, ccy = M['m10'] / M['m00'], M['m01'] / M['m00']
    dist = ((ccx - roi_center[0]) ** 2 + (ccy - roi_center[1]) ** 2) ** 0.5

    # ellipticity: contour area vs area of the fitted ellipse (valve ~ 1.0)
    ellipticity = 0.0
    if len(cnt) >= 5:
        (_, _), (ema, eMA), _ = cv2.fitEllipse(cnt)
        ell_area = np.pi * (ema / 2) * (eMA / 2)
        if ell_area > 0:
            ellipticity = min(area, ell_area) / max(area, ell_area)

    # penalty for a too large contour (cluster of valves)
    size_pen = 0.0
    if ref_area and ref_area > 0 and area > 1.6 * ref_area:
        # soft penalty growing with how much the area exceeds the reference
        size_pen = min(0.6, 0.3 * (area / ref_area - 1.6))

    # score: ellipticity raises it; distance from centre and size lower it.
    # Distance is normalised by (cx + cy) of the ROI so the score is size-free.
    score = ellipticity - 0.5 * (dist / (roi_center[0] + roi_center[1] + 1e-6)) - size_pen
    return score, ellipticity


def measure_shell(roi_gray, roi_bgr=None, box_offset=(0, 0), roi_shrink=0.12,
                  ref_area=None, sep_iter=1):
    """ACCURATE valve measurement via PCA - centre, angle, length, width from one computation.

    Replaces the fitEllipse + minAreaRect + bbox mix with one consistent method:
      - centroid of mask pixels -> precise centre (more stable than the bbox)
      - principal axis (PCA) -> angle, sub-pixel and smooth
      - range of projections onto the axes -> length/width from the SAME pixels
    Measured on the ORIGINAL (unrotated) image, so the final crop needs only
    one rotation (half the interpolation blur of a double rotation).
    No erosion for measurement (erosion systematically shrinks the size);
    erosion is used ONLY to SELECT the contour in a cluster, then the size is
    measured on the non-eroded mask of the selected contour.

    Args:
        roi_gray: grayscale crop of the YOLO box
        roi_bgr: BGR crop of the box (for the saturation mask against debris)
        box_offset: (x1, y1) of the box -> converts to global coordinates
        roi_shrink: fraction trimmed from each ROI edge (cuts off neighbours
                    touching the box border)
        ref_area: reference valve area (cluster penalty during selection)
        sep_iter: erosion used ONLY to separate clusters when selecting the
                  contour (not for measurement)
    Returns:
        dict {length, width, angle_vertical, center_global, fill_ratio, contrast}
        or None. length/width are in px (convert to um with the scale bar).
    """
    h, w = roi_gray.shape[:2]
    ox, oy = box_offset

    # shrink the ROI to its central part
    sx, sy = int(w * roi_shrink), int(h * roi_shrink)
    if w - 2*sx > 5 and h - 2*sy > 5:
        roi = roi_gray[sy:h - sy, sx:w - sx]
        roi_c = roi_bgr[sy:h - sy, sx:w - sx] if roi_bgr is not None else None
        sub_off_x, sub_off_y = sx, sy
    else:
        roi, roi_c = roi_gray, roi_bgr
        sub_off_x, sub_off_y = 0, 0

    # mask WITHOUT erosion (for measurement) - erosion shrinks the size
    mask_measure = clean_mask(roi, roi_bgr=roi_c, erode_iter=0)
    # mask WITH erosion only for contour selection (separates touching clusters)
    mask_select = clean_mask(roi, roi_bgr=roi_c, erode_iter=sep_iter) if sep_iter else mask_measure

    contours, _ = cv2.findContours(mask_select, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None

    roi_center = (roi.shape[1] / 2, roi.shape[0] / 2)
    min_area = 0.02 * roi.shape[0] * roi.shape[1]   # ignore small noise (<2 % of ROI)

    best, best_score = None, -1e9
    for cnt in contours:
        score, _ = _score_contour(cnt, roi_center, min_area, ref_area=ref_area)
        if score is not None and score > best_score:
            best, best_score = cnt, score
    if best is None:
        best = max(contours, key=cv2.contourArea)   # fallback: largest contour

    # The selected contour comes from the eroded mask (to separate clusters), but
    # measurement must use the NON-eroded mask - find the matching contour there
    # by nearest centroid.
    M_sel = cv2.moments(best)
    if M_sel['m00'] == 0:
        return None
    sel_cx, sel_cy = M_sel['m10'] / M_sel['m00'], M_sel['m01'] / M_sel['m00']

    meas_contours, _ = cv2.findContours(mask_measure, cv2.RETR_EXTERNAL,
                                        cv2.CHAIN_APPROX_SIMPLE)
    measured = None
    if meas_contours:
        # non-eroded contour whose centroid is closest to the selected one
        best_meas, best_d = None, 1e18
        for mc in meas_contours:
            Mm = cv2.moments(mc)
            if Mm['m00'] == 0:
                continue
            mcx, mcy = Mm['m10'] / Mm['m00'], Mm['m01'] / Mm['m00']
            d = (mcx - sel_cx) ** 2 + (mcy - sel_cy) ** 2
            if d < best_d:
                best_meas, best_d = mc, d
        if best_meas is not None:
            measured = np.zeros_like(mask_measure)
            cv2.drawContours(measured, [best_meas], -1, 255, -1)
    if measured is None:
        # fallback: filled selected contour (eroded, so slightly smaller)
        measured = np.zeros_like(mask_select)
        cv2.drawContours(measured, [best], -1, 255, -1)

    # PCA on the pixels of the (non-eroded) mask
    ys, xs = np.where(measured > 0)
    if len(xs) < 10:
        return None
    pts = np.column_stack([xs, ys]).astype(np.float64)
    mean = pts.mean(axis=0)
    pts_c = pts - mean
    cov = np.cov(pts_c.T)
    # guard: nearly singular matrix (extremely thin fragment)
    if not np.all(np.isfinite(cov)):
        return None
    eigvals, eigvecs = np.linalg.eigh(cov)   # eigenvalues in ascending order
    if eigvals[-1] <= 1e-6:
        return None
    major = eigvecs[:, -1]   # apical (long) axis
    minor = eigvecs[:, -2]   # transapical (short) axis

    angle_major = np.degrees(np.arctan2(major[1], major[0]))
    # rotation that makes the major axis vertical (verified empirically: rot = major - 90),
    # wrapped to -90..90
    angle_v = angle_major - 90.0
    while angle_v > 90:
        angle_v -= 180
    while angle_v < -90:
        angle_v += 180

    # length / width = extent of pixel projections onto the two axes
    proj_major = pts_c @ major
    proj_minor = pts_c @ minor
    length = float(proj_major.max() - proj_major.min())
    width = float(proj_minor.max() - proj_minor.min())

    # --- detection quality metrics ---
    # fill ratio: mask pixels vs area of the bounding rectangle (L x W).
    # A full ellipse gives ~0.79; low values = holey/incomplete mask (weak detection).
    bbox_area = max(length * width, 1.0)
    fill_ratio = float(len(xs) / bbox_area)
    # valve contrast: background (outside mask) minus valve (inside mask), median grey
    inside = roi[measured > 0]
    outside = roi[measured == 0]
    if inside.size > 0 and outside.size > 0:
        contrast = float(np.median(outside) - np.median(inside))
    else:
        contrast = 0.0

    gx, gy = ox + sub_off_x, oy + sub_off_y
    return {'length': length, 'width': width, 'angle_vertical': angle_v,
            'center_global': (mean[0] + gx, mean[1] + gy),
            'fill_ratio': round(fill_ratio, 3), 'contrast': round(contrast, 1)}


def measure_ellipse(roi_gray, roi_bgr=None, box_offset=(0, 0), roi_shrink=0.12,
                    erode_iter=1, ref_area=None):
    """[DEPRECATED] fitEllipse measurement - kept for backward compatibility.
    Use measure_shell (PCA) instead: more accurate and consistent.
    """
    h, w = roi_gray.shape[:2]
    ox, oy = box_offset

    # shrink ROI to its central part (cuts off neighbours at the box border)
    sx, sy = int(w * roi_shrink), int(h * roi_shrink)
    if w - 2*sx > 5 and h - 2*sy > 5:
        roi = roi_gray[sy:h - sy, sx:w - sx]
        roi_c = roi_bgr[sy:h - sy, sx:w - sx] if roi_bgr is not None else None
        sub_off_x, sub_off_y = sx, sy
    else:
        roi, roi_c = roi_gray, roi_bgr
        sub_off_x, sub_off_y = 0, 0

    mask = clean_mask(roi, roi_bgr=roi_c, erode_iter=erode_iter)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None

    roi_center = (roi.shape[1] / 2, roi.shape[0] / 2)
    min_area = 0.02 * roi.shape[0] * roi.shape[1]   # ignore small noise

    # pick the contour with the highest score (centre + ellipticity - size)
    best, best_score = None, -1e9
    for cnt in contours:
        score, _ = _score_contour(cnt, roi_center, min_area, ref_area=ref_area)
        if score is not None and score > best_score:
            best, best_score = cnt, score
    if best is None:
        best = max(contours, key=cv2.contourArea)   # fallback

    # global offset = box offset + ROI shrink
    gx, gy = ox + sub_off_x, oy + sub_off_y

    if len(best) >= 5:
        (cx, cy), (ma, MA), angle = cv2.fitEllipse(best)
        length, width = max(ma, MA), min(ma, MA)
        # fitEllipse 'angle' = orientation of the main axis. Rotating BY +angle
        # makes the long axis vertical (verified on angles 0-160 degrees).
        angle_v = angle
        if length < width:
            rect = cv2.minAreaRect(best)
            (cx, cy), (rw, rh), _ = rect
            length, width = max(rw, rh), min(rw, rh)
            angle_v = angle_to_vertical(rect)
    else:
        rect = cv2.minAreaRect(best)
        (cx, cy), (rw, rh), _ = rect
        length, width = max(rw, rh), min(rw, rh)
        angle_v = angle_to_vertical(rect)

    return {'length': length, 'width': width,
            'angle_vertical': angle_v, 'center_global': (cx + gx, cy + gy)}



def _valve_rect_score(grad, cx, cy, theta_deg, length, width):
    """Mean gradient energy inside a rotated rectangle minus half of the energy on
    its flanks. High when the rectangle lies on the valve (striae, outline)."""
    t = np.deg2rad(theta_deg)
    ax, ay = np.sin(t), -np.cos(t)          # along the valve (towards its top end)
    nx, ny = np.cos(t), np.sin(t)           # across the valve
    h, w = grad.shape
    ys, xs = np.mgrid[0:h, 0:w]
    px, py = xs - cx, ys - cy
    a = px * ax + py * ay
    n = px * nx + py * ny
    inside = (np.abs(a) <= length / 2) & (np.abs(n) <= width / 2)
    flank = (np.abs(a) <= length / 2) & (np.abs(n) > width / 2) & (np.abs(n) <= width)
    if inside.sum() < 50:
        return -1e9
    return float(grad[inside].mean() - 0.5 * (grad[flank].mean() if flank.any() else 0.0))


def angle_from_box(gray, box_xyxy, lw_ratio=4.0, refine=12, step=1.0, pad=0.15, ds=4):
    """Valve tilt and length from the shape of a TIGHT detection box (v7).

    Why: measure_shell trims 12 % from each side of the box (roi_shrink). For a
    tilted valve in an almost square box this cuts off the valve ends, and the
    PCA angle of the remaining blob is pulled towards 0 / 90 deg (first full
    run: errors of 10-40 deg). The box itself holds the tilt.

    A valve of length L, width W = L / lw_ratio, tilted by t from vertical has a
    box of  bw = L sin t + W cos t,  bh = L cos t + W sin t.
    1. |t| from bw / bh (lw_ratio = typical length/width of the valve);
    2. sign ('/' or '\\') and a +-refine deg correction: the rotated rectangle
       L x W with the highest gradient energy (valve outline and striae).

    Args:
        gray: grey image (full photo)
        box_xyxy: detection box in image coordinates
        lw_ratio: expected valve length / width (P. ferrophila ~4)
    Returns:
        dict {angle_vertical, center_global, length, abs_angle_box, score}
        angle_vertical uses the same convention as measure_shell / get_rotated_patch
        (+ = top end tilted to the right). length = valve length estimated from
        the box (px), not a measurement.
    """
    x1, y1, x2, y2 = [float(v) for v in box_xyxy]
    bw, bh = max(x2 - x1, 1.0), max(y2 - y1, 1.0)
    r = 1.0 / lw_ratio
    ts = np.deg2rad(np.arange(0.0, 90.01, 0.25))
    pred = (np.sin(ts) + r * np.cos(ts)) / (np.cos(ts) + r * np.sin(ts))
    t0 = float(np.rad2deg(ts[np.argmin(np.abs(pred - bw / bh))]))
    tr = np.deg2rad(t0)
    length = max(bh / (np.cos(tr) + r * np.sin(tr)), bw / (np.sin(tr) + r * np.cos(tr)))
    length = min(length, float(np.hypot(bw, bh)))

    H, W = gray.shape[:2]
    X1, Y1 = int(max(0, x1 - pad * bw)), int(max(0, y1 - pad * bh))
    X2, Y2 = int(min(W, x2 + pad * bw)), int(min(H, y2 + pad * bh))
    patch = gray[Y1:Y2, X1:X2]
    center = ((x1 + x2) / 2, (y1 + y2) / 2)
    if patch.size == 0:
        return {'angle_vertical': t0, 'center_global': center, 'length': length,
                'abs_angle_box': t0, 'score': float('nan')}
    patch = cv2.resize(patch, None, fx=1 / ds, fy=1 / ds, interpolation=cv2.INTER_AREA).astype(np.float32)
    gx = cv2.Sobel(patch, cv2.CV_32F, 1, 0)
    gy = cv2.Sobel(patch, cv2.CV_32F, 0, 1)
    grad = cv2.GaussianBlur(np.hypot(gx, gy), (0, 0), 2)
    cx, cy = (center[0] - X1) / ds, (center[1] - Y1) / ds
    Ld, Wd = 0.9 * length / ds, length * r / ds
    best_s, best_t = -1e18, t0
    for sgn in (1, -1):
        for d in np.arange(-refine, refine + 1e-6, step):
            th = sgn * t0 + d
            s = _valve_rect_score(grad, cx, cy, th, Ld, Wd)
            if s > best_s:
                best_s, best_t = s, th
    return {'angle_vertical': float(best_t), 'center_global': center, 'length': float(length),
            'abs_angle_box': t0, 'score': float(best_s)}


def rotate_reflect(img, angle, center):
    """Rotate the image by `angle` around `center`, with a REFLECT border.

    For valves near the image edge the border is filled with a mirror image,
    so it blends in naturally with no empty corner. Taken from the V1 approach.
    """
    h, w = img.shape[:2]
    M = cv2.getRotationMatrix2D((float(center[0]), float(center[1])), angle, 1.0)
    return cv2.warpAffine(img, M, (w, h),
                          flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)


def get_rotated_patch(img, center, angle, crop_w, crop_h, shift=(0, 0)):
    """Cut an aligned crop (V1 style): reflect padding -> rotation -> crop.

    Padding by the crop size around the whole image guarantees that even a valve
    right at the edge has enough material around it: the crop is ALWAYS full,
    the border blends in (mirrored), no empty corners or artificial fill.
    Note: the mirrored border is image content that is not real - masks built
    on such a crop may pick up mirrored structures near the edge.

    Args:
        img: source image (BGR)
        center: (cx, cy) valve centre in original image coordinates
        angle: rotation angle (degrees) that makes the valve vertical
        crop_w, crop_h: crop size (no resize - scale is preserved)
        shift: (dx, dy) shift in CROP coordinates (after rotation):
               +dx = object moves right, +dy = object moves down.
               Independent of the rotation angle.
    Returns:
        crop of crop_h x crop_w x 3, or None if inputs are degenerate
    """
    # guard: degenerate size
    if crop_w <= 0 or crop_h <= 0:
        return None
    h, w = img.shape[:2]
    cx, cy = float(center[0]), float(center[1])
    # guard: invalid centre (NaN / inf)
    if not (np.isfinite(cx) and np.isfinite(cy)):
        return None

    pad = max(crop_w, crop_h)
    img_padded = cv2.copyMakeBorder(img, pad, pad, pad, pad, cv2.BORDER_REFLECT)
    ph, pw = img_padded.shape[:2]
    pcx, pcy = cx + pad, cy + pad

    M = cv2.getRotationMatrix2D((pcx, pcy), angle, 1.0)
    rotated = cv2.warpAffine(img_padded, M, (pw, ph), flags=cv2.INTER_LINEAR)

    # shift in CROP coordinates (after rotation). +dx moves the object right,
    # so the window moves left (hence -dx). Same for dy.
    dx, dy = shift
    x1 = int(round(pcx - crop_w / 2 - dx))
    y1 = int(round(pcy - crop_h / 2 - dy))
    # clamp into the valid area so the slice is never empty
    x1 = max(0, min(x1, pw - crop_w))
    y1 = max(0, min(y1, ph - crop_h))
    patch = rotated[y1:y1 + crop_h, x1:x1 + crop_w]
    if patch.size == 0:
        return None
    return patch


def refine_after_rotation(img, center, angle, work_size=None, roi_bgr_full=None):
    """After rotation, re-measure the valve mask for a PRECISE centre and size.

    Idea: a rough angle (from fitEllipse) makes the valve vertical; then the mask
    is measured again in the straightened image -> precise centre (re-centring
    both sideways and up/down) and precise size (from the mask bounding box,
    not from an approximated ellipse).

    Steps: rotate around `center` -> cut a working area around it ->
    mask (with saturation) -> best central contour -> bounding box.

    Args:
        img: source BGR image
        center: rough centre (from measure_ellipse) in img coordinates
        angle: rotation angle to vertical
        work_size: (w, h) of the working area; if None it is estimated
        roi_bgr_full: unused (reserved)
    Returns:
        dict {center_global, length, width, angle_correction} in coordinates of
        the ORIGINAL img, or None on failure (the caller keeps rough values)
    """
    h, w = img.shape[:2]
    pad = max(w, h)
    img_padded = cv2.copyMakeBorder(img, pad, pad, pad, pad, cv2.BORDER_REFLECT)
    pcx, pcy = center[0] + pad, center[1] + pad
    M = cv2.getRotationMatrix2D((float(pcx), float(pcy)), angle, 1.0)
    rotated = cv2.warpAffine(img_padded, M,
                             (img_padded.shape[1], img_padded.shape[0]),
                             flags=cv2.INTER_LINEAR)

    # working area around the centre (large enough to contain the whole valve)
    if work_size is None:
        ws = int(pad)        # generous area
        ww, wh = ws, ws
    else:
        ww, wh = int(work_size[0] * 1.6), int(work_size[1] * 1.6)
    wx1 = int(round(pcx - ww / 2)); wy1 = int(round(pcy - wh / 2))
    wx1 = max(0, min(wx1, rotated.shape[1] - ww))
    wy1 = max(0, min(wy1, rotated.shape[0] - wh))
    work = rotated[wy1:wy1 + wh, wx1:wx1 + ww]
    if work.size == 0:
        return None

    work_gray = cv2.cvtColor(work, cv2.COLOR_BGR2GRAY)
    mask = clean_mask(work_gray, roi_bgr=work, erode_iter=1)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None

    # choose the contour closest to the centre of the working area (the valve)
    wc = (work.shape[1] / 2, work.shape[0] / 2)
    min_area = 0.01 * work.shape[0] * work.shape[1]
    best, best_score = None, -1e9
    for cnt in contours:
        score, _ = _score_contour(cnt, wc, min_area)
        if score is not None and score > best_score:
            best, best_score = cnt, score
    if best is None:
        return None

    bx, by, bw, bh = cv2.boundingRect(best)
    # precise bbox centre in the working area
    cx_w, cy_w = bx + bw / 2, by + bh / 2
    # size: the valve is vertical -> height = length, width = width.
    # Note: measured on an ERODED mask (erode_iter=1), so slightly too small.
    length, width = max(bw, bh), min(bw, bh)

    # residual angle: if the valve is still slightly tilted after rotation,
    # measure it and return a correction (fine-tuning beyond the rough angle)
    angle_correction = 0.0
    if len(best) >= 5:
        (_, _), (rma, rMA), rang = cv2.fitEllipse(best)
        # rang = orientation in the (already straightened) working area; ideally ~0 or ~180.
        # Map to -90..90 (deviation from vertical).
        resid = rang if rang <= 90 else rang - 180
        # apply only a small correction (within +-20 deg); larger means a bad mask
        if abs(resid) <= 20:
            angle_correction = resid

    # map the centre back to coordinates of the ORIGINAL img (inverse rotation, remove pad)
    cx_rot, cy_rot = cx_w + wx1, cy_w + wy1
    Minv = cv2.getRotationMatrix2D((float(pcx), float(pcy)), -angle, 1.0)
    px = Minv[0, 0] * cx_rot + Minv[0, 1] * cy_rot + Minv[0, 2]
    py = Minv[1, 0] * cx_rot + Minv[1, 1] * cy_rot + Minv[1, 2]
    gx, gy = px - pad, py - pad

    return {'center_global': (gx, gy), 'length': float(length),
            'width': float(width), 'angle_correction': float(angle_correction)}


def compute_crop_size(lengths, widths, percentile=95, margin=0.15, round_to=10):
    """Compute one fixed crop size from the measured sizes of all valves.

    Uses a percentile (not the max), which is robust to wrong/extreme detections.
    Valves above the percentile can be cut at the crop edge - check them.

    Args:
        lengths, widths: lists of measured lengths and widths (px)
        percentile: percentile to use (default 95)
        margin: extra margin (0.15 = +15 %)
        round_to: round up to a multiple of this (tidy numbers)
    Returns:
        (crop_w, crop_h) in pixels
    """
    # guard: drop invalid values (NaN, <= 0)
    lengths = [v for v in lengths if np.isfinite(v) and v > 0]
    widths = [v for v in widths if np.isfinite(v) and v > 0]
    if not lengths or not widths:
        raise ValueError('compute_crop_size: no valid sizes (empty or zeros)')

    L = np.percentile(lengths, percentile) * (1 + margin)
    W = np.percentile(widths, percentile) * (1 + margin)

    def _round(v):
        return max(round_to, int(np.ceil(v / round_to) * round_to))

    # the valve stands vertical: height = length, width = width
    return _round(W), _round(L)


def crop_fixed(img, center, crop_w, crop_h, border_value=(255, 255, 255)):
    """Cut a fixed rectangle (crop_w x crop_h) around the centre. NO resize.

    If the crop extends beyond the image, the rest is filled with border_value
    (keeps the fixed size and the scale).
    """
    cx, cy = int(center[0]), int(center[1])
    half_w, half_h = crop_w // 2, crop_h // 2

    # target canvas
    canvas = np.full((crop_h, crop_w, 3), border_value, dtype=img.dtype)

    # source area (clipped to the image)
    x1, y1 = cx - half_w, cy - half_h
    x2, y2 = x1 + crop_w, y1 + crop_h

    sx1, sy1 = max(0, x1), max(0, y1)
    sx2, sy2 = min(img.shape[1], x2), min(img.shape[0], y2)

    # where it goes in the canvas
    dx1, dy1 = sx1 - x1, sy1 - y1
    dx2, dy2 = dx1 + (sx2 - sx1), dy1 + (sy2 - sy1)

    canvas[dy1:dy2, dx1:dx2] = img[sy1:sy2, sx1:sx2]
    return canvas


def estimate_bg_color(img, margin=20):
    """Estimate the background colour from a frame along the image border.

    In microscopy the border is mostly background: take a frame `margin` px
    thick and compute the median (more robust to objects at the edge than the mean).

    Returns: (B, G, R) tuple
    """
    h, w = img.shape[:2]
    m = min(margin, h // 4, w // 4)
    if m < 1:
        m = 1
    top = img[:m, :].reshape(-1, img.shape[2])
    bottom = img[-m:, :].reshape(-1, img.shape[2])
    left = img[:, :m].reshape(-1, img.shape[2])
    right = img[:, -m:].reshape(-1, img.shape[2])
    frame = np.vstack([top, bottom, left, right])
    med = np.median(frame, axis=0)
    return tuple(int(v) for v in med)


def box_touches_edge(box_xyxy, img_w, img_h, tol=2):
    """True if the detection box touches the image border (the valve may be incomplete).

    Args:
        box_xyxy: (x1, y1, x2, y2)
        img_w, img_h: image size in px
        tol: tolerance in px (how close to the border counts as touching)
    """
    x1, y1, x2, y2 = box_xyxy
    return (x1 <= tol or y1 <= tol or x2 >= img_w - tol or y2 >= img_h - tol)


def crop_fixed_blurred(img, center, crop_w, crop_h, bg_color, blur_ksize=21):
    """Like crop_fixed, but the fill beyond the image border = bg_color + soft blur.

    The fill is VISUAL ONLY - the valve is measured on the original before cropping.

    Steps: fill the canvas with bg_color, paste the real part of the image, and
    softly blur the fill areas (where there was no real image) so the transition
    is not sharp.
    """
    cx, cy = int(center[0]), int(center[1])
    half_w, half_h = crop_w // 2, crop_h // 2

    canvas = np.full((crop_h, crop_w, 3), bg_color, dtype=img.dtype)
    mask_real = np.zeros((crop_h, crop_w), dtype=np.uint8)  # 1 = real image

    x1, y1 = cx - half_w, cy - half_h
    x2, y2 = x1 + crop_w, y1 + crop_h
    sx1, sy1 = max(0, x1), max(0, y1)
    sx2, sy2 = min(img.shape[1], x2), min(img.shape[0], y2)
    dx1, dy1 = sx1 - x1, sy1 - y1
    dx2, dy2 = dx1 + (sx2 - sx1), dy1 + (sy2 - sy1)

    canvas[dy1:dy2, dx1:dx2] = img[sy1:sy2, sx1:sx2]
    mask_real[dy1:dy2, dx1:dx2] = 1

    # no fill needed (crop fully inside the image) -> return directly
    if mask_real.all():
        return canvas

    # blur the whole canvas, then use the blurred pixels only where there was fill
    if blur_ksize % 2 == 0:
        blur_ksize += 1
    blurred = cv2.GaussianBlur(canvas, (blur_ksize, blur_ksize), 0)
    mask3 = np.repeat(mask_real[:, :, None], 3, axis=2)
    out = np.where(mask3 == 1, canvas, blurred)
    return out.astype(img.dtype)


def excel_suffix(n):
    """Convert an index (0, 1, 2, ...) to Excel-style letters: A, B, ..., Z, AA, AB, ...

    Used to name several valves found on one image.
    n=0 -> 'A', n=25 -> 'Z', n=26 -> 'AA', n=27 -> 'AB'
    """
    s = ''
    n += 1  # 1-based
    while n > 0:
        n, rem = divmod(n - 1, 26)
        s = chr(65 + rem) + s
    return s


def info():
    """One-line list of the public functions in this module."""
    return ('crop_utils: angle_to_vertical, measure_from_box, clean_mask, '
            'measure_shell, measure_ellipse, rotate_reflect, get_rotated_patch, '
            'refine_after_rotation, compute_crop_size, crop_fixed, crop_fixed_blurred, '
            'estimate_bg_color, box_touches_edge, excel_suffix')
