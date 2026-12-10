"""
verif_utils.py
==============
Backend for the interactive crop verification window (05_verification_v7).

Decision Y-R7 (phase 1): the user clicks the top and the bottom apex of a valve,
angle, centre, polarity and length are derived from the two clicks. Every
decision (accept / reject with a reason / possible duplicate / deformed + type /
raphe side / width) goes to ONE table, `verification.csv`, from which a seeded
random selection can be drawn.

Design rules
- The table is the single source of truth. It is rewritten atomically after
  every action, and every action is also appended to `verification_log.csv`.
- Verified crops go to crops/verified/<model>/<version>/<locality>/
  (clean run v7; 04 refuses to run once this folder exists).
- Geometry is stored in GLOBAL image coordinates (pixels of the original
  photo), so it does not depend on any crop or display window.
- Pure Python + OpenCV; no Colab import here, so it can be tested offline.
"""

from __future__ import annotations

import base64
import csv
import json
import os
import random
import re
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

# ----------------------------------------------------------------------------
# Vocabularies (stored verbatim in the table)
# ----------------------------------------------------------------------------
REJECT_REASONS = [
    'other_species',     # other species / not P. ferrophila
    'broken',            # broken / cracked valve
    'overlapped',        # overlapped by another valve or debris
    'girdle_view',       # girdle view / tilted
    'out_of_focus',      # out of focus
    'photo_edge',        # cut by the photo edge / incomplete
    'duplicate',         # same valve as another crop
    'other',             # other (write a note)
]
DEFORM_TYPES = ['margin_notch', 'curved_axis', 'raphe_asymmetry',
                'irregular_apex', 'other']
RAPHE_SIDES = ['', 'left', 'right', 'not_visible']
STATUSES = ['pending', 'accepted', 'rejected']

COLUMNS = [
    'name', 'locality', 'image', 'on_edge', 'conf',
    # check flags from 04 (v7); empty in tables built from older crop_meta.json
    'quality', 'too_large', 'overlaps_other', 'overlap_cls', 'class_conflict',
    'conflict_cls', 'conflict_conf', 'sharpness', 'dup_score', 'possible_dup_of',
    'status', 'reviewed', 'reason', 'duplicate_of',
    'deformed', 'deform_types', 'raphe_side', 'note', 'no_apex', 'manual_adjust', 'expert_pick',
    'apex_top_x', 'apex_top_y', 'apex_bot_x', 'apex_bot_y',
    'wid_a_x', 'wid_a_y', 'wid_b_x', 'wid_b_y',
    'angle', 'center_x', 'center_y',
    'length_px', 'width_px', 'length_um', 'width_um', 'longer_than_crop',
    'legacy_status', 'legacy_angle', 'legacy_center_x', 'legacy_center_y',
    'auto_length_px', 'auto_width_px', 'in_landmark_set', 'updated',
]
LOG_COLUMNS = ['time', 'name', 'locality', 'action', 'detail']

_IMG_NUM = re.compile(r'(\d+)')


# ----------------------------------------------------------------------------
# Geometry
# ----------------------------------------------------------------------------
def angle_from_apices(top, bot):
    """Rotation angle (deg, for cv2.getRotationMatrix2D) that puts `top` straight
    above `bot`. Polarity is kept: the first click always ends up on top.

    With M = getRotationMatrix2D(c, a, 1) a vector v maps to
    |v| * (cos(theta - a), sin(theta - a)), theta = atan2(vy, vx). We need the
    rotated top->bot vector to point down (+y), i.e. theta - a = 90 deg.
    """
    vx, vy = bot[0] - top[0], bot[1] - top[1]
    a = np.degrees(np.arctan2(vy, vx)) - 90.0
    return float((a + 180.0) % 360.0 - 180.0)      # wrap to [-180, 180)


def geometry_from_clicks(top, bot, wid_a=None, wid_b=None, um_per_px=None,
                         crop_h=None):
    """Derive centre, angle, length (and width) from apex clicks (global px)."""
    top = np.asarray(top, float); bot = np.asarray(bot, float)
    axis = bot - top
    length = float(np.linalg.norm(axis))
    if length < 1:
        raise ValueError('apex clicks are identical')
    g = {'center_x': float((top[0] + bot[0]) / 2), 'center_y': float((top[1] + bot[1]) / 2),
         'angle': angle_from_apices(top, bot), 'length_px': round(length, 1),
         'width_px': ''}
    if wid_a is not None and wid_b is not None:
        u = axis / length
        n = np.array([-u[1], u[0]])                      # transapical direction
        g['width_px'] = round(abs(float((np.asarray(wid_b, float) - np.asarray(wid_a, float)) @ n)), 1)
    g['length_um'] = round(g['length_px'] * um_per_px, 2) if um_per_px else ''
    g['width_um'] = (round(g['width_px'] * um_per_px, 2)
                     if um_per_px and g['width_px'] != '' else '')
    g['longer_than_crop'] = int(crop_h is not None and length > crop_h)
    return g


def view_matrix(center, angle, view_w, view_h, scale=1.0):
    """Affine matrix global -> view: rotate by `angle` about `center` (same
    convention as crop_utils.get_rotated_patch), scale, and put `center` in the
    middle of the view."""
    M = cv2.getRotationMatrix2D((float(center[0]), float(center[1])), float(angle), float(scale))
    M[0, 2] += view_w / 2.0 - center[0]
    M[1, 2] += view_h / 2.0 - center[1]
    return M


def render_view(img, center, angle, view_w, view_h, scale=1.0):
    """Rotated context view around the valve. Returns (view, M, Minv)."""
    M = view_matrix(center, angle, view_w, view_h, scale)
    view = cv2.warpAffine(img, M, (int(view_w), int(view_h)), flags=cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_REFLECT)
    return view, M, cv2.invertAffineTransform(M)


def apply_affine(M, pt):
    x, y = float(pt[0]), float(pt[1])
    return (float(M[0, 0] * x + M[0, 1] * y + M[0, 2]),
            float(M[1, 0] * x + M[1, 1] * y + M[1, 2]))


def image_number(path_or_name):
    """Camera frame number from 'IMG_1695.JPG' / 'IMG_1695_B.png' -> 1695."""
    m = _IMG_NUM.search(Path(str(path_or_name)).stem)
    return int(m.group(1)) if m else None


def encode_jpeg(img, quality=90):
    ok, buf = cv2.imencode('.jpg', img, [cv2.IMWRITE_JPEG_QUALITY, quality])
    return 'data:image/jpeg;base64,' + base64.b64encode(buf.tobytes()).decode('ascii')


# ----------------------------------------------------------------------------
# Table I/O (atomic)
# ----------------------------------------------------------------------------
def _atomic_write_csv(path, rows, columns):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + '.tmp')
    with open(tmp, 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=columns, extrasaction='ignore')
        w.writeheader()
        for r in rows:
            w.writerow({c: r.get(c, '') for c in columns})
    os.replace(tmp, path)


def read_table(path):
    with open(path, newline='', encoding='utf-8') as f:
        return list(csv.DictReader(f))


def build_table(auto_meta, verified_meta=None, landmark_names=None):
    """Initial table from crop_meta.json (+ the old crop_meta_verified.json).

    The old verification is imported as `legacy_*` columns and as the starting
    status, so 744 accepted / 167 rejected crops are not lost. `reviewed` = 0
    everywhere: a row counts as done only after it has been seen in the new
    window (clicks, reason).
    """
    legacy = {}
    if verified_meta:
        for grp in ('crop_records', 'edge_records'):
            for m in verified_meta.get(grp, []):
                legacy[(m.get('locality'), m['name'])] = m
    landmark_names = {n.lower() for n in (landmark_names or [])}
    rows = []
    for grp in ('crop_records', 'edge_records'):
        for m in auto_meta.get(grp, []):
            key = (m.get('locality'), m['name'])
            lm = legacy.get(key)
            if lm is None:
                leg_status = 'pending'
            elif lm.get('rejected'):
                leg_status = 'rejected'
            elif lm.get('verified'):
                leg_status = 'accepted'
            else:
                leg_status = 'pending'
            src = lm if lm is not None else m
            rows.append({
                'name': m['name'], 'locality': m.get('locality') or '',
                'image': m['img_path'], 'on_edge': int(bool(m.get('on_edge'))),
                'conf': round(float(m.get('conf') or 0), 3),
                **_flags_from_meta(m),
                'status': leg_status, 'reviewed': 0,
                'reason': '', 'duplicate_of': '', 'deformed': '', 'deform_types': '',
                'raphe_side': '', 'note': '',
                'angle': float(src['angle_vertical']),
                'center_x': float(src['center_global'][0]),
                'center_y': float(src['center_global'][1]),
                'legacy_status': leg_status,
                'legacy_angle': float(src['angle_vertical']) if lm else '',
                'legacy_center_x': float(src['center_global'][0]) if lm else '',
                'legacy_center_y': float(src['center_global'][1]) if lm else '',
                'auto_length_px': round(float(m.get('length') or 0), 1),
                'auto_width_px': round(float(m.get('width') or 0), 1),
                'in_landmark_set': int(m['name'].lower() in landmark_names),
                'updated': '',
            })
    return rows


def _flags_from_meta(m):
    """Check flags written by 04 v7 (missing keys -> empty)."""
    b = lambda k: (int(bool(m[k])) if k in m else '')
    return {
        'quality': m.get('quality', ''), 'too_large': b('too_large'),
        'overlaps_other': b('overlaps_other'), 'overlap_cls': m.get('overlap_cls', '') or '',
        'class_conflict': b('class_conflict'), 'conflict_cls': m.get('conflict_cls', '') or '',
        'conflict_conf': m.get('conflict_conf', '') if m.get('conflict_conf') is not None else '',
        'sharpness': m.get('sharpness', ''),
        'dup_score': m.get('dup_score', ''),
        'possible_dup_of': m.get('possible_dup_of', '') or '',
    }


def flag_list(r):
    """Short human-readable list of the 04 flags of a row (for the window)."""
    out = []
    if str(r.get('possible_dup_of') or ''):
        out.append(f"possible duplicate ({r.get('dup_score')})")
    if str(r.get('class_conflict')) == '1':
        out.append(f"also {r.get('conflict_cls')} {r.get('conflict_conf')}")
    if str(r.get('overlaps_other')) == '1':
        out.append(f"overlap {r.get('overlap_cls')}")
    if str(r.get('too_large')) == '1':
        out.append('larger than crop')
    if r.get('quality') in ('weak', 'borderline'):
        out.append(f"quality {r.get('quality')}")
    return out


def is_flagged(r):
    return bool(flag_list(r))


# ----------------------------------------------------------------------------
# Duplicates
# ----------------------------------------------------------------------------
def duplicate_candidates(rows, i, frame_window=2, len_tol=0.10, max_n=8):
    """Crops that may show the same valve as rows[i].

    Same locality, camera frame number within +-frame_window (neighbouring
    fields of view), similar length. On the SAME photo a nearby centre means a
    double detection. Lengths use apex clicks when present, else measure_shell.
    """
    r = rows[i]
    num = image_number(r['image'])
    if num is None:
        return []
    L = _length(r)
    out = []
    for j, s in enumerate(rows):
        if j == i or s['locality'] != r['locality']:
            continue
        if s['status'] == 'rejected' and s['reason'] != 'duplicate':
            continue
        n2 = image_number(s['image'])
        if n2 is None or abs(n2 - num) > frame_window:
            continue
        L2 = _length(s)
        same_photo = (n2 == num)
        if same_photo:
            d = np.hypot(float(s['center_x']) - float(r['center_x']),
                         float(s['center_y']) - float(r['center_y']))
            if L and d > 0.5 * L:
                continue                        # a different valve on the same photo
        elif L and L2 and abs(L2 - L) / L > len_tol:
            continue
        rel = abs(L2 - L) / L if (L and L2) else 1.0
        out.append({'j': j, 'name': s['name'], 'same_photo': same_photo,
                    'dframe': abs(n2 - num), 'rel_len': round(rel, 3)})
    # candidates found by 04 (similar image + size + crop correlation) go first,
    # also when they lie outside frame_window (similar dHash, not adjacent number)
    from04 = [n for n in str(r.get('possible_dup_of') or '').split(';') if n]
    have = {c['name'] for c in out}
    by_name = {(s['locality'], s['name']): j for j, s in enumerate(rows)}
    for n in from04:
        j = by_name.get((r['locality'], n))
        if j is not None and n not in have:
            s = rows[j]
            n2 = image_number(s['image'])
            L2 = _length(s)
            out.append({'j': j, 'name': n, 'same_photo': n2 == num,
                        'dframe': abs(n2 - num) if n2 is not None else -1,
                        'rel_len': round(abs(L2 - L) / L, 3) if (L and L2) else 1.0})
    for c in out:
        c['from04'] = c['name'] in from04
    out.sort(key=lambda c: (not c['from04'], not c['same_photo'], c['dframe'], c['rel_len']))
    return out[:max_n]


def _length(r):
    for k in ('length_px', 'auto_length_px'):
        try:
            v = float(r.get(k) or 0)
            if v > 0:
                return v
        except ValueError:
            pass
    return 0.0


# ----------------------------------------------------------------------------
# Seeded random selection
# ----------------------------------------------------------------------------
def to_crop_xy(r, pt, crop_w, crop_h):
    """Global photo point -> pixel coordinates in the saved crop of row r.
    Same transform as crop_utils.get_rotated_patch (rotation about the centre,
    window x1 = round(cx - crop_w/2)), so the point lands exactly on the crop."""
    cx, cy, a = float(r['center_x']), float(r['center_y']), float(r['angle'])
    M = cv2.getRotationMatrix2D((cx, cy), a, 1.0)
    x, y = apply_affine(M, pt)
    # get_rotated_patch works on a padded image; the pad cancels out, only the rounding stays
    pad = max(crop_w, crop_h)
    x1 = int(round(cx + pad - crop_w / 2)) - pad
    y1 = int(round(cy + pad - crop_h / 2)) - pad
    return round(x - x1, 1), round(y - y1, 1)


SELECTION_COLUMNS = [
    'name', 'locality', 'selection_type', 'seed', 'n_per_loc', 'model_name', 'crop_w', 'crop_h',
    'deformed', 'deform_types', 'raphe_side', 'no_apex',
    'apex_top_cx', 'apex_top_cy', 'apex_bot_cx', 'apex_bot_cy',
    'wid_a_cx', 'wid_a_cy', 'wid_b_cx', 'wid_b_cy',
    'length_px', 'width_px', 'length_um', 'width_um', 'longer_than_crop',
    'angle', 'center_x', 'center_y', 'image', 'conf', 'quality', 'expert_pick', 'note', 'um_per_px',
]


def selection_table(sel, crop_w, crop_h, selection_type, model_name, seed='', n_per_loc='', um_per_px=None):
    """Rows for selection.csv (the contract with the landmark maker project).
    Apex / width clicks are given in CROP pixel coordinates (*_cx, *_cy):
    x to the right, y down, origin = top-left corner of the crop image.
    With um_per_px the um columns are recomputed from the px columns, so rows
    clicked before the calibration was known get them too."""
    out = []
    for r in sel:
        d = {k: r.get(k, '') for k in SELECTION_COLUMNS}
        d.update({'selection_type': selection_type, 'seed': seed, 'n_per_loc': n_per_loc,
                  'model_name': model_name, 'crop_w': crop_w, 'crop_h': crop_h,
                  'um_per_px': um_per_px or ''})
        if um_per_px:
            for k in ('length', 'width'):
                v = r.get(f'{k}_px', '')
                d[f'{k}_um'] = round(float(v) * um_per_px, 2) if v not in ('', None) else ''
        for src, dst in (('apex_top', 'apex_top_c'), ('apex_bot', 'apex_bot_c'),
                         ('wid_a', 'wid_a_c'), ('wid_b', 'wid_b_c')):
            if r.get(f'{src}_x') not in ('', None):
                d[f'{dst}x'], d[f'{dst}y'] = to_crop_xy(
                    r, (float(r[f'{src}_x']), float(r[f'{src}_y'])), crop_w, crop_h)
        # safeguard: apex_top must be the upper apex in the crop (a 180 deg turn of an
        # already accepted crop in an older version did not swap the saved apices)
        if d.get('apex_top_cy') not in ('', None) and d.get('apex_bot_cy') not in ('', None) \
                and float(d['apex_top_cy']) > float(d['apex_bot_cy']):
            d['apex_top_cx'], d['apex_bot_cx'] = d['apex_bot_cx'], d['apex_top_cx']
            d['apex_top_cy'], d['apex_bot_cy'] = d['apex_bot_cy'], d['apex_top_cy']
        out.append(d)
    return out


def sanity_check(rows, out_root, crop_w, crop_h, versions=('original',), raphe_target=None,
                 um_per_px=None, length_um_range=(25, 70), expert_target=None,
                 tilt_deg=3.0, center_tol_px=40, verbose=True):
    """Read-only check of the verification table before the selections are built.

    Returns {check name: [problem rows as tuples]}. Checks:
      apex_swapped      apex_top below apex_bot in the crop
      apex_outside      an apex outside the crop width (wrong click)
      apex_tilt         apical axis in the crop tilted more than tilt_deg (rotation not applied)
      off_center        apex midpoint more than center_tol_px from the crop centre
      length_range      length (um) outside length_um_range (needs um_per_px)
      longer_than_crop  valve longer than the crop height (apex cut off)
      raphe_side        raphe side not raphe_target (and not 'not_visible')
      no_apex           accepted without apex clicks ('apex missing')
      deformed_no_type  deformed = 1 without a deformation type
      crop_missing      accepted, but the crop file is missing on disk
      crop_orphan       crop file on disk without an accepted row
      dup_target        accepted crop whose duplicate_of points to a crop that is not accepted (the kept one is gone)
      expert_not_accepted  expert pick on a crop that is not accepted
      expert_count      expert picks per locality != expert_target
      unreviewed        crops not reviewed yet (excluding edge crops)
    """
    out_root = Path(out_root)
    acc = [r for r in rows if r['status'] == 'accepted']
    by_name = {(r['locality'], r['name']): r for r in rows}
    P = {k: [] for k in ('apex_swapped', 'apex_outside', 'apex_tilt', 'off_center', 'length_range',
                         'longer_than_crop', 'raphe_side', 'no_apex', 'deformed_no_type', 'crop_missing',
                         'crop_orphan', 'dup_target', 'expert_not_accepted', 'expert_count', 'unreviewed')}
    for r in acc:
        key = (r['locality'], r['name'])
        if r.get('apex_top_x') in ('', None):
            P['no_apex'].append(key)
        else:
            tx, ty = to_crop_xy(r, (float(r['apex_top_x']), float(r['apex_top_y'])), crop_w, crop_h)
            bx, by = to_crop_xy(r, (float(r['apex_bot_x']), float(r['apex_bot_y'])), crop_w, crop_h)
            if ty > by:
                P['apex_swapped'].append(key + (round(ty), round(by)))
            if not (0 <= tx < crop_w and 0 <= bx < crop_w):
                P['apex_outside'].append(key + (round(tx), round(bx)))
            tilt = abs(float(np.degrees(np.arctan2(bx - tx, by - ty)))) if (by - ty) else 90.0
            tilt = min(tilt, 180 - tilt)
            if tilt > tilt_deg:
                P['apex_tilt'].append(key + (round(tilt, 1),))
            mx, my = (tx + bx) / 2, (ty + by) / 2
            dc = float(np.hypot(mx - crop_w / 2, my - crop_h / 2))
            if dc > center_tol_px:
                P['off_center'].append(key + (round(dc),))
            if ty < 0 or by >= crop_h or str(r.get('longer_than_crop')) == '1':
                P['longer_than_crop'].append(key)
            if um_per_px and r.get('length_px') not in ('', None):
                L = float(r['length_px']) * um_per_px
                if not (length_um_range[0] <= L <= length_um_range[1]):
                    P['length_range'].append(key + (round(L, 1),))
        if raphe_target and r.get('raphe_side') not in (raphe_target, 'not_visible'):
            P['raphe_side'].append(key + (r.get('raphe_side') or '(empty)',))
        if str(r.get('deformed')) == '1' and not r.get('deform_types'):
            P['deformed_no_type'].append(key)
        for v in versions:
            if not (out_root / v / r['locality'] / r['name']).exists():
                P['crop_missing'].append(key + (v,))
    acc_keys = {(r['locality'], r['name']) for r in acc}
    for v in versions:
        d = out_root / v
        if d.exists():
            for f in d.glob('*/*'):
                if f.is_file() and (f.parent.name, f.name) not in acc_keys:
                    P['crop_orphan'].append((f.parent.name, f.name, v))
    for r in rows:
        key = (r['locality'], r['name'])
        t = r.get('duplicate_of')
        if t and r['status'] == 'accepted':     # a rejected duplicate is out anyway
            kept = by_name.get((r['locality'], t))
            if kept is None or kept['status'] != 'accepted':
                P['dup_target'].append(key + (t, kept['status'] if kept else 'missing'))
        if str(r.get('expert_pick')) == '1' and r['status'] != 'accepted':
            P['expert_not_accepted'].append(key + (r['status'],))
        if str(r.get('reviewed')) != '1' and str(r.get('on_edge')) != '1':
            P['unreviewed'].append(key)
    if expert_target:
        from collections import Counter
        locs = sorted({r['locality'] for r in rows})
        cnt = Counter(r['locality'] for r in acc if str(r.get('expert_pick')) == '1')
        P['expert_count'] = [(l, cnt.get(l, 0), expert_target) for l in locs if cnt.get(l, 0) != expert_target]
    if verbose:
        print(f'accepted: {len(acc)} | rows: {len(rows)}')
        for k, v in P.items():
            mark = 'OK ' if not v else '!! '
            print(f'{mark}{k:<20} {len(v):4d}' + (f'   e.g. {v[:3]}' if v else ''))
    return P


def eligible(rows, include_deformed=True):
    """Accepted, reviewed, not a duplicate of another crop."""
    out = []
    for r in rows:
        if r['status'] != 'accepted' or str(r['reviewed']) != '1':
            continue
        if r.get('duplicate_of'):
            continue
        if not include_deformed and str(r.get('deformed')) == '1':
            continue
        out.append(r)
    return out


def expert_selection(rows):
    """Valves picked by the expert in the window (expert_pick = 1), accepted,
    reviewed and not a duplicate. Returns (picked, report per locality)."""
    picked = [r for r in eligible(rows) if str(r.get('expert_pick')) == '1']
    picked.sort(key=lambda r: (r['locality'], r['name']))
    by_loc = {}
    for r in eligible(rows):
        d = by_loc.setdefault(r['locality'], {'locality': r['locality'], 'eligible': 0, 'selected': 0})
        d['eligible'] += 1
        d['selected'] += int(str(r.get('expert_pick')) == '1')
    return picked, [by_loc[k] for k in sorted(by_loc)]


def random_selection(rows, n_per_locality=20, seed=2026, include_deformed=True):
    """Draw n crops per locality from the eligible ones, reproducibly.

    The pool for each locality is sorted by name before shuffling, so the draw
    depends only on the table content and the seed, not on row order.
    """
    by_loc = {}
    for r in eligible(rows, include_deformed):
        by_loc.setdefault(r['locality'], []).append(r)
    picked, report = [], []
    for loc in sorted(by_loc):
        pool = sorted(by_loc[loc], key=lambda r: r['name'])
        rng = random.Random(f'{seed}:{loc}')
        rng.shuffle(pool)
        sel = pool[:n_per_locality]
        picked += sel
        report.append({'locality': loc, 'eligible': len(pool), 'selected': len(sel),
                       'short': max(0, n_per_locality - len(pool))})
    return picked, report


# ----------------------------------------------------------------------------
# Backend for the window
# ----------------------------------------------------------------------------
class VerifyBackend:
    """State + actions behind the HTML window. Every public method returns the
    JSON-able payload the JS side renders."""

    def __init__(self, rows, table_path, log_path, out_root, crop_w, crop_h,
                 get_rotated_patch, versions=('original',), img_format='png',
                 um_per_px=None, view_w=900, view_h=1400, view_scale=1.0,
                 require_apex=True, show='pending', thumb_dirs=None, raphe_target=None,
                 expert_target=None):
        self.rows = rows
        self.expert_target = int(expert_target) if expert_target else None
        self.table_path, self.log_path = Path(table_path), Path(log_path)
        self.out_root = Path(out_root)
        self.crop_w, self.crop_h = int(crop_w), int(crop_h)
        self.get_rotated_patch = get_rotated_patch
        self.versions, self.img_format = list(versions), img_format
        self.um = um_per_px
        self.view_w, self.view_h, self.view_scale = int(view_w), int(view_h), float(view_scale)
        self.require_apex = require_apex
        self.raphe_target = raphe_target if raphe_target in ('left', 'right') else None
        self.thumb_dirs = [Path(d) for d in (thumb_dirs or [])]
        self.loc_filter = 'all'
        self.show = show
        self.order = []
        self.pos = 0
        self.clicks = []           # global coords of clicks on the current row
        self.manual = []           # manual adjustments of the current row (rotate / shift / 180)
        self._img_cache = {}
        self._minv = None
        self._refilter()

    # ---------- filtering ----------
    def _match(self, r):
        if self.loc_filter != 'all' and r['locality'] != self.loc_filter:
            return False
        s = self.show
        if s == 'all':
            return True
        if s == 'pending':
            return str(r['reviewed']) != '1' and str(r['on_edge']) != '1'
        if s == 'legacy_rejected':
            return r['legacy_status'] == 'rejected' and not r['reason']
        if s == 'edge':
            return str(r['on_edge']) == '1'
        if s == 'flagged':       # not reviewed yet and at least one 04 flag
            return str(r['reviewed']) != '1' and str(r['on_edge']) != '1' and is_flagged(r)
        if s == 'clean':         # not reviewed yet and no 04 flag (fast pass)
            return str(r['reviewed']) != '1' and str(r['on_edge']) != '1' and not is_flagged(r)
        if s == 'accepted':
            return r['status'] == 'accepted'
        if s == 'rejected':
            return r['status'] == 'rejected'
        if s == 'deformed':
            return str(r.get('deformed')) == '1'
        if s == 'expert':
            return str(r.get('expert_pick')) == '1'
        if s == 'landmark_set':
            return str(r.get('in_landmark_set')) == '1'
        return True

    def _refilter(self, keep_name=None):
        self.order = [i for i, r in enumerate(self.rows) if self._match(r)]
        self.pos = 0
        if keep_name:
            for k, i in enumerate(self.order):
                if self.rows[i]['name'] == keep_name:
                    self.pos = k
                    break

    def localities(self):
        return sorted({r['locality'] for r in self.rows})

    # ---------- persistence ----------
    def _save(self, i, action, detail=''):
        r = self.rows[i]
        r['updated'] = datetime.now().isoformat(timespec='seconds')
        _atomic_write_csv(self.table_path, self.rows, COLUMNS)
        new = not self.log_path.exists()
        with open(self.log_path, 'a', newline='', encoding='utf-8') as f:
            w = csv.DictWriter(f, fieldnames=LOG_COLUMNS)
            if new:
                w.writeheader()
            w.writerow({'time': r['updated'], 'name': r['name'], 'locality': r['locality'],
                        'action': action, 'detail': detail})

    def _out_path(self, version, r):
        d = self.out_root / version / r['locality']
        d.mkdir(parents=True, exist_ok=True)
        return d / r['name']

    def _write_crop(self, r):
        img = self._image(r)
        if img is None:
            return False
        c = (float(r['center_x']), float(r['center_y']))
        for v in self.versions:
            src = img if v == 'original' else cv2.cvtColor(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
            patch = self.get_rotated_patch(src, c, float(r['angle']), self.crop_w, self.crop_h)
            if patch is None or patch.size == 0:
                return False
            cv2.imwrite(str(self._out_path(v, r)), patch)
        return True

    def _delete_crop(self, r):
        for v in self.versions:
            p = self.out_root / v / r['locality'] / r['name']
            if p.exists():
                p.unlink()

    def _image(self, r):
        p = r['image']
        if p not in self._img_cache:
            if len(self._img_cache) > 6:
                self._img_cache.pop(next(iter(self._img_cache)))
            self._img_cache[p] = cv2.imread(str(p))
        return self._img_cache[p]

    # ---------- rendering ----------
    def _cur(self):
        if not self.order:
            return None
        self.pos = max(0, min(self.pos, len(self.order) - 1))
        return self.order[self.pos]

    def _remaining(self):
        return sum(1 for r in self.rows if str(r['reviewed']) != '1' and str(r['on_edge']) != '1')

    def payload(self, msg=''):
        i = self._cur()
        if i is None:
            return {'empty': True, 'msg': 'No crops for this filter.', 'remaining': self._remaining(),
                    'localities': self.localities(), 'loc_filter': self.loc_filter, 'show': self.show}
        r = self.rows[i]
        img = self._image(r)
        if img is None:
            return {'empty': True, 'msg': f'Cannot read {r["image"]}', 'remaining': self._remaining(),
                    'localities': self.localities(), 'loc_filter': self.loc_filter, 'show': self.show}
        c = (float(r['center_x']), float(r['center_y']))
        view, M, Minv = render_view(img, c, float(r['angle']), self.view_w, self.view_h, self.view_scale)
        self._minv = Minv
        to_view = lambda p: apply_affine(M, p)
        saved = []
        if r.get('apex_top_x') not in ('', None):
            saved = [to_view((float(r['apex_top_x']), float(r['apex_top_y']))),
                     to_view((float(r['apex_bot_x']), float(r['apex_bot_y'])))]
            if r.get('wid_a_x') not in ('', None):
                saved += [to_view((float(r['wid_a_x']), float(r['wid_a_y']))),
                          to_view((float(r['wid_b_x']), float(r['wid_b_y'])))]
        cands = duplicate_candidates(self.rows, i)
        thumbs = []
        for cd in cands:
            s = self.rows[cd['j']]
            t = self._thumb(s)
            thumbs.append({'name': s['name'], 'same_photo': cd['same_photo'], 'dframe': cd['dframe'],
                           'rel_len': cd['rel_len'], 'from04': cd.get('from04', False), 'png': t,
                           # decision already made on the candidate (shown under the thumbnail)
                           'status': s.get('status', ''), 'reviewed': str(s.get('reviewed', '')),
                           'reason': s.get('reason', ''), 'duplicate_of': s.get('duplicate_of', ''),
                           'expert': str(s.get('expert_pick', '')) == '1',
                           'is_kept_for_me': s.get('duplicate_of', '') == r['name']})
        # crops already marked as duplicates OF this crop (this one is the kept one)
        dup_by = [x['name'] for x in self.rows
                  if x['locality'] == r['locality'] and x.get('duplicate_of') == r['name']]
        return {
            'empty': False, 'idx': self.pos, 'total': len(self.order), 'remaining': self._remaining(),
            'png': encode_jpeg(view), 'w': self.view_w, 'h': self.view_h,
            'frame': [self.view_w / 2 - self.crop_w * self.view_scale / 2,
                      self.view_h / 2 - self.crop_h * self.view_scale / 2,
                      self.crop_w * self.view_scale, self.crop_h * self.view_scale],
            'clicks': [to_view(p) for p in self.clicks], 'saved': saved,
            'row': {k: r.get(k, '') for k in COLUMNS},
            'cands': thumbs, 'dup_by': dup_by, 'msg': msg, 'flags': flag_list(r),
            'expert_loc': sum(1 for x in self.rows if x['locality'] == r['locality']
                              and str(x.get('expert_pick')) == '1' and x['status'] == 'accepted'),
            'expert_target': self.expert_target,
            'localities': self.localities(), 'loc_filter': self.loc_filter, 'show': self.show,
        }

    def _thumb(self, s, h=272):
        img = self._image(s)
        if img is None:
            return ''
        patch = self.get_rotated_patch(img, (float(s['center_x']), float(s['center_y'])),
                                       float(s['angle']), self.crop_w, self.crop_h)
        if patch is None:
            return ''
        w = int(round(patch.shape[1] * h / patch.shape[0]))
        return encode_jpeg(cv2.resize(patch, (w, h), interpolation=cv2.INTER_AREA), 80)

    # ---------- actions (callbacks) ----------
    def load(self, pos):
        self.pos = int(pos); self.clicks = []; self.manual = []
        return self.payload()

    def setshow(self, show):
        self.show = show; self.clicks = []; self._refilter()
        return self.payload()

    def setloc(self, loc):
        self.loc_filter = loc; self.clicks = []; self._refilter()
        return self.payload()

    def click(self, x, y):
        """Click in view coordinates. 1st = top apex, 2nd = bottom apex, then
        the view is re-rendered on the new geometry; 3rd + 4th = width."""
        if self._minv is None:
            return self.payload()
        g = apply_affine(self._minv, (x, y))
        if len(self.clicks) >= 4:
            self.clicks = []
        self.clicks.append(g)
        i = self._cur(); r = self.rows[i]
        msg = {1: 'top apex ok, click the bottom apex', 3: 'click the other margin (width)'}.get(len(self.clicks), '')
        if len(self.clicks) == 2:
            geo = geometry_from_clicks(self.clicks[0], self.clicks[1], um_per_px=self.um, crop_h=self.crop_h)
            r.update({'angle': geo['angle'], 'center_x': geo['center_x'], 'center_y': geo['center_y']})
            self.manual = []    # manual steps before the apices only helped to see them; apices win
            msg = f"length {geo['length_px']:.0f} px" + (' - LONGER THAN THE CROP' if geo['longer_than_crop'] else '') \
                  + ' | optional: 2 clicks for the width, then Accept'
        if len(self.clicks) == 4:
            geo = geometry_from_clicks(*self.clicks, um_per_px=self.um, crop_h=self.crop_h)
            msg = f"length {geo['length_px']:.0f} px, width {geo['width_px']:.0f} px"
        return self.payload(msg)

    def reset_clicks(self):
        i = self._cur(); r = self.rows[i]
        self.clicks = []; self.manual = []
        # back to the last saved geometry (apex clicks if any, else legacy/auto)
        if r.get('apex_top_x') not in ('', None):
            geo = geometry_from_clicks((float(r['apex_top_x']), float(r['apex_top_y'])),
                                       (float(r['apex_bot_x']), float(r['apex_bot_y'])))
            r.update({'angle': geo['angle'], 'center_x': geo['center_x'], 'center_y': geo['center_y']})
        elif r.get('legacy_angle') not in ('', None):
            r.update({'angle': float(r['legacy_angle']), 'center_x': float(r['legacy_center_x']),
                      'center_y': float(r['legacy_center_y'])})
        return self.payload('clicks cleared')

    def adjust(self, kind, value=0.0, dy=0.0):
        """Manual geometry change of the current crop (v7).
        kind: 'rot' (value = degrees, + = clockwise on screen), 'flip' (180 deg,
        swaps top/bottom; apex clicks are swapped too), 'shift' (value, dy = px in
        CROP coordinates: + = valve moves right / down)."""
        i = self._cur()
        if i is None:
            return self.payload()
        r = self.rows[i]
        a = float(r['angle'])
        if kind == 'rot':
            r['angle'] = a - float(value)      # + value = clockwise on screen
            self.manual.append(f'rot{float(value):+g}')
        elif kind == 'flip':
            r['angle'] = a + 180.0
            if len(self.clicks) >= 2:
                self.clicks[0], self.clicks[1] = self.clicks[1], self.clicks[0]
            elif r.get('apex_top_x') not in ('', None):
                # already accepted crop turned without new clicks: the saved apices
                # swap roles too, so apex_top stays the upper one in the crop
                for k in ('x', 'y'):
                    r[f'apex_top_{k}'], r[f'apex_bot_{k}'] = r[f'apex_bot_{k}'], r[f'apex_top_{k}']
            self.manual.append('flip180')
        elif kind == 'shift':
            # crop -> global: the crop is the image rotated by `angle` around the centre
            t = np.deg2rad(a)
            dxg = float(value) * np.cos(t) - float(dy) * np.sin(t)
            dyg = float(value) * np.sin(t) + float(dy) * np.cos(t)
            r['center_x'] = float(r['center_x']) - dxg
            r['center_y'] = float(r['center_y']) - dyg
            self.manual.append(f'shift{float(value):+g},{float(dy):+g}')
        else:
            return self.payload('unknown adjustment')
        r['angle'] = ((float(r['angle']) + 180.0) % 360.0) - 180.0
        return self.payload(f"angle {float(r['angle']):.1f} | " + ' '.join(self.manual[-4:]))

    def raphe_click(self, x, y):
        """Right click on the side of the apical axis where the raphe is deflected.
        The side is read in the crop orientation (top apex up). If it is not
        `raphe_target`, the crop is turned by 180 deg (apex clicks swapped), so all
        crops end up with the raphe on the same side."""
        if self._minv is None:
            return self.payload()
        i = self._cur(); r = self.rows[i]
        g = apply_affine(self._minv, (x, y))
        t = np.deg2rad(float(r['angle']))
        u = (g[0] - float(r['center_x'])) * np.cos(t) + (g[1] - float(r['center_y'])) * np.sin(t)
        side = 'left' if u < 0 else 'right'
        if self.raphe_target and side != self.raphe_target:
            self.adjust('flip')
            self.manual[-1] = 'raphe_flip180'
            side = self.raphe_target
            msg = f'raphe {side} (turned by 180)'
        else:
            msg = f'raphe {side}'
        r['raphe_side'] = side
        return self.payload(msg)

    def accept(self, fields):
        """fields: {deformed, deform_types, raphe_side, note} from the form."""
        i = self._cur(); r = self.rows[i]
        no_apex = bool((fields or {}).get('no_apex'))
        has_apex = len(self.clicks) >= 2 or r.get('apex_top_x') not in ('', None)
        if self.require_apex and not has_apex and not no_apex:
            return self.payload('Click the top and the bottom apex first (or tick "apex missing").')
        if len(self.clicks) >= 2:
            a = self.clicks
            geo = geometry_from_clicks(a[0], a[1], *(a[2:4] if len(a) == 4 else ()),
                                       um_per_px=self.um, crop_h=self.crop_h)
            if self.manual:     # manual rotate / shift after the clicks wins for the crop
                geo = {k: v for k, v in geo.items() if k not in ('angle', 'center_x', 'center_y')}
            r.update(geo)
            r.update({'apex_top_x': round(a[0][0], 1), 'apex_top_y': round(a[0][1], 1),
                      'apex_bot_x': round(a[1][0], 1), 'apex_bot_y': round(a[1][1], 1)})
            if len(a) == 4:
                r.update({'wid_a_x': round(a[2][0], 1), 'wid_a_y': round(a[2][1], 1),
                          'wid_b_x': round(a[3][0], 1), 'wid_b_y': round(a[3][1], 1)})
        self._apply_fields(r, fields)
        r['no_apex'] = int(no_apex and not has_apex)
        if r['no_apex']:
            r.update({'length_px': '', 'length_um': '', 'longer_than_crop': ''})
        r['manual_adjust'] = ' '.join(self.manual)
        r.update({'status': 'accepted', 'reviewed': 1, 'reason': ''})
        ok = self._write_crop(r)
        self._save(i, 'accept', json.dumps({k: r.get(k, '') for k in ('angle', 'length_px', 'width_px',
                                                             'deformed', 'deform_types', 'no_apex',
                                                             'manual_adjust')}, ensure_ascii=False))
        return self._advance('accepted' + ('' if ok else ' (CROP NOT WRITTEN)'))

    def reject(self, reason, fields):
        if reason not in REJECT_REASONS:
            return self.payload('Choose a reject reason.')
        i = self._cur(); r = self.rows[i]
        self._apply_fields(r, fields)
        r.update({'status': 'rejected', 'reviewed': 1, 'reason': reason, 'expert_pick': 0})
        self._delete_crop(r)
        self._save(i, 'reject', reason)
        return self._advance(f'rejected: {reason}')

    def set_expert(self, value):
        """Expert pick on/off for the current crop. Saved at once; it counts only
        for accepted crops (a reject clears it)."""
        i = self._cur()
        if i is None:
            return self.payload()
        r = self.rows[i]
        r['expert_pick'] = int(bool(value))
        self._save(i, 'expert', str(r['expert_pick']))
        note = '' if r['status'] == 'accepted' else ' (counts after Accept)'
        if self.expert_target and r['expert_pick']:
            n = sum(1 for x in self.rows if x['locality'] == r['locality']
                    and str(x.get('expert_pick')) == '1' and x['status'] == 'accepted')
            if n > self.expert_target:
                note += f' - OVER THE TARGET ({n}/{self.expert_target})'
        return self.payload(('expert pick ON' if r['expert_pick'] else 'expert pick OFF') + note)

    def mark_duplicate(self, other_name):
        """Mark the current crop as a duplicate of `other_name` (the kept one)."""
        i = self._cur(); r = self.rows[i]
        if other_name and other_name == r['name']:
            return self.payload('A crop cannot be a duplicate of itself.')
        r['duplicate_of'] = other_name or ''
        self._save(i, 'duplicate', other_name or 'clear')
        return self.payload(f'duplicate of: {other_name}' if other_name else 'duplicate cleared')

    def _apply_fields(self, r, fields):
        fields = fields or {}
        d = fields.get('deformed')
        r['deformed'] = '' if d in (None, '') else int(bool(d))
        types = [t for t in fields.get('deform_types', []) if t in DEFORM_TYPES]
        r['deform_types'] = ';'.join(types)
        side = fields.get('raphe_side', None)
        if side is not None:
            r['raphe_side'] = side if side in RAPHE_SIDES else ''
        r['note'] = str(fields.get('note', ''))[:300].replace('\n', ' ')
        if 'expert_pick' in fields:
            r['expert_pick'] = int(bool(fields.get('expert_pick')))

    def _advance(self, msg):
        self.clicks = []; self.manual = []
        name = self.rows[self._cur()]['name']
        if self.show in ('pending', 'legacy_rejected', 'flagged', 'clean'):
            self._refilter()            # the done row drops out of the filter
        else:
            self._refilter(keep_name=name)
            self.pos = min(self.pos + 1, len(self.order) - 1)
        return self.payload(msg)


# ----------------------------------------------------------------------------
# Summaries for the thesis
# ----------------------------------------------------------------------------
def summary_by_locality(rows):
    """Counts per locality: accepted, rejected per reason, deformed, duplicates."""
    out = {}
    for r in rows:
        if str(r['reviewed']) != '1':
            continue
        s = out.setdefault(r['locality'], {'reviewed': 0, 'accepted': 0, 'rejected': 0,
                                           'deformed': 0, 'duplicates': 0,
                                           **{f'rej_{k}': 0 for k in REJECT_REASONS}})
        s['reviewed'] += 1
        s[r['status']] = s.get(r['status'], 0) + 1
        if r['status'] == 'rejected':
            s[f"rej_{r['reason']}"] += 1
        if str(r.get('deformed')) == '1' and r['status'] == 'accepted':
            s['deformed'] += 1
        if r.get('duplicate_of'):
            s['duplicates'] += 1
    for s in out.values():
        s['deformed_pct'] = round(100 * s['deformed'] / s['accepted'], 1) if s['accepted'] else ''
    return out


def audit_old_verified(verified_meta, verified_root, versions=('original',)):
    """Bug check for the old 05: crops flagged `rejected` whose file still sits
    in crops/verified/ (happens when a page was written again with REJECT
    cleared - the loop re-saves the crop but never resets `rejected`)."""
    bad = []
    root = Path(verified_root)
    for grp in ('crop_records', 'edge_records'):
        for m in verified_meta.get(grp, []):
            if not m.get('rejected'):
                continue
            for v in versions:
                base = root / 'na_kraji' / v if m.get('on_edge') else root / v
                p = base / (m.get('locality') or '') / m['name']
                if p.exists():
                    bad.append(str(p))
    return bad
