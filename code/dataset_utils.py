"""
dataset_utils.py
================
Dataset preparation and model evaluation:
- persistent train/val split (assignment CSV with a `round` column)
- model evaluation and metric logging to CSV

Parameters (val_ratio, round, seed) are passed as arguments: they come from
the CONFIG cell of the notebook, they are not constants.
"""

import csv
from pathlib import Path
from datetime import datetime
import numpy as np


# ============================================================
# PERSISTENT SPLIT
# ============================================================
# Each image is assigned to train or val ONCE, in the active-learning round in
# which it was first annotated, and keeps that assignment in all later rounds.
# This prevents an image from moving from train to val between rounds
# (which would leak training data into validation).

def load_assignment(path):
    """Read split_assignment.csv -> dict {stem: (split, round)}.
    Returns {} if the file does not exist (first run)."""
    assign = {}
    path = Path(path)
    if path.exists():
        with open(path, newline='') as f:
            for row in csv.DictReader(f):
                assign[row['filename']] = (row['split'], int(row['round']))
    return assign


def save_assignment(path, assign):
    """Write dict {stem: (split, round)} to CSV, sorted by stem (stable diffs)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['filename', 'split', 'round'])
        for stem in sorted(assign):
            split, rnd = assign[stem]
            w.writerow([stem, split, rnd])


def locality_map(pool_dir):
    """Map image stem -> locality, from the folder structure pool/<locality>/<image>.

    Used to stratify the split by locality. Stems must be unique across
    localities (checked: 582 pool images, no duplicates).

    Returns: dict {stem: locality_folder_name} ({} if pool_dir does not exist)
    """
    from config import IMG_EXTENSIONS
    out = {}
    pool_dir = Path(pool_dir)
    if not pool_dir.exists():
        return out
    for sub in sorted(pool_dir.iterdir()):
        if not sub.is_dir():
            continue
        for p in sorted(sub.iterdir()):
            if p.is_file() and p.suffix.lower() in IMG_EXTENSIONS:
                if p.stem in out and out[p.stem] != sub.name:
                    raise ValueError(f'locality_map: stem {p.stem} is in two localities '
                                     f'({out[p.stem]}, {sub.name}) - rename one file')
                out[p.stem] = sub.name
    return out


def _n_val_for_group(n, val_ratio):
    """Number of val images for a group of n NEW images.

    round(n * val_ratio), but at least 1 when the group has 3 or more images,
    so that every locality with enough images is represented in val.
    Groups of 1-2 images go fully to train.
    """
    if n < 3:
        return 0
    return max(1, int(round(n * val_ratio)))


def update_split(stems, assign, current_round, val_ratio=0.2, seed=42, groups=None):
    """Persistent split: existing stems keep their split, only new ones are split.

    New stems are sorted and shuffled with seed + current_round, so the result
    is reproducible and each round uses a different (but fixed) permutation.

    Without `groups` (original behaviour): at least one new image goes to val
    when 5 or more new images are added; with fewer than 5, all go to train.

    With `groups` (stratified, recommended): new images are split SEPARATELY
    within each locality (see _n_val_for_group), so localities with unequal
    image counts are each represented proportionally in val. Images without a
    locality in `groups` form one extra group '_unknown'.

    Note: stems that are in `assign` but not in `stems` are kept in the CSV;
    the notebook only uses entries for images that actually exist.

    Args:
        stems: set/iterable of image stems that exist on disk
        assign: existing assignment dict (from load_assignment), updated in place
        current_round: current active-learning round (stored for new images)
        val_ratio: fraction of NEW images that go to val
        seed: base seed for reproducibility
        groups: optional dict {stem: locality} (from locality_map)
    Returns:
        (assign, n_new_train, n_new_val) - updated assignment + counts of new images
    """
    stems = set(stems)
    new_stems = sorted(s for s in stems if s not in assign)

    n_new_val = 0
    if new_stems:
        rng = np.random.default_rng(seed + current_round)
        val_new = set()
        if groups is None:
            idx = rng.permutation(len(new_stems))
            n_new_val = max(1, int(len(new_stems) * val_ratio)) if len(new_stems) >= 5 else 0
            val_new = {new_stems[i] for i in idx[:n_new_val]}
        else:
            by_group = {}
            for s in new_stems:   # new_stems is sorted -> deterministic order
                by_group.setdefault(groups.get(s, '_unknown'), []).append(s)
            for g in sorted(by_group):
                members = by_group[g]
                k = _n_val_for_group(len(members), val_ratio)
                idx = rng.permutation(len(members))
                val_new.update(members[i] for i in idx[:k])
            n_new_val = len(val_new)
        for s in new_stems:
            assign[s] = ('val' if s in val_new else 'train', current_round)

    n_new_train = len(new_stems) - n_new_val
    return assign, n_new_train, n_new_val


def split_by_group(assign, groups, stems=None):
    """Count train/val per locality, for a check table in the notebook.

    Returns: dict {locality: {'train': n, 'val': n}} (only stems in `stems` if given)
    """
    out = {}
    for s, (split, _) in assign.items():
        if stems is not None and s not in stems:
            continue
        g = groups.get(s, '_unknown')
        out.setdefault(g, {'train': 0, 'val': 0})[split] += 1
    return out


# ============================================================
# NEAR-DUPLICATE PHOTOS ("twins")
# ============================================================
# Some fields were photographed twice on purpose (another focal plane or a
# small shift). Such a pair must behave as ONE unit: never one image in train
# and its twin in val (leakage), and one valve must not be measured twice
# (pseudo-replication). Same dHash as the sanity check in 00 (section 8).

def _dhash(path):
    """64-bit difference hash (bool array) or None if the image is unreadable."""
    import cv2
    img = cv2.imread(str(path), cv2.IMREAD_REDUCED_GRAYSCALE_8)
    if img is None:
        return None
    small = cv2.resize(img, (9, 8), interpolation=cv2.INTER_AREA)
    return (small[:, 1:] > small[:, :-1]).flatten()


def near_duplicate_groups(pool_dir, max_hamming=4, cache_path=None, workers=16):
    """Find near-duplicate photos within each locality of pool/<locality>/.

    Pairs with dHash distance <= max_hamming are joined into groups
    (transitively). Only images in the same locality are compared.

    Speed: reading ~600 photos from Google Drive is the slow part, so files are
    read in parallel (`workers` threads) and hashes are stored in `cache_path`
    (CSV). On the next run only new or changed files are read.

    Returns: dict {stem: set of twin stems (without the stem itself)},
             only for stems that have at least one twin.
    """
    from concurrent.futures import ThreadPoolExecutor, as_completed
    from config import IMG_EXTENSIONS
    pool_dir = Path(pool_dir)

    files = [p for sub in sorted(pool_dir.iterdir()) if sub.is_dir()
             for p in sorted(sub.iterdir())
             if p.is_file() and p.suffix.lower() in IMG_EXTENSIONS]

    def key(p):
        st = p.stat()
        return f'{p.parent.name}/{p.name}', f'{st.st_size}_{int(st.st_mtime)}'

    cache = {}
    if cache_path is not None and Path(cache_path).exists():
        with open(cache_path, newline='') as f:
            for row in csv.DictReader(f):
                cache[row['file']] = (row['stamp'], row['dhash'])

    hashes, todo = {}, []
    for p in files:
        k, stamp = key(p)
        if k in cache and cache[k][0] == stamp and cache[k][1]:
            hashes[p] = np.array([c == '1' for c in cache[k][1]], dtype=bool)
        else:
            todo.append(p)

    if todo:
        import time
        print(f'   dHash: reading {len(todo)} images ({len(files) - len(todo)} from cache)...', flush=True)
        t0, done = time.time(), 0
        with ThreadPoolExecutor(max_workers=workers) as ex:
            futs = {ex.submit(_dhash, p): p for p in todo}
            for fut in as_completed(futs):
                h = fut.result()
                if h is not None:
                    hashes[futs[fut]] = h
                done += 1
                if done % 25 == 0 or done == len(todo):
                    el = time.time() - t0
                    eta = el / done * (len(todo) - done)
                    print(f'\r   {done}/{len(todo)} images | {el:.0f} s | ~{eta:.0f} s left   ',
                          end='', flush=True)
        print()
        if cache_path is not None:
            Path(cache_path).parent.mkdir(parents=True, exist_ok=True)
            with open(cache_path, 'w', newline='') as f:
                w = csv.writer(f)
                w.writerow(['file', 'stamp', 'dhash'])
                for p in files:
                    if p in hashes:
                        k, stamp = key(p)
                        w.writerow([k, stamp, ''.join('1' if b else '0' for b in hashes[p])])

    parent = {}

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    by_loc = {}
    for p in files:
        if p in hashes:
            by_loc.setdefault(p.parent.name, []).append(p)
    for loc, ps in by_loc.items():
        stems = [p.stem for p in ps]
        H = np.array([hashes[p] for p in ps], dtype=np.uint8)
        for i in range(len(H)):
            d = np.count_nonzero(H[i + 1:] != H[i], axis=1)
            for j in np.where(d <= max_hamming)[0]:
                a, b = stems[i], stems[i + 1 + j]
                parent.setdefault(a, a); parent.setdefault(b, b)
                ra, rb = find(a), find(b)
                if ra != rb:
                    parent[rb] = ra

    members = {}
    for s in parent:
        members.setdefault(find(s), set()).add(s)
    return {s: members[find(s)] - {s} for s in parent}


# ============================================================
# METRICS AND LOGGING
# ============================================================
def per_class_ap50(res):
    """Map class id -> AP50 from an Ultralytics val() result.

    res.box.ap50 is ordered like res.box.ap_class_index (classes present in val),
    so indexing it with a class id is wrong when a class is missing from val.
    Classes absent from val are simply not in the dict.
    """
    idx = getattr(res.box, 'ap_class_index', None)
    ap = res.box.ap50
    if idx is None:                      # very old Ultralytics: assume full order
        return {i: float(v) for i, v in enumerate(ap)}
    return {int(c): float(v) for c, v in zip(idx, ap)}


def eval_model_on_val(model, yaml_path):
    """Run model.val() on the val split of dataset.yaml and return key metrics.

    Args:
        model: loaded Ultralytics YOLO model
        yaml_path: path to dataset.yaml
    Returns:
        dict with mAP50, mAP50_95, precision, recall, F1 (from mean P and R),
        ferro_AP50 (AP50 of the target class)
    """
    from config import ferrophila_index
    res = model.val(data=str(yaml_path), verbose=False)

    p = float(res.box.mp)   # mean precision over classes
    r = float(res.box.mr)   # mean recall over classes
    f1 = (2 * p * r / (p + r)) if (p + r) > 0 else 0.0

    # AP50 of the target class. Ultralytics orders res.box.ap50 by the classes
    # PRESENT in the val set (res.box.ap_class_index), not by class id, so map it.
    ferro_ap = per_class_ap50(res).get(ferrophila_index(), float('nan'))

    return {
        'mAP50': round(float(res.box.map50), 4),
        'mAP50_95': round(float(res.box.map), 4),
        'precision': round(p, 4),
        'recall': round(r, 4),
        'F1': round(f1, 4),
        'ferro_AP50': round(ferro_ap, 4),
    }


def log_metrics(metrics_log_path, rows):
    """Append rows (list of dicts) to metrics_log.csv; header is written once.
    Missing keys are written as empty cells, unknown keys are ignored.
    A (model, eval_on) pair that is already in the log is NOT written again
    (re-running 02 for another VER would otherwise duplicate older models).
    Returns the number of rows written."""
    fieldnames = ['model', 'eval_on', 'n_val', 'mAP50', 'mAP50_95',
                  'precision', 'recall', 'F1', 'ferro_AP50', 'date']
    path = Path(metrics_log_path)
    done = logged_pairs(path)
    write_header = not path.exists()
    n = 0
    with open(path, 'a', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        if write_header:
            w.writeheader()
        for r in rows:
            key = (r.get('model'), r.get('eval_on'))
            if key in done:
                continue
            w.writerow({k: r.get(k, '') for k in fieldnames})
            done.add(key)
            n += 1
    return n


def logged_pairs(metrics_log_path):
    """Set of (model, eval_on) pairs already in metrics_log.csv."""
    path = Path(metrics_log_path)
    if not path.exists():
        return set()
    with open(path, newline='') as f:
        return {(r['model'], r['eval_on']) for r in csv.DictReader(f)}


def now_str():
    """Current local time as 'YYYY-MM-DD HH:MM' (for the `date` column)."""
    return datetime.now().strftime('%Y-%m-%d %H:%M')


def info():
    """One-line list of the public functions in this module."""
    return ('dataset_utils: load/save/update_split (optional stratification), '
            'locality_map, split_by_group, near_duplicate_groups, per_class_ap50, eval_model_on_val, log_metrics')
