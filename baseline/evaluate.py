"""Evaluate the bare-board check on a folder of bare-board photos.

    python evaluate.py --photos PHOTOS_DIR --kicad-root KICAD_DIR --out eval_out [--jobs 4]

Photos: every .jpg/.jpeg under PHOTOS_DIR whose path names a board label such as
1a, 2c or 5b (in the file name or a folder name). Files with "title" in the name
are skipped. If your names carry no label, pass --map labels.csv with rows
"relative/path.jpg,1a".

KiCad: KICAD_DIR holds the design folders 01_*, 02_*, ... each with one .kicad_pcb.

What it does
  * every real photo is a GOOD sample (the boards are bare and undamaged)
  * for every good photo, one synthetic defect of each kind (open, short, spur)
    is painted into the registered image (see defects.py): the DEFECTIVE samples
  * split by physical board: --test-boards (default: the last board of each
    design, the last two for a design with 6 or more boards, e.g. 1e, 1f, 2c,
    3c, 4c, 5c) is held out; the rest is validation
  * decision score = largest extra/missing copper blob (mm^2), plus 100 if the
    netlist check failed. The threshold is set on validation: among thresholds
    with FNR <= --max-fnr (default 5%), the fewest false positives, then the
    fewest misses, placed midway between the highest good score and the top
    of that range
  * reports FPR and FNR with Wilson 95% intervals on the held-out boards, ROC
    curves, recall per defect kind, connection-level netlist precision/recall,
    trace width vs design with repeatability, and timing (mean +/- SD)

Outputs in --out: results.csv, summary.json, summary.md, roc.png, overlays/.

With --save-defects, also defects/: the simulated defects as the checker gets
them, BEFORE analysis, for the first photo of each board (--save-defects all:
every photo, about 3 MB per image):
  <board>_<photo>_clean.jpg          the photo straightened to the board frame
  <board>_<photo>_<kind>.jpg         the same image with one defect painted in
  <board>_<photo>_<kind>_marked.jpg  the same, with a red box on the defect
  index.csv                          one row per defect: where it is, its size,
                                     and whether the check caught it
Defects are painted into the straightened image (20 px/mm, origin at the
board's top-left corner), not into the raw photo.
"""
import argparse
import csv
import glob
import json
import math
import os
import re
import sys
import time
import zlib
from multiprocessing import Pool

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import defects  # noqa: E402
import measure  # noqa: E402
import bareboard as pc  # noqa: E402
from kicad_pcb import Board  # noqa: E402

LABEL_RE = re.compile(r'(?<![0-9a-zA-Z])([1-9])([a-fA-F])(?![0-9a-zA-Z])')

# ------------------------------------------------------------------ helpers


def wilson(k, n, z=1.96):
    if n == 0:
        return (float('nan'), float('nan'), float('nan'))
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (p, max(0.0, c - h), min(1.0, c + h))


_RAW_CACHE = {}


def _raw_stems(folder):
    if folder not in _RAW_CACHE:
        _RAW_CACHE[folder] = {os.path.splitext(f)[0].lower() for f in os.listdir(folder)
                              if f.lower().endswith(('.dng', '.cr2', '.cr3', '.nef', '.arw', '.raf', '.heic'))}
    return _RAW_CACHE[folder]


def find_photos(root, mapping=None):
    out = []
    for path in sorted(glob.glob(os.path.join(root, '**', '*'), recursive=True)):
        if not path.lower().endswith(('.jpg', '.jpeg')):
            continue
        rel = os.path.relpath(path, root)
        if 'title' in os.path.basename(rel).lower():
            continue
        folder, stem = os.path.dirname(path), os.path.splitext(os.path.basename(path))[0]
        raws = _raw_stems(folder)
        if raws and stem.lower() not in raws:
            continue                      # a JPG with no RAW twin is the label (title) shot
        if mapping is not None:
            lab = mapping.get(rel.replace('\\', '/'))
        else:
            hits = LABEL_RE.findall(rel)
            lab = (hits[-1][0] + hits[-1][1].lower()) if hits else None
        if lab:
            out.append((path, lab))
    return out


def find_designs(kroot):
    d = {}
    for p in sorted(glob.glob(os.path.join(kroot, '0[0-9]_*', '*.kicad_pcb'))):
        n = int(os.path.basename(os.path.dirname(p))[:2])
        d[str(n)] = p
    return d


def pairs(groups):
    s = set()
    for g in groups:
        g = sorted(set(g))
        for i in range(len(g)):
            for j in range(i + 1, len(g)):
                s.add((g[i], g[j]))
    return s


# ------------------------------------------------------------------ worker
_REF = {}


def _ref(pcb, ppm):
    key = (pcb, ppm)
    if key not in _REF:
        b = Board(pcb)
        _REF[key] = (b, pc.reference(b, ppm))
    return _REF[key]


def save_defect(save_dir, name, clean, img, kind, desc, ppm):
    """Write one simulated defect as the checker gets it, plus a copy with a red box on it."""
    cv2.imwrite(os.path.join(save_dir, name + '.jpg'), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
    diff = cv2.absdiff(img, clean).max(axis=2) > 0
    ys, xs = np.nonzero(diff)
    if len(ys):
        x0, y0, x1, y1 = int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())
    else:
        x0 = x1 = int(desc['x_mm'] * ppm)
        y0 = y1 = int(desc['y_mm'] * ppm)
    pad = int(round(1.0 * ppm))      # 1 mm margin so the box does not hide the defect
    H, W = img.shape[:2]
    bx0, by0, bx1, by1 = max(0, x0 - pad), max(0, y0 - pad), min(W - 1, x1 + pad), min(H - 1, y1 + pad)
    marked = img.copy()
    th = max(2, int(round(0.15 * ppm)))
    cv2.rectangle(marked, (bx0, by0), (bx1, by1), (0, 0, 255), th)
    size = desc.get('size_mm', desc.get('size_mm2'))
    unit = 'mm2' if 'size_mm2' in desc else 'mm'
    txt = f"{kind} {size:.2f} {unit}"
    fs = 0.05 * ppm
    (tw, tht), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, fs, th)
    tx = min(max(0, bx0), W - tw - 2)
    ty = by0 - th - 4 if by0 - tht - th - 4 > 0 else min(H - 4, by1 + tht + th + 4)
    cv2.putText(marked, txt, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, fs, (0, 0, 255), th, cv2.LINE_AA)
    cv2.imwrite(os.path.join(save_dir, name + '_marked.jpg'), marked, [cv2.IMWRITE_JPEG_QUALITY, 90])
    return {'defect_image': f'defects/{name}.jpg', 'defect_bbox_px': f'{x0} {y0} {x1 - x0 + 1} {y1 - y0 + 1}'}


def work(job):
    path, label, pcb, ppm, n_per_kind, seed, overlay_dir, do_overlay, save_dir = job
    board, ref = _ref(pcb, ppm)
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    rows = []
    base = {'photo': path, 'board': label, 'design': label[0]}
    if img is None:
        rows.append({**base, 'variant': 'good', 'kind': '', 'error': 'unreadable'})
        return rows, None
    t0 = time.perf_counter()
    try:
        res, aux = pc.check(img, board, ppm, ref=ref)
    except Exception as e:  # registration failure counts as a failed (rejected) board
        rows.append({**base, 'variant': 'good', 'kind': '', 'error': repr(e), 'netlist_ok': False,
                     'score': 999.0})
        return rows, None
    t_check = time.perf_counter() - t0
    names = board.pad_labels()
    ref_pairs = pairs(res['reference_netlist'])

    def row(r, variant, kind, extra=None):
        got = pairs(r['extracted_netlist'])
        d = {**base, 'variant': variant, 'kind': kind, 'error': '',
             'netlist_ok': r['netlist_ok'], 'pixel_score_mm2': r['anomaly_score_mm2'],
             'score': r['anomaly_score_mm2'] + (0.0 if r['netlist_ok'] else 100.0),
             'opens': len(r['opens']), 'shorts': len(r['shorts']), 'missing_pads': len(r['missing_pads']),
             'pairs_ref': len(ref_pairs), 'pairs_got': len(got), 'pairs_tp': len(got & ref_pairs)}
        if extra:
            d.update(extra)
        return d

    tw = measure.trace_widths(img, aux['H'], board, ppm)
    tws = measure.summarize(tw)
    rows.append(row(res, 'good', '', {
        'seconds_check': round(t_check, 4),
        'orientation_deg': res['registration']['orientation_deg'],
        'ecc_cc': res['registration']['ecc_cc'],
        'trace_width_median_mm': tws.get('median_mm'), 'trace_profiles': tws.get('n_profiles'),
        'b_thr': res['copper_threshold_b_L'][0], 'L_thr': res['copper_threshold_b_L'][1]}))
    if do_overlay and overlay_dir:
        stem = f"{label}_{os.path.splitext(os.path.basename(path))[0]}"
        cv2.imwrite(os.path.join(overlay_dir, stem + '_overlay.jpg'),
                    pc.overlay(aux['warped'], aux['copper'], aux['labels'], board, ppm, aux['assign'],
                               pc.verdict_text(res), res['pixel_defects']), [cv2.IMWRITE_JPEG_QUALITY, 85])

    pstem = f"{label}_{os.path.splitext(os.path.basename(path))[0]}"
    if save_dir:
        cv2.imwrite(os.path.join(save_dir, pstem + '_clean.jpg'), aux['warped'], [cv2.IMWRITE_JPEG_QUALITY, 95])
    rng = np.random.default_rng([seed, zlib.crc32(os.path.basename(path).encode())])
    gt, legend, cut = ref[0], ref[5], ref[3]
    for kind in defects.KINDS:
        for k in range(n_per_kind):
            try:
                im2, desc = defects.inject(aux['warped'], board, ppm, kind, rng, aux['copper'], legend, gt, cut)
            except RuntimeError as e:
                rows.append({**base, 'variant': 'defect', 'kind': kind, 'error': 'inject: ' + str(e)})
                continue
            extra = {'defect_x_mm': round(desc['x_mm'], 2), 'defect_y_mm': round(desc['y_mm'], 2),
                     'defect_size': desc.get('size_mm', desc.get('size_mm2')),
                     'defect_size_unit': 'mm2' if 'size_mm2' in desc else 'mm'}
            if save_dir:   # written before analysis, so the files show exactly what the checker gets
                extra.update(save_defect(save_dir, f"{pstem}_{kind}" + (f"{k + 1}" if n_per_kind > 1 else ''),
                                         aux['warped'], im2, kind, desc, ppm))
            r2, a2 = pc.analyze(im2, board, ppm, ref)
            rows.append(row(r2, 'defect', kind, extra))
            if do_overlay and overlay_dir and k == 0:
                stem = f"{label}_{os.path.splitext(os.path.basename(path))[0]}_{kind}"
                cv2.imwrite(os.path.join(overlay_dir, stem + '_overlay.jpg'),
                            pc.overlay(a2['warped'], a2['copper'], a2['labels'], board, ppm, a2['assign'],
                                       pc.verdict_text(r2), r2['pixel_defects']), [cv2.IMWRITE_JPEG_QUALITY, 85])
    return rows, {'board': label, 'photo': path, 'segments': tw}


# ------------------------------------------------------------------ metrics


def pick_threshold(good, bad, max_fnr):
    """Threshold t (fail if score >= t) set on validation.

    Among thresholds that keep FNR <= max_fnr, take those with the fewest false
    positives, then of those the fewest misses, and put the threshold midway
    between the highest good score below that range and the top of the range,
    so the margin is shared between good and defective boards."""
    good, bad = np.asarray(good, float), np.asarray(bad, float)
    if len(bad) == 0:
        return pc.MIN_DEFECT_MM2
    cand = np.unique(np.r_[good, bad, good + 1e-6])
    best, feas = None, []
    for t in cand:
        fp = int(np.sum(good >= t))
        fn = int(np.sum(bad < t))
        if fn <= max_fnr * len(bad):
            feas.append((t, fp))
    if not feas:
        return float(bad.min())
    min_fp = min(fp for _, fp in feas)
    ts = [t for t, fp in feas if fp == min_fp]
    fn_of = {t: int(np.sum(bad < t)) for t in ts}
    min_fn = min(fn_of.values())
    ts = [t for t in ts if fn_of[t] == min_fn]
    lo, hi = min(ts), max(ts)
    below = good[good < lo]
    prev = float(below.max()) if len(below) else 0.0
    return 0.5 * (prev + hi) if hi > prev else lo


def _f(v, nd=3):
    return 'n/a' if v is None else f'{v:.{nd}f}'


def rates(good, bad, t):
    fp = int(np.sum(np.asarray(good) >= t))
    fn = int(np.sum(np.asarray(bad) < t))
    return fp, len(good), fn, len(bad)


def roc(good, bad):
    th = np.unique(np.r_[good, bad, np.inf])
    pts = []
    for t in th[::-1]:
        fp, ng, fn, nb = rates(good, bad, t)
        pts.append((fp / max(ng, 1), 1 - fn / max(nb, 1)))
    return np.array(pts)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--photos', required=True)
    ap.add_argument('--kicad-root', required=True)
    ap.add_argument('--out', default='eval_out')
    ap.add_argument('--ppm', type=float, default=pc.PPM)
    ap.add_argument('--defects-per-kind', type=int, default=1)
    ap.add_argument('--test-boards', default='', help='comma list, e.g. 1e,1f,2c,3c,4c,5c (default: last board per design)')
    ap.add_argument('--max-fnr', type=float, default=0.05)
    ap.add_argument('--jobs', type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument('--map', default=None, help='CSV of relative_path,board_label')
    ap.add_argument('--seed', type=int, default=513)
    ap.add_argument('--limit', type=int, default=0, help='use only the first N photos per board (quick runs)')
    ap.add_argument('--save-defects', nargs='?', const='first', default=None, choices=['first', 'all'],
                    help='write the simulated defects, before analysis, to OUT/defects/ '
                         '(first photo of each board; "all" for every photo)')
    a = ap.parse_args(argv)

    mapping = None
    if a.map:
        with open(a.map, newline='') as f:
            mapping = {r[0].replace('\\', '/'): r[1].strip().lower() for r in csv.reader(f) if len(r) >= 2}
    designs = find_designs(a.kicad_root)
    photos = [(p, l) for p, l in find_photos(a.photos, mapping) if l[0] in designs]
    if a.limit:
        seen = {}
        keep = []
        for p, l in photos:
            seen[l] = seen.get(l, 0) + 1
            if seen[l] <= a.limit:
                keep.append((p, l))
        photos = keep
    if not photos:
        sys.exit('no labelled photos found (expected 1a, 2b ... in file or folder names; or use --map)')
    boards = sorted({l for _, l in photos})
    if a.test_boards:
        test = {b.strip().lower() for b in a.test_boards.split(',')}
    else:
        test = set()
        for d in sorted({b[0] for b in boards}):
            bs = sorted(b for b in boards if b[0] == d)
            test |= set(bs[-2:] if len(bs) >= 6 else bs[-1:])
    print(f'{len(photos)} photos, boards {",".join(boards)}; held-out test boards: {",".join(sorted(test))}')

    os.makedirs(a.out, exist_ok=True)
    ovd = os.path.join(a.out, 'overlays')
    os.makedirs(ovd, exist_ok=True)
    dfd = None
    if a.save_defects:
        dfd = os.path.join(a.out, 'defects')
        os.makedirs(dfd, exist_ok=True)
    first = {}
    jobs = []
    for p, l in photos:
        is_first = l not in first
        save = dfd if (dfd and (a.save_defects == 'all' or is_first)) else None
        jobs.append((p, l, designs[l[0]], a.ppm, a.defects_per_kind, a.seed, ovd, is_first, save))
        first.setdefault(l, p)

    t0 = time.time()
    rows, widths = [], []
    if a.jobs > 1:
        with Pool(a.jobs) as pool:
            for i, (r, w) in enumerate(pool.imap_unordered(work, jobs, chunksize=1), 1):
                rows += r
                if w:
                    widths.append(w)
                print(f'\r{i}/{len(jobs)} photos  {time.time() - t0:.0f} s', end='', flush=True)
    else:
        for i, j in enumerate(jobs, 1):
            r, w = work(j)
            rows += r
            if w:
                widths.append(w)
            print(f'\r{i}/{len(jobs)} photos  {time.time() - t0:.0f} s', end='', flush=True)
    print()
    for r in rows:
        r['split'] = 'test' if r['board'] in test else 'val'

    keys = []
    for r in rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    with open(os.path.join(a.out, 'results.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)

    ok = [r for r in rows if 'score' in r]
    G = {s: [r['score'] for r in ok if r['variant'] == 'good' and r['split'] == s] for s in ('val', 'test')}
    B = {s: [r['score'] for r in ok if r['variant'] == 'defect' and r['split'] == s] for s in ('val', 'test')}
    t = max(pick_threshold(G['val'], B['val'], a.max_fnr), 1e-6)
    if dfd:
        saved = sorted((r for r in rows if r.get('defect_image')), key=lambda r: r['defect_image'])
        with open(os.path.join(dfd, 'index.csv'), 'w', newline='') as f:
            w = csv.writer(f)
            w.writerow(['image', 'marked_image', 'clean_image', 'photo', 'board', 'split', 'kind',
                        'x_mm', 'y_mm', 'size', 'size_unit', 'bbox_px_x_y_w_h',
                        'netlist_ok', 'opens', 'shorts', 'pixel_score_mm2', 'caught'])
            for r in saved:
                img = os.path.basename(r['defect_image'])
                stem = f"{r['board']}_{os.path.splitext(os.path.basename(r['photo']))[0]}"
                w.writerow([img, img[:-4] + '_marked.jpg', stem + '_clean.jpg',
                            os.path.relpath(r['photo'], a.photos).replace('\\', '/'), r['board'], r['split'],
                            r['kind'], r['defect_x_mm'], r['defect_y_mm'], r['defect_size'], r['defect_size_unit'],
                            r['defect_bbox_px'], r.get('netlist_ok'), r.get('opens'), r.get('shorts'),
                            r.get('pixel_score_mm2'), bool(r.get('score', 999) >= t)])
    S = {'threshold_score': t,
         'threshold_meaning': ('netlist check only (any pixel blob passes)' if t > 99 else
                               f'fail if netlist check fails or a copper blob >= {t:.3f} mm^2'),
         'n_photos': len(photos), 'boards': boards, 'test_boards': sorted(test),
         'inject_errors': sum(1 for r in rows if str(r.get('error', '')).startswith('inject')),
         'registration_errors': sum(1 for r in rows if r['variant'] == 'good' and r.get('error'))}
    for s in ('val', 'test'):
        fp, ng, fn, nb = rates(G[s], B[s], t)
        S[s] = {'good': ng, 'defective': nb, 'FP': fp, 'FN': fn,
                'FPR_wilson95': wilson(fp, ng), 'FNR_wilson95': wilson(fn, nb)}
        S[s]['recall_by_kind'] = {}
        for kind in defects.KINDS:
            sc = [r['score'] for r in ok if r['variant'] == 'defect' and r['split'] == s and r['kind'] == kind]
            S[s]['recall_by_kind'][kind] = wilson(int(np.sum(np.asarray(sc) >= t)), len(sc))
        # netlist check alone
        gn = [r for r in ok if r['variant'] == 'good' and r['split'] == s]
        bn = [r for r in ok if r['variant'] == 'defect' and r['split'] == s]
        S[s]['netlist_only'] = {'FPR_wilson95': wilson(sum(not r['netlist_ok'] for r in gn), len(gn)),
                                'FNR_wilson95': wilson(sum(r['netlist_ok'] for r in bn), len(bn))}
    # false positives per design (all splits)
    S['false_positive_photos'] = [{'photo': r['photo'], 'board': r['board'], 'score': r['score']}
                                  for r in ok if r['variant'] == 'good' and r['score'] >= t]
    # connection-level netlist precision / recall on good photos
    gp = [r for r in ok if r['variant'] == 'good' and 'pairs_tp' in r]
    tp = sum(r['pairs_tp'] for r in gp)
    S['netlist_connections_good'] = {'precision': tp / max(1, sum(r['pairs_got'] for r in gp)),
                                     'recall': tp / max(1, sum(r['pairs_ref'] for r in gp))}
    # timing
    secs = [r['seconds_check'] for r in ok if r['variant'] == 'good' and 'seconds_check' in r]
    if len(secs) > 1:
        secs = secs[1:]
    S['timing_seconds_per_photo'] = {'mean': float(np.mean(secs)) if secs else None,
                                     'sd': float(np.std(secs, ddof=1)) if len(secs) > 1 else None,
                                     'n': len(secs), 'jobs': a.jobs,
                                     'note': 'full pipeline per photo on one CPU core (parallel runs share the CPU)'}
    # trace width
    per_board = {}
    for w in widths:
        s_ = measure.summarize(w['segments'])
        if s_.get('n_profiles'):
            per_board.setdefault(w['board'], []).append(s_['median_mm'])
    S['trace_width'] = {
        'design_copper_mm': 0.2, 'design_mask_opening_mm': 0.6,
        'all_photos_median_mm': float(np.median([v for vs in per_board.values() for v in vs])) if per_board else None,
        'per_board': {b: {'n_photos': len(v), 'mean_mm': float(np.mean(v)),
                          'sd_mm': float(np.std(v, ddof=1)) if len(v) > 1 else None}
                      for b, v in sorted(per_board.items())},
        'repeatability_sd_mm_mean_over_boards': float(np.mean([np.std(v, ddof=1) for v in per_board.values() if len(v) > 1]))
        if any(len(v) > 1 for v in per_board.values()) else None,
        'board_to_board_sd_mm': float(np.std([np.mean(v) for v in per_board.values()], ddof=1)) if len(per_board) > 1 else None}

    with open(os.path.join(a.out, 'summary.json'), 'w') as f:
        json.dump(S, f, indent=1, default=float)

    # ROC plot
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(5.2, 5))
        for s, col in (('val', '#7a5ca8'), ('test', '#c99a2e')):
            pg = [r['pixel_score_mm2'] for r in ok if r['variant'] == 'good' and r['split'] == s and 'pixel_score_mm2' in r]
            pb = [r['pixel_score_mm2'] for r in ok if r['variant'] == 'defect' and r['split'] == s and 'pixel_score_mm2' in r]
            if pg and pb:
                R = roc(pg, pb)
                ax.plot(R[:, 0], R[:, 1], color=col, lw=1, ls='--', label=f'pixel blobs only ({s})')
            if G[s] and B[s]:
                R = roc(G[s], B[s])
                ax.plot(R[:, 0], R[:, 1], color=col, lw=2, label=f'netlist + pixel ({s})')
                fp, ng, fn, nb = rates(G[s], B[s], t)
                ax.plot([fp / ng], [1 - fn / nb], 'o', color=col, ms=8, mec='k')
        ax.set_xlabel('False-positive rate (good boards failed)')
        ax.set_ylabel('True-positive rate (defective boards caught)')
        ax.set_xlim(-0.02, 1.0)
        ax.set_ylim(0, 1.02)
        ax.grid(alpha=.3)
        ax.legend(loc='lower right', fontsize=8)
        ax.set_title('Bare-board check, dots = operating point')
        fig.tight_layout()
        fig.savefig(os.path.join(a.out, 'roc.png'), dpi=160)
    except Exception as e:  # plotting is optional
        print('ROC plot skipped:', e)

    # markdown summary
    def pct(w):
        return f'{100 * w[0]:.1f}% [{100 * w[1]:.1f}, {100 * w[2]:.1f}]' if not math.isnan(w[0]) else 'n/a'
    md = ['# Bare-board check: evaluation', '',
          f"{S['n_photos']} real photos (all good, bare boards) and {len(B['val']) + len(B['test'])} synthetic defects. "
          f"Held-out boards: {', '.join(S['test_boards'])}.", '',
          f"Operating point (set on validation for FNR <= {100 * a.max_fnr:.0f}%): {S['threshold_meaning']}.", '',
          '| Split | Good | Defective | FPR (95% Wilson) | FNR (95% Wilson) |', '|---|---:|---:|---|---|']
    for s in ('val', 'test'):
        md.append(f"| {s} | {S[s]['good']} | {S[s]['defective']} | {pct(S[s]['FPR_wilson95'])} | {pct(S[s]['FNR_wilson95'])} |")
    md += ['', '| Defect kind | Recall, test (95% Wilson) |', '|---|---|']
    for kind, w in S['test']['recall_by_kind'].items():
        md.append(f'| {kind} | {pct(w)} |')
    tw = S['trace_width']
    md += ['', f"Netlist connections on good photos: precision {S['netlist_connections_good']['precision']:.4f}, "
               f"recall {S['netlist_connections_good']['recall']:.4f}.", '',
           f"Trace width: median {_f(tw['all_photos_median_mm'])} mm measured vs 0.2 mm design copper "
           f"(0.6 mm mask opening); repeatability SD {_f(tw['repeatability_sd_mm_mean_over_boards'], 4)} mm within a board, "
           f"{_f(tw['board_to_board_sd_mm'], 4)} mm between boards.", '',
           f"Time per photo: {_f(S['timing_seconds_per_photo']['mean'], 2)} s +/- {_f(S['timing_seconds_per_photo']['sd'], 2)} s "
           f"(n={S['timing_seconds_per_photo']['n']}, {S['timing_seconds_per_photo']['jobs']} parallel jobs).", '']
    if S['false_positive_photos']:
        md += ['False positives:', ''] + [f"- {r['board']} {os.path.basename(r['photo'])} score {r['score']:.3f}"
                                          for r in S['false_positive_photos']]
    with open(os.path.join(a.out, 'summary.md'), 'w') as f:
        f.write('\n'.join(md) + '\n')
    print('\n'.join(md))


if __name__ == '__main__':
    main()
