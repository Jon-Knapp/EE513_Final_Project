"""bareboard: classical bare-board inspection from one top-view photo.

    python bareboard.py photo.jpg board.kicad_pcb [--out DIR] [--ppm 20]
    python bareboard.py FOLDER --kicad-root ../kicad [--out DIR]

A folder is processed photo by photo. Each photo's design comes from the board
label in its file or folder name (3c_IMG_2150.JPG is design 3, layout
<kicad-root>/03_*/*.kicad_pcb), unless one layout is given for all of them.

Steps
  1. Find the dark solder-mask board against the light background, fit its
     four edges with robust line fits, and get the outline corners.
  2. Homography from those corners to the KiCad Edge.Cuts rectangle. The four
     90-degree orientations are tried; the one whose copper best matches the
     design wins. ECC on the copper maps then refines the homography.
  3. Copper (gold ENIG) is segmented in the registered image by thresholding
     the Lab b* (yellow) channel, then cleaned with morphology.
  4. Connected components of the copper are the extracted nets. Each KiCad pad
     is assigned the component under its annular ring. The same labelling run
     on the rasterised KiCad copper gives the reference top-side netlist.
  5. Opens (a reference net split over several components) and shorts (one
     component touching several reference nets) are reported, plus a pixel
     comparison against the design: missing copper and extra copper blobs.

Outputs in --out: <stem>_overlay.png, <stem>_registered.png, <stem>_copper.png,
<stem>_result.json (netlist, diff, verdict, scores).
"""
import argparse
import json
import math
import os
import sys
import time

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from kicad_pcb import Board  # noqa: E402

# ---------------------------------------------------------------- defaults
PPM = 20.0            # canonical frame, pixels per mm
DET_LONG = 1600       # long side of the image used for board detection
CLOSE_MM = 0.05       # morphology close radius on the copper mask (TO-92 pads are only 0.22 mm apart)
TOL_MM = 0.35         # positional tolerance for the pixel comparison
REPORT_MM2 = 0.05         # smallest blob listed in the report
MIN_DEFECT_MM2 = 0.25  # smallest extra/missing copper blob that fails a board (tune on validation)
B_REL = 6.0               # copper b* must be at least this far above the mask's median b*
L_MIN_GAP, L_MAX = 12.0, 90.0  # lightness threshold: at least mask+12, at most 90
L_FRAC = 0.35             # L threshold: this far from mask median to copper median
SILK_GROW_MM = 0.15       # legend lines are widened by this much on each side (print spread, registration)
MASK_MARGIN_MM = 0.2      # solder-mask margin around copper in these layouts
OPENING_MM = 0.3          # no legend within this distance of design copper (mask opening)
NARROW_GAP_MM = 0.45    # design gaps narrower than this (TO-92 0.22 mm, CP 0.4 mm) are cut, not inspected for shorts
EXTRA_L_FRAC = 0.5        # extra copper: at least half way from mask to copper lightness
EXTRA_B_REL = 10.0        # ... and this much yellower than the mask
RING_MIN = 0.25       # share of a pad ring that must be copper for the pad to count


# ---------------------------------------------------------------- step 1
def find_board_quad(img_bgr, aspect=None):
    """Return the 4 outline corners (float32, image px, TL,TR,BR,BL order) and the board mask.

    Dark blobs (Otsu on Lab L) are candidates. A blob that touches the image
    border (a floor, a shadow) is skipped; the rest are ranked by area times
    rectangularity, and, when the design's aspect ratio is given, by how well
    their minimum-area rectangle matches it.
    """
    h, w = img_bgr.shape[:2]
    s = DET_LONG / max(h, w)
    small = cv2.resize(img_bgr, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA) if s < 1 else img_bgr.copy()
    if s >= 1:
        s = 1.0
    L = cv2.cvtColor(small, cv2.COLOR_BGR2LAB)[..., 0]
    L = cv2.GaussianBlur(L, (5, 5), 0)
    _, m = cv2.threshold(L, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, k)   # copper and holes inside the board
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, k)    # specks on the background
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m, 8)
    if n < 2:
        raise RuntimeError('no board found')
    H_, W_ = m.shape
    best, best_score = None, -1.0
    for i in range(1, n):
        x, y, bw, bh, area = stats[i]
        if area < 0.002 * H_ * W_:
            continue
        touches = x <= 1 or y <= 1 or x + bw >= W_ - 1 or y + bh >= H_ - 1
        cnts, _ = cv2.findContours(np.uint8(lab[y:y + bh, x:x + bw] == i), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        c = max(cnts, key=cv2.contourArea)
        (_, _), (rw, rh), _ = cv2.minAreaRect(c)
        rect = area / max(rw * rh, 1.0)
        score = area * rect ** 4
        if aspect:
            ar = max(rw, rh) / max(min(rw, rh), 1.0)
            score *= math.exp(-abs(math.log(ar / aspect)) / 0.08)
        if touches:
            score *= 1e-3
        if score > best_score:
            best, best_score = i, score
    board = np.uint8(lab == best) * 255
    # fill interior holes (drill holes show the background through the board)
    cnts, _ = cv2.findContours(board, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cnt = max(cnts, key=cv2.contourArea)
    board = np.zeros_like(board)
    cv2.drawContours(board, [cnt], -1, 255, -1)

    # rough quad: approxPolyDP on the hull, else minAreaRect
    hull = cv2.convexHull(cnt)
    peri = cv2.arcLength(hull, True)
    quad = None
    for eps in np.linspace(0.01, 0.08, 15):
        ap = cv2.approxPolyDP(hull, eps * peri, True)
        if len(ap) == 4:
            quad = ap.reshape(4, 2).astype(np.float32)
            break
    if quad is None:
        quad = cv2.boxPoints(cv2.minAreaRect(cnt)).astype(np.float32)
    quad = order_corners(quad)

    # refine: robust line fit to the contour points near each rough edge
    pts = cnt.reshape(-1, 2).astype(np.float32)
    lines = []
    for i in range(4):
        a, b = quad[i], quad[(i + 1) % 4]
        d = b - a
        L_ = np.linalg.norm(d)
        u = d / L_
        nrm = np.array([-u[1], u[0]])
        rel = pts - a
        t = rel @ u
        dist = np.abs(rel @ nrm)
        sel = (t > 0.1 * L_) & (t < 0.9 * L_) & (dist < 0.02 * L_ + 3)
        if sel.sum() < 10:
            lines.append((a, u))
            continue
        vx, vy, x0, y0 = cv2.fitLine(pts[sel], cv2.DIST_HUBER, 0, 0.01, 0.01).ravel()
        lines.append((np.array([x0, y0]), np.array([vx, vy])))
    ref = []
    for i in range(4):
        p1, d1 = lines[(i - 1) % 4]
        p2, d2 = lines[i]
        A = np.array([d1, -d2]).T
        try:
            t = np.linalg.solve(A, p2 - p1)
            ref.append(p1 + t[0] * d1)
        except np.linalg.LinAlgError:
            ref.append(quad[i])
    quad = np.float32(ref) / s
    board_full = cv2.resize(board, (w, h), interpolation=cv2.INTER_NEAREST) if s < 1 else board
    return quad, board_full


def order_corners(q):
    q = np.asarray(q, np.float32)
    c = q.mean(0)
    ang = np.arctan2(q[:, 1] - c[1], q[:, 0] - c[0])
    q = q[np.argsort(ang)]                # clockwise in image coords, starting at -pi
    start = np.argmin(q.sum(1))           # top-left = smallest x+y
    return np.roll(q, -start, axis=0)


# ---------------------------------------------------------------- step 3
def copper_map(warped_bgr):
    """Return (b*, L) float32 maps of a registered image.

    ENIG gold is the only clearly yellow thing on the board: b* is about
    +11..+40 on copper, -8..0 on the purple mask and -4..+2 on white silkscreen.
    JPEG stores colour at half resolution, so b* bleeds across narrow gaps;
    lightness L is sharp (mask about 0..25, gold 70..175) and splits them.
    """
    lab = cv2.cvtColor(warped_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    return lab[..., 2] - 128, lab[..., 0]


def _otsu(v, lo, hi):
    if v.size < 50:
        return (lo + hi) / 2
    vmin, rng = float(v.min()), float(np.ptp(v)) + 1e-6
    v8 = np.clip((v - vmin) / rng * 255, 0, 255).astype(np.uint8)
    t8, _ = cv2.threshold(v8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return float(np.clip(vmin + t8 / 255.0 * rng, lo, hi))


def threshold_copper(bmap, lmap, valid, ppm, legend=None):
    """Copper = bright (L) and less blue than the mask (b*), inside the board, off the legend.

    Lightness is the main cue: Otsu over the board splits mask from bright
    copper, and the threshold sits L_FRAC of the way from the mask median to the
    copper median. Colour is relative: thin traces pick up the purple around
    them (in the Dec 11 photos traces read b* about -7, pads +6, mask -20), so
    copper only has to be B_REL above the mask's b*. White silkscreen is as
    bright as copper, so the design's F.SilkS legend (minus the mask openings,
    where the fab never prints) is excluded instead of relying on colour.
    """
    inb = valid > 0
    if legend is not None:
        inb = inb & (legend == 0)
    lv = lmap[inb]
    t_o = _otsu(lv, float(lv.min()), float(lv.max()))
    mask_px = inb & (lmap <= t_o)
    mask_l = float(np.median(lmap[mask_px])) if mask_px.any() else 10.0
    bright = inb & (lmap > t_o)
    cu_l = float(np.median(lmap[bright])) if bright.any() else mask_l + 80
    tl = float(np.clip(mask_l + L_FRAC * (cu_l - mask_l), mask_l + L_MIN_GAP, L_MAX))
    mask_b = float(np.median(bmap[mask_px])) if mask_px.any() else -5.0
    tb = mask_b + B_REL
    cu = np.uint8(inb & (lmap > tl) & (bmap > tb)) * 255
    r = int(round(CLOSE_MM * ppm))
    if r > 0:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
        cu = cv2.morphologyEx(cu, cv2.MORPH_CLOSE, k)
    # drop specks smaller than about 0.05 mm^2
    n, lab, st, _ = cv2.connectedComponentsWithStats(cu, 8)
    small = np.flatnonzero(st[:, cv2.CC_STAT_AREA] < 0.05 * ppm * ppm)
    cu[np.isin(lab, small[small > 0])] = 0
    return cu, (tb, tl, mask_l, cu_l, mask_b)


# ---------------------------------------------------------------- step 2
def _copper_likelihood(warped, legend=None):
    """0..1 map of 'bright and not blue', with the silkscreen legend suppressed."""
    lab = cv2.cvtColor(warped, cv2.COLOR_BGR2LAB).astype(np.float32)
    L, bb = lab[..., 0], lab[..., 2] - 128
    lo, hi = np.percentile(L, 50), np.percentile(L, 99.7)
    z = np.clip((L - lo) / (hi - lo + 1e-6), 0, 1)
    z *= np.clip((bb - np.median(bb)) / 10.0, 0, 1)
    if legend is not None:
        z[legend > 0] = 0
    return z


def ecc_refine(template, inp, ppm, levels=((0.25, 0.35), (0.5, 0.15))):
    """Coarse-to-fine ECC (homography). Returns W with inp(W x) ~ template(x), and the last cc."""
    W = np.eye(3, dtype=np.float32)
    cc = None
    crit = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 60, 1e-5)
    for sc, sig_mm in levels:
        S = np.diag([sc, sc, 1.0]).astype(np.float32)
        t = cv2.resize(template, None, fx=sc, fy=sc, interpolation=cv2.INTER_AREA)
        i = cv2.resize(inp, None, fx=sc, fy=sc, interpolation=cv2.INTER_AREA)
        sig = max(0.8, sig_mm * ppm * sc)
        t = cv2.GaussianBlur(t, (0, 0), sig)
        i = cv2.GaussianBlur(i, (0, 0), sig)
        Ws = (S @ W @ np.linalg.inv(S)).astype(np.float32)
        try:
            cc, Ws = cv2.findTransformECC(t, i, Ws, cv2.MOTION_HOMOGRAPHY, crit, None, 1)
        except cv2.error:
            break
        W = (np.linalg.inv(S) @ Ws @ S).astype(np.float32)
    return W, cc


def register(img, board, ppm, quad, gt=None, legend=None):
    W, H = board.canvas(ppm)
    dst = board.corners_px(ppm)
    gt = board.copper_mask(ppm) if gt is None else gt
    gt_soft = cv2.GaussianBlur(gt.astype(np.float32) / 255, (0, 0), 0.3 * ppm)
    # Orientation: everything printed on the board (copper openings and the
    # white legend) is brighter than the mask. Correlate lightness with that
    # template for each of the 4 corner orderings. Copper alone is not enough:
    # design 1's trace loop looks almost the same turned 180 degrees, but its
    # legend (R1, D1, J1 outlines and text) does not.
    sw, sh = W // 4, H // 4
    bright_t = gt_soft
    if legend is not None:
        bright_t = np.maximum(bright_t, cv2.GaussianBlur(legend.astype(np.float32) / 255, (0, 0), 0.3 * ppm))
    g = cv2.resize(bright_t, (sw, sh), interpolation=cv2.INTER_AREA)
    m = np.zeros((sh, sw), np.uint8)
    e = max(2, int(0.08 * min(sw, sh)))  # ignore a border band: corner fits can be off by a few px
    m[e:-e, e:-e] = 1
    gz = g[m > 0]
    gz = (gz - gz.mean()) / (gz.std() + 1e-6)
    best = None
    for rot in range(4):
        src = np.roll(quad, -rot, axis=0)
        Hm = cv2.getPerspectiveTransform(src, dst)
        small = cv2.warpPerspective(img, np.diag([0.25, 0.25, 1.0]) @ Hm, (sw, sh), flags=cv2.INTER_AREA)
        L = copper_map(small)[1][m > 0]
        z = (L - L.mean()) / (L.std() + 1e-6)
        score = float((z * gz).mean())
        if best is None or score > best[0]:
            best = (score, rot, Hm)
    score, rot, Hm = best
    warped = cv2.warpPerspective(img, Hm, (W, H), flags=cv2.INTER_LINEAR)

    # ECC refinement, coarse to fine, on the mask openings vs a copper likelihood map
    ecc_ok, cc = False, None
    tmpl = board.copper_mask(ppm, grow=MASK_MARGIN_MM).astype(np.float32) / 255
    leg = None
    if legend is not None:
        leg = cv2.dilate(legend, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (int(0.6 * ppm) | 1,) * 2))
    inp = _copper_likelihood(warped, leg).astype(np.float32)
    Wm, cc = ecc_refine(tmpl, inp, ppm)
    if cc is not None and cc > 0.2:
        Hm2 = np.linalg.inv(np.linalg.inv(Hm) @ Wm)
        if np.isfinite(Hm2).all():
            Hm = Hm2
            warped = cv2.warpPerspective(img, Hm, (W, H), flags=cv2.INTER_LINEAR)
            ecc_ok = True
    return Hm, warped, {'orientation_deg': 90 * rot, 'orientation_score': score,
                        'ecc_refined': ecc_ok, 'ecc_cc': float(cc) if ecc_ok else None}


# ---------------------------------------------------------------- step 4
def pad_rings(board, ppm, shape):
    """List of pixel index arrays, one per pad: the pad copper minus its drill."""
    rings = []
    for p in board.pads:
        m = np.zeros(shape, np.uint8)
        board.draw_pad(m, p, ppm, 255, grow=0.0, hole=True)
        rings.append(np.flatnonzero(m))
    return rings


def assign_pads(labels, cu, rings):
    out = []
    flat_l, flat_c = labels.ravel(), cu.ravel()
    for idx in rings:
        if len(idx) == 0:
            out.append((0, 0.0))
            continue
        cov = float((flat_c[idx] > 0).mean())
        ls = flat_l[idx]
        ls = ls[ls > 0]
        if cov < RING_MIN or len(ls) == 0:
            out.append((0, cov))
        else:
            out.append((int(np.bincount(ls).argmax()), cov))
    return out


def groups(assign, names):
    g = {}
    for (lab, _), n in zip(assign, names):
        if lab:
            g.setdefault(lab, []).append(n)
    return sorted(sorted(v) for v in g.values())


def compare(ref_assign, got_assign, names):
    """Opens, shorts and missing pads of the extracted netlist against the reference."""
    ref_of = {n: l for (l, _), n in zip(ref_assign, names)}
    got_of = {n: l for (l, _), n in zip(got_assign, names)}
    opens, shorts, missing = [], [], []
    for n in names:
        if ref_of[n] and not got_of[n]:
            missing.append(n)
    by_ref = {}
    for n in names:
        if ref_of[n]:
            by_ref.setdefault(ref_of[n], []).append(n)
    for r, pads in by_ref.items():
        comps = {}
        for n in pads:
            if got_of[n]:
                comps.setdefault(got_of[n], []).append(n)
        if len(comps) > 1:
            opens.append(sorted(sorted(v) for v in comps.values()))
    by_got = {}
    for n in names:
        if got_of[n]:
            by_got.setdefault(got_of[n], []).append(n)
    for g, pads in by_got.items():
        refs = {}
        for n in pads:
            refs.setdefault(ref_of[n], []).append(n)
        if len(refs) > 1:
            shorts.append(sorted(sorted(v) for v in refs.values()))
    return opens, shorts, missing


# ---------------------------------------------------------------- step 5
def pixel_defects(cu, gt, valid, ppm, opening=None, cu_extra=None):
    """Extra copper: detected more than TOL_MM outside the mask opening (the bare
    laminate beside a trace looks as bright as the copper at ~10 px/mm).
    Missing copper: design copper with nothing detected within TOL_MM.
    valid already excludes the legend. cu_extra, if given, is a stricter copper
    map used for the extra-copper test only."""
    tol = max(1, int(round(TOL_MM * ppm)))
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * tol + 1, 2 * tol + 1))
    ref_open = gt if opening is None else opening
    extra = cv2.bitwise_and(cu if cu_extra is None else cu_extra, cv2.bitwise_not(cv2.dilate(ref_open, k)))
    extra = cv2.bitwise_and(extra, valid)
    missing = cv2.bitwise_and(gt, cv2.bitwise_not(cv2.dilate(cu, k)))
    res = {}
    for name, m in (('extra', extra), ('missing', missing)):
        n, _, st, cen = cv2.connectedComponentsWithStats(m, 8)
        blobs = []
        for i in range(1, n):
            area = st[i, cv2.CC_STAT_AREA] / ppm ** 2
            if area >= REPORT_MM2:
                blobs.append({'x_mm': float(cen[i][0] / ppm), 'y_mm': float(cen[i][1] / ppm),
                              'area_mm2': round(float(area), 3),
                              'bbox_px': [int(v) for v in st[i, :4]]})
        res[name] = sorted(blobs, key=lambda b: -b['area_mm2'])
    return res, extra, missing


# ---------------------------------------------------------------- overlay
def overlay(warped, cu, labels, board, ppm, assign, verdict, defects):
    vis = (warped.astype(np.float32) * 0.45).astype(np.uint8)
    n = labels.max() + 1
    rng = np.random.default_rng(7)
    cols = rng.integers(60, 255, (n, 3), dtype=np.int32)
    cols[0] = 0
    col_img = cols[labels].astype(np.uint8)
    m = cu > 0
    vis[m] = (0.25 * vis[m] + 0.75 * col_img[m]).astype(np.uint8)
    for p, (lab, cov) in zip(board.pads, assign):
        x, y = board.to_px(p['x'], p['y'], ppm)
        c = (0, 255, 0) if lab else (0, 0, 255)
        cv2.circle(vis, (int(x), int(y)), int(0.5 * max(p['w'], p['h']) * ppm) + 3, c, 2)
    for kind, col in (('extra', (0, 0, 255)), ('missing', (255, 0, 255))):
        for bl in defects[kind]:
            x, y, w, h = bl['bbox_px']
            cv2.rectangle(vis, (x - 6, y - 6), (x + w + 6, y + h + 6), col, 3)
    txt = f"{verdict}"
    cv2.putText(vis, txt, (20, 60), cv2.FONT_HERSHEY_SIMPLEX, 1.8, (255, 255, 255), 6)
    cv2.putText(vis, txt, (20, 60), cv2.FONT_HERSHEY_SIMPLEX, 1.8,
                (0, 200, 0) if verdict.startswith('PASS') else (0, 0, 255), 3)
    return vis


# ---------------------------------------------------------------- narrow gaps
def narrow_gap_cut(gt, ppm, max_gap_mm=NARROW_GAP_MM):
    """Pixels on the mid-line between two different design copper features that are
    closer than max_gap_mm (TO-92 pads are 0.22 mm apart). At about 18 px/mm and
    with JPEG blur the camera cannot resolve these gaps, so the copper mask is cut
    along them before labelling. Returns (cut mask, number of such gaps)."""
    inv = cv2.bitwise_not(gt)
    dist, lab = cv2.distanceTransformWithLabels(inv, cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_CCOMP)
    lim = 0.5 * max_gap_mm * ppm + 0.5
    cut = np.zeros(gt.shape, np.uint8)
    pairs = set()
    for dy, dx in ((0, 1), (1, 0), (1, 1), (1, -1)):
        a = lab[max(0, -dy):lab.shape[0] - max(0, dy), max(0, -dx):lab.shape[1] - max(0, dx)]
        b = lab[max(0, dy):, max(0, dx):lab.shape[1] + min(0, dx) if dx < 0 else None][:a.shape[0], :a.shape[1]]
        da = dist[max(0, -dy):dist.shape[0] - max(0, dy), max(0, -dx):dist.shape[1] - max(0, dx)]
        edge = (a != b) & (da < lim) & (da > 0)
        ys, xs = np.nonzero(edge)
        cut[ys + max(0, -dy), xs + max(0, -dx)] = 255
        for u, v in zip(a[edge][::25], b[edge][::25]):
            pairs.add((min(u, v), max(u, v)))
    cut = cv2.dilate(cut, cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3)))
    cut[gt > 0] = 0
    return cut, len(pairs)


_OPEN_CACHE = {}


def board_opening(board, ppm):
    """Solder-mask openings: copper grown by the 0.2 mm mask margin."""
    key = (board.path, ppm)
    if key not in _OPEN_CACHE:
        _OPEN_CACHE[key] = board.copper_mask(ppm, grow=MASK_MARGIN_MM)
    return _OPEN_CACHE[key]


_THIN_CACHE = {}
SILK_SHIFT_MM = 0.3       # search window for the legend's print offset against copper


def align_legend(light, board, ppm, legend):
    """Find the legend's print offset and return the legend shifted by it.

    Fabs print the silkscreen in a separate step, so it can sit 0.1-0.2 mm off
    the copper. A legend line that slips out of the exclusion band reads as a
    thin copper line and can join two nets (seen on design 5's TO-92 outline).
    Search integer shifts within SILK_SHIFT_MM for the one where the thin
    (ungrown) legend is brightest, then move the grown legend by it.
    """
    key = (board.path, ppm)
    if key not in _THIN_CACHE:
        thin = board.silk_mask(ppm, grow=0.0)
        thin = cv2.bitwise_and(thin, cv2.bitwise_not(board.copper_mask(ppm, grow=OPENING_MM + 0.2)))
        _THIN_CACHE[key] = np.flatnonzero(thin)
    idx = _THIN_CACHE[key]
    if len(idx) < 50:
        return legend, (0, 0)
    H, W = light.shape
    ys, xs = np.divmod(idx, W)
    r = int(round(SILK_SHIFT_MM * ppm))
    best = (-1e9, 0, 0)
    for dy in range(-r, r + 1):
        for dx in range(-r, r + 1):
            yy, xx = ys + dy, xs + dx
            ok = (yy >= 0) & (yy < H) & (xx >= 0) & (xx < W)
            v = float(light[yy[ok], xx[ok]].mean())
            if v > best[0]:
                best = (v, dx, dy)
    _, dx, dy = best
    if dx == 0 and dy == 0:
        return legend, (0, 0)
    M = np.float32([[1, 0, dx], [0, 1, dy]])
    moved = cv2.warpAffine(legend, M, (W, H), flags=cv2.INTER_NEAREST)
    return cv2.bitwise_or(moved, legend) if max(abs(dx), abs(dy)) <= 1 else moved, (dx, dy)


def verdict_text(res):
    t = res['verdict']
    if t == 'FAIL':
        t += f"  opens {len(res['opens'])}  shorts {len(res['shorts'])}  blob {res['anomaly_score_mm2']:.2f} mm2"
    return t


# ---------------------------------------------------------------- main API
def reference(board, ppm):
    """Reference top-side netlist from the rasterised design (same code path as the photo)."""
    gt = board.copper_mask(ppm)
    gt_holes = board.copper_mask(ppm, holes=True)
    _, lab = cv2.connectedComponents(gt_holes, connectivity=8)
    rings = pad_rings(board, ppm, gt.shape)
    ref_assign = assign_pads(lab, gt_holes, rings)
    cut, n_narrow = narrow_gap_cut(gt, ppm)
    r = max(1, int(round(OPENING_MM * ppm)))
    opening = cv2.dilate(gt, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1)))
    legend = cv2.bitwise_and(board.silk_mask(ppm, grow=SILK_GROW_MM), cv2.bitwise_not(opening))
    return gt, ref_assign, rings, cut, n_narrow, legend


def analyze(warped, board, ppm=PPM, ref=None, min_defect_mm2=None):
    """Inspect an image already registered to the board frame."""
    t0 = time.perf_counter()
    min_defect_mm2 = MIN_DEFECT_MM2 if min_defect_mm2 is None else min_defect_mm2
    H, W = warped.shape[:2]
    valid = np.full((H, W), 255, np.uint8)
    edge = int(round(0.6 * ppm))   # ignore the outermost 0.6 mm (edge bevel, mouse bites)
    valid[:edge] = valid[-edge:] = 0
    valid[:, :edge] = valid[:, -edge:] = 0
    yel, light = copper_map(warped)
    gt, ref_assign, rings, cut, n_narrow, legend = ref if ref is not None else reference(board, ppm)
    legend, silk_shift = align_legend(light, board, ppm, legend)
    cu, thr = threshold_copper(yel, light, valid, ppm, legend)
    cu_net = cu.copy()
    cu_net[cut > 0] = 0          # split design gaps the camera cannot resolve
    _, labels = cv2.connectedComponents(cu_net, connectivity=8)
    got_assign = assign_pads(labels, cu, rings)
    names = board.pad_labels()
    opens, shorts, missing = compare(ref_assign, got_assign, names)
    # Extra copper must look like real exposed metal, not a lighter patch of mask
    # (glare, the bevel along the board edge): brighter and yellower than the
    # loose map that traces the thin, purple-tinted traces.
    _, _, mask_l, cu_l, mask_b = thr
    strict = (light > mask_l + EXTRA_L_FRAC * (cu_l - mask_l)) & (yel > mask_b + EXTRA_B_REL)
    cu_extra = cv2.bitwise_and(cu, np.uint8(strict) * 255)
    defects, extra, miss = pixel_defects(cu, gt, cv2.bitwise_and(valid, cv2.bitwise_not(legend)), ppm,
                                         opening=board_opening(board, ppm), cu_extra=cu_extra)
    net_fail = bool(opens or shorts or missing)
    score = max([b['area_mm2'] for b in defects['extra'] + defects['missing']] + [0.0])
    pix_fail = score >= min_defect_mm2
    verdict = 'FAIL' if (net_fail or pix_fail) else 'PASS'
    result = {
        'board': os.path.basename(board.path), 'ppm': ppm, 'verdict': verdict,
        'netlist_ok': not net_fail, 'pixel_ok': not pix_fail,
        'anomaly_score_mm2': score, 'min_defect_mm2': min_defect_mm2,
        'opens': opens, 'shorts': shorts, 'missing_pads': missing,
        'pixel_defects': {k: [b for b in v if b['area_mm2'] >= REPORT_MM2] for k, v in defects.items()},
        'extracted_netlist': groups(got_assign, names),
        'reference_netlist': groups(ref_assign, names),
        'pad_coverage': {n: round(c, 3) for n, (_, c) in zip(names, got_assign)},
        'narrow_gaps_not_inspected': n_narrow,
        'silk_shift_mm': [round(silk_shift[0] / ppm, 2), round(silk_shift[1] / ppm, 2)],
        'copper_threshold_b_L': [round(thr[0], 2), round(thr[1], 2)],
        'seconds_analyze': round(time.perf_counter() - t0, 3),
    }
    return result, {'warped': warped, 'copper': cu, 'labels': labels, 'assign': got_assign,
                    'extra': extra, 'missing': miss, 'L': light, 'b': yel}


def check(img, board, ppm=PPM, quad=None, ref=None, min_defect_mm2=None):
    """Full pipeline on a raw photo: find board, register, analyze."""
    t0 = time.perf_counter()
    if ref is None:
        ref = reference(board, ppm)
    if quad is None:
        bw, bh = board.size_mm
        quad, _ = find_board_quad(img, aspect=max(bw, bh) / min(bw, bh))
    Hm, warped, reginfo = register(img, board, ppm, quad, gt=ref[0], legend=ref[5])
    result, aux = analyze(warped, board, ppm, ref, min_defect_mm2)
    result['registration'] = {**reginfo, 'corners_px': np.round(quad, 2).tolist()}
    result['seconds'] = round(time.perf_counter() - t0, 3)
    aux['H'] = Hm
    return result, aux


def kicad_netlist_diff(board, ref_assign):
    """Where top copper alone does not join pads that KiCad puts on one net (e.g. joined by the B.Cu pour)."""
    names = board.pad_labels()
    by_net = {}
    for p, n, (lab, _) in zip(board.pads, names, ref_assign):
        if p['net']:
            by_net.setdefault(p['net'], set()).add(lab)
    return {net: len(labs) for net, labs in by_net.items() if len(labs) > 1}


OPERATING_POINT_MM2 = 0.184   # blob threshold that evaluate.py picked on the 12 validation boards


def _inspect_one(photo, board, a):
    img = cv2.imread(photo, cv2.IMREAD_COLOR)
    if img is None:
        print(f'{photo}: cannot read')
        return None
    res, aux = check(img, board, a.ppm, min_defect_mm2=a.min_defect)
    res['photo'] = photo
    res['kicad_nets_split_on_top_copper'] = kicad_netlist_diff(board, reference(board, a.ppm)[1])
    os.makedirs(a.out, exist_ok=True)
    stem = os.path.splitext(os.path.basename(photo))[0]
    cv2.imwrite(os.path.join(a.out, stem + '_registered.png'), aux['warped'])
    cv2.imwrite(os.path.join(a.out, stem + '_copper.png'), aux['copper'])
    cv2.imwrite(os.path.join(a.out, stem + '_overlay.png'),
                overlay(aux['warped'], aux['copper'], aux['labels'], board, a.ppm, aux['assign'],
                        verdict_text(res), {k: [b for b in v if b['area_mm2'] >= a.min_defect]
                                         for k, v in res['pixel_defects'].items()}))
    with open(os.path.join(a.out, stem + '_result.json'), 'w') as f:
        json.dump(res, f, indent=1)
    print(f"{os.path.basename(photo)}: {res['verdict']}  opens={len(res['opens'])} shorts={len(res['shorts'])} "
          f"missing_pads={len(res['missing_pads'])} largest_copper_blob={res['anomaly_score_mm2']:.2f} mm2 "
          f"({res['seconds']} s)")
    return res


def main(argv=None):
    import glob
    import re
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('photo', help='a photo, or a folder of photos')
    ap.add_argument('kicad_pcb', nargs='?', help='layout for every photo (else found from --kicad-root)')
    ap.add_argument('--kicad-root', default=os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'kicad'),
                    help='folder holding 01_*/ ... 05_*/ with the .kicad_pcb files')
    ap.add_argument('--out', default='bareboard_out')
    ap.add_argument('--ppm', type=float, default=PPM)
    ap.add_argument('--min-defect', type=float, default=OPERATING_POINT_MM2,
                    help='extra/missing copper blob area (mm^2) that fails a board (default: the evaluated operating point)')
    a = ap.parse_args(argv)
    if os.path.isdir(a.photo):
        photos = sorted(p for p in glob.glob(os.path.join(a.photo, '**', '*'), recursive=True)
                        if p.lower().endswith(('.jpg', '.jpeg', '.png')) and 'title' not in os.path.basename(p).lower())
    else:
        photos = [a.photo]
    if not photos:
        sys.exit(f'no photos in {a.photo}')
    layouts = {}
    for p in sorted(glob.glob(os.path.join(a.kicad_root, '0[0-9]_*', '*.kicad_pcb'))):
        layouts[str(int(os.path.basename(os.path.dirname(p))[:2]))] = p
    boards, results, t0 = {}, [], time.perf_counter()
    for photo in photos:
        pcb = a.kicad_pcb
        if pcb is None:
            hits = re.findall(r'(?<![0-9a-zA-Z])([1-9])([a-fA-F])(?![0-9a-zA-Z])', os.path.relpath(photo, a.photo)
                              if os.path.isdir(a.photo) else os.path.basename(photo))
            pcb = layouts.get(hits[-1][0]) if hits else None
            if pcb is None:
                print(f'{photo}: no board label in the name and no layout given; skipped')
                continue
        if pcb not in boards:
            boards[pcb] = Board(pcb)
        r = _inspect_one(photo, boards[pcb], a)
        if r is not None:
            results.append(r)
    if not results:
        return 2
    n_fail = sum(r['verdict'] != 'PASS' for r in results)
    dt = time.perf_counter() - t0
    if len(results) > 1:
        print(f'{len(results)} photos: {len(results) - n_fail} PASS, {n_fail} FAIL; '
              f'{dt / len(results):.2f} s per photo, outputs in {a.out}')
    return 0 if n_fail == 0 else 1


if __name__ == '__main__':
    sys.exit(main())
