"""Synthetic bare-board defects painted into a registered board image.

Each defect is drawn in the board frame (pixels = mm * ppm) using colours
sampled from the same photo, so lighting and noise match:

  open   a 0.3 to 1.0 mm stretch of a trace (and its mask opening) repainted as mask
  short  a 0.2 to 0.4 mm copper bridge from a trace or pad to nearby copper of
         another top-side net, 0.5 to 6 mm away, on a path that does not cross
         the silkscreen legend (a bridge under silkscreen is hidden from any
         top-view camera, so it is out of scope) or a design gap that bareboard.py
         does not inspect (the 0.22 mm TO-92 pad gaps)
  spur   a blob of stray copper, 0.3 to 1.5 mm^2, on bare mask at least 0.5 mm
         from any design copper

The edges of each patch are feathered over about 0.1 mm so it is not a
perfectly sharp synthetic edge.
"""
import math

import cv2
import numpy as np

KINDS = ('open', 'short', 'spur')
MAX_SHORT_MM = 6.0
MIN_SHORT_MM = 0.5   # bridges shorter than this are not injected (design gaps under 0.4 mm are not inspected)


def _colours(warped, copper, legend):
    lab = cv2.cvtColor(warped, cv2.COLOR_BGR2LAB)
    L = lab[..., 0]
    bare = (copper == 0) & (legend == 0) & (L < np.percentile(L, 60))
    mask_c = np.median(warped[bare], axis=0) if bare.any() else np.array([30, 15, 25])
    cu = copper > 0
    if cu.any():
        bright = cu & (L >= np.median(L[cu]))       # typical lit gold, not the dark plated holes
        cu_c = np.median(warped[bright], axis=0)
    else:
        cu_c = np.array([60, 150, 170])
    return mask_c.astype(np.float32), cu_c.astype(np.float32)


def _paint(img, mask, colour, ppm, noise_from=None, rng=None):
    """Alpha-blend colour into img where mask is set, with feathered edges and matched noise."""
    a = cv2.GaussianBlur(mask.astype(np.float32) / 255.0, (0, 0), max(0.6, 0.05 * ppm))
    a = np.clip(a * 1.6, 0, 1)[..., None]
    fill = np.empty_like(img, dtype=np.float32)
    fill[:] = colour
    if noise_from is not None and rng is not None:
        fill += rng.normal(0, noise_from, img.shape).astype(np.float32)
    out = img.astype(np.float32) * (1 - a) + fill * a
    return np.clip(out, 0, 255).astype(np.uint8)


def inject(warped, board, ppm, kind, rng, copper, legend, gt, cut=None):
    """Return (defective image, description dict).

    copper: detected copper mask of the good image; legend: F.SilkS mask;
    gt: design copper; cut: bareboard.py's narrow-gap cut (design gaps under
    NARROW_GAP_MM, which bareboard.py does not inspect), avoided by shorts."""
    block = legend if cut is None else cv2.bitwise_or(legend, cut)
    img = warped.copy()
    mask_c, cu_c = _colours(warped, copper, legend)
    noise = float(np.std(warped[(copper == 0) & (legend == 0)].astype(np.float32))) * 0.5
    H, W = gt.shape
    m = np.zeros((H, W), np.uint8)

    if kind == 'open':
        segs = [s for s in board.segments if math.hypot(s['x2'] - s['x1'], s['y2'] - s['y1']) >= 3.0]
        s = segs[rng.integers(len(segs))]
        t = rng.uniform(0.25, 0.75)
        g = rng.uniform(0.3, 1.0)
        x = s['x1'] + t * (s['x2'] - s['x1'])
        y = s['y1'] + t * (s['y2'] - s['y1'])
        ang = math.degrees(math.atan2(s['y2'] - s['y1'], s['x2'] - s['x1']))
        cx, cy = board.to_px(x, y, ppm)
        box = cv2.boxPoints(((cx, cy), (g * ppm, (s['w'] + 0.7) * ppm), ang))
        cv2.fillPoly(m, [np.int32(np.round(box))], 255)
        img = _paint(img, m, mask_c, ppm, noise, rng)
        return img, {'kind': 'open', 'x_mm': x - board.outline[0], 'y_mm': y - board.outline[1],
                     'size_mm': round(g, 3), 'net': s['net']}

    if kind == 'short':
        _, lab = cv2.connectedComponents(gt, connectivity=8)
        gy, gx = np.nonzero(gt)
        for _ in range(300):
            k0 = rng.integers(len(gy))
            px, py = int(gx[k0]), int(gy[k0])
            la = lab[py, px]
            s = {'net': ''}
            r = int(MAX_SHORT_MM * ppm)
            y0, y1, x0, x1 = max(0, py - r), min(H, py + r), max(0, px - r), min(W, px + r)
            win = lab[y0:y1, x0:x1]
            ys, xs = np.nonzero((win > 0) & (win != la))
            if len(ys) == 0:
                continue
            d = (ys + y0 - py) ** 2 + (xs + x0 - px) ** 2
            ok = d >= (MIN_SHORT_MM * ppm) ** 2         # below 0.5 mm the camera cannot resolve the gap
            if not ok.any():
                continue
            cand = np.flatnonzero(ok)
            cand = cand[np.argsort(d[cand])][:400:20]   # nearest few, spread out
            w = rng.uniform(0.2, 0.4)
            hit = None
            for k in cand:
                qx, qy = int(xs[k] + x0), int(ys[k] + y0)
                m[:] = 0
                cv2.line(m, (px, py), (qx, qy), 255, max(1, int(round(w * ppm))), cv2.LINE_AA)
                if not (block[m > 0] > 0).any():      # not under silkscreen, not across an uninspected gap
                    hit = (qx, qy)
                    break
            if hit is None:
                continue
            qx, qy = hit
            img = _paint(img, m, cu_c, ppm, noise * 0.6, rng)
            return img, {'kind': 'short', 'x_mm': (px + qx) / 2 / ppm, 'y_mm': (py + qy) / 2 / ppm,
                         'size_mm': round(math.hypot(qx - px, qy - py) / ppm, 3), 'width_mm': round(w, 3),
                         'net': s['net']}
        raise RuntimeError('no short candidate found')

    if kind == 'spur':
        far = cv2.dilate(gt, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (int(1.0 * ppm) * 2 + 1,) * 2))
        edge = int(2.0 * ppm)
        ok = (far == 0) & (legend == 0)
        ok[:edge] = ok[-edge:] = False
        ok[:, :edge] = ok[:, -edge:] = False
        ys, xs = np.nonzero(ok)
        k = rng.integers(len(ys))
        area = rng.uniform(0.3, 1.5)
        ratio = rng.uniform(1.0, 3.0)
        a = math.sqrt(area * ratio / math.pi)
        b = area / (math.pi * a)
        cv2.ellipse(m, (int(xs[k]), int(ys[k])), (max(1, int(a * ppm)), max(1, int(b * ppm))),
                    rng.uniform(0, 180), 0, 360, 255, -1)
        img = _paint(img, m, cu_c, ppm, noise * 0.6, rng)
        return img, {'kind': 'spur', 'x_mm': xs[k] / ppm, 'y_mm': ys[k] / ppm, 'size_mm2': round(area, 3)}

    raise ValueError(kind)
