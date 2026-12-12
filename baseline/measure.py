"""Sub-pixel trace width from a registered photo.

For every straight F.Cu segment at least 2 mm long, lightness profiles are
taken across the trace every 0.25 mm (skipping 0.8 mm at each end, where pads
and corners are). Each profile is sampled from the ORIGINAL photo through the
inverse homography, so there is no double interpolation. The edge on each side
is the sub-pixel half-maximum crossing between the local mask level and the
trace peak (linear interpolation between samples). Width is converted to mm by
the board frame, whose scale comes from the KiCad outline.
"""
import math

import cv2
import numpy as np

HALF_SPAN_MM = 0.55   # profile reaches this far either side of the centre line
STEP_MM = 0.01        # sample spacing along the profile
ALONG_MM = 0.25       # spacing between profiles along the trace
END_SKIP_MM = 0.8


def _edge(prof, c, direction, half):
    i = c
    n = len(prof)
    while 0 <= i + direction < n and prof[i + direction] >= half:
        i += direction
    j = i + direction
    if not (0 <= j < n):
        return None
    a, b = prof[i], prof[j]
    if a == b:
        return float(i)
    return i + direction * (a - half) / (a - b)


def trace_widths(photo_bgr, H_img_to_board, board, ppm, skip_points=None):
    """Return a list of dicts: segment index, net, design width, measured widths (mm)."""
    L = cv2.cvtColor(photo_bgr, cv2.COLOR_BGR2LAB)[..., 0].astype(np.float32)
    Hinv = np.linalg.inv(H_img_to_board)
    x0b, y0b, _, _ = board.outline
    offs = np.arange(-HALF_SPAN_MM, HALF_SPAN_MM + 1e-9, STEP_MM)
    c = len(offs) // 2
    base_n = int(0.12 / STEP_MM)
    out = []
    for si, s in enumerate(board.segments):
        dx, dy = s['x2'] - s['x1'], s['y2'] - s['y1']
        length = math.hypot(dx, dy)
        if length < 2.0:
            continue
        ux, uy = dx / length, dy / length
        nx, ny = -uy, ux
        ts = np.arange(END_SKIP_MM, length - END_SKIP_MM + 1e-9, ALONG_MM)
        widths = []
        for t in ts:
            cx, cy = s['x1'] + ux * t, s['y1'] + uy * t
            # board-mm -> board-px -> photo-px
            bx = (cx + nx * offs - x0b) * ppm
            by = (cy + ny * offs - y0b) * ppm
            pts = np.stack([bx, by, np.ones_like(bx)])
            q = Hinv @ pts
            px, py = q[0] / q[2], q[1] / q[2]
            prof = cv2.remap(L, px.astype(np.float32)[None], py.astype(np.float32)[None],
                             cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)[0]
            base = float(np.median(np.r_[prof[:base_n], prof[-base_n:]]))
            k = c - int(0.1 / STEP_MM) + int(np.argmax(prof[c - int(0.1 / STEP_MM): c + int(0.1 / STEP_MM) + 1]))
            peak = float(prof[k])
            if peak - base < 25:          # too little contrast (glare or a defect): skip
                continue
            half = 0.5 * (base + peak)
            left = _edge(prof, k, -1, half)
            right = _edge(prof, k, +1, half)
            if left is None or right is None:
                continue
            w = (right - left) * STEP_MM
            if 0.05 < w < 2 * HALF_SPAN_MM - 0.1:
                widths.append(w)
        if widths:
            out.append({'segment': si, 'net': s['net'], 'design_mm': s['w'],
                        'n': len(widths), 'median_mm': float(np.median(widths)),
                        'mean_mm': float(np.mean(widths)), 'sd_mm': float(np.std(widths))})
    return out


def summarize(per_segment):
    if not per_segment:
        return {'n_profiles': 0}
    w = np.concatenate([[d['median_mm']] * d['n'] for d in per_segment])
    return {'n_segments': len(per_segment), 'n_profiles': int(len(w)),
            'median_mm': float(np.median(w)), 'mean_mm': float(np.mean(w)), 'sd_mm': float(np.std(w)),
            'design_mm': float(np.median([d['design_mm'] for d in per_segment]))}
