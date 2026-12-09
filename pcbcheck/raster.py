"""Exact pixel masks of the top side, drawn from the parsed board geometry.

Image frame: the Edge.Cuts bounding box. Pixel (u, v) covers board point
x = x0 + (u + 0.5) / ppm,  y = y0 + (v + 0.5) / ppm   (mm, KiCad frame, y down),
so a pixel centre maps to mm with ``mm = origin + (px + 0.5) / ppm``.
"""
from __future__ import annotations

import colorsys
import math

import cv2
import numpy as np

from .kicad_board import Board, Segment

SHIFT = 4                       # cv2 fixed-point bits: 1/16 px vertex precision
_ONE = 1 << SHIFT


def _capsule(s: Segment, half_w: float, steps: int = 12) -> list[tuple[float, float]]:
    ang = math.atan2(s.y2 - s.y1, s.x2 - s.x1)
    pts = []
    for (cx, cy), a0 in (((s.x2, s.y2), ang - math.pi / 2), ((s.x1, s.y1), ang + math.pi / 2)):
        for i in range(steps + 1):
            a = a0 + math.pi * i / steps
            pts.append((cx + half_w * math.cos(a), cy + half_w * math.sin(a)))
    return pts


def _circle(cx, cy, r, steps=48):
    return [(cx + r * math.cos(2 * math.pi * i / steps), cy + r * math.sin(2 * math.pi * i / steps)) for i in range(steps)]


class Canvas:
    def __init__(self, board: Board, ppm: float):
        self.x0, self.y0, x1, y1 = board.outline_rect
        self.ppm = ppm
        self.w = int(math.ceil((x1 - self.x0) * ppm))
        self.h = int(math.ceil((y1 - self.y0) * ppm))

    def new(self, dtype=np.uint8):
        return np.zeros((self.h, self.w), dtype)

    def fill(self, img, poly, value=255):
        # pixel centre convention: mm -> px is (mm - origin) * ppm - 0.5
        arr = np.array([[((x - self.x0) * self.ppm - 0.5) * _ONE, ((y - self.y0) * self.ppm - 0.5) * _ONE]
                        for x, y in poly], dtype=np.float64)
        cv2.fillPoly(img, [np.round(arr).astype(np.int32)], value, lineType=cv2.LINE_8, shift=SHIFT)

    def meta(self) -> dict:
        return {'ppm': self.ppm, 'width_px': self.w, 'height_px': self.h, 'origin_mm': [self.x0, self.y0],
                'px_to_mm': 'x_mm = origin_x + (u + 0.5) / ppm ; y_mm = origin_y + (v + 0.5) / ppm'}


def render(board: Board, ppm: float = 40.0) -> tuple[dict[str, np.ndarray], dict]:
    """Return masks and metadata.

    copper_top   255 where top copper is (pads + F.Cu tracks), drill holes cut out
    mask_open    255 where the F.Mask layer is open (copper or bare laminate shows instead of purple mask)
    drills       255 inside drilled holes
    board        255 inside the Edge.Cuts outline
    net_labels   net index (1-based, see meta['nets']) on top copper, 0 elsewhere
    """
    cv = Canvas(board, ppm)
    nets = board.nets
    net_id = {n: i + 1 for i, n in enumerate(nets)}
    if len(nets) > 254:
        raise ValueError('too many nets for an 8-bit label image')

    copper, mask_open, drills, labels = cv.new(), cv.new(), cv.new(), cv.new()
    outline = cv.new()
    x0, y0, x1, y1 = board.outline_rect
    cv.fill(outline, [(x0, y0), (x1, y0), (x1, y1), (x0, y1)])

    for s in board.segments:
        if s.layer != 'F.Cu':
            continue
        poly = _capsule(s, s.width / 2)
        cv.fill(copper, poly)
        cv.fill(labels, poly, net_id.get(s.net, 255))
        if s.mask_margin is not None:
            cv.fill(mask_open, _capsule(s, s.width / 2 + s.mask_margin))
    for p in board.pads:
        if p.kind == 'np_thru_hole':
            if p.drill:
                cv.fill(drills, _circle(p.x, p.y, p.drill / 2))
            continue
        if not p.on_front:
            continue
        poly = p.outline()
        cv.fill(copper, poly)
        cv.fill(labels, poly, net_id.get(p.net, 255))
        if any(l in ('F.Mask', '*.Mask') for l in p.layers):
            cv.fill(mask_open, p.outline(grow=p.mask_margin))
        if p.drill:
            cv.fill(drills, _circle(p.x, p.y, p.drill / 2))

    copper[drills > 0] = 0
    labels[drills > 0] = 0
    mask_open[drills > 0] = 0
    meta = cv.meta() | {'nets': {str(i): n for n, i in net_id.items()}}
    return {'copper_top': copper, 'mask_open': mask_open, 'drills': drills, 'board': outline,
            'net_labels': labels}, meta


def net_colours(n: int) -> list[tuple[int, int, int]]:
    """n well-separated BGR colours."""
    out = []
    for i in range(n):
        r, g, b = colorsys.hsv_to_rgb((i * 0.618034) % 1.0, 0.85, 1.0)
        out.append((int(b * 255), int(g * 255), int(r * 255)))
    return out


def preview(masks: dict[str, np.ndarray], meta: dict, board: Board, ppm: float) -> np.ndarray:
    """Colour picture for eyeballing: mask purple, mask openings tan, each net its own colour, ref labels."""
    h, w = masks['board'].shape
    img = np.zeros((h, w, 3), np.uint8)
    img[masks['board'] > 0] = (70, 20, 43)            # purple solder mask (BGR)
    img[masks['mask_open'] > 0] = (120, 170, 190)     # bare laminate inside openings
    cols = net_colours(len(meta['nets']))
    for k, _ in meta['nets'].items():
        img[masks['net_labels'] == int(k)] = cols[int(k) - 1]
    img[masks['drills'] > 0] = (255, 255, 255)
    x0, y0 = meta['origin_mm']
    font_scale = ppm / 40 * 0.6
    for fp in board.footprints:
        if fp.courtyard:
            a = (int((fp.courtyard[0] - x0) * ppm), int((fp.courtyard[1] - y0) * ppm))
            b = (int((fp.courtyard[2] - x0) * ppm), int((fp.courtyard[3] - y0) * ppm))
            cv2.rectangle(img, a, b, (200, 200, 200), 1)
            cv2.putText(img, fp.ref, (a[0] + 3, a[1] + int(14 * font_scale / 0.6)), cv2.FONT_HERSHEY_SIMPLEX,
                        font_scale, (255, 255, 255), max(1, int(ppm / 40)), cv2.LINE_AA)
    # legend
    y = int(20 * font_scale / 0.6)
    for k, name in meta['nets'].items():
        cv2.putText(img, name, (6, y), cv2.FONT_HERSHEY_SIMPLEX, font_scale, cols[int(k) - 1],
                    max(1, int(ppm / 40)), cv2.LINE_AA)
        y += int(22 * font_scale / 0.6)
    return img
