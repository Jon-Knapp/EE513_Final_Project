"""Read a KiCad 10 .kicad_pcb into plain geometry: pads, tracks, zones, outline.

Coordinates are KiCad's: millimetres, x to the right, y down.
Angles are degrees, counter-clockwise as seen on screen (KiCad's convention).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field, asdict
from pathlib import Path

from . import sexpr as sx


def rotate(x: float, y: float, deg: float) -> tuple[float, float]:
    """Rotate a vector by ``deg`` CCW on screen, in KiCad's y-down frame."""
    if not deg:
        return x, y
    a = math.radians(deg)
    c, s = math.cos(a), math.sin(a)
    return x * c + y * s, -x * s + y * c


@dataclass
class Pad:
    ref: str
    number: str
    net: str
    kind: str            # thru_hole, smd, np_thru_hole, connect
    shape: str           # circle, rect, oval, roundrect, ...
    x: float             # absolute centre, mm
    y: float
    angle: float         # absolute pad rotation, deg
    w: float             # pad size before rotation
    h: float
    drill: float | None
    layers: list[str]
    rratio: float = 0.0  # roundrect corner ratio
    mask_margin: float = 0.0
    pinfunction: str = ''
    pintype: str = ''

    @property
    def pin(self) -> str:
        return f'{self.ref}-{self.number}'

    @property
    def on_front(self) -> bool:
        return any(l in ('F.Cu', '*.Cu') for l in self.layers)

    def outline(self, grow: float = 0.0, arc_steps: int = 16) -> list[tuple[float, float]]:
        """Pad copper outline as a polygon in absolute mm, optionally grown by ``grow`` on every side."""
        w, h = self.w + 2 * grow, self.h + 2 * grow
        if self.shape == 'circle':
            r = w / 2
            pts = [(r * math.cos(2 * math.pi * i / (4 * arc_steps)),
                    r * math.sin(2 * math.pi * i / (4 * arc_steps))) for i in range(4 * arc_steps)]
        else:
            if self.shape == 'oval':
                r = min(w, h) / 2
            elif self.shape == 'roundrect':
                r = self.rratio * min(self.w, self.h) + grow
            else:  # rect, trapezoid and custom fall back to their bounding rectangle
                r = 0.0
            pts = _rounded_rect(w, h, r, arc_steps)
        out = []
        for px, py in pts:
            rx, ry = rotate(px, py, self.angle)
            out.append((self.x + rx, self.y + ry))
        return out


def _rounded_rect(w: float, h: float, r: float, steps: int) -> list[tuple[float, float]]:
    hw, hh = w / 2, h / 2
    if r <= 1e-9:
        return [(-hw, -hh), (hw, -hh), (hw, hh), (-hw, hh)]
    r = min(r, hw, hh)
    pts = []
    for cx, cy, a0 in ((hw - r, -hh + r, -90), (hw - r, hh - r, 0), (-hw + r, hh - r, 90), (-hw + r, -hh + r, 180)):
        for i in range(steps + 1):
            a = math.radians(a0 + 90 * i / steps)
            pts.append((cx + r * math.cos(a), cy + r * math.sin(a)))
    return pts


@dataclass
class Footprint:
    ref: str
    value: str
    lib_id: str
    x: float
    y: float
    angle: float
    layer: str
    pads: list[Pad] = field(default_factory=list)
    courtyard: list[float] | None = None    # [xmin, ymin, xmax, ymax] absolute mm
    fab_bbox: list[float] | None = None     # body outline on F.Fab, same form


@dataclass
class Segment:
    x1: float
    y1: float
    x2: float
    y2: float
    width: float
    layer: str
    net: str
    mask_margin: float | None   # set when the track is exposed through the mask (layers include F.Mask)

    @property
    def length(self) -> float:
        return math.hypot(self.x2 - self.x1, self.y2 - self.y1)


@dataclass
class Zone:
    net: str
    layers: list[str]
    outline: list[tuple[float, float]]
    filled: dict[str, list[list[tuple[float, float]]]]  # layer -> filled polygons


@dataclass
class Board:
    path: str
    version: int
    generator_version: str
    outline_rect: list[float]       # [xmin, ymin, xmax, ymax] of Edge.Cuts, mm
    outline_shapes: list[dict]
    footprints: list[Footprint]
    segments: list[Segment]
    zones: list[Zone]
    arcs: int
    vias: int
    pad_to_mask_clearance: float

    @property
    def pads(self) -> list[Pad]:
        return [p for fp in self.footprints for p in fp.pads]

    @property
    def nets(self) -> list[str]:
        names = {p.net for p in self.pads if p.net} | {s.net for s in self.segments if s.net}
        return sorted(names)


def _xy(node) -> tuple[float, float]:
    return float(node[1]), float(node[2])


def _layers(node) -> list[str]:
    ls = sx.child(node, 'layers')
    if ls is not None:
        return [str(v) for v in ls[1:]]
    l = sx.value(node, 'layer')
    return [l] if l else []


def _net_name(node) -> str:
    """KiCad 10 writes ``(net "NAME")``; older files write ``(net 3 "NAME")``."""
    n = sx.child(node, 'net')
    if n is None:
        return ''
    return str(n[-1]) if len(n) > 1 else ''


def _graphic_points(g, fx=0.0, fy=0.0, fa=0.0) -> list[tuple[float, float]]:
    """Representative points of a gr_/fp_ graphic, transformed to absolute coordinates."""
    tag = g[0][3:]
    pts: list[tuple[float, float]] = []
    if tag in ('line', 'rect'):
        (x1, y1), (x2, y2) = _xy(sx.child(g, 'start')), _xy(sx.child(g, 'end'))
        pts = [(x1, y1), (x2, y1), (x2, y2), (x1, y2)] if tag == 'rect' else [(x1, y1), (x2, y2)]
    elif tag == 'circle':
        (cx, cy), (ex, ey) = _xy(sx.child(g, 'center')), _xy(sx.child(g, 'end'))
        r = math.hypot(ex - cx, ey - cy)
        pts = [(cx - r, cy - r), (cx + r, cy + r)]
    elif tag == 'arc':
        pts = [_xy(sx.child(g, k)) for k in ('start', 'mid', 'end')]
    elif tag == 'poly':
        pts = [_xy(p) for p in sx.child(g, 'pts')[1:] if p[0] == 'xy']
    out = []
    for x, y in pts:
        rx, ry = rotate(x, y, fa)
        out.append((fx + rx, fy + ry))
    return out


def _bbox(pts):
    if not pts:
        return None
    xs, ys = [p[0] for p in pts], [p[1] for p in pts]
    return [min(xs), min(ys), max(xs), max(ys)]


def load_board(path: str | Path) -> Board:
    root = sx.load(path)
    if root[0] != 'kicad_pcb':
        raise ValueError(f'{path} is not a kicad_pcb file')
    setup = sx.child(root, 'setup') or ['setup']
    p2m = float(sx.value(setup, 'pad_to_mask_clearance', 0.0))

    footprints: list[Footprint] = []
    for f in sx.children(root, 'footprint'):
        at = sx.child(f, 'at')
        fx, fy = float(at[1]), float(at[2])
        fa = float(at[3]) if len(at) > 3 else 0.0
        props = {p[1]: p[2] for p in sx.children(f, 'property')}
        fp = Footprint(ref=props.get('Reference', '?'), value=props.get('Value', ''), lib_id=str(f[1]),
                       x=fx, y=fy, angle=fa, layer=sx.value(f, 'layer', 'F.Cu'))
        fp_margin = sx.value(f, 'solder_mask_margin')
        crt, fab = [], []
        for g in f[1:]:
            if isinstance(g, list) and g and str(g[0]).startswith('fp_') and g[0] != 'fp_text':
                layer = sx.value(g, 'layer')
                if layer == 'F.CrtYd':
                    crt += _graphic_points(g, fx, fy, fa)
                elif layer == 'F.Fab':
                    fab += _graphic_points(g, fx, fy, fa)
        fp.courtyard, fp.fab_bbox = _bbox(crt), _bbox(fab)
        for p in sx.children(f, 'pad'):
            pat = sx.child(p, 'at')
            lx, ly = float(pat[1]), float(pat[2])
            pang = float(pat[3]) if len(pat) > 3 else fa
            rx, ry = rotate(lx, ly, fa)
            size = sx.child(p, 'size')
            drill = sx.child(p, 'drill')
            dval = None
            if drill is not None:
                nums = [v for v in drill[1:] if isinstance(v, float)]
                dval = nums[0] if nums else None
            margin = sx.value(p, 'solder_mask_margin', fp_margin if fp_margin is not None else p2m)
            fp.pads.append(Pad(ref=fp.ref, number=str(p[1]), net=_net_name(p), kind=str(p[2]), shape=str(p[3]),
                               x=fx + rx, y=fy + ry, angle=pang, w=float(size[1]), h=float(size[2]),
                               drill=dval, layers=_layers(p), rratio=float(sx.value(p, 'roundrect_rratio', 0.0)),
                               mask_margin=float(margin), pinfunction=str(sx.value(p, 'pinfunction', '')),
                               pintype=str(sx.value(p, 'pintype', ''))))
        footprints.append(fp)

    segments = []
    for s in sx.children(root, 'segment'):
        (x1, y1), (x2, y2) = _xy(sx.child(s, 'start')), _xy(sx.child(s, 'end'))
        layers = _layers(s)
        cu = [l for l in layers if l.endswith('.Cu')]
        exposed = any(l.endswith('.Mask') for l in layers)
        segments.append(Segment(x1, y1, x2, y2, float(sx.value(s, 'width')), cu[0] if cu else '', _net_name(s),
                                float(sx.value(s, 'solder_mask_margin', p2m)) if exposed else None))

    zones = []
    for z in sx.children(root, 'zone'):
        poly = sx.child(z, 'polygon')
        outline = [_xy(p) for p in sx.child(poly, 'pts')[1:]] if poly is not None else []
        filled: dict[str, list] = {}
        for fpoly in sx.children(z, 'filled_polygon'):
            filled.setdefault(sx.value(fpoly, 'layer'), []).append([_xy(p) for p in sx.child(fpoly, 'pts')[1:]])
        zones.append(Zone(_net_name(z), _layers(z), outline, filled))

    edge_shapes, edge_pts = [], []
    for g in root[1:]:
        if isinstance(g, list) and g and str(g[0]).startswith('gr_') and sx.value(g, 'layer') == 'Edge.Cuts':
            pts = _graphic_points(g)
            edge_shapes.append({'type': g[0], 'points': [list(p) for p in pts]})
            edge_pts += pts
    for fp_node in sx.children(root, 'footprint'):  # board edges drawn inside footprints, if any
        at = sx.child(fp_node, 'at')
        fa = float(at[3]) if len(at) > 3 else 0.0
        for g in fp_node[1:]:
            if isinstance(g, list) and g and str(g[0]).startswith('fp_') and sx.value(g, 'layer') == 'Edge.Cuts':
                pts = _graphic_points(g, float(at[1]), float(at[2]), fa)
                edge_shapes.append({'type': g[0], 'points': [list(p) for p in pts]})
                edge_pts += pts
    if not edge_pts:
        raise ValueError(f'{path}: no Edge.Cuts outline')

    return Board(path=str(path), version=int(sx.value(root, 'version', 0)),
                 generator_version=str(sx.value(root, 'generator_version', '')),
                 outline_rect=_bbox(edge_pts), outline_shapes=edge_shapes, footprints=footprints,
                 segments=segments, zones=zones, arcs=len(sx.children(root, 'arc')),
                 vias=len(sx.children(root, 'via')), pad_to_mask_clearance=p2m)
