"""Copper connectivity on the top layer, and netlist comparison.

The camera sees only the top (F.Cu) side, so the ground truth for a photo is which pads are joined by
*top* copper. Pads of one net that are joined only through the back-side GND pour show up as separate
top-side islands, and the photo pipeline must not call them opens.
"""
from __future__ import annotations

import math
from collections import defaultdict

from .kicad_board import Board, Pad, Segment

EPS = 1e-4


# ---------- small geometry helpers ----------
def _pt_seg_dist(px, py, ax, ay, bx, by) -> float:
    dx, dy = bx - ax, by - ay
    L2 = dx * dx + dy * dy
    t = 0.0 if L2 == 0 else max(0.0, min(1.0, ((px - ax) * dx + (py - ay) * dy) / L2))
    return math.hypot(px - (ax + t * dx), py - (ay + t * dy))


def _segs_cross(a, b, c, d) -> bool:
    def orient(p, q, r):
        return (q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0])
    o1, o2, o3, o4 = orient(a, b, c), orient(a, b, d), orient(c, d, a), orient(c, d, b)
    return (o1 * o2 < 0) and (o3 * o4 < 0)


def _seg_seg_dist(a, b, c, d) -> float:
    if _segs_cross(a, b, c, d):
        return 0.0
    return min(_pt_seg_dist(*a, *c, *d), _pt_seg_dist(*b, *c, *d),
               _pt_seg_dist(*c, *a, *b), _pt_seg_dist(*d, *a, *b))


def _inside(px, py, poly) -> bool:
    inside = False
    n = len(poly)
    for i in range(n):
        (x1, y1), (x2, y2) = poly[i], poly[(i + 1) % n]
        if (y1 > py) != (y2 > py) and px < (x2 - x1) * (py - y1) / (y2 - y1) + x1:
            inside = not inside
    return inside


def _seg_poly_dist(a, b, poly) -> float:
    if _inside(*a, poly) or _inside(*b, poly):
        return 0.0
    n = len(poly)
    return min(_seg_seg_dist(a, b, poly[i], poly[(i + 1) % n]) for i in range(n))


def _poly_poly_touch(p, q) -> bool:
    if any(_inside(x, y, q) for x, y in p) or any(_inside(x, y, p) for x, y in q):
        return True
    return any(_segs_cross(p[i], p[(i + 1) % len(p)], q[j], q[(j + 1) % len(q)])
               for i in range(len(p)) for j in range(len(q)))


class _DSU:
    def __init__(self, n):
        self.p = list(range(n))

    def find(self, i):
        while self.p[i] != i:
            self.p[i] = self.p[self.p[i]]
            i = self.p[i]
        return i

    def union(self, i, j):
        self.p[self.find(i)] = self.find(j)


# ---------- top-side islands ----------
def top_islands(board: Board) -> list[dict]:
    """Connected copper islands on F.Cu: each is {'nets', 'pads', 'segments'} (segment indices into board.segments)."""
    pads = [p for p in board.pads if p.on_front and p.kind != 'np_thru_hole']
    segs = [(i, s) for i, s in enumerate(board.segments) if s.layer == 'F.Cu']
    polys = [p.outline() for p in pads]
    n_p = len(pads)
    dsu = _DSU(n_p + len(segs))

    for k, (_, s) in enumerate(segs):
        a, b = (s.x1, s.y1), (s.x2, s.y2)
        for j, poly in enumerate(polys):
            if _seg_poly_dist(a, b, poly) <= s.width / 2 + EPS:
                dsu.union(n_p + k, j)
        for k2 in range(k + 1, len(segs)):
            t = segs[k2][1]
            if _seg_seg_dist(a, b, (t.x1, t.y1), (t.x2, t.y2)) <= (s.width + t.width) / 2 + EPS:
                dsu.union(n_p + k, n_p + k2)
    for i in range(n_p):
        for j in range(i + 1, n_p):
            if _poly_poly_touch(polys[i], polys[j]):
                dsu.union(i, j)

    groups: dict[int, dict] = defaultdict(lambda: {'nets': set(), 'pads': [], 'segments': []})
    for i, p in enumerate(pads):
        g = groups[dsu.find(i)]
        g['pads'].append(p.pin)
        g['nets'].add(p.net)
    for k, (idx, s) in enumerate(segs):
        g = groups[dsu.find(n_p + k)]
        g['segments'].append(idx)
        g['nets'].add(s.net)
    out = []
    for g in groups.values():
        g['nets'] = sorted(n for n in g['nets'] if n) or ['']
        g['pads'] = sorted(g['pads'], key=_pin_key)
        out.append(g)
    out.sort(key=lambda g: (g['nets'], g['pads']))
    return out


def _pin_key(pin: str):
    ref, _, num = pin.rpartition('-')
    letters = ''.join(c for c in ref if c.isalpha())
    digits = ''.join(c for c in ref if c.isdigit())
    return letters, int(digits or 0), int(num) if num.isdigit() else 0, num


def pcb_netlist(board: Board) -> dict[str, list[str]]:
    """Net name -> sorted pins, from the pads' net assignments (what KiCad thinks is connected)."""
    nets: dict[str, list[str]] = defaultdict(list)
    for p in board.pads:
        if p.net:
            nets[p.net].append(p.pin)
    return {k: sorted(v, key=_pin_key) for k, v in sorted(nets.items())}


def zone_bridges(board: Board, islands: list[dict]) -> dict[str, list[str]]:
    """Nets whose top-side islands are joined through a back-side zone of the same net.

    Assumes each through-hole pad of the zone's net connects to the pour (KiCad's default thermal relief),
    which holds for these boards: the GND pour covers the whole back.
    """
    zone_nets = {z.net: z.layers for z in board.zones if z.net}
    return {net: layers for net, layers in zone_nets.items()
            if sum(1 for g in islands if g['nets'] == [net]) > 1}


# ---------- KiCad netlist file (kicad-cli sch export netlist) ----------
def read_kicad_netlist(path) -> dict:
    from . import sexpr as sx
    root = sx.load(path)
    comps = {}
    for c in sx.children(sx.child(root, 'components'), 'comp'):
        comps[sx.value(c, 'ref')] = {'value': sx.value(c, 'value', ''), 'footprint': sx.value(c, 'footprint', '')}
    nets = {}
    for n in sx.children(sx.child(root, 'nets'), 'net'):
        pins = [f"{sx.value(node, 'ref')}-{sx.value(node, 'pin')}" for node in sx.children(n, 'node')]
        nets[sx.value(n, 'name')] = sorted(pins, key=_pin_key)
    return {'components': comps, 'nets': nets}


def compare_netlists(a: dict[str, list[str]], b: dict[str, list[str]], ignore_single_pin: bool = True) -> dict:
    """Compare two netlists as partitions of pins, ignoring net names."""
    def groups(n):
        return {frozenset(p) for p in n.values() if not ignore_single_pin or len(p) > 1}
    ga, gb = groups(a), groups(b)
    return {'match': ga == gb,
            'only_in_first': [sorted(g, key=_pin_key) for g in ga - gb],
            'only_in_second': [sorted(g, key=_pin_key) for g in gb - ga]}


def connections(netlist: dict[str, list[str]]) -> set[frozenset]:
    """Every unordered pin pair that shares a net: the unit for connection-level precision/recall."""
    out = set()
    for pins in netlist.values():
        for i in range(len(pins)):
            for j in range(i + 1, len(pins)):
                out.add(frozenset((pins[i], pins[j])))
    return out
