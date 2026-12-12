"""Read the parts of a .kicad_pcb file that a bare-board top-view check needs.

Gives the board outline (Edge.Cuts), every pad on the top copper with its
board position, size, shape and net, and every F.Cu track segment. Also
rasterises a pixel-exact top copper mask in a canonical board frame.
"""
import math
import re

import cv2
import numpy as np

_TOK = re.compile(r'\(|\)|"(?:[^"\\]|\\.)*"|[^\s()"]+')


def parse_sexpr(text):
    stack, cur = [], []
    for m in _TOK.finditer(text):
        t = m.group(0)
        if t == '(':
            stack.append(cur)
            cur = []
        elif t == ')':
            done = cur
            cur = stack.pop()
            cur.append(done)
        elif t.startswith('"'):
            cur.append(t[1:-1])
        else:
            cur.append(t)
    return cur[0]


def _find(node, key):
    return [c for c in node if isinstance(c, list) and c and c[0] == key]


def _one(node, key):
    r = _find(node, key)
    return r[0] if r else None


def _num(x):
    return float(x)


def _arc_points(p0, p1, p2, n=48):
    """Points on the circular arc from p0 through p1 to p2."""
    (ax, ay), (bx, by), (cx, cy) = p0, p1, p2
    d = 2 * (ax * (by - cy) + bx * (cy - ay) + cx * (ay - by))
    if abs(d) < 1e-9:
        return [p0, p2]
    ux = ((ax * ax + ay * ay) * (by - cy) + (bx * bx + by * by) * (cy - ay) + (cx * cx + cy * cy) * (ay - by)) / d
    uy = ((ax * ax + ay * ay) * (cx - bx) + (bx * bx + by * by) * (ax - cx) + (cx * cx + cy * cy) * (bx - ax)) / d
    r = math.hypot(ax - ux, ay - uy)
    t0, t1, t2 = (math.atan2(y - uy, x - ux) for x, y in (p0, p1, p2))
    # go from t0 to t2 the way that passes t1
    def norm(a):
        return a % (2 * math.pi)
    ccw = norm(t1 - t0) < norm(t2 - t0)
    span = norm(t2 - t0) if ccw else -norm(t0 - t2)
    return [(ux + r * math.cos(t0 + span * k / n), uy + r * math.sin(t0 + span * k / n)) for k in range(n + 1)]


class Board:
    def __init__(self, path):
        self.path = path
        root = parse_sexpr(open(path, encoding='utf-8').read())
        self.outline = self._outline(root)
        self.pads = self._pads(root)
        self.segments = self._segments(root)
        self.silk = self._silk(root)
        self.nets = sorted({p['net'] for p in self.pads if p['net']} |
                           {s['net'] for s in self.segments if s['net']})

    # ---- parsing -------------------------------------------------------
    @staticmethod
    def _outline(root):
        xs, ys = [], []
        for kind in ('gr_rect', 'gr_line'):
            for g in _find(root, kind):
                lay = _one(g, 'layer')
                if lay and lay[1] == 'Edge.Cuts':
                    for k in ('start', 'end'):
                        e = _one(g, k)
                        xs.append(_num(e[1]))
                        ys.append(_num(e[2]))
        if not xs:
            raise ValueError('no Edge.Cuts outline in ' + 'board')
        return (min(xs), min(ys), max(xs), max(ys))

    @staticmethod
    def _pads(root):
        pads = []
        for fp in _find(root, 'footprint'):
            at = _one(fp, 'at')
            fx, fy = _num(at[1]), _num(at[2])
            frot = _num(at[3]) if len(at) > 3 else 0.0
            ref = '?'
            for p in _find(fp, 'property'):
                if p[1] == 'Reference':
                    ref = p[2]
            fpname = fp[1]
            th = math.radians(frot)
            c, s = math.cos(th), math.sin(th)
            for pad in _find(fp, 'pad'):
                layers = _one(pad, 'layers')
                lays = layers[1:] if layers else []
                if not any(l in ('*.Cu', 'F.Cu') for l in lays):
                    continue
                pat = _one(pad, 'at')
                px, py = _num(pat[1]), _num(pat[2])
                prot = _num(pat[3]) if len(pat) > 3 else frot
                size = _one(pad, 'size')
                drill = _one(pad, 'drill')
                net = _one(pad, 'net')
                pads.append({
                    'ref': ref, 'pin': pad[1], 'footprint': fpname,
                    'shape': pad[3],
                    'x': fx + px * c + py * s,
                    'y': fy - px * s + py * c,
                    'w': _num(size[1]), 'h': _num(size[2]), 'angle': prot,
                    'drill': _num(drill[1]) if drill and len(drill) > 1 and drill[1] != 'oval' else (
                        _num(drill[2]) if drill and len(drill) > 2 else 0.0),
                    'net': net[1] if net and len(net) > 1 else '',
                })
        return pads

    @staticmethod
    def _silk(root):
        """F.SilkS legend as board-frame primitives: ('poly', [(x,y)...], width) and
        ('text', cx, cy, w, h, angle). Footprint graphics are rotated into place."""
        out = []

        def xf(fx, fy, c, s):
            return lambda x, y: (fx + x * c + y * s, fy - x * s + y * c)

        def add_items(node, T, base_rot):
            for g in node:
                if not (isinstance(g, list) and g):
                    continue
                lay = _one(g, 'layer')
                if not lay or len(lay) < 2 or lay[1] != 'F.SilkS':
                    continue
                stroke = _one(g, 'stroke')
                wid = _num(_one(stroke, 'width')[1]) if stroke and _one(stroke, 'width') else 0.12
                kind = g[0]
                if kind in ('fp_line', 'gr_line'):
                    a, b = _one(g, 'start'), _one(g, 'end')
                    out.append(('poly', [T(_num(a[1]), _num(a[2])), T(_num(b[1]), _num(b[2]))], wid))
                elif kind in ('fp_rect', 'gr_rect'):
                    a, b = _one(g, 'start'), _one(g, 'end')
                    x0, y0, x1, y1 = _num(a[1]), _num(a[2]), _num(b[1]), _num(b[2])
                    out.append(('poly', [T(x0, y0), T(x1, y0), T(x1, y1), T(x0, y1), T(x0, y0)], wid))
                elif kind in ('fp_circle', 'gr_circle'):
                    c_, e = _one(g, 'center'), _one(g, 'end')
                    cx, cy = _num(c_[1]), _num(c_[2])
                    r = math.hypot(_num(e[1]) - cx, _num(e[2]) - cy)
                    pts = [T(cx + r * math.cos(t), cy + r * math.sin(t)) for t in np.linspace(0, 2 * math.pi, 73)]
                    out.append(('poly', pts, wid))
                elif kind in ('fp_arc', 'gr_arc'):
                    a, m, b = _one(g, 'start'), _one(g, 'mid'), _one(g, 'end')
                    P = [(_num(q[1]), _num(q[2])) for q in (a, m, b)]
                    out.append(('poly', [T(x, y) for x, y in _arc_points(*P)], wid))
                elif kind in ('fp_poly', 'gr_poly'):
                    pts = [T(_num(q[1]), _num(q[2])) for q in _one(g, 'pts')[1:] if q[0] == 'xy']
                    out.append(('poly', pts + pts[:1], wid))
                elif kind in ('property', 'fp_text', 'gr_text'):
                    hide = _one(g, 'hide')
                    if (hide and hide[-1] == 'yes') or 'hide' in g:
                        continue
                    text = g[2] if kind == 'property' else g[2] if kind == 'fp_text' else g[1]
                    at = _one(g, 'at')
                    font = _one(_one(g, 'effects') or [], 'font') if _one(g, 'effects') else None
                    size = _one(font, 'size') if font else None
                    th = _num(size[1]) if size else 1.0
                    tw = _num(size[2]) if size and len(size) > 2 else th
                    x, y = T(_num(at[1]), _num(at[2]))
                    ang = _num(at[3]) if len(at) > 3 else base_rot
                    out.append(('text', x, y, 0.95 * tw * max(1, len(str(text))), 1.25 * th, ang))

        for fp in _find(root, 'footprint'):
            at = _one(fp, 'at')
            fx, fy = _num(at[1]), _num(at[2])
            frot = _num(at[3]) if len(at) > 3 else 0.0
            th = math.radians(frot)
            add_items(fp, xf(fx, fy, math.cos(th), math.sin(th)), frot)
        add_items(root, lambda x, y: (x, y), 0.0)
        return out

    @staticmethod
    def _segments(root):
        segs = []
        for s in _find(root, 'segment'):
            lay = _one(s, 'layer') or _one(s, 'layers')
            if not lay or 'F.Cu' not in lay[1:]:
                continue
            a, b = _one(s, 'start'), _one(s, 'end')
            net = _one(s, 'net')
            segs.append({'x1': _num(a[1]), 'y1': _num(a[2]),
                         'x2': _num(b[1]), 'y2': _num(b[2]),
                         'w': _num(_one(s, 'width')[1]),
                         'net': net[1] if net and len(net) > 1 else ''})
        return segs

    # ---- geometry ------------------------------------------------------
    @property
    def size_mm(self):
        x0, y0, x1, y1 = self.outline
        return x1 - x0, y1 - y0

    def canvas(self, ppm):
        w, h = self.size_mm
        return int(round(w * ppm)), int(round(h * ppm))

    def to_px(self, x, y, ppm):
        x0, y0, _, _ = self.outline
        return (x - x0) * ppm, (y - y0) * ppm

    def corners_px(self, ppm):
        W, H = self.canvas(ppm)
        return np.float32([[0, 0], [W, 0], [W, H], [0, H]])

    def draw_pad(self, img, p, ppm, val, grow=0.0, hole=False):
        cx, cy = self.to_px(p['x'], p['y'], ppm)
        w, h = (p['w'] + 2 * grow) * ppm, (p['h'] + 2 * grow) * ppm
        if p['shape'] in ('circle',) or (p['shape'] == 'oval' and abs(w - h) < 1e-6):
            cv2.circle(img, (int(round(cx)), int(round(cy))), int(round(w / 2)), val, -1, cv2.LINE_8)
        elif p['shape'] == 'oval':
            # stadium: a thick line between the two end-cap centres
            th = math.radians(p['angle'])
            long_ = max(w, h)
            short = min(w, h)
            along_x = w >= h
            d = (long_ - short) / 2
            ux, uy = (math.cos(th), -math.sin(th)) if along_x else (math.sin(th), math.cos(th))
            a = (int(round(cx - ux * d)), int(round(cy - uy * d)))
            b = (int(round(cx + ux * d)), int(round(cy + uy * d)))
            cv2.line(img, a, b, val, max(1, int(round(short))), cv2.LINE_8)
            cv2.circle(img, a, int(round(short / 2)), val, -1)
            cv2.circle(img, b, int(round(short / 2)), val, -1)
        else:  # rect / roundrect
            box = cv2.boxPoints(((cx, cy), (w, h), -p['angle']))
            cv2.fillPoly(img, [np.int32(np.round(box))], val)
        if hole and p['drill'] > 0:
            cv2.circle(img, (int(round(cx)), int(round(cy))), int(round(p['drill'] * ppm / 2)), 0, -1)

    def copper_mask(self, ppm, grow=0.0, holes=False):
        """Top copper (pads + F.Cu tracks) as uint8 0/255 in the board frame."""
        W, H = self.canvas(ppm)
        m = np.zeros((H, W), np.uint8)
        for s in self.segments:
            a = tuple(int(round(v)) for v in self.to_px(s['x1'], s['y1'], ppm))
            b = tuple(int(round(v)) for v in self.to_px(s['x2'], s['y2'], ppm))
            t = max(1, int(round((s['w'] + 2 * grow) * ppm)))
            cv2.line(m, a, b, 255, t, cv2.LINE_8)
            cv2.circle(m, a, t // 2, 255, -1)
            cv2.circle(m, b, t // 2, 255, -1)
        for p in self.pads:
            self.draw_pad(m, p, ppm, 255, grow)
        if holes:
            for p in self.pads:
                if p['drill'] > 0:
                    cx, cy = self.to_px(p['x'], p['y'], ppm)
                    cv2.circle(m, (int(round(cx)), int(round(cy))), int(round(p['drill'] * ppm / 2)), 0, -1)
        return m

    def silk_mask(self, ppm, grow=0.0):
        """F.SilkS legend (lines, arcs, circles, rects and text boxes) as uint8 0/255."""
        W, H = self.canvas(ppm)
        m = np.zeros((H, W), np.uint8)
        for it in self.silk:
            if it[0] == 'poly':
                pts = np.int32(np.round([self.to_px(x, y, ppm) for x, y in it[1]]))
                t = max(1, int(round((it[2] + 2 * grow) * ppm)))
                cv2.polylines(m, [pts], False, 255, t, cv2.LINE_8)
            else:
                _, x, y, w, h, ang = it
                cx, cy = self.to_px(x, y, ppm)
                box = cv2.boxPoints(((cx, cy), ((w + 2 * grow) * ppm, (h + 2 * grow) * ppm), -ang))
                cv2.fillPoly(m, [np.int32(np.round(box))], 255)
        return m

    def pad_labels(self):
        """One unique name per pad. Some footprints repeat a pad number (a push button has two pads
        numbered 1 and two numbered 2), so a repeat gets a suffix: SW1.2, SW1.2#2."""
        seen, out = {}, []
        for p in self.pads:
            n = f"{p['ref']}.{p['pin']}"
            k = seen.get(n, 0) + 1
            seen[n] = k
            out.append(n if k == 1 else f"{n}#{k}")
        return out
