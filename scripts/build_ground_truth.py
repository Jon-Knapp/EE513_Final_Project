"""Build the KiCad ground truth for every design in kicad/.

For each design folder kicad/NN_name/ this writes ground_truth/NN_name/:

  netlist_sch.net     schematic netlist from `kicad-cli sch export netlist` (kicadsexpr)
  board.json          outline, footprints with pad centres, nets, F.Cu tracks, top-side islands, checks
  pads.csv            one row per pad: ref, pin, net, centre in board and KiCad coordinates
  masks/*.png         exact top-side masks at --ppm pixels per mm (see masks/raster.json for the frame)
  kicad_top.svg       `kicad-cli pcb export svg` of F.Cu, F.Mask and Edge.Cuts, board area only
  render_top.png      `kicad-cli pcb render --side top`, orthographic, purple mask, parts shown
  render_top_bare.png the same with the 3D models removed (the bare board)

and ground_truth/summary.json with one line per design.

Usage:  python scripts/build_ground_truth.py [--ppm 40] [--no-render] [--kicad-cli PATH]
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import statistics
import subprocess
import sys
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pcbcheck import connectivity as conn          # noqa: E402
from pcbcheck.kicad_board import load_board         # noqa: E402
from pcbcheck.raster import render, preview         # noqa: E402

DEFAULT_CLI = [r'C:\Program Files\KiCad\10.0\bin\kicad-cli.exe', '/usr/bin/kicad-cli',
               '/Applications/KiCad/KiCad.app/Contents/MacOS/kicad-cli']


def find_cli(arg: str | None) -> str | None:
    for c in [arg, os.environ.get('KICAD_CLI'), shutil.which('kicad-cli'), *DEFAULT_CLI]:
        if c and Path(c).exists():
            return c
    return None


def run(cli: str, *args: str) -> None:
    r = subprocess.run([cli, *args], capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f'kicad-cli {" ".join(args[:3])} failed:\n{r.stdout}\n{r.stderr}')


# Purple mask, white silk, ENIG: a board stackup so `--use-board-stackup-colors` matches the real boards.
STACKUP = ('(stackup (layer "F.SilkS" (type "Top Silk Screen") (color "White")) '
           '(layer "F.Mask" (type "Top Solder Mask") (color "Purple") (thickness 0.01)) '
           '(layer "F.Cu" (type "copper") (thickness 0.035)) '
           '(layer "dielectric 1" (type "core") (thickness 1.51) (material "FR4") (epsilon_r 4.5) (loss_tangent 0.02)) '
           '(layer "B.Cu" (type "copper") (thickness 0.035)) '
           '(layer "B.Mask" (type "Bottom Solder Mask") (color "Purple") (thickness 0.01)) '
           '(layer "B.SilkS" (type "Bottom Silk Screen") (color "White")) '
           '(copper_finish "ENIG") (dielectric_constraints no))')


def strip_models(text: str) -> str:
    """Remove every (model ...) block so the 3D render shows the bare board."""
    out, i = [], 0
    while True:
        j = text.find('(model "', i)
        if j < 0:
            out.append(text[i:])
            return ''.join(out)
        out.append(text[i:j])
        depth, k, in_str = 0, j, False
        while True:
            ch = text[k]
            if ch == '"' and text[k - 1] != '\\':
                in_str = not in_str
            elif not in_str and ch == '(':
                depth += 1
            elif not in_str and ch == ')':
                depth -= 1
                if depth == 0:
                    break
            k += 1
        i = k + 1


def render_views(cli: str, pcb: Path, out: Path, width: int = 2000, height: int = 1600) -> None:
    """Orthographic top renders in the boards' purple: render_top.png with parts, render_top_bare.png without."""
    import tempfile
    text = pcb.read_text(encoding='utf-8')
    if '(stackup' not in text:
        text = text.replace('(setup', '(setup ' + STACKUP, 1)
    with tempfile.TemporaryDirectory() as td:
        for fname, body in (('render_top.png', text), ('render_top_bare.png', strip_models(text))):
            tmp = Path(td) / pcb.name
            tmp.write_text(body, encoding='utf-8')
            run(cli, 'pcb', 'render', '--side', 'top', '--quality', 'high', '--background', 'opaque',
                '--use-board-stackup-colors', '--width', str(width), '--height', str(height), '--zoom', '0.85',
                '-o', str(out / fname), str(tmp))


def r4(v: float) -> float:
    return round(v, 4)


def build_design(folder: Path, out: Path, cli: str | None, ppm: float, do_render: bool) -> dict:
    name = folder.name
    pcb = folder / f'{name}.kicad_pcb'
    sch = folder / f'{name}.kicad_sch'
    out.mkdir(parents=True, exist_ok=True)
    board = load_board(pcb)
    x0, y0, x1, y1 = board.outline_rect

    # --- netlists ---
    pcb_nets = conn.pcb_netlist(board)
    sch_net_path = out / 'netlist_sch.net'
    sch_cmp = None
    if cli:
        run(cli, 'sch', 'export', 'netlist', '--format', 'kicadsexpr', '-o', str(sch_net_path), str(sch))
    if sch_net_path.exists():
        sch_nl = conn.read_kicad_netlist(sch_net_path)
        sch_cmp = conn.compare_netlists(sch_nl['nets'], pcb_nets)
        sch_cmp['net_names_differ'] = sorted(
            {n for n in pcb_nets if n not in sch_nl['nets']} | {n for n in sch_nl['nets'] if n not in pcb_nets})
        sch_cmp['components_match'] = sorted(sch_nl['components']) == sorted(fp.ref for fp in board.footprints)

    # --- top copper ---
    islands = conn.top_islands(board)
    shorts = [g for g in islands if len(g['nets']) > 1]
    split_nets = {}
    for g in islands:
        if len(g['nets']) == 1:
            split_nets.setdefault(g['nets'][0], []).append(g['pads'])
    split_nets = {n: v for n, v in split_nets.items() if len(v) > 1}
    unrouted_pins = [g['pads'][0] for g in islands if len(g['pads']) == 1 and not g['segments']
                     and len(pcb_nets.get(g['nets'][0], [])) > 1]
    bridges = conn.zone_bridges(board, islands)
    top_nl = {}
    for i, g in enumerate(islands):
        if g['pads']:
            top_nl[f"{g['nets'][0]}#{i}"] = g['pads']

    f_segs = [s for s in board.segments if s.layer == 'F.Cu']
    widths = sorted({s.width for s in f_segs})
    margins = sorted({s.mask_margin for s in f_segs if s.mask_margin is not None})

    doc = {
        'design': name,
        'source': {'pcb': str(pcb.relative_to(ROOT)), 'sch': str(sch.relative_to(ROOT)),
                   'kicad_file_version': board.version, 'generator_version': board.generator_version},
        'units': 'mm; KiCad frame, x right, y down. *_board fields are relative to the outline top-left corner.',
        'outline': {
            'rect_kicad': [r4(v) for v in board.outline_rect],
            'width': r4(x1 - x0), 'height': r4(y1 - y0),
            'corners_board': [[0, 0], [r4(x1 - x0), 0], [r4(x1 - x0), r4(y1 - y0)], [0, r4(y1 - y0)]],
            'corner_order': 'top-left, top-right, bottom-right, bottom-left (as seen from the top)',
            'shapes': board.outline_shapes,
        },
        'footprints': [{
            'ref': fp.ref, 'value': fp.value, 'footprint': fp.lib_id, 'layer': fp.layer,
            'at_kicad': [r4(fp.x), r4(fp.y)], 'at_board': [r4(fp.x - x0), r4(fp.y - y0)], 'rotation': fp.angle,
            'courtyard_board': [r4(fp.courtyard[0] - x0), r4(fp.courtyard[1] - y0),
                                r4(fp.courtyard[2] - x0), r4(fp.courtyard[3] - y0)] if fp.courtyard else None,
            'pads': [{'pin': p.number, 'net': p.net, 'shape': p.shape, 'type': p.kind,
                      'at_board': [r4(p.x - x0), r4(p.y - y0)], 'rotation': p.angle,
                      'size': [p.w, p.h], 'drill': p.drill, 'function': p.pinfunction} for p in fp.pads],
        } for fp in board.footprints],
        'nets': pcb_nets,
        'tracks_top': [{'net': s.net, 'start_board': [r4(s.x1 - x0), r4(s.y1 - y0)],
                        'end_board': [r4(s.x2 - x0), r4(s.y2 - y0)], 'width': s.width,
                        'mask_opening': r4(s.width + 2 * s.mask_margin) if s.mask_margin is not None else None,
                        'length': r4(s.length)} for s in f_segs],
        'zones': [{'net': z.net, 'layers': z.layers} for z in board.zones],
        'top_islands': islands,
        'checks': {
            'top_shorts': shorts,
            'nets_split_on_top': split_nets,
            'split_nets_joined_by_zone': bridges,
            'unrouted_pins_on_top': unrouted_pins,
            'schematic_vs_pcb': sch_cmp,
            'arcs': board.arcs, 'vias': board.vias,
        },
        'stats': {
            'footprints': len(board.footprints), 'pads': len(board.pads), 'nets': len(pcb_nets),
            'multi_pin_nets': sum(1 for v in pcb_nets.values() if len(v) > 1),
            'pin_pair_connections': len(conn.connections(pcb_nets)),
            'top_islands': len(islands),
            'top_track_segments': len(f_segs), 'top_track_widths': widths,
            'top_track_mask_margins': margins,
            'top_track_length_total': r4(sum(s.length for s in f_segs)),
            'top_track_length_median': r4(statistics.median([s.length for s in f_segs])) if f_segs else 0,
        },
    }
    (out / 'board.json').write_text(json.dumps(doc, indent=1), encoding='utf-8')

    with open(out / 'pads.csv', 'w', newline='', encoding='utf-8') as fh:
        w = csv.writer(fh)
        w.writerow(['ref', 'pin', 'net', 'x_board_mm', 'y_board_mm', 'x_kicad_mm', 'y_kicad_mm',
                    'shape', 'w_mm', 'h_mm', 'rotation', 'drill_mm', 'value', 'function'])
        for fp in board.footprints:
            for p in fp.pads:
                w.writerow([fp.ref, p.number, p.net, r4(p.x - x0), r4(p.y - y0), r4(p.x), r4(p.y),
                            p.shape, p.w, p.h, p.angle, p.drill, fp.value, p.pinfunction])

    # --- masks ---
    mdir = out / 'masks'
    mdir.mkdir(exist_ok=True)
    masks, meta = render(board, ppm)
    for k, img in masks.items():
        cv2.imwrite(str(mdir / f'{k}.png'), img)
    cv2.imwrite(str(mdir / 'preview.png'), preview(masks, meta, board, ppm))
    (mdir / 'raster.json').write_text(json.dumps(meta, indent=1), encoding='utf-8')

    # --- KiCad's own views ---
    if cli:
        svg_tmp = out / '_svg.svg'
        run(cli, 'pcb', 'export', 'svg', '--mode-single', '--layers', 'F.Cu,F.Mask,Edge.Cuts',
            '--page-size-mode', '2', '--exclude-drawing-sheet', '-o', str(svg_tmp), str(pcb))
        svg_tmp.replace(out / 'kicad_top.svg')
        if do_render:
            render_views(cli, pcb, out)

    s = doc['stats']
    return {'design': name, 'outline_mm': [doc['outline']['width'], doc['outline']['height']],
            'parts': s['footprints'], 'pads': s['pads'], 'nets': s['nets'], 'multi_pin_nets': s['multi_pin_nets'],
            'connections': s['pin_pair_connections'], 'top_islands': s['top_islands'],
            'track_widths_mm': widths, 'track_mask_opening_mm': [r4(min(widths) + 2 * m) for m in margins],
            'schematic_matches_pcb': sch_cmp['match'] if sch_cmp else None,
            'top_shorts': len(shorts), 'nets_split_on_top': sorted(split_nets),
            'split_nets_joined_by_back_zone': sorted(bridges), 'unrouted_pins_on_top': unrouted_pins}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--kicad-dir', default=str(ROOT / 'kicad'))
    ap.add_argument('--out', default=str(ROOT / 'ground_truth'))
    ap.add_argument('--ppm', type=float, default=40.0, help='mask resolution, pixels per mm (default 40)')
    ap.add_argument('--kicad-cli', default=None)
    ap.add_argument('--no-render', action='store_true', help='skip the slow 3D top render')
    args = ap.parse_args()

    cli = find_cli(args.kicad_cli)
    if not cli:
        print('kicad-cli not found: skipping netlist export, SVG and render (set KICAD_CLI)', file=sys.stderr)
    summary = []
    for folder in sorted(p for p in Path(args.kicad_dir).iterdir() if (p / f'{p.name}.kicad_pcb').exists()):
        print(f'{folder.name} ...', flush=True)
        summary.append(build_design(folder, Path(args.out) / folder.name, cli, args.ppm, not args.no_render))
    Path(args.out, 'summary.json').write_text(json.dumps(summary, indent=1), encoding='utf-8')
    for row in summary:
        print(json.dumps(row))


if __name__ == '__main__':
    main()
