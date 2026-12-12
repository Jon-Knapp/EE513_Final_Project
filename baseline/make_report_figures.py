"""Figures and tables for the Project 3 report, from the photos, the layouts and eval_out/.

    python make_report_figures.py --photos ../photos --kicad-root ../kicad --eval ../eval_out \
        --figures ../figures --checks ../project3_checks.json

Run evaluate.py with --save-defects first: the defect figures use eval_out/defects/.
Writes figures/p3_*.png and project3_checks.json (the design table and the
per-check detection breakdown the report notebook reads).
"""
import argparse
import csv
import glob
import json
import os
import re

import cv2
import numpy as np

import bareboard as pc
from evaluate import find_designs, wilson
from kicad_pcb import Board

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

plt.rcParams.update({'font.family': 'STIXGeneral', 'mathtext.fontset': 'stix', 'font.size': 8,
                     'axes.linewidth': 0.6, 'xtick.major.width': 0.6, 'ytick.major.width': 0.6,
                     'savefig.dpi': 300, 'savefig.bbox': 'tight', 'savefig.pad_inches': 0.02})
KIND_COL = {'open': '#c0392b', 'short': '#2471a3', 'spur': '#7d3c98'}


def rgb(img):
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def photo_path(photos, rel):
    rel = rel.replace('\\', '/')
    rel = re.sub(r'^(\.\./)?photos/', '', rel)
    return os.path.join(photos, rel)


def design_table(photos, kicad_root, rows):
    designs = find_designs(kicad_root)
    out = []
    firsts = {}
    for r in rows:
        if r['variant'] == 'good':
            firsts.setdefault(r['board'], r['photo'])
    for d in sorted(designs):
        b = Board(designs[d])
        gt, ref_assign, rings, cut, n_narrow, legend = pc.reference(b, pc.PPM)
        names = b.pad_labels()
        groups = pc.groups(ref_assign, names)
        refs = sorted({p['ref'] for p in b.pads})
        split = pc.kicad_netlist_diff(b, ref_assign)
        ppms = []
        for lab, rel in firsts.items():
            if lab[0] != d:
                continue
            img = cv2.imread(photo_path(photos, rel))
            bw, bh = b.size_mm
            quad, _ = pc.find_board_quad(img, aspect=max(bw, bh) / min(bw, bh))
            q = pc.order_corners(quad)
            sides = [np.linalg.norm(q[(i + 1) % 4] - q[i]) for i in range(4)]
            long_px, short_px = max(sides[0], sides[2], sides[1], sides[3]), min(sides)
            ppms.append(0.5 * (np.mean(sorted(sides)[2:]) / max(bw, bh) + np.mean(sorted(sides)[:2]) / min(bw, bh)))
        boards = sorted({lab for lab in firsts if lab[0] == d})
        out.append({'design': d, 'name': os.path.splitext(os.path.basename(designs[d]))[0],
                    'size_mm': [round(b.size_mm[0], 1), round(b.size_mm[1], 1)],
                    'footprints': len(refs), 'pads': len(b.pads), 'segments': len(b.segments),
                    'kicad_nets': len(b.nets), 'top_side_nets': len(groups),
                    'nets_joined_off_top': len(split), 'narrow_gaps': int(n_narrow),
                    'boards': boards, 'photo_px_per_mm': [round(float(min(ppms)), 1), round(float(max(ppms)), 1)]})
    return out


def breakdown(rows, t):
    """Detections per kind and split for the combined check, the netlist check alone and the pixel check alone."""
    res = {}
    for s in ('val', 'test'):
        res[s] = {}
        for kind in ('open', 'short', 'spur'):
            rs = [r for r in rows if r['variant'] == 'defect' and r['split'] == s and r['kind'] == kind]
            n = len(rs)
            net = sum(r['netlist_ok'] == 'False' for r in rs)
            pix = sum(float(r['pixel_score_mm2']) >= t for r in rs)
            both = sum(float(r['score']) >= t for r in rs)
            res[s][kind] = {'n': n, 'netlist': net, 'pixel': pix, 'combined': both,
                            'combined_wilson95': wilson(both, n)}
        g = [r for r in rows if r['variant'] == 'good' and r['split'] == s]
        res[s]['good'] = {'n': len(g), 'max_pixel_score_mm2': max(float(r['pixel_score_mm2']) for r in g),
                          'netlist_fail': sum(r['netlist_ok'] == 'False' for r in g)}
    return res


def fig_pipeline(photos, kicad_root, rel, out):
    designs = find_designs(kicad_root)
    path = photo_path(photos, rel)
    lab = re.search(r'([1-9][a-f])', rel).group(1)
    b = Board(designs[lab[0]])
    img = cv2.imread(path)
    res, aux = pc.check(img, b)
    quad = np.float32(res['registration']['corners_px'])
    a = img.copy()
    cv2.polylines(a, [np.int32(quad)], True, (0, 255, 255), max(4, img.shape[1] // 300))
    for i, (x, y) in enumerate(quad):
        cv2.circle(a, (int(x), int(y)), max(10, img.shape[1] // 120), (0, 0, 255), -1)
    W, H = b.canvas(pc.PPM)
    reg = aux['warped']
    cu = cv2.cvtColor(aux['copper'], cv2.COLOR_GRAY2BGR)
    ref = pc.reference(b, pc.PPM)
    leg = ref[5]
    cu[(leg > 0) & (aux['copper'] == 0)] = (90, 90, 90)
    ov = pc.overlay(reg, aux['copper'], aux['labels'], b, pc.PPM, aux['assign'], pc.verdict_text(res),
                    res['pixel_defects'])
    panels = [rgb(a), rgb(reg), rgb(cu), rgb(ov)]
    titles = ['(a) photo, detected outline', '(b) registered to the layout', '(c) copper (gray: masked legend)',
              '(d) nets and pad check']
    ar = [p.shape[1] / p.shape[0] for p in panels]
    fig, axs = plt.subplots(1, 4, figsize=(7.0, 7.0 / sum(ar) * 1.12), gridspec_kw={'width_ratios': ar})
    for ax, p, tt in zip(axs, panels, titles):
        ax.imshow(p)
        ax.set_title(tt, fontsize=7.5, pad=2)
        ax.axis('off')
    plt.subplots_adjust(wspace=0.03)
    fig.savefig(out)
    plt.close(fig)
    return {'photo': rel, 'verdict': res['verdict'], 'orientation_deg': res['registration']['orientation_deg'],
            'ecc_cc': res['registration']['ecc_cc'], 'silk_shift_mm': res.get('silk_shift_mm')}


def crop(img, cx, cy, half):
    H, W = img.shape[:2]
    x0, y0 = int(max(0, min(W - 2 * half, cx - half))), int(max(0, min(H - 2 * half, cy - half)))
    return img[y0:y0 + 2 * half, x0:x0 + 2 * half]


def pick(index, kind, split='test', prefer=None):
    rs = [r for r in index if r['kind'] == kind and r['split'] == split and r['caught'] == 'True']
    if prefer:
        pr = [r for r in rs if r['board'] == prefer]
        rs = pr or rs
    return rs[0]


def overlay_for(ev, r):
    return os.path.join(ev, 'overlays', r['image'].replace('.jpg', '_overlay.jpg'))


def fig_defect_crops(ev, index, out, choice):
    rows = [pick(index, k, prefer=choice.get(k)) for k in ('open', 'short', 'spur')]
    fig, axs = plt.subplots(3, 2, figsize=(3.45, 5.25))
    info = []
    for i, r in enumerate(rows):
        x, y, w, h = map(int, r['bbox_px_x_y_w_h'].split())
        cx, cy = x + w // 2, y + h // 2
        half = int(max(5.0 * pc.PPM, 0.75 * max(w, h)))
        a = cv2.imread(os.path.join(ev, 'defects', r['image']))     # exactly what the checker receives
        o = cv2.imread(overlay_for(ev, r))
        for j, im in enumerate((a, o)):
            ax = axs[i, j]
            ax.imshow(rgb(crop(im, cx, cy, half)))
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_linewidth(0.4)
        verdict = []
        if r['netlist_ok'] == 'False':
            verdict.append(f"netlist: {int(r['opens'])} open, {int(r['shorts'])} short")
        if float(r['pixel_score_mm2']) > 0:
            verdict.append(f"blob {float(r['pixel_score_mm2']):.2f} mm²")
        unit = 'mm²' if r['size_unit'] == 'mm2' else 'mm'
        axs[i, 0].set_ylabel(f"{r['kind']}, {r['board']}\n{float(r['size']):.2f} {unit}", fontsize=7.5)
        axs[i, 1].set_xlabel('; '.join(verdict), fontsize=6.5, labelpad=1)
        info.append({k: r[k] for k in ('image', 'board', 'kind', 'size', 'size_unit', 'netlist_ok', 'opens', 'shorts',
                                       'pixel_score_mm2', 'x_mm', 'y_mm')} | {'crop_mm': round(2 * half / pc.PPM, 1)})
    axs[0, 0].set_title('simulated defect (input)', fontsize=7.5, pad=2)
    axs[0, 1].set_title('overlay after analysis', fontsize=7.5, pad=2)
    plt.subplots_adjust(wspace=0.04, hspace=0.32)
    fig.savefig(out)
    plt.close(fig)
    return info


def fig_defect_grid(ev, index, out, choice, miss, extra_note=''):
    """Columns: one caught open, short and spur on held-out boards, plus the one missed defect; rows: input, overlay."""
    cols = [pick(index, k, prefer=choice.get(k)) for k in ('open', 'short', 'spur')]
    m = [r for r in index if r['image'] == miss]
    cols += m
    n = len(cols)
    fig, axs = plt.subplots(2, n, figsize=(7.0, 7.0 / n * 2 * 1.02 + 0.35))
    info = []
    for j, r in enumerate(cols):
        x, y, w, h = map(int, r['bbox_px_x_y_w_h'].split())
        cx, cy = x + w // 2, y + h // 2
        half = int(max(3.5 * pc.PPM, 0.7 * max(w, h)))
        a = cv2.imread(os.path.join(ev, 'defects', r['image']))
        o = cv2.imread(overlay_for(ev, r))
        for i, im in enumerate((a, o)):
            ax = axs[i, j]
            ax.imshow(rgb(crop(im, cx, cy, half)))
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_linewidth(0.4)
        unit = 'mm²' if r['size_unit'] == 'mm2' else 'mm'
        caught = r['caught'] == 'True'
        note = ' (missed)' if not caught else (f' ({extra_note})' if r['image'] == miss and extra_note else '')
        head = f"({'abcd'[j]}) {r['kind']}, {float(r['size']):.2f} {unit}, {r['board']}" + note
        axs[0, j].set_title(head, fontsize=7, pad=2)
        verdict = []
        if r['netlist_ok'] == 'False':
            verdict.append(f"{int(r['opens'])} open, {int(r['shorts'])} short")
        if float(r['pixel_score_mm2']) >= 0.05:
            verdict.append(f"blob {float(r['pixel_score_mm2']):.2f} mm²")
        axs[1, j].set_xlabel('; '.join(verdict) if verdict else 'PASS: nothing found', fontsize=6.5, labelpad=1)
        info.append({k: r[k] for k in ('image', 'board', 'split', 'kind', 'size', 'size_unit', 'netlist_ok', 'opens',
                                       'shorts', 'pixel_score_mm2', 'caught')} | {'crop_mm': round(2 * half / pc.PPM, 1)})
    axs[0, 0].set_ylabel('input', fontsize=7.5)
    axs[1, 0].set_ylabel('overlay', fontsize=7.5)
    plt.subplots_adjust(wspace=0.04, hspace=0.12)
    fig.savefig(out)
    plt.close(fig)
    return info


def fig_defect_full(ev, r, out):
    a = cv2.imread(os.path.join(ev, 'defects', r['marked_image']))
    o = cv2.imread(overlay_for(ev, r))
    ar = a.shape[1] / a.shape[0]
    fig, axs = plt.subplots(1, 2, figsize=(7.0, 7.0 / (2 * ar) * 1.08))
    for ax, im, tt in zip(axs, (a, o), ('(a) simulated short, as the checker receives it (red box added for the reader)',
                                        '(b) overlay after analysis')):
        ax.imshow(rgb(im))
        ax.set_title(tt, fontsize=7.5, pad=2)
        ax.axis('off')
    plt.subplots_adjust(wspace=0.03)
    fig.savefig(out)
    plt.close(fig)
    return {k: r[k] for k in ('image', 'board', 'kind', 'size', 'opens', 'shorts', 'pixel_score_mm2')}


def fig_scores(rows, t, out):
    fig, axs = plt.subplots(1, 2, figsize=(3.45, 1.75), gridspec_kw={'width_ratios': [1.35, 1]})
    ax = axs[0]
    floor = 0.01
    groups = [('good', [r for r in rows if r['variant'] == 'good'])] + \
             [(k, [r for r in rows if r['variant'] == 'defect' and r['kind'] == k]) for k in ('open', 'short', 'spur')]
    rng = np.random.default_rng(0)
    for i, (name, rs) in enumerate(groups):
        v = np.array([max(floor, float(r['score'])) for r in rs])
        test = np.array([r['split'] == 'test' for r in rs])
        y = i + rng.uniform(-0.28, 0.28, len(v))
        col = '#555555' if name == 'good' else KIND_COL[name]
        ax.scatter(v[~test], y[~test], s=2.5, c=col, alpha=0.45, linewidths=0, marker='o')
        ax.scatter(v[test], y[test], s=4, facecolors='none', edgecolors=col, linewidths=0.4, marker='o')
    ax.axvline(t, color='k', lw=0.6, ls='--')
    ax.text(t * 1.15, 0.5, f't = {t:.3f}', fontsize=6.5, va='center')
    ax.set_xscale('log')
    ax.set_xlim(floor * 0.8, 200)
    ax.set_yticks(range(4))
    ax.set_yticklabels(['good', 'open', 'short', 'spur'])
    ax.set_xlabel('score (mm²; +100 if netlist fails)')
    ax.set_title('(a) decision score', fontsize=7.5, pad=2)
    ax.tick_params(labelsize=6.5)
    ax = axs[1]
    for s, ls in (('val', '-'), ('test', '--')):
        for key, col, lab in (('score', 'k', 'combined'), ('pixel_score_mm2', '#999999', 'pixel only')):
            g = np.array([float(r[key]) for r in rows if r['variant'] == 'good' and r['split'] == s])
            bd = np.array([float(r[key]) for r in rows if r['variant'] == 'defect' and r['split'] == s])
            th = np.unique(np.r_[g, bd, np.inf])[::-1]
            fpr = [np.mean(g >= x) for x in th]
            tpr = [np.mean(bd >= x) for x in th]
            ax.plot(fpr, tpr, ls=ls, color=col, lw=0.8, label=f'{lab}, {s}')
    ax.set_xlim(-0.02, 1)
    ax.set_ylim(0, 1.02)
    ax.set_xlabel('false-positive rate')
    ax.set_ylabel('true-positive rate')
    ax.set_title('(b) ROC', fontsize=7.5, pad=2)
    ax.legend(fontsize=5.5, frameon=False, loc='lower right')
    ax.tick_params(labelsize=6.5)
    plt.subplots_adjust(wspace=0.45)
    fig.savefig(out)
    plt.close(fig)


def fig_widths(S, out):
    pb = S['trace_width']['per_board']
    labs = sorted(pb)
    fig, ax = plt.subplots(figsize=(3.45, 1.55))
    x = np.arange(len(labs))
    m = [pb[k]['mean_mm'] for k in labs]
    sd = [pb[k]['sd_mm'] for k in labs]
    cols = ['C%d' % (int(k[0]) - 1) for k in labs]
    ax.errorbar(x, m, yerr=sd, fmt='none', ecolor='k', elinewidth=0.6, capsize=1.5)
    ax.scatter(x, m, c=cols, s=10, zorder=3)
    ax.axhline(0.2, color='k', lw=0.6, ls=':')
    ax.axhline(0.6, color='k', lw=0.6, ls='--')
    ax.text(len(labs) - 0.5, 0.215, 'design copper 0.2 mm', ha='right', fontsize=6)
    ax.text(len(labs) - 0.5, 0.575, 'mask opening 0.6 mm', ha='right', va='top', fontsize=6)
    ax.set_xticks(x)
    ax.set_xticklabels(labs, fontsize=6.5)
    ax.set_ylim(0.15, 0.65)
    ax.set_ylabel('visible width (mm)')
    ax.tick_params(labelsize=6.5)
    fig.savefig(out)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--photos', required=True)
    ap.add_argument('--kicad-root', required=True)
    ap.add_argument('--eval', required=True)
    ap.add_argument('--figures', default='../figures')
    ap.add_argument('--checks', default='../project3_checks.json')
    ap.add_argument('--pipeline-photo', default='photos/03_transistor_switch/3c/IMG_2150.JPG')
    ap.add_argument('--extra-defect', default='3a_IMG_2115_open.jpg',
                    help='fourth defect in the grid figure when nothing was missed')
    ap.add_argument('--extra-note', default='missed before fix')
    a = ap.parse_args()
    os.makedirs(a.figures, exist_ok=True)
    S = json.load(open(os.path.join(a.eval, 'summary.json')))
    rows = list(csv.DictReader(open(os.path.join(a.eval, 'results.csv'))))
    test = set(S['test_boards'])
    for r in rows:
        r['split'] = r.get('split') or ('test' if r['board'] in test else 'val')
    t = S['threshold_score']
    index = list(csv.DictReader(open(os.path.join(a.eval, 'defects', 'index.csv'))))
    C = {'threshold_score': t}
    C['designs'] = design_table(a.photos, a.kicad_root, rows)
    C['breakdown'] = breakdown(rows, t)
    C['pipeline_example'] = fig_pipeline(a.photos, a.kicad_root, a.pipeline_photo,
                                         os.path.join(a.figures, 'p3_pipeline.png'))
    choice = {'open': '1f', 'short': '4c', 'spur': '2c'}
    C['defect_examples'] = fig_defect_crops(a.eval, index, os.path.join(a.figures, 'p3_defect_crops.png'), choice)
    miss = [r['image'] for r in index if r['caught'] != 'True']
    extra = miss[0] if miss else a.extra_defect
    C['defect_grid'] = fig_defect_grid(a.eval, index, os.path.join(a.figures, 'p3_defect_grid.png'), choice,
                                       extra, '' if miss else a.extra_note)
    full = pick(index, 'short', prefer='5c')
    C['defect_full_example'] = fig_defect_full(a.eval, full, os.path.join(a.figures, 'p3_defect_full.png'))
    fig_scores(rows, t, os.path.join(a.figures, 'p3_scores_roc.png'))
    fig_widths(S, os.path.join(a.figures, 'p3_trace_width.png'))
    misses = [{k: r[k] for k in ('photo', 'board', 'kind', 'defect_x_mm', 'defect_y_mm', 'defect_size', 'score')}
              for r in rows if r['variant'] == 'defect' and float(r['score']) < t]
    C['missed_defects'] = misses
    with open(a.checks, 'w') as f:
        json.dump(C, f, indent=1, default=float)
    print(json.dumps({k: C[k] for k in ('designs', 'breakdown', 'missed_defects')}, indent=1, default=float)[:6000])


if __name__ == '__main__':
    main()
