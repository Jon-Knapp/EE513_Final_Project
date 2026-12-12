"""Netlist extraction and comparison, on the layouts and on clean synthetic renders."""
import cv2
import numpy as np
import pytest

import bareboard as pc
import defects
from conftest import render

NAMES = ['R1.1', 'R1.2', 'D1.1', 'D1.2']
REF = [(1, 1.0), (2, 1.0), (2, 1.0), (3, 1.0)]     # R1.2 and D1.1 share a net


def test_compare_identical_is_clean():
    assert pc.compare(REF, REF, NAMES) == ([], [], [])


def test_compare_finds_open():
    got = [(1, 1.0), (2, 1.0), (4, 1.0), (3, 1.0)]  # R1.2 and D1.1 now on different components
    opens, shorts, missing = pc.compare(REF, got, NAMES)
    assert opens == [[['D1.1'], ['R1.2']]] and shorts == [] and missing == []


def test_compare_finds_short():
    got = [(1, 1.0), (1, 1.0), (1, 1.0), (3, 1.0)]  # R1.1 joined to the R1.2/D1.1 net
    opens, shorts, missing = pc.compare(REF, got, NAMES)
    assert opens == [] and len(shorts) == 1 and missing == []
    assert sorted(sum(shorts[0], [])) == ['D1.1', 'R1.1', 'R1.2']


def test_compare_finds_missing_pad():
    got = [(0, 0.1), (2, 1.0), (2, 1.0), (3, 1.0)]
    assert pc.compare(REF, got, NAMES)[2] == ['R1.1']


def test_assign_pads_majority_and_coverage():
    labels = np.array([[1, 1, 2, 0]])
    cu = (labels > 0).astype(np.uint8) * 255
    rings = [np.array([0, 1, 2]), np.array([3])]
    out = pc.assign_pads(labels, cu, rings)
    assert out[0][0] == 1 and out[0][1] == pytest.approx(1.0)
    assert out[1] == (0, 0.0)        # no copper on the ring: missing


@pytest.mark.parametrize('n', ['1', '2', '3', '4', '5'])
def test_reference_netlist_equals_kicad(board_ref, n):
    board, ref = board_ref(n)
    assert pc.kicad_netlist_diff(board, ref[1]) == {}


@pytest.mark.parametrize('n', ['1', '2', '3', '4', '5'])
def test_clean_render_passes(board_ref, n):
    board, ref = board_ref(n)
    r, _ = pc.analyze(render(ref), board, pc.PPM, ref)
    assert r['netlist_ok'], (r['opens'], r['shorts'], r['missing_pads'])
    assert r['extracted_netlist'] == r['reference_netlist']
    assert r['verdict'] == 'PASS'


@pytest.mark.parametrize('n', ['1', '3'])
def test_injected_defects_are_caught_on_render(board_ref, n):
    board, ref = board_ref(n)
    img = render(ref)
    clean, aux = pc.analyze(img, board, pc.PPM, ref)
    rng = np.random.default_rng(7)
    for kind in defects.KINDS:
        bad, desc = defects.inject(img, board, pc.PPM, kind, rng, aux['copper'], ref[5], ref[0], ref[3])
        r, _ = pc.analyze(bad, board, pc.PPM, ref)
        if kind == 'open':
            assert len(r['opens']) >= 1, desc
        elif kind == 'short':
            assert len(r['shorts']) >= 1, desc
        else:   # a spur changes no net; only the pixel check sees it
            assert r['netlist_ok'], desc
            assert r['anomaly_score_mm2'] >= 0.25 > clean['anomaly_score_mm2'], desc
        assert r['verdict'] == 'FAIL', (kind, desc)


def test_inject_is_deterministic(board_ref):
    board, ref = board_ref('2')
    img = render(ref)
    _, aux = pc.analyze(img, board, pc.PPM, ref)
    a, da = defects.inject(img, board, pc.PPM, 'short', np.random.default_rng([1, 2]), aux['copper'], ref[5], ref[0], ref[3])
    b, db = defects.inject(img, board, pc.PPM, 'short', np.random.default_rng([1, 2]), aux['copper'], ref[5], ref[0], ref[3])
    assert np.array_equal(a, b) and da == db
    assert not np.array_equal(a, img)


def test_narrow_gap_cut_splits_close_pads():
    gt = np.zeros((40, 60), np.uint8)
    gt[10:30, 5:28] = 255
    gt[10:30, 32:55] = 255            # 4 px gap = 0.2 mm at 20 px/mm
    cut, n = pc.narrow_gap_cut(gt, 20.0)
    assert n >= 1
    merged = cv2.dilate(gt, np.ones((5, 5), np.uint8))
    merged[cut > 0] = 0
    assert cv2.connectedComponents(merged, connectivity=8)[0] - 1 == 2
