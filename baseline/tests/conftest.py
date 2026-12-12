"""Shared fixtures for the baseline tests.

Run from the repository root or from baseline/:   python -m pytest baseline/tests -q

The KiCad files are found in ../kicad (the repository layout) or in the folder named
by the KICAD_ROOT environment variable. The photo tests use the one committed sample,
tests/data/3c_IMG_2150.JPG (board 3c, a held-out test board).
"""
import os
import sys

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
BASELINE = os.path.dirname(HERE)
sys.path.insert(0, BASELINE)

import cv2  # noqa: E402

import bareboard as pc  # noqa: E402
import evaluate as ev  # noqa: E402
from kicad_pcb import Board  # noqa: E402

SAMPLE_PHOTO = os.path.join(HERE, 'data', '3c_IMG_2150.JPG')


def _kicad_root():
    for root in (os.environ.get('KICAD_ROOT'), os.path.join(BASELINE, '..', 'kicad')):
        if root and ev.find_designs(root):
            return root
    return None


@pytest.fixture(scope='session')
def designs():
    root = _kicad_root()
    if root is None:
        pytest.skip('KiCad files not found: put them in ../kicad or set KICAD_ROOT')
    d = ev.find_designs(root)
    assert len(d) == 5, d
    return d


_BOARDS = {}


@pytest.fixture(scope='session')
def board_ref(designs):
    """design number -> (Board, reference tuple from bareboard.reference)."""
    def get(n):
        if n not in _BOARDS:
            b = Board(designs[n])
            _BOARDS[n] = (b, pc.reference(b, pc.PPM))
        return _BOARDS[n]
    return get


def render(ref, seed=0):
    """A clean synthetic 'photo' already in the board frame: purple mask, ENIG copper where
    the layout has copper, white legend, a little blur and noise. Known answer: it must pass."""
    gt, legend = ref[0], ref[5]
    rng = np.random.default_rng(seed)
    img = np.empty(gt.shape + (3,), np.float32)
    img[:] = (95, 45, 80)              # mask, BGR
    img[gt > 0] = (80, 165, 205)       # ENIG
    img[legend > 0] = (230, 230, 230)  # legend
    img = cv2.GaussianBlur(img, (0, 0), 1.6)
    img += rng.normal(0, 3, img.shape)
    return np.clip(img, 0, 255).astype(np.uint8)


@pytest.fixture(scope='session')
def sample_photo():
    if not os.path.exists(SAMPLE_PHOTO):
        pytest.skip('sample photo missing')
    img = cv2.imread(SAMPLE_PHOTO, cv2.IMREAD_COLOR)
    assert img is not None
    return img
