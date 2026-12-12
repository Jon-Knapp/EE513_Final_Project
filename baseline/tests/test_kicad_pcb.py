"""Layout parser: S-expressions, the five designs, unique pad names."""
from types import SimpleNamespace

import numpy as np

import kicad_pcb
from kicad_pcb import Board


def test_parse_sexpr_nesting_and_strings():
    tree = kicad_pcb.parse_sexpr('(kicad_pcb (version 2024) (footprint "R 1" (at 1.5 -2 90)))')
    assert tree[0] == 'kicad_pcb'
    assert tree[1] == ['version', '2024']
    assert tree[2][0] == 'footprint' and tree[2][1] == 'R 1'
    assert tree[2][2] == ['at', '1.5', '-2', '90']


def test_pad_labels_repeated_pad_numbers_get_suffixes():
    # A push button has two pads numbered 1 and two numbered 2. Before the fix they shared a
    # name, the netlist comparison merged them, and an open between them went unreported.
    fake = SimpleNamespace(pads=[{'ref': 'SW1', 'pin': '1'}, {'ref': 'SW1', 'pin': '2'},
                                 {'ref': 'SW1', 'pin': '1'}, {'ref': 'SW1', 'pin': '2'},
                                 {'ref': 'R1', 'pin': '1'}])
    assert Board.pad_labels(fake) == ['SW1.1', 'SW1.2', 'SW1.1#2', 'SW1.2#2', 'R1.1']


def test_all_designs_parse(designs):
    for n, path in designs.items():
        b = Board(path)
        w, h = b.size_mm
        assert 30 < w < 200 and 30 < h < 200, (n, b.size_mm)
        assert len(b.pads) >= 6 and len(b.segments) >= 3, n
        names = b.pad_labels()
        assert len(names) == len(set(names)), f'design {n} has duplicate pad names'


def test_copper_raster_scale(designs):
    b = Board(designs['1'])
    m = b.copper_mask(20.0)
    W, H = b.canvas(20.0)
    assert m.shape == (H, W)
    assert m.dtype == np.uint8 and set(np.unique(m)) <= {0, 255}
    assert 0.01 < (m > 0).mean() < 0.5
