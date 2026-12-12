"""End to end on the committed sample photo (board 3c, held out from threshold setting)."""
import zlib

import numpy as np

import bareboard as pc
import defects
import measure

THRESHOLD_MM2 = 0.184      # the operating point evaluate.py picked on the validation boards


def test_sample_photo_passes_and_registers(sample_photo, board_ref):
    board, ref = board_ref('3')
    r, aux = pc.check(sample_photo, board, pc.PPM, ref=ref, min_defect_mm2=THRESHOLD_MM2)
    assert r['verdict'] == 'PASS', pc.verdict_text(r)
    assert r['extracted_netlist'] == r['reference_netlist']
    assert r['registration']['ecc_refined'] and r['registration']['ecc_cc'] > 0.85
    assert abs(r['silk_shift_mm'][0]) <= 0.3 and abs(r['silk_shift_mm'][1]) <= 0.3


def test_sample_photo_defects_caught(sample_photo, board_ref):
    board, ref = board_ref('3')
    _, aux = pc.check(sample_photo, board, pc.PPM, ref=ref)
    rng = np.random.default_rng([0, zlib.crc32(b'3c_IMG_2150.JPG')])
    for kind in defects.KINDS:
        bad, desc = defects.inject(aux['warped'], board, pc.PPM, kind, rng, aux['copper'], ref[5], ref[0], ref[3])
        r, _ = pc.analyze(bad, board, pc.PPM, ref, min_defect_mm2=THRESHOLD_MM2)
        assert r['verdict'] == 'FAIL', (kind, desc, pc.verdict_text(r))


def test_sample_photo_trace_width(sample_photo, board_ref):
    # Visible width is the 0.6 mm mask opening blurred at about 10 px/mm, not the 0.2 mm copper:
    # the full evaluation gives a median of 0.47 mm over 180 photos.
    board, ref = board_ref('3')
    _, aux = pc.check(sample_photo, board, pc.PPM, ref=ref)
    s = measure.summarize(measure.trace_widths(sample_photo, aux['H'], board, pc.PPM))
    assert s['n_profiles'] > 50
    assert 0.35 < s['median_mm'] < 0.6
