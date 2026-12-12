"""Evaluation helpers: Wilson intervals, the threshold rule, photo labels."""
import pytest

import evaluate as ev


def test_wilson_zero_of_sixty():
    p, lo, hi = ev.wilson(0, 60)
    assert p == 0 and lo == 0 and hi == pytest.approx(0.0602, abs=5e-4)   # the report's [0, 6.0%]


def test_wilson_half_is_symmetric():
    p, lo, hi = ev.wilson(30, 60)
    assert p == 0.5 and 0.5 - lo == pytest.approx(hi - 0.5)


def test_pick_threshold_midway_between_classes():
    good = [0.0, 0.02, 0.115]
    bad = [0.253, 0.6, 100.0]
    assert ev.pick_threshold(good, bad, 0.05) == pytest.approx(0.184)


def test_pick_threshold_prefers_no_false_positives():
    good = [0.0, 0.1, 0.5]          # one good photo scores above two defects
    bad = [0.3, 0.4, 2.0, 3.0, 100.0]
    t = ev.pick_threshold(good, bad, 0.5)
    fp, _, fn, _ = ev.rates(good, bad, t)
    assert fp == 0 and fn == 2


def test_rates_and_roc_ends():
    good, bad = [0.0, 0.1], [0.3, 100.0]
    assert ev.rates(good, bad, 0.2) == (0, 2, 0, 2)
    pts = ev.roc(good, bad)
    assert tuple(pts[0]) == (0.0, 0.0) and tuple(pts[-1]) == (1.0, 1.0)


def test_pairs_from_groups():
    assert ev.pairs([['a', 'b', 'c'], ['d']]) == {('a', 'b'), ('a', 'c'), ('b', 'c')}


@pytest.mark.parametrize('path,label', [('photos/03_transistor_switch/3c/IMG_2150.JPG', '3c'),
                                        ('photos\\01_led_resistor\\1F\\IMG_1.JPG', '1f')])
def test_label_from_path(path, label):
    hits = ev.LABEL_RE.findall(path)
    assert hits[-1][0] + hits[-1][1].lower() == label
