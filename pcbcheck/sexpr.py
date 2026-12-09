"""Minimal S-expression reader for KiCad files (.kicad_pcb, .net, .kicad_sch).

A node is a Python list whose first item is its tag, e.g. ``['at', 190.0, 122.0, -90.0]``.
Quoted strings stay ``str``; bare atoms that look like numbers become ``float``.
"""
from __future__ import annotations

import re
from pathlib import Path

_TOKEN = re.compile(r'\s*(?:(\()|(\))|"((?:[^"\\]|\\.)*)"|([^\s()"]+))', re.S)
_NUM = re.compile(r'^[+-]?(\d+\.?\d*|\.\d+)([eE][+-]?\d+)?$')
_ESC = re.compile(r'\\(.)')


def parse(text: str) -> list:
    stack: list[list] = [[]]
    pos, n = 0, len(text)
    while pos < n:
        m = _TOKEN.match(text, pos)
        if not m:
            if text[pos:].strip() == '':
                break
            raise ValueError(f'bad s-expression near offset {pos}: {text[pos:pos + 40]!r}')
        pos = m.end()
        open_, close, quoted, atom = m.groups()
        if open_:
            stack.append([])
        elif close:
            node = stack.pop()
            stack[-1].append(node)
        elif quoted is not None:
            stack[-1].append(_ESC.sub(r'\1', quoted))
        elif atom is not None:
            stack[-1].append(float(atom) if _NUM.match(atom) else atom)
    if len(stack) != 1 or len(stack[0]) != 1:
        raise ValueError('unbalanced s-expression')
    return stack[0][0]


def load(path: str | Path) -> list:
    return parse(Path(path).read_text(encoding='utf-8'))


def children(node: list, tag: str) -> list[list]:
    """All direct children of ``node`` with the given tag."""
    return [c for c in node[1:] if isinstance(c, list) and c and c[0] == tag]


def child(node: list, tag: str, default=None):
    """First direct child with the given tag, or ``default``."""
    for c in node[1:]:
        if isinstance(c, list) and c and c[0] == tag:
            return c
    return default


def value(node: list, tag: str, default=None):
    """The first value of the first child with ``tag``: ``(width 0.2)`` -> 0.2."""
    c = child(node, tag)
    return c[1] if c is not None and len(c) > 1 else default
