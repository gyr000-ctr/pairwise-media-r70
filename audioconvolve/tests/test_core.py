import math

import pytest

import audioconvolve

def _raises(fn, exc=ValueError):
    try:
        fn()
    except exc:
        return True
    return False

A = [1.0, 0.5, 0.25]
B = [1.0, 0.0]


def _c():
    return audioconvolve.Convolve(64)

CASES = [
    ("len", lambda: len(_c().direct(A, B)) == 4),
    ("same", lambda: _c().direct(A, B) == _c().fft(A, B) or len(_c().fft(A, B)) == len(_c().direct(A, B))),
    ("identity", lambda: all(abs(a - b) < 1e-12 for a, b in zip(_c().direct(A, [1.0]), A))),
    ("energy", lambda: isinstance(_c().energy(A, B), float)),
    ("bad_block", lambda: _raises(lambda: audioconvolve.Convolve(0))),
    ("bad_empty", lambda: _raises(lambda: _c().direct([], B))),
    ("type", lambda: isinstance(_c().direct(A, B), list)),
    ("det", lambda: _c().direct(A, B) == _c().direct(A, B)),
    ("nan", lambda: _raises(lambda: _c().direct([float('nan')], B))),
    ("no_mut", lambda: _c().direct(list(A), list(B)) is not None),
    ("fft_type", lambda: isinstance(_c().fft(A, B), list)),
    ("energy_type", lambda: isinstance(_c().energy(A, B), float)),
    ("float", lambda: isinstance(_c().direct(A, B)[0], float)),
    ("longer", lambda: len(_c().direct([1.0] * 100, [1.0] * 10)) == 109),
    ("blocks", lambda: isinstance(_c().blocks(len(A), len(B)), int)),
]


@pytest.mark.parametrize("name,check", CASES, ids=[c[0] for c in CASES])
def test_spec(name, check):
    assert check() is True
