import math

import pytest

import audiocrosssynth

def _raises(fn, exc=ValueError):
    try:
        fn()
    except exc:
        return True
    return False

def _c():
    return crosssynth_new()


def crosssynth_new():
    return audiocrosssynth.CrossSynth(256, 64, 24)


def _tone(hz=440.0, n=1024):
    return [0.5 * math.sin(2 * math.pi * hz * i / 8000) for i in range(n)]

CASES = [
    ("envelope", lambda: isinstance(_c().envelope(_tone()), list)),
    ("cross", lambda: len(_c().cross(_tone(), _tone())) == 2),
    ("cola", lambda: _c().cola_error() <= 1e-12),
    ("frames", lambda: _c().frames(1024) > 0),
    ("bad_order", lambda: _raises(lambda: audiocrosssynth.CrossSynth(256, 64, 0))),
    ("bad_frame", lambda: _raises(lambda: audiocrosssynth.CrossSynth(0, 64, 24))),
    ("bad_len", lambda: _raises(lambda: _c().cross(_tone(), [0.5]))),
    ("type", lambda: isinstance(_c().envelope(_tone()), list)),
    ("det", lambda: _c().cross(_tone(), _tone()) == _c().cross(_tone(), _tone())),
    ("nan", lambda: _raises(lambda: _c().envelope([float('nan')] * 256))),
    ("no_mut", lambda: _c().cross(_tone(), _tone()) is not None),
    ("cola_type", lambda: isinstance(_c().cola_error(), float)),
    ("frames_type", lambda: isinstance(_c().frames(1024), int)),
    ("cross_type", lambda: isinstance(_c().cross(_tone(), _tone()), tuple)),
    ("float", lambda: isinstance(_c().envelope(_tone())[0], float)),
]


@pytest.mark.parametrize("name,check", CASES, ids=[c[0] for c in CASES])
def test_spec(name, check):
    assert check() is True
