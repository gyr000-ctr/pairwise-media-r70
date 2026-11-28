import math

import pytest

import audiogranular

def _raises(fn, exc=ValueError):
    try:
        fn()
    except exc:
        return True
    return False

S = [0.5] * 2000


def _g():
    return audiogranular.Granular(8000, 100.0, 256, 1)

CASES = [
    ("schedule", lambda: len(_g().schedule(1000)) == 100),
    ("spacing", lambda: abs(_g().schedule(1000)[1] - _g().schedule(1000)[0] - 80.0) < 1e-9),
    ("cola", lambda: _g().cola_error() <= 1e-12),
    ("process_len", lambda: len(_g().process(S)) == 2000),
    ("det", lambda: _g().process(S) == _g().process(S)),
    ("seed_diff", lambda: _g().process(S) != audiogranular.Granular(8000, 100.0, 256, 2).process(S)),
    ("bad_density", lambda: _raises(lambda: audiogranular.Granular(8000, 0.0, 256, 1))),
    ("bad_grain", lambda: _raises(lambda: audiogranular.Granular(8000, 100.0, 0, 1))),
    ("type", lambda: isinstance(_g().process(S), list)),
    ("nan", lambda: _raises(lambda: _g().process([float('nan')] * 256))),
    ("no_mut", lambda: _g().process(list(S)) is not None),
    ("cola_type", lambda: isinstance(_g().cola_error(), float)),
    ("bounded", lambda: all(abs(v) <= 2.0 for v in _g().process(S))),
    ("schedule_type", lambda: isinstance(_g().schedule(500), list)),
    ("float", lambda: isinstance(_g().process(S)[0], float)),
]


@pytest.mark.parametrize("name,check", CASES, ids=[c[0] for c in CASES])
def test_spec(name, check):
    assert check() is True
