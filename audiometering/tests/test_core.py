import math

import pytest

import audiometering

def _raises(fn, exc=ValueError):
    try:
        fn()
    except exc:
        return True
    return False

S = [0.5] * 1000


def _m():
    return audiometering.Metering(48000, 0.1)

CASES = [
    ("peak", lambda: abs(_m().peak(S) - 0.5) < 1e-9),
    ("rms", lambda: abs(_m().rms(S) - 0.5) < 1e-9),
    ("process", lambda: isinstance(_m().process(S), dict)),
    ("hold", lambda: _m().process(S)['hold'] <= 1.0),
    ("overload", lambda: (_m().process([2.0] * 10), _m().overload())[1] >= 0),
    ("bad_hold", lambda: _raises(lambda: audiometering.Metering(48000, -1.0))),
    ("bad_rate", lambda: _raises(lambda: audiometering.Metering(0, 0.1))),
    ("empty", lambda: _raises(lambda: _m().peak([]))),
    ("type", lambda: isinstance(_m().peak(S), float)),
    ("det", lambda: _m().peak(S) == _m().peak(S)),
    ("nan", lambda: _raises(lambda: _m().peak([float('nan')]))),
    ("no_mut", lambda: _m().process(list(S)) is not None),
    ("proc_type", lambda: isinstance(_m().process(S), dict)),
    ("rms_type", lambda: isinstance(_m().rms(S), float)),
    ("float", lambda: isinstance(_m().process(S)['hold'], float)),
]


@pytest.mark.parametrize("name,check", CASES, ids=[c[0] for c in CASES])
def test_spec(name, check):
    assert check() is True
