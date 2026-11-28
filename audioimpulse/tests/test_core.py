import math

import pytest

import audioimpulse

def _raises(fn, exc=ValueError):
    try:
        fn()
    except exc:
        return True
    return False

def _i():
    return impulse_new()


def impulse_new():
    return audioimpulse.Impulse(48000, 0.5, [0.01, 0.02])

CASES = [
    ("build", lambda: len(_i().build(1000)) == 1000),
    ("first", lambda: abs(_i().build(1000)[0]) > 0.0),
    ("energy", lambda: _i().energy() > 0.0),
    ("decay", lambda: _i().build(1000)[500] <= _i().build(1000)[10] + 1e-9),
    ("bad_rt60", lambda: _raises(lambda: audioimpulse.Impulse(48000, 0.0, []))),
    ("bad_rate", lambda: _raises(lambda: audioimpulse.Impulse(0, 0.5, []))),
    ("bad_n", lambda: _raises(lambda: _i().build(0))),
    ("type", lambda: isinstance(_i().build(100), list)),
    ("det", lambda: _i().build(100) == _i().build(100)),
    ("nan", lambda: _raises(lambda: audioimpulse.Impulse(48000, float('nan'), []))),
    ("no_mut", lambda: _i().build(100) is not None),
    ("energy_type", lambda: isinstance(_i().energy(), float)),
    ("float", lambda: isinstance(_i().build(10)[0], float)),
    ("no_reflections", lambda: isinstance(audioimpulse.Impulse(48000, 0.5, []).build(100), list)),
    ("rt60", lambda: abs(_i().rt60() - 0.5) < 1e-9),
]


@pytest.mark.parametrize("name,check", CASES, ids=[c[0] for c in CASES])
def test_spec(name, check):
    assert check() is True
