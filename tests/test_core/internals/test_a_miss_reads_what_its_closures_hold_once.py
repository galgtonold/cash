"""A miss that changed the attributes of several arguments looks up what
the code it ran read once, not once per argument.

Whether a hit may replay attributes the call bound asks, for each changed
argument, whether something the call read outside its arguments holds it
(`PurityChecks.held_outside`). What a closure made outside the call holds
(a ``functools.wraps`` decorator's wrapper) is found through the whole heap
(`argument_sharing.closure_values`), which costs milliseconds; it is read
once for the call. Each argument is still checked against all of it: a
closure holding the second argument refuses the replay.
"""

from __future__ import annotations

import functools
import types
import warnings

import pytest

from cash import argument_sharing

pytestmark = pytest.mark.filterwarnings("ignore::cash.exceptions.CashImpurityWarning")


def _wrapped(f):
    @functools.wraps(f)
    def wrapper(*args, **kwargs):
        return f(*args, **kwargs)

    return wrapper


@_wrapped
def _double(n):
    return 2 * n


class Thing:
    def __init__(self):
        self.x = 0


def _fill(a, b, c, n):
    a.x = _double(n)
    b.x = n
    c.x = n
    return n


def test_three_changed_arguments_read_the_closures_once(disk_cash, monkeypatch):
    seen = []
    real = argument_sharing.closure_values

    def counting(codes):
        seen.append(list(codes))
        return real(codes)

    monkeypatch.setattr(argument_sharing, "closure_values", counting)
    cached = disk_cash.cache(_fill)
    first = [Thing() for _ in range(3)]
    cached(*first, 4)
    assert [len(codes) for codes in seen] == [1], seen
    again = [Thing() for _ in range(3)]
    assert cached(*again, 4) == 4
    assert [t.x for t in again] == [8, 4, 4]
    assert cached.cache_info()["hits"] == 1


def _made_outside(box):
    def bumper():
        box.thing.x += 1

    return bumper


REG = types.SimpleNamespace(thing=None)
_bump = _made_outside(REG)


def _bind_two(a, b):
    a.y = 1
    _bump()
    return 1


def test_a_closure_holding_the_second_argument_still_refuses(disk_cash):
    """``b`` is what the closure's cell holds: the change the call makes is
    made on that one whatever is handed in, so the call is not replayed."""
    cached = disk_cash.cache(_bind_two)
    REG.thing = held = Thing()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        cached(Thing(), held)
        a2, b2 = Thing(), Thing()
        cached(a2, b2)
    assert held.x == 2
    assert b2.x == 0
    assert a2.y == 1
