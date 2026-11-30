"""A global or captured counter the call only moves on is cached with a
warning; a read of it that can reach the result runs the call uncached.

``global calls; calls += 1; return x * 2`` returns the same values with or
without the write, so a hit skips only the write, as for any other warned
side effect (IMPURE-SIDE-EFFECTS names it). Such a call ran uncached once every
rebinding did. A read of the counter anywhere else the call runs -- the
return, a condition, a helper, ``k`` of another counter, ``globals()`` --
can change what it returns, so that call still runs uncached.
"""

from __future__ import annotations

import sys
import warnings

import pytest

from cash.exceptions import CashImpurityWarning

calls = 0
other = 0
MODULE = sys.modules[__name__]


@pytest.fixture(autouse=True)
def _fresh_counters(monkeypatch):
    monkeypatch.setattr(MODULE, "calls", 0)
    monkeypatch.setattr(MODULE, "other", 0)


def counts_with_augmented_add(x):
    global calls
    calls += 1
    return x * 2


def counts_with_plain_add(x):
    global calls
    calls = calls + 1
    return x * 2


def counts_down(x):
    global calls
    calls = calls - 1
    return x * 2


def _tick():
    global calls
    calls += 1


def counts_through_a_helper(x):
    _tick()
    return x * 2


def _cell_counter():
    n = 0

    def counts_in_a_cell(x):
        nonlocal n
        n += 1
        return x * 2

    return counts_in_a_cell


COUNTERS = {
    "calls += 1": lambda: counts_with_augmented_add,
    "calls = calls + 1": lambda: counts_with_plain_add,
    "calls = calls - 1": lambda: counts_down,
    "a helper's calls += 1": lambda: counts_through_a_helper,
    "nonlocal n += 1": _cell_counter,
}


@pytest.mark.parametrize("trace", ["1", "0"])
@pytest.mark.parametrize("counter", list(COUNTERS))
def test_a_counter_only_moved_on_is_cached_with_a_warning(disk_cash, monkeypatch, counter, trace):
    monkeypatch.setenv("CASH_TRACE", trace)
    cached = disk_cash.cache(COUNTERS[counter]())
    with pytest.warns(CashImpurityWarning, match=r"\[scope_mutation\] (global|nonlocal)"):
        out = [cached(5) for _ in range(3)]
    assert out == [10, 10, 10]
    assert cached.cache_info()["hits"] == 2


def returns_it(x):
    global calls
    calls += 1
    return x + calls


def branches_on_it(x):
    global calls
    calls += 1
    if calls > 1:
        return x
    return x * 2


def _peek():
    return calls


def a_helper_reads_it(x):
    global calls
    calls += 1
    return x + _peek()


def feeds_another_counter(x):
    global calls, other
    calls += 1
    other += calls
    return x + other


def reads_it_through_globals(x):
    global calls
    calls += 1
    return x + globals()["calls"]


def passes_it_on(x):
    global calls
    calls += 1
    return max(x, calls)


def _cell_reader():
    n = 0

    def returns_its_cell(x):
        nonlocal n
        n += 1
        return x + n

    return returns_its_cell


ESCAPES = {
    "the return": lambda: returns_it,
    "a condition": lambda: branches_on_it,
    "a helper": lambda: a_helper_reads_it,
    "another counter's step": lambda: feeds_another_counter,
    "globals()": lambda: reads_it_through_globals,
    "an argument": lambda: passes_it_on,
    "a captured cell": _cell_reader,
}


def _plain(make, calls_made):
    fn = make()
    out = [fn(5) for _ in range(calls_made)]
    MODULE.calls = 0
    MODULE.other = 0
    return out


@pytest.mark.parametrize("trace", ["1", "0"])
@pytest.mark.parametrize("escape", list(ESCAPES))
def test_a_read_that_can_reach_the_result_runs_it_uncached(disk_cash, monkeypatch, escape, trace):
    monkeypatch.setenv("CASH_TRACE", trace)
    plain = _plain(ESCAPES[escape], 3)
    cached = disk_cash.cache(ESCAPES[escape]())
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        out = [cached(5) for _ in range(3)]
    assert out == plain
    assert cached.cache_info()["hits"] == 0
