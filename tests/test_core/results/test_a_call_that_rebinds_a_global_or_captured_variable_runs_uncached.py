"""A cached function that rebinds a module global or a variable it closes
over runs uncached, so every call returns what plain Python returns.

``global G; G = G + 1`` returns another result on every call. The key left
the written name out, and a hit skipped the write, so the first result was
served for good and ``G`` stopped moving. Rebinding it from a helper, or
only on some calls, did the same. A function defined inside the cached one
that rebinds a variable of that call is no such state, and a write the user
waived with ``# @cash:assume-safe`` or ``assume_safe=True`` is cached, as
documented: a hit skips it.
"""

from __future__ import annotations

import sys
import warnings

import pytest

from cash import Cash
from cash.exceptions import CashImpureFunctionError, CashImpurityWarning

G = 1
MODULE = sys.modules[__name__]


@pytest.fixture(autouse=True)
def _fresh_global(monkeypatch):
    monkeypatch.setattr(MODULE, "G", 1)


def counts_in_a_global(x):
    global G
    G = G + 1
    return x + G


def _bump():
    global G
    G += 1
    return G


def counts_through_a_helper(x):
    return x + _bump()


def resets_sometimes(x, reset=False):
    global G
    if reset:
        G = 0
    return x + G


def _counter():
    n = 0

    def counts_in_a_cell(x):
        nonlocal n
        n += 1
        return x + n

    return counts_in_a_cell


def _plain_runs(make, calls):
    G_before = MODULE.G
    fn = make()
    out = [fn(1) for _ in range(calls)]
    after = MODULE.G
    MODULE.G = G_before
    return out, after


COUNTERS = {
    "a global": lambda: counts_in_a_global,
    "a global a helper rebinds": lambda: counts_through_a_helper,
    "a captured variable": _counter,
}


@pytest.mark.parametrize("trace", ["1", "0"])
@pytest.mark.parametrize("counter", list(COUNTERS))
def test_every_call_returns_what_plain_python_does(disk_cash, monkeypatch, counter, trace):
    monkeypatch.setenv("CASH_TRACE", trace)
    plain, plain_g = _plain_runs(COUNTERS[counter], 4)
    cached = disk_cash.cache(COUNTERS[counter]())
    with pytest.warns(CashImpurityWarning, match="IMPURE-SCOPE-MUTATION"):
        out = [cached(1) for _ in range(4)]
    assert out == plain
    assert MODULE.G == plain_g
    assert cached.cache_info()["hits"] == 0


def test_a_second_process_runs_it_again(tmp_path):
    first = Cash(cache_dir=str(tmp_path / ".cash"), register_magic=False).cache(counts_in_a_global)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        assert first(1) == 3
        MODULE.G = 1
        second = Cash(cache_dir=str(tmp_path / ".cash"), register_magic=False).cache(counts_in_a_global)
        assert second(1) == 3
    assert MODULE.G == 2
    assert second.cache_info()["hits"] == 0


def test_a_global_it_rebinds_only_sometimes_is_read_as_it_is_now(disk_cash):
    cached = disk_cash.cache(resets_sometimes)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        assert cached(1) == 2
        MODULE.G = 5
        assert cached(1) == 6


def test_a_variable_of_the_call_its_inner_function_rebinds_is_cached(disk_cash):
    @disk_cash.cache
    def total(xs):
        acc = 0

        def add(v):
            nonlocal acc
            acc += v

        for v in xs:
            add(v)
        return acc

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        assert [total((1, 2)) for _ in range(3)] == [3, 3, 3]
    assert total.cache_info()["hits"] == 2


def waived_on_the_write(x):
    global G
    G = G + 1  # @cash:assume-safe
    return x + G


def waived_on_the_declaration(x):
    global G  # @cash:assume-safe
    G = G + 1
    return x + G


def waived_on_the_def(x):  # @cash:assume-safe
    global G
    G = G + 1
    return x + G


@pytest.mark.parametrize("waived", [waived_on_the_write, waived_on_the_declaration, waived_on_the_def])
def test_a_waived_write_is_cached_and_a_hit_skips_it(disk_cash, waived):
    cached = disk_cash.cache(waived)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        assert [cached(1) for _ in range(3)] == [3, 3, 3]
    assert cached.cache_info()["hits"] == 2
    assert MODULE.G == 2


def test_assume_safe_caches_it_and_a_hit_skips_the_write(disk_cash):
    cached = disk_cash.cache(counts_in_a_global, assume_safe=True)
    assert [cached(1) for _ in range(3)] == [3, 3, 3]
    assert cached.cache_info()["hits"] == 2


def test_strict_raises(disk_cash):
    cached = disk_cash.cache(counts_in_a_global, strict=True)
    with pytest.raises(CashImpureFunctionError):
        cached(1)
