"""A cached function that changes in place a module global or a captured
object that its code also reads runs uncached, so every call returns what
plain Python returns.

``LOG.append(x); return len(LOG)`` returns 1, 2, 3. The key left out a
global the body changes in place, and a hit skipped the append, so the
first result was served for good. A dict counted into, a set of values
already seen, a captured list, a helper that appends to a global the cached
function reads, or one handed the global, did the same. A global the body
only reads, a local copy, a list it only appends to and never reads, and a
call counter (``RUNS["n"] += 1``, ``C[k] = C.get(k, 0) + 1``) keep
caching. A memo dict the function
reads and fills runs uncached: cash cannot tell it from a set of values
already seen, whose result does depend on it. A waived write, or
``assume_safe=True``, is cached as documented: a hit skips it.
"""

from __future__ import annotations

import sys
import warnings

import pytest

from cash import Cash
from cash.exceptions import CashImpureFunctionError, CashImpurityWarning

MODULE = sys.modules[__name__]
LOG: list = []
COUNTS: dict = {}
SEEN: set = set()
MEMO: dict = {}
DATA = [1, 2, 3]
RUNS = {"n": 0}
APPENDED: list = []


@pytest.fixture(autouse=True)
def _fresh_globals(monkeypatch):
    for name, value in (("LOG", []), ("COUNTS", {}), ("SEEN", set()), ("MEMO", {}), ("APPENDED", [])):
        monkeypatch.setattr(MODULE, name, value)
    monkeypatch.setattr(MODULE, "RUNS", {"n": 0})


def appends_and_counts(x):
    LOG.append(x)
    return len(LOG)


def counts_into_a_dict(x):
    COUNTS[x] = COUNTS.get(x, 0) + 1
    return COUNTS[x]


def first_time(x):
    if x in SEEN:
        return False
    SEEN.add(x)
    return True


def _record(x):
    LOG.append(x)


def a_helper_appends(x):
    _record(x)
    return len(LOG)


def _add(items, x):
    items.append(x)


def hands_it_to_a_helper(x):
    _add(LOG, x)
    return len(LOG)


def _captured_list():
    acc: list = []

    def appends_to_a_captured_list(x):
        acc.append(x)
        return len(acc)

    return appends_to_a_captured_list


def _plain(make, calls):
    fn = make()
    out = [fn(1) for _ in range(calls)]
    for name, value in (("LOG", []), ("COUNTS", {}), ("SEEN", set())):
        setattr(MODULE, name, value)
    return out


CHANGES = {
    "a list it appends to and reads": lambda: appends_and_counts,
    "a dict it counts into": lambda: counts_into_a_dict,
    "a set of values seen": lambda: first_time,
    "a global a helper appends to": lambda: a_helper_appends,
    "a global handed to a helper": lambda: hands_it_to_a_helper,
    "a captured list": _captured_list,
}


@pytest.fixture
def alone(monkeypatch):
    """No other thread runs, as in a plain script: a test runner may keep
    one of its own."""
    monkeypatch.setattr("cash.decorator.store.other_thread_alive", lambda *a, **k: False)


@pytest.mark.parametrize("trace", ["1", "0"])
@pytest.mark.parametrize("change", list(CHANGES))
def test_every_call_returns_what_plain_python_does(disk_cash, monkeypatch, alone, change, trace):
    monkeypatch.setenv("CASH_TRACE", trace)
    plain = _plain(CHANGES[change], 4)
    cached = disk_cash.cache(CHANGES[change]())
    with pytest.warns(CashImpurityWarning, match="IMPURE-SCOPE-MUTATION"):
        out = [cached(1) for _ in range(4)]
    assert out == plain
    assert cached.cache_info()["hits"] == 0


def test_a_second_process_runs_it_again(tmp_path, alone):
    first = Cash(cache_dir=str(tmp_path / ".cash"), register_magic=False).cache(appends_and_counts)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        assert first(1) == 1
        MODULE.LOG = []
        second = Cash(cache_dir=str(tmp_path / ".cash"), register_magic=False).cache(appends_and_counts)
        assert [second(1), second(1)] == [1, 2]
    assert second.cache_info()["hits"] == 0


def test_beside_another_thread_a_change_is_not_stored_and_stays_keyed(disk_cash, monkeypatch):
    """Another thread might have made the change: the call is not stored,
    the global stays in the key, and every call still returns what plain
    Python returns."""
    monkeypatch.setattr("cash.decorator.store.other_thread_alive", lambda *a, **k: True)
    cached = disk_cash.cache(hands_it_to_a_helper)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        assert [cached(1) for _ in range(4)] == [1, 2, 3, 4]
    assert cached.cache_info()["hits"] == 0


def test_a_global_handed_to_a_helper_is_not_stored_in_a_second_process(tmp_path, alone):
    first = Cash(cache_dir=str(tmp_path / ".cash"), register_magic=False).cache(hands_it_to_a_helper)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        assert first(1) == 1
        MODULE.LOG = []
        second = Cash(cache_dir=str(tmp_path / ".cash"), register_magic=False).cache(hands_it_to_a_helper)
        assert [second(1), second(1)] == [1, 2]
    assert second.cache_info()["hits"] == 0


def memoised(x):
    if x in MEMO:
        return MEMO[x]
    r = x * 10
    MEMO[x] = r
    return r


def test_a_memo_dict_it_reads_and_fills_runs_uncached(disk_cash):
    cached = disk_cash.cache(memoised)
    with pytest.warns(CashImpurityWarning, match="IMPURE-SCOPE-MUTATION"):
        assert [cached(2) for _ in range(3)] == [20, 20, 20]
    assert cached.cache_info()["hits"] == 0


def only_reads(x):
    return sum(DATA) + x


def changes_a_local_copy(x):
    mine = list(DATA)
    mine.append(x)
    return len(mine)


def only_appends(x):
    APPENDED.append(x)
    return x * 2


def counts_its_runs(x):
    RUNS["n"] += 1
    return x * 3


def tallies(x):
    COUNTS[x] = COUNTS.get(x, 0) + 1
    SEEN.add(x)
    MEMO.setdefault(x, x)
    return x * 4


def logs_and_warns(x):
    import logging

    logging.getLogger("cash-test-inplace").info("x=%s", x)
    warnings.warn("noted", UserWarning, stacklevel=1)
    return x + 1


@pytest.mark.parametrize(
    "fn", [only_reads, changes_a_local_copy, only_appends, counts_its_runs, tallies, logs_and_warns]
)
def test_what_it_never_reads_back_keeps_caching(disk_cash, fn):
    cached = disk_cash.cache(fn)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        out = [cached(1) for _ in range(4)]
    assert out == [fn(1)] * 4
    # A dict seen changing while the call ran stops being keyed, which
    # costs one more miss (`learn_mutating_captures`); the calls after hit.
    assert cached.cache_info()["hits"] >= 2


def waived_on_the_line(x):
    LOG.append(x)  # @cash:assume-safe
    return len(LOG)


def waived_on_the_def(x):  # @cash:assume-safe
    LOG.append(x)
    return len(LOG)


@pytest.mark.parametrize("waived", [waived_on_the_line, waived_on_the_def])
def test_a_waived_change_is_cached_and_a_hit_skips_it(disk_cash, waived):
    cached = disk_cash.cache(waived)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        assert [cached(1) for _ in range(3)] == [1, 1, 1]
    assert cached.cache_info()["hits"] == 2
    assert MODULE.LOG == [1]


def test_assume_safe_caches_it_and_a_hit_skips_the_change(disk_cash):
    cached = disk_cash.cache(appends_and_counts, assume_safe=True)
    assert [cached(1) for _ in range(3)] == [1, 1, 1]
    assert cached.cache_info()["hits"] == 2


def test_strict_raises(disk_cash):
    cached = disk_cash.cache(appends_and_counts, strict=True)
    with pytest.raises(CashImpureFunctionError):
        cached(1)
