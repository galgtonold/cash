"""A function with ``ignore=`` has its state segment served by the state memo.

The part of the key the state memo remembers (`KeyBuilder._code_state_pre`:
code, helpers, cached callees, captures, defaults, globals) reads no
argument; which parameters are ignored is fixed by the decoration and
folded on every call with the rest of the segment. So ``ignore=`` does not
keep a function off the memo (nilearn's maskers pass it on every cached
call), and neither does a ``key=`` function, which runs after the segment
and is folded with its code and the globals it reads on every call.
Neither takes the fast hit path, which finds a call by every argument it
was given.

Each scenario checks the segment IS reused before it moves something, and
that what is served is what a fresh fold gives: a global or a helper the
function reads changed misses, an ignored argument changed hits, a keyed
argument changed misses. The global scenario runs a second time against a
memo that never notices a change, which must serve the stale segment: that
shows the scenario reaches the memo at all.
"""

from __future__ import annotations

import pytest

from cash import Cash
from cash.decorator import state_memo

pytestmark = [
    pytest.mark.core,
    pytest.mark.skipif(not state_memo.ENABLED, reason="the state memo needs the C extension"),
    pytest.mark.filterwarnings("ignore::cash.exceptions.CashImpurityWarning"),
]

RATE = 2
SALT = "a"


def offset(x):
    return x + 1


def scaled(x, verbose=0):
    return offset(x) * RATE


def keyed_by(x, verbose=0):
    return x * RATE


def salted(x, verbose=0):
    return f"{x}{SALT}"


@pytest.fixture(autouse=True)
def _put_back():
    global RATE, SALT
    saved = (RATE, SALT, offset.__code__)
    yield
    RATE, SALT, offset.__code__ = saved


@pytest.fixture(params=["honest", "sabotaged"])
def memo_kind(request, monkeypatch):
    """``sabotaged``: the memo takes every change for none (and the verify
    mode, which would catch that, is off)."""
    if request.param == "sabotaged":
        monkeypatch.setattr(state_memo, "VERIFY", False)
        monkeypatch.setattr(state_memo, "_world_epoch", lambda: 1)
        monkeypatch.setattr(state_memo, "moved", lambda: None)
        monkeypatch.setattr(state_memo, "moved_registry", lambda: None)
        monkeypatch.setattr(state_memo.StateMemo, "_holds", lambda self: True)
    return request.param


@pytest.fixture
def c():
    return Cash(backend="memory", register_magic=False)


def _spec(c, f):
    return c._registry.cached[f.__wrapped__.__module__ + "." + f.__wrapped__.__qualname__]


def _state(c, f):
    """The segment through the memo, and a fresh fold of it."""
    spec = _spec(c, f)
    return c._keys._code_state(spec, [], note=True), c._keys._code_state_now(spec, [], note=True)


def _warm(c, f, *args, **kwargs):
    """Call *f* until its segment is reused on a hit; return the segment."""
    for _ in range(6):
        before = state_memo.STATS["reused"]
        f(*args, **kwargs)
        if state_memo.STATS["reused"] > before:
            got, fresh = _state(c, f)
            assert got == fresh
            return got
    raise AssertionError("the segment is not being reused: the test proves nothing")


def test_an_ignored_argument_changed_still_hits_through_the_memo(c):
    f = c.cache(scaled, ignore=["verbose"])
    _warm(c, f, 3, verbose=0)
    hits, reused = f.cache_info()["hits"], state_memo.STATS["reused"]
    assert f(3, verbose=5) == 8
    assert f.cache_info()["hits"] == hits + 1
    assert state_memo.STATS["reused"] > reused
    assert _spec(c, f).hit_memo is None  # the fast hit path stays off for ignore=


def test_a_keyed_argument_changed_misses(c):
    f = c.cache(scaled, ignore=["verbose"])
    _warm(c, f, 3)
    misses = f.cache_info()["misses"]
    assert f(4, verbose=1) == 10
    assert f.cache_info()["misses"] == misses + 1


def test_a_global_rebound_misses(c, memo_kind):
    global RATE
    f = c.cache(scaled, ignore=["verbose"])
    old = _warm(c, f, 3)
    RATE = 5
    got, fresh = _state(c, f)
    assert fresh != old, "the change did not move the segment: the scenario proves nothing"
    if memo_kind == "honest":
        assert got == fresh
        misses = f.cache_info()["misses"]
        assert f(3, verbose=9) == 20
        assert f.cache_info()["misses"] == misses + 1
    else:
        assert got == old  # stale: the sabotage is what the honest run guards against


def test_a_helper_edited_misses(c):
    f = c.cache(scaled, ignore=["verbose"])
    old = _warm(c, f, 3)
    offset.__code__ = (lambda x: x + 100).__code__
    got, fresh = _state(c, f)
    assert fresh != old
    assert got == fresh
    misses = f.cache_info()["misses"]
    assert f(3) == 206
    assert f.cache_info()["misses"] == misses + 1


def test_a_key_function_keeps_the_segment_served(c):
    f = c.cache(keyed_by, key=lambda x, verbose=0: x)
    _warm(c, f, 3)
    hits, reused = f.cache_info()["hits"], state_memo.STATS["reused"]
    assert f(3, verbose=4) == 6
    assert f.cache_info()["hits"] == hits + 1
    assert state_memo.STATS["reused"] > reused
    assert _spec(c, f).hit_memo is None  # the fast hit path stays off for key=


def test_a_global_the_key_function_reads_rebound_misses(c):
    global SALT
    f = c.cache(keyed_by, key=salted)
    old = c._keys._code_state_now(_spec(c, f), [], note=True)
    _warm(c, f, 3)
    SALT = "b"
    got, fresh = _state(c, f)
    assert fresh != old, "the change did not move the segment: the scenario proves nothing"
    assert got == fresh
    misses = f.cache_info()["misses"]
    f(3)
    assert f.cache_info()["misses"] == misses + 1


def test_a_global_the_function_reads_rebound_under_a_key_function_misses(c):
    global RATE
    f = c.cache(keyed_by, key=lambda x, verbose=0: x)
    old = _warm(c, f, 3)
    RATE = 5
    got, fresh = _state(c, f)
    assert fresh != old
    assert got == fresh
    assert f(3) == 15
