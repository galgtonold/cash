"""The installed library versions a call folds are remembered beside its state segment.

Which libraries a call reaches is worked out from the code and the globals
of the function, its helpers and cached callees; it was worked out again on
every hit. It is now remembered with the state segment's capture and served
only when the state memo served that very capture (nothing the walk reads
moved, ``sys.modules`` included), while `library_versions.forget` has not
run and no module was imported since.

Each scenario first checks the versions ARE served from the memo, then moves
one thing and checks they are worked out again and the segment is what a
fresh fold gives. The verify mode is shown to catch a stale list.
"""

from __future__ import annotations

import importlib
import sys

import numpy as np
import pytest

from cash import Cash
from cash.decorator import environment_fold, library_versions, state_memo

pytestmark = [
    pytest.mark.core,
    pytest.mark.skipif(not environment_fold.ENABLED, reason="the memo needs the state memo (the C extension)"),
    pytest.mark.filterwarnings("ignore::cash.exceptions.CashImpurityWarning"),
]


def average(x):
    return float(np.mean(x))


@pytest.fixture
def c():
    return Cash(backend="memory", register_magic=False)


@pytest.fixture
def walks(monkeypatch):
    """How many times the libraries a call reaches were worked out (the
    verify mode, which works them out again behind each reuse, off)."""
    monkeypatch.setattr(environment_fold, "VERIFY", False)
    count = [0]
    real = environment_fold.library_versions

    def counted(*args, **kwargs):
        count[0] += 1
        return real(*args, **kwargs)

    monkeypatch.setattr(environment_fold, "library_versions", counted)
    return count


def _spec(c, f):
    return c._registry.cached[f.__wrapped__.__module__ + "." + f.__wrapped__.__qualname__]


def _state(c, f):
    """The segment as a call builds it, and a fresh fold of it."""
    spec = _spec(c, f)
    return c._keys._code_state(spec, [], note=True), c._keys._code_state_now(spec, [], note=True)


def _warm(c, f, walks):
    """Ask for the segment until the versions are served from the memo."""
    f(np.array([1.0, 2.0]))
    for _ in range(6):
        before = walks[0]
        got, fresh = _state(c, f)
        assert got == fresh
        walks[0] -= 1  # the fresh fold's own walk
        if walks[0] == before:
            return got
    raise AssertionError("the versions are not being remembered: the test proves nothing")


def _walked_once_more(c, f, walks):
    before = walks[0]
    got, fresh = _state(c, f)
    assert got == fresh
    return walks[0] - before == 2  # the call's own walk, and the fresh fold's


def test_the_versions_are_served_on_a_hit_and_name_the_library(c, walks):
    f = c.cache(average)
    state = _warm(c, f, walks)
    hits = f.cache_info()["hits"]
    reused = environment_fold.STATS["reused"]
    for _ in range(3):  # a call's key build is its own context: remembered there on its first reuse
        assert f(np.array([1.0, 2.0])) == 1.5  # an array: keyed in full, not by the fast hit path
    assert f.cache_info()["hits"] == hits + 3
    assert environment_fold.STATS["reused"] > reused
    assert any(name == "numpy" for name, _version in library_versions.library_versions([average], None))
    assert _state(c, f)[0] == state


def test_an_upgrade_cash_is_told_of_is_worked_out_again(c, walks, monkeypatch, tmp_path):
    f = c.cache(average)
    old = _warm(c, f, walks)
    real = library_versions._version
    # The map of installs, with the versions of the libraries it has
    # followed, is saved for the next process under the per-user cache: the
    # made-up version must not reach it, or every later process (another
    # test worker too) reads numpy 999.0 from it.
    monkeypatch.setattr(library_versions, "per_user_cache_root", lambda: tmp_path / "user")
    monkeypatch.setattr(library_versions, "_version", lambda dist: "999.0" if dist == "numpy" else real(dist))
    library_versions.forget()
    try:
        got, fresh = _state(c, f)
        assert fresh != old, "the upgrade did not move the segment: the scenario proves nothing"
        assert got == fresh
        misses = f.cache_info()["misses"]
        f(np.array([1.0, 2.0]))
        assert f.cache_info()["misses"] == misses + 1
    finally:
        monkeypatch.undo()
        library_versions.forget()


def test_an_import_works_them_out_again(c, walks, tmp_path, monkeypatch):
    f = c.cache(average)
    _warm(c, f, walks)
    name = f"fresh_{tmp_path.name.replace('-', '_')}"
    (tmp_path / f"{name}.py").write_text("X = 1\n", encoding="utf-8")
    monkeypatch.syspath_prepend(str(tmp_path))
    importlib.invalidate_caches()
    try:
        importlib.import_module(name)
        assert _walked_once_more(c, f, walks)
    finally:
        sys.modules.pop(name, None)


def test_the_verify_mode_catches_a_stale_list(c, walks, monkeypatch):
    f = c.cache(average)
    _warm(c, f, walks)
    memo = _spec(c, f).state_memo
    slots = [cap.libraries for cap in memo.entries.values() if cap.libraries]
    assert slots, "nothing remembered: the scenario proves nothing"
    for slot in slots:
        slot[1] = [("numpy", "0.0")]
    monkeypatch.setattr(environment_fold, "VERIFY", True)
    with pytest.raises(environment_fold.LibraryMemoMismatch):
        _state(c, f)


def test_without_the_state_memo_nothing_is_remembered(c, walks, monkeypatch):
    monkeypatch.setattr(state_memo, "ENABLED", False)
    f = c.cache(average)
    f([1.0, 2.0])
    for _ in range(3):
        assert _walked_once_more(c, f, walks)
