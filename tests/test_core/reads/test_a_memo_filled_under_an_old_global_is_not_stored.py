"""A call that an ``lru_cache`` helper answers from what it computed under
an older value of a global it reads is not stored.

A cached function called a helper memoised with ``functools.lru_cache``,
and the helper read the module global ``BASE``. ``BASE`` went from 4 to 3:
the key folds what the helper reads, so the call missed and ran again, but
the helper's memo handed back the 7 it computed with ``BASE = 4``. cash
stored that 7 under the key for ``BASE = 3``, and a fresh process with
``BASE = 3`` was served 7 where plain Python computes 6. A memo only says
what it computed, not under which globals, so once a global it reads has
moved while it holds answers, a call it answers is returned and not stored,
and says so (STORE-MEMO-STALE). The same holds for a cached function that is
itself an ``lru_cache``.
"""

from __future__ import annotations

import importlib
import textwrap
import warnings

import pytest

from cash import CashCacheStoreFailedWarning
from tests._modules import forget_module
from tests._scripts import run_python

pytestmark = [pytest.mark.core]

SCRIPT = textwrap.dedent(
    """
    import functools, sys
    import cash

    BASE = 4

    @functools.lru_cache
    def memo(x):
        return x + BASE

    @cash.cache
    def total(x):
        return memo(x)

    if len(sys.argv) == 1:
        print(total(3))
    BASE = 3
    print(total(3))
    """
)


def _module(tmp_path, monkeypatch, name, source):
    """*source* imported as the module *name*, gone again after the test."""
    (tmp_path / f"{name}.py").write_text(textwrap.dedent(source), encoding="utf-8")
    monkeypatch.syspath_prepend(str(tmp_path))
    forget_module(monkeypatch, name)
    return importlib.import_module(name)


def _codes(caught):
    return [getattr(w.message, "code", None) for w in caught]


def test_a_fresh_process_computes_with_the_global_as_it_is(tmp_path):
    (tmp_path / "main.py").write_text(SCRIPT, encoding="utf-8")
    cache = tmp_path / "cache"

    first = run_python("main.py", cwd=tmp_path, cache_dir=cache)
    assert first.stdout.split() == ["7", "7"]  # the memo's answer, as in plain Python
    again = run_python("main.py", "again", cwd=tmp_path, cache_dir=cache)
    assert again.stdout.split() == ["6"], again.stderr  # BASE = 3 from the start


def test_the_memo_s_old_answer_is_returned_not_stored_and_said(tmp_path, monkeypatch):
    mod = _module(
        tmp_path,
        monkeypatch,
        "memo_helper_job",
        """
        import functools
        import cash

        BASE = 4

        @functools.lru_cache
        def memo(x):
            return x + BASE

        @cash.cache
        def total(x):
            return memo(x)
        """,
    )
    assert mod.total(3) == 7
    mod.BASE = 3
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        assert mod.total(3) == 7  # the memo's answer, as without cash
        assert mod.total(3) == 7

    said = [w for w in caught if getattr(w.message, "code", None) == "STORE-MEMO-STALE"]
    assert len(said) == 1, _codes(caught)
    assert said[0].category is CashCacheStoreFailedWarning
    assert "memo" in str(said[0].message)
    assert "BASE" in str(said[0].message)
    mod.memo.cache_clear()
    assert mod.total(3) == 6  # nothing was stored for BASE = 3


def test_a_stacked_memo_under_an_old_global_is_not_stored(tmp_path, monkeypatch):
    mod = _module(
        tmp_path,
        monkeypatch,
        "memo_stacked_job",
        """
        import functools
        import cash

        BASE = 4

        @cash.cache
        @functools.lru_cache
        def own(x):
            return x + BASE
        """,
    )
    assert mod.own(3) == 7
    mod.BASE = 3
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        assert mod.own(3) == 7  # the memo's answer, as without cash

    assert "STORE-MEMO-STALE" in _codes(caught)
    mod.own.__wrapped__.cache_clear()
    assert mod.own(3) == 6  # nothing was stored for BASE = 3


def test_a_memo_whose_global_held_still_is_stored(tmp_path, monkeypatch):
    """The control: a memo helper the call reaches answers from what it
    computed with the same globals, and another global the cached function
    reads moves: each new call is stored, with no warning."""
    mod = _module(
        tmp_path,
        monkeypatch,
        "memo_steady_job",
        """
        import functools
        import cash

        BASE = 4
        SCALE = 1
        runs = []

        @functools.lru_cache
        def memo(x):
            return x + BASE

        @cash.cache
        def total(x, y):
            runs.append((x, y))  # @cash:assume-safe
            return memo(x) * SCALE + y
        """,
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        assert mod.total(3, 0) == 7
        assert mod.total(3, 1) == 8  # a new call the memo answers
        mod.SCALE = 2
        assert mod.total(3, 0) == 14  # the memo answers again; BASE held still
        assert mod.total(3, 1) == 15
        assert mod.total(3, 0) == 14
        assert mod.total(3, 1) == 15

    assert mod.runs == [(3, 0), (3, 1), (3, 0), (3, 1)]  # each stored, then served
    assert "STORE-MEMO-STALE" not in _codes(caught)
