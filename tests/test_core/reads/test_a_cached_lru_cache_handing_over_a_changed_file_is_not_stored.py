"""A cached function that is itself an ``lru_cache`` memo, called after the
file it read changed, is not stored: its memo handed back the old file's data.

A parser was written ``@cash.cache`` over ``@functools.lru_cache``. Its
first call read the file, and both layers kept the answer. Then the file
changed: cash saw its file dependency move and ran the call again, but the
call went into the ``lru_cache``, which handed back what it kept and read
nothing. cash stored that old answer against the new file, with no file to
check, and the next process was served the old file's length where plain
Python read the new one. The memo's earlier read is the cached function's
own, which the check of a helper's remembered reads left out. The call now
returns what plain Python returns, is not stored, and says so
(STORE-MEMO-STALE).
"""

from __future__ import annotations

import functools
import os
import textwrap
import warnings

import pytest

from cash import Cash, CashCacheStoreFailedWarning
from tests._scripts import run_python

pytestmark = [pytest.mark.core]

SCRIPT = textwrap.dedent(
    """
    import functools
    import cash

    @cash.cache
    @functools.lru_cache
    def parsed(name):
        with open(name) as fh:
            return fh.read().split()

    print(len(parsed("data.txt")))
    with open("data.txt", "w") as fh:
        fh.write("2\\n")
    print(len(parsed("data.txt")))
    """
)


def _bump(path):
    """Move the file's time on, so a coarse clock still sees the change."""
    st = os.stat(path)
    os.utime(path, ns=(st.st_atime_ns, st.st_mtime_ns + 2_000_000_000))


def _codes(caught):
    return [getattr(w.message, "code", None) for w in caught]


def test_the_next_process_reads_the_file_as_it_is(tmp_path):
    (tmp_path / "data.txt").write_text("a b c\n", encoding="utf-8")
    (tmp_path / "main.py").write_text(SCRIPT, encoding="utf-8")
    cache = tmp_path / "cache"

    first = run_python("main.py", cwd=tmp_path, cache_dir=cache)
    assert first.stdout.split() == ["3", "3"]  # the lru_cache's answer, as in plain Python
    second = run_python("main.py", cwd=tmp_path, cache_dir=cache)
    # The file now holds one word: plain Python prints 1 twice.
    assert second.stdout.split() == ["1", "1"], second.stderr


def test_the_old_answer_is_returned_not_stored_and_said(tmp_path):
    data = tmp_path / "data.txt"
    data.write_text("a b c\n", encoding="utf-8")
    c = Cash(cache_dir=str(tmp_path / "cache"))
    runs = []

    @c.cache
    @functools.lru_cache
    def parsed(path):
        runs.append(path)
        with open(path, encoding="utf-8") as fh:
            return fh.read().split()

    assert len(parsed(str(data))) == 3
    data.write_text("2\n", encoding="utf-8")
    _bump(data)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        assert len(parsed(str(data))) == 3  # the memo's answer, as without cash
        assert len(parsed(str(data))) == 3

    assert len(runs) == 1  # the lru_cache answered both, as it does without cash
    said = [w for w in caught if getattr(w.message, "code", None) == "STORE-MEMO-STALE"]
    assert len(said) == 1, _codes(caught)
    assert said[0].category is CashCacheStoreFailedWarning
    assert os.path.normcase(str(data)) in os.path.normcase(str(said[0].message))
    parsed.__wrapped__.cache_clear()
    assert len(parsed(str(data))) == 1  # nothing was stored for the new file


def test_a_stacked_memo_over_an_unchanged_file_is_stored(tmp_path):
    """The control: the same stack over files that do not change caches
    each path, the second one too, with no warning."""
    one, two = tmp_path / "one.txt", tmp_path / "two.txt"
    one.write_text("a b\n", encoding="utf-8")
    two.write_text("a b c\n", encoding="utf-8")
    c = Cash(cache_dir=str(tmp_path / "cache"))
    runs = []

    @c.cache
    @functools.lru_cache
    def parsed(path):
        runs.append(path)
        with open(path, encoding="utf-8") as fh:
            return fh.read().split()

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        assert len(parsed(str(one))) == 2
        assert len(parsed(str(two))) == 3
        parsed.__wrapped__.cache_clear()
        assert len(parsed(str(one))) == 2
        assert len(parsed(str(two))) == 3

    assert runs == [str(one), str(two)]  # the second round came from cash's entries
    assert "STORE-MEMO-STALE" not in _codes(caught)
