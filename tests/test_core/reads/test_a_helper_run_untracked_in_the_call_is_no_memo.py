"""A helper that reads a file inside an ``untracked()`` block of a cached
call ran in the call: it is no memo, and the call is stored.

A setup ran its helpers inside ``untracked()`` so a game's config would not
become an input. The helper read the config and wrote it again, as the game
does at every start. With tracking set aside, its read was kept as one made
outside every cached call, so the store's memo check took the helper for a
memo that had handed the call the config as it was before it was written,
and refused the store, saying nothing: every call ran again. A refusal for a
memo whose file changed now says so (STORE-MEMO-STALE).
"""

from __future__ import annotations

import functools
import os
import warnings

import pytest

from cash import Cash, CashCacheStoreFailedWarning
from cash.tracking.tracker_context import untracked

pytestmark = [pytest.mark.core]


def _bump(path):
    """Move the file's time on, so a coarse clock still sees the change."""
    st = os.stat(path)
    os.utime(path, ns=(st.st_atime_ns, st.st_mtime_ns + 2_000_000_000))


def _configure(path):
    """A plain helper: reads the config, then writes it again."""
    with open(path, encoding="utf-8") as fh:
        text = fh.read()
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(text + "started\n")
    _bump(path)
    return len(text)


def _codes(caught):
    return [getattr(w.message, "code", None) for w in caught]


@pytest.mark.parametrize("ran_before", [False, True], ids=["first-run", "after-a-run-outside"])
def test_a_helper_writing_its_config_inside_untracked_is_stored(tmp_path, ran_before):
    config = tmp_path / "config.ini"
    config.write_text("v=0\n", encoding="utf-8")
    c = Cash(cache_dir=str(tmp_path / "cache"))
    runs = []

    @c.cache
    def setup(n):
        runs.append(n)
        with untracked():
            _configure(str(config))
        return n * 2

    if ran_before:
        _configure(str(config))  # its read outside every call is remembered
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        assert setup(3) == 6
        assert setup(3) == 6

    assert runs == [3], setup.explain(3)
    assert "STORE-MEMO-STALE" not in _codes(caught)


def test_a_memo_handing_over_a_changed_file_is_not_stored_and_says_so(tmp_path):
    """The control: a real memo, filled before the file changed and not
    read again in the call, is still refused, now out loud."""
    data = tmp_path / "data.txt"
    data.write_text("1\n2\n", encoding="utf-8")

    @functools.lru_cache(maxsize=4)
    def parse(path):
        with open(path, encoding="utf-8") as fh:
            return [int(line) for line in fh if line.strip()]

    c = Cash(cache_dir=str(tmp_path / "cache"))
    runs = []

    @c.cache
    def total():
        runs.append(1)
        return sum(parse(str(data)))

    parse(str(data))  # the memo is filled outside every call
    data.write_text("10\n20\n", encoding="utf-8")
    _bump(data)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        assert total() == 3  # the memo's answer, as without cash
        assert total() == 3

    assert len(runs) == 2, "the old memo's answer was stored for the new file"
    said = [w for w in caught if getattr(w.message, "code", None) == "STORE-MEMO-STALE"]
    assert len(said) == 1, _codes(caught)
    assert said[0].category is CashCacheStoreFailedWarning
    # Windows keeps the path case-folded.
    assert os.path.normcase(str(data)) in os.path.normcase(str(said[0].message))
