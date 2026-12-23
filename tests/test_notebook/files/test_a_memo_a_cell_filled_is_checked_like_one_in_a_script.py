"""A memo a cell filled before its file changed hands a cached call the old
data: the call is not stored, as in a script, and says so.

Code a cell defines compiles under a pseudo-filename, so a read it made was
credited to no code. ``parse("data.txt")`` in a cell filled an
``lru_cache``; the file changed; ``total()`` got the old rows, read nothing,
and was stored as the answer for the file as it is now, which a new kernel
was then served. A cell's code is the user's own code, so its reads are now
remembered, and the store's memo check runs as it does in a script
(STORE-MEMO-STALE).
"""

from __future__ import annotations

import warnings

import pytest

from tests._cell_driver import run_cash_cell

pytestmark = [pytest.mark.notebook]

PARSE = """
@functools.lru_cache(maxsize=4)
def parse(path):
    'Parses {name}.'
    return [int(line) for line in open(path) if line.strip()]
"""

TOTAL = """
runs = []

@cash.cache
def total():
    runs.append(1)
    return sum(parse("{name}"))
"""

BUMP = """
st = os.stat("data.txt")
os.utime("data.txt", ns=(st.st_atime_ns, st.st_mtime_ns + 2_000_000_000))
"""


def _setup(magics, name="data.txt"):
    # Each test's code is its own: what a cell's code read is remembered
    # process-wide, by the code, and equal code is the same code.
    run_cash_cell(magics, f'import os, functools, cash\nopen("{name}", "w").write("1\\n2\\n")')
    run_cash_cell(magics, PARSE.format(name=name))
    run_cash_cell(magics, TOTAL.format(name=name))
    run_cash_cell(magics, f'parse("{name}")')


def _codes(caught):
    return [getattr(w.message, "code", None) for w in caught]


def test_a_memo_filled_before_the_file_changed_is_not_stored(cash_magics, mock_shell, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    _setup(cash_magics)
    run_cash_cell(cash_magics, 'open("data.txt", "w").write("10\\n20\\n")' + BUMP)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        run_cash_cell(cash_magics, "a = total()")
        run_cash_cell(cash_magics, "b = total()")

    ns = mock_shell.user_ns
    assert (ns["a"], ns["b"]) == (3, 3)  # the memo's answer, as without cash
    assert len(ns["runs"]) == 2, ns["total"].explain()
    said = [w for w in caught if getattr(w.message, "code", None) == "STORE-MEMO-STALE"]
    assert len(said) == 1, _codes(caught)
    assert "data.txt" in str(said[0].message)


def test_a_memo_of_an_unchanged_file_is_still_stored(cash_magics, mock_shell, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    _setup(cash_magics, name="kept.txt")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        run_cash_cell(cash_magics, "a = total()")
        run_cash_cell(cash_magics, "b = total()")

    ns = mock_shell.user_ns
    assert (ns["a"], ns["b"]) == (3, 3)
    assert len(ns["runs"]) == 1, ns["total"].explain()
    assert "STORE-MEMO-STALE" not in _codes(caught)
