"""A statement calling a function of yours that reads the clock or a UUID.

``s = stamp(1)``, with ``stamp`` doing some work and returning
``time.time()``: the statement's text reads no clock, so it was cached and
the first time came back on every run, without a word. It now runs every
time and KEY-AMBIENT-READ says why, once.
"""

from __future__ import annotations

import sys
import types
import warnings

import pytest

from cash.exceptions import CashImpurityWarning
from tests._cell_driver import run_cash_cell

_IMPORTS = "import time\nimport uuid"
_STAMP = "def stamp(x):\n    time.sleep(0.2)\n    return x, str(uuid.uuid4())"
_OUTER = "def label(x):\n    return {'stamp': stamp(x)}"
_TIMED = (
    "def timed(x):\n    t0 = time.perf_counter()\n    y = x * 2\n"
    "    time.sleep(0.2)\n    print('took', time.perf_counter() - t0)\n    return y"
)


def _run_twice(magics, cells, statement):
    cells = [_IMPORTS, *cells, statement]
    values = []
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        for cell in cells:
            run_cash_cell(magics, cell, cells=cells)
        values.append(magics.shell.user_ns["s"])
        run_cash_cell(magics, statement, cells=cells)
        values.append(magics.shell.user_ns["s"])
    found = [str(w.message) for w in caught if issubclass(w.category, CashImpurityWarning)]
    return values, [m for m in found if "KEY-AMBIENT-READ" in m]


@pytest.mark.parametrize(
    ("cells", "statement", "names"),
    [
        ([_STAMP], "s = stamp(1)", "stamp()"),
        ([_STAMP, _OUTER], "s = label(1)", "stamp()"),
    ],
    ids=["direct", "through-a-helper"],
)
def test_a_helper_reading_a_uuid_runs_every_time(full_warning_text, cash_magics, cells, statement, names):
    values, found = _run_twice(cash_magics, cells, statement)
    assert values[0] != values[1]
    assert len(found) == 1, found
    assert names in found[0]
    assert "uuid.uuid4()" in found[0]


@pytest.fixture
def main_namespace(mock_shell, monkeypatch):
    """The notebook's namespace is ``__main__``'s, as in IPython: the
    analysis of ``label`` then follows it into ``stamp``."""
    main = types.ModuleType("__main__")
    main.__dict__.update(mock_shell.user_ns)
    mock_shell.user_ns = mock_shell.user_global_ns = main.__dict__
    monkeypatch.setitem(sys.modules, "__main__", main)


def test_through_a_helper_the_read_is_named_once_by_its_reader(full_warning_text, main_namespace, cash_magics):
    """``label`` and ``stamp`` both reach the read: it was named once for
    each, in whichever order the two were found, on runs that followed."""
    values, found = _run_twice(cash_magics, [_STAMP, _OUTER], "s = label(1)")
    assert values[0] != values[1]
    assert len(found) == 1, found
    assert "runs stamp()" in found[0]


def test_a_clock_read_only_logged_is_cached(full_warning_text, cash_magics):
    values, found = _run_twice(cash_magics, [_TIMED], "s = timed(3)")
    assert found == []


def test_assume_safe_keeps_the_first_value(full_warning_text, cash_magics):
    values, found = _run_twice(cash_magics, [_STAMP], "s = stamp(1)  # @cash:assume-safe")
    assert values[0] == values[1]
    assert found == []


_SETTINGS = "import os\ndef settings(x):\n    return x, len(dict(os.environ))"


@pytest.mark.parametrize(
    ("cells", "statement", "example"),
    [
        ([_STAMP], "s = stamp(1)", "stamp(x, now=time.time())"),
        ([_SETTINGS], "s = settings(1)", 'os.environ.get("NAME")'),
    ],
    ids=["clock", "environment"],
)
def test_the_fix_shows_the_read_it_names(full_warning_text, cash_magics, cells, statement, example):
    """A read of the environment was told to pass in the clock."""
    _, found = _run_twice(cash_magics, cells, statement)
    assert len(found) == 1, found
    assert example in found[0]
    other = "stamp(x, now=time.time())" if example.startswith("os.") else "os.environ.get"
    assert other not in found[0]
