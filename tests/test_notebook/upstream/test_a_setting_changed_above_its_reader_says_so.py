"""A statement a cell builds on that read a setting a statement above it
changed after it ran is re-run for the cell, as a run from the top reads
it, and the cell says so (NOTEBOOK-SETTING-ABOVE).

``os.environ['M'] = '9'`` with ``def mode()`` reading it, ``os.environ['M']
= '1'``, ``x = [mode()]``, ``def push(...)``, ``x.append(5)``, run in the
order 1, 3, 2, 4, 5: the reader ran before the setting above it. Run All
gives ``[1, 5]``, and so does the last cell, on its first run and on every
later one, whether the reader's result was stored or not. (Keyed on what
the reader read, the check took ``x`` for up to date and the cell gave
``[9, 5]``; run again with nothing stored, ``[1, 5]``.) The same for a
setting on a module of the user's, edited and run again above its reader.

A setting below the reader is not this case: the reader keeps what it read
there, as a run from the top does.
"""

from __future__ import annotations

import os
import sys
import warnings

import pytest

from cash.notebook.upstream.replay import UpstreamRepairGap
from tests._cell_driver import run_cash_cell

VAR = f"CASH_UT_SET_ABOVE_{os.getpid()}"
SETUP = f"import os\nos.environ['{VAR}'] = '9'\ndef mode():\n    return int(os.environ['{VAR}'])"
SET = f"os.environ['{VAR}'] = '1'"
PUSH = "def push(items, x):\n    items.append(x)\n    return items"
CODE = "NOTEBOOK-SETTING-ABOVE"
OUT_OF_ORDER = (0, 2, 1, 3, 4)


@pytest.fixture(autouse=True)
def _no_var(monkeypatch):
    monkeypatch.delenv(VAR, raising=False)


def _run(magics, cells, order):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        for at in order:
            run_cash_cell(magics, cells[at], cells=cells)
    return [str(w.message) for w in caught if CODE in str(w.message)]


FLOORS = [pytest.param(3600.0, id="re-run"), pytest.param(0.0, id="stored")]


@pytest.mark.parametrize("floor", FLOORS)
@pytest.mark.parametrize(("last", "name"), [("x.append(5)", "x"), ("y = x + [5]", "y")])
def test_the_last_cell_gets_the_run_all_answer_and_says_so(cash_magics, cash_instance, mock_shell, floor, last, name):
    cash_instance.config.min_execution_time_to_cache_seconds = floor
    cells = [SETUP, SET, "x = [mode()]", PUSH, last]
    first = _run(cash_magics, cells, OUT_OF_ORDER)
    assert mock_shell.user_ns[name] == [1, 5]
    # Said as soon as the cell builds on the reader, in the re-run wording.
    assert len(first) == 1, first
    assert "'x = [mode()]' in cell 3" in first[0] and repr(VAR) in first[0] and "in cell 2" in first[0]
    assert "re-ran it" in first[0], first[0]
    # The same cell run again: the same answer, said once.
    for _ in range(2):
        assert _run(cash_magics, cells, [4]) == []
        assert mock_shell.user_ns[name] == [1, 5]


def test_run_all_in_order_is_quiet(cash_magics, mock_shell):
    cells = [SETUP, SET, "x = [mode()]", PUSH, "x.append(5)", "print(x)"]
    assert _run(cash_magics, cells, range(len(cells))) == []
    assert _run(cash_magics, cells, range(len(cells))) == []
    assert mock_shell.user_ns["x"] == [1, 5]


@pytest.mark.parametrize("floor", FLOORS)
def test_a_setting_below_the_reader_is_not_this_warning(cash_magics, cash_instance, mock_shell, floor):
    """Changed below the reader, the setting is read as a run from the top
    reads it: the reader keeps ``'9'``, re-run or not, and this warning does
    not apply. Nothing stored, the repair is refused (NOTEBOOK-REPAIR-GAP)
    rather than re-run the reader under the setting below it."""
    cash_instance.config.min_execution_time_to_cache_seconds = floor
    cells = [SETUP, "x = [mode()]", PUSH, SET, "x.append(5)"]
    found = _run(cash_magics, cells, range(len(cells)))
    assert mock_shell.user_ns["x"] == [9, 5]
    if floor:
        with pytest.raises(UpstreamRepairGap, match=VAR):
            found += _run(cash_magics, cells, [4])
        assert mock_shell.user_ns["x"] == [9, 5]
    else:
        found += _run(cash_magics, cells, [4])
        assert mock_shell.user_ns["x"] == [9, 5]
    assert found == []


def test_nothing_changed_is_quiet(cash_magics, cash_instance, mock_shell):
    cash_instance.config.min_execution_time_to_cache_seconds = 0.0
    cells = [SETUP, "zz = 1", "x = [mode()]", PUSH, "x.append(5)"]
    assert _run(cash_magics, cells, OUT_OF_ORDER) == []
    assert _run(cash_magics, cells, [4]) == []


MODULE = "lib_setting_above"


@pytest.fixture
def lib_module(tmp_path, monkeypatch):
    (tmp_path / f"{MODULE}.py").write_text("K = 9\ndef k():\n    return K\n", encoding="utf-8")
    monkeypatch.syspath_prepend(str(tmp_path))
    sys.modules.pop(MODULE, None)
    yield
    sys.modules.pop(MODULE, None)


@pytest.mark.parametrize("floor", FLOORS)
def test_a_setting_on_a_module_edited_and_run_warns_too(cash_magics, cash_instance, mock_shell, lib_module, floor):
    """Run All, then edit the setting above the reader and run it: the
    reader read the old value, and is re-run on the new one, as Run All
    does, stored or not. (Run out of order instead, a cell that sets
    a module's data is a producer of the module, and the repair runs it
    before the reader.)"""
    cash_instance.config.min_execution_time_to_cache_seconds = floor
    cells = [f"import {MODULE} as lib", "lib.K = 1", "x = [lib.k()]", PUSH, "x.append(5)"]
    assert _run(cash_magics, cells, range(len(cells))) == []
    cells[1] = "lib.K = 3"
    assert _run(cash_magics, cells, [1]) == []
    found = _run(cash_magics, cells, [4])
    assert mock_shell.user_ns["x"] == [3, 5]
    assert len(found) == 1, found
    assert "'x = [lib.k()]' in cell 3" in found[0] and "'lib.K = 3' in cell 2" in found[0]
    assert "re-ran it" in found[0], found[0]
