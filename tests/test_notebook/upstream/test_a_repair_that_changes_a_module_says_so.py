"""A statement re-run above a cell to bring it up to date that changes one
of the user's modules says so (NOTEBOOK-REPAIR-MODULE).

``import lib``, ``a = lib.note(8)``, ``print(a)``, where ``note`` appends
to a list the module holds and returns its length. Run only the last cell:
cash runs ``a = lib.note(8)`` for it, and the module keeps the append, so a
Run All after it prints 2 where plain Python prints 1 (plain Jupyter prints
2 after a second Run All). The same with ``lib.FACTOR = 7`` above the
reader of ``a = lib.scale(8)``. The repair is kept; it is said.
"""

from __future__ import annotations

import sys
import warnings

import pytest

from tests._cell_driver import run_cash_cell

MODULE = "lib_repair_module"
LIB = "SEEN = []\nFACTOR = 2\ndef note(x):\n    SEEN.append(x)\n    return len(SEEN)\ndef scale(x):\n    return x * FACTOR\n"
CODE = "NOTEBOOK-REPAIR-MODULE"


@pytest.fixture(autouse=True)
def lib_module(tmp_path, monkeypatch):
    (tmp_path / f"{MODULE}.py").write_text(LIB, encoding="utf-8")
    monkeypatch.syspath_prepend(str(tmp_path))
    sys.modules.pop(MODULE, None)
    yield
    sys.modules.pop(MODULE, None)


def _run(magics, cells, order):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        for at in order:
            run_cash_cell(magics, cells[at], cells=cells)
    return [str(w.message) for w in caught if CODE in str(w.message)]


def test_a_call_that_changes_a_module_run_for_a_cell_alone_warns(cash_magics, mock_shell):
    cells = [f"import {MODULE} as lib", "a = lib.note(8)", "print(a)"]
    found = _run(cash_magics, cells, [2])
    assert mock_shell.user_ns["a"] == 1
    assert len(found) == 1, found
    assert "'a = lib.note(8)' in cell 2" in found[0]
    assert repr(MODULE) in found[0]
    assert "Run All" in found[0]


def test_a_setting_on_a_module_run_for_a_cell_alone_warns(cash_magics, mock_shell):
    cells = [f"import {MODULE} as lib", "a = lib.scale(8)", "lib.FACTOR = 7", "print(a)"]
    found = _run(cash_magics, cells, [3])
    assert any("'lib.FACTOR = 7' in cell 3" in text for text in found), found
    assert not any("lib.scale" in text for text in found), found


def test_run_all_in_order_is_quiet(cash_magics, mock_shell):
    cells = [f"import {MODULE} as lib", "a = lib.note(8)", "lib.FACTOR = 7", "print(a)"]
    assert _run(cash_magics, cells, range(len(cells))) == []
    assert mock_shell.user_ns["a"] == 1


def test_a_repair_that_changes_no_module_is_quiet(cash_magics, mock_shell):
    """The positive control's twin: the same repair, of a statement that
    only reads the module."""
    cells = [f"import {MODULE} as lib", "a = lib.scale(8)", "print(a)"]
    assert _run(cash_magics, cells, [2]) == []
    assert mock_shell.user_ns["a"] == 16
