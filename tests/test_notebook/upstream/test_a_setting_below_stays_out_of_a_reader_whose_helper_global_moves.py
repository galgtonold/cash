"""An environment variable a cell below sets does not reach a statement
above that reads it, also when a function the statement calls reads a
global that a cell below changes.

``os.environ['M'] = '5'`` with ``def mode(): return int(os.environ['M'])``,
``C = {'r': 9, 't': [1]}`` with ``def rated(x): return x * C['r']``, then
``a = mode() + rated(5)``, then ``C['t'].append(1)`` and
``os.environ['M'] = '2'``, then ``print(a)``: on the first Run All a plain
kernel prints 50, and cash printed 47. Before the last cell the upstream
check ran ``a = mode() + rated(5)`` again under the new setting.

The simulation takes the environment a statement read from the runtime's
record when a cell of the notebook changed it, and finds the record by the
rest of the statement's key. That rest held the lineages of the globals the
called functions read (``C``), which the simulation takes as the kernel
holds them now: moved on by the append below. It found no record, keyed
the reader with the environment as the whole notebook left it, and the
reader looked stale. The record is now found by the key less those globals.
The same with a callee that changes its own global (``K.append(x)``).
"""

import os

import pytest

from tests._cell_driver import run_cash_cell

VAR = f"CASH_UT_HELPER_GLOBAL_{os.getpid()}"


def _set(value):
    return f"os.environ['{VAR}'] = '{value}'"


MODE = f"{_set(5)}\ndef mode():\n    return int(os.environ['{VAR}'])"
RATED = "C = {'r': 9, 't': [1]}\ndef rated(x):\n    return x * C['r']"
CHANGED_BELOW = ["import os", MODE, RATED, "a = mode() + rated(5)", f"C['t'].append(1)\n{_set(2)}", "y = a"]
KEEP = "K = []\ndef keep(x):\n    K.append(x)\n    return 1"
CHANGED_BY_ITSELF = [
    "import os",
    _set(2),
    KEEP,
    f"s = [keep(5), int(os.environ['{VAR}'])]",
    _set(5),
    "y = (list(K), s)",
]


@pytest.fixture(autouse=True)
def _no_var(monkeypatch):
    monkeypatch.delenv(VAR, raising=False)


def _run_all(magics, cells):
    for cell in cells:
        run_cash_cell(magics, cell, cells=cells)


def test_a_global_a_cell_below_changes(cash_magics, mock_shell):
    for _ in range(3):
        _run_all(cash_magics, CHANGED_BELOW)
        assert mock_shell.user_ns["y"] == 50


def test_a_global_the_callee_changes_itself(cash_magics, mock_shell):
    _run_all(cash_magics, CHANGED_BY_ITSELF)
    assert mock_shell.user_ns["y"] == ([5], [1, 2])


def test_an_edit_of_the_global_above_still_reaches_the_reader(cash_magics, mock_shell):
    _run_all(cash_magics, CHANGED_BELOW)
    edited = [*CHANGED_BELOW[:2], RATED.replace("'r': 9", "'r': 10"), *CHANGED_BELOW[3:]]
    _run_all(cash_magics, edited)
    assert mock_shell.user_ns["y"] == 55


def test_a_change_from_outside_the_cells_still_reaches_the_reader(cash_magics, mock_shell):
    """Set by a statement no cell holds (a console, the shell): the reader
    runs again with the new value, as before."""
    _run_all(cash_magics, CHANGED_BELOW)
    run_cash_cell(cash_magics, _set(9), cells=CHANGED_BELOW)
    run_cash_cell(cash_magics, CHANGED_BELOW[-1], cells=CHANGED_BELOW)
    assert mock_shell.user_ns["y"] == 54
