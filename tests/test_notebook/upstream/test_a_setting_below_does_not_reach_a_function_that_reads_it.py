"""An environment variable a cell below sets does not reach a statement
above that reads it through a function of the notebook.

``os.environ['MODE'] = '2'`` and ``def mode(): return
int(os.environ['MODE'])`` in one cell, ``l3 = [mode()]``,
``os.environ['MODE'] = '6'``, ``print(l3)``: on the first Run All a plain
kernel prints ``[2]``, and cash printed ``[6]``. Before the last cell the
upstream check ran ``l3 = [mode()]`` again under the new setting.

The statement's own key took the value it read from the record, as the
runtime saw it. The function's identity, which every key naming ``mode``
folds once its body reads a global (``int`` here), read the environment
the ``def`` reads live, so in the simulation,
where the environment holds what the whole notebook left, ``mode`` was
another function and ``l3`` missed. The identity now folds the value the
``def``'s key folded. A read written in the statement itself
(``l3 = [os.environ['MODE']]``) was right all along.
"""

import os

import pytest

from tests._cell_driver import run_cash_cell

VAR = f"CASH_UT_HELPER_MODE_{os.getpid()}"
SETUP = f"import os\nos.environ['{VAR}'] = '2'\ndef mode():\n    return int(os.environ['{VAR}'])"


def _set(value):
    return f"os.environ['{VAR}'] = str({value})"


CASES = {
    "list": ([SETUP, "l3 = [mode()]", _set(6), "y = l3"], [2]),
    "int": ([SETUP, "i3 = mode()", _set(6), "y = i3"], 2),
    "appended": ([SETUP, "l3 = [mode()]", _set(6), "n = []\nn.append(l3)", "y = (l3, n)"], ([2], [[2]])),
    "read_twice": ([SETUP, "l3 = [mode()]", _set(3), "l4 = [mode()]", _set(6), "y = (l3, l4)"], ([2], [3])),
}


@pytest.fixture(autouse=True)
def _no_var(monkeypatch):
    monkeypatch.delenv(VAR, raising=False)


def _run_all(magics, cells):
    for cell in cells:
        run_cash_cell(magics, cell, cells=cells)


@pytest.mark.parametrize("case", sorted(CASES))
def test_every_run_all_gives_what_a_plain_run_gives(cash_magics, mock_shell, case):
    cells, expected = CASES[case]
    for _ in range(3):
        _run_all(cash_magics, cells)
        assert mock_shell.user_ns["y"] == expected


def test_running_the_last_cell_again_keeps_the_value(cash_magics, mock_shell):
    cells, expected = CASES["list"]
    _run_all(cash_magics, cells)
    run_cash_cell(cash_magics, cells[-1], cells=cells)
    assert mock_shell.user_ns["y"] == expected


def test_a_change_from_outside_the_cells_still_reaches_the_function(cash_magics, mock_shell):
    """Set by a statement no cell holds (a console, the shell): the reader
    runs again with the new value, as before."""
    cells, _expected = CASES["list"]
    _run_all(cash_magics, cells)
    run_cash_cell(cash_magics, f"os.environ['{VAR}'] = '9'", cells=cells)
    run_cash_cell(cash_magics, cells[-1], cells=cells)
    assert mock_shell.user_ns["y"] == [9]


def test_an_edit_of_the_setting_above_still_reaches_the_function(cash_magics, mock_shell):
    cells, _expected = CASES["list"]
    _run_all(cash_magics, cells)
    edited = [SETUP.replace("= '2'", "= '4'"), *cells[1:]]
    _run_all(cash_magics, edited)
    assert mock_shell.user_ns["y"] == [4]
