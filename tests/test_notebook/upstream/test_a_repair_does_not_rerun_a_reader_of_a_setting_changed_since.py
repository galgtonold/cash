"""A repair does not re-run a statement that reads an environment variable
a statement below it has changed since it ran.

``os.environ['M'] = '9'`` with ``def mode(): return
int(os.environ['M'])``, ``i = mode() + 1``, ``def push(items, x)`` (it
appends to ``items``), ``os.environ['M'] = '1'``, then ``l =
push(list(push([1], i)), 5)``: Run All, then the last cell alone. Every
plain run has ``i == 10`` there. The last cell hands ``i`` to ``push``,
which changes its argument, so its check rebuilt ``i`` as the cells above
leave it, by running ``i = mode() + 1`` again: that read the ``'1'`` the
cell below had set, and the cell printed ``[1, 2, 5]``.

The simulation keys such a statement with what it read when it ran, as a
run from the top reads it. A re-run reads the value the notebook left, so no
re-run gives what the simulation took it for: the repair is refused, and
the cell runs as written (``NOTEBOOK-REPAIR-GAP``), on the values in memory.

A re-run is the repair only for a statement with no entry. Each of these
takes under a millisecond, below the store floor, but on a busy machine a
stall can make one measure tens of milliseconds and be stored; the check
then restores it, or answers the last cell from its own entry, and nothing
re-runs. So the floor is pinned out of reach here, and the stored case has
its own test below.
"""

import os

import pytest

from cash.notebook.upstream.replay import UpstreamRepairGap
from tests._cell_driver import run_cash_cell

VAR = f"CASH_UT_LATER_RUN_{os.getpid()}"
SETUP = f"import os\nos.environ['{VAR}'] = '9'\ndef mode():\n    return int(os.environ['{VAR}'])"
PUSH = "def push(items, x):\n    items.append(x)\n    return items"
SET_BELOW = f"os.environ['{VAR}'] = '1'"


@pytest.fixture(autouse=True)
def _no_var(monkeypatch):
    monkeypatch.delenv(VAR, raising=False)


@pytest.fixture(autouse=True)
def _nothing_stored(cash_instance):
    """No statement gets an entry, however long a stall makes it measure,
    so a repair has to re-run the reader."""
    cash_instance.config.min_execution_time_to_cache_seconds = 3600.0


def _run_all(magics, cells):
    for cell in cells:
        run_cash_cell(magics, cell, cells=cells)


CASES = [
    ("i = mode() + 1", "l = push(list(push([1], i)), 5)", "i", 10),
    ("x = [mode()]", "x.append(5)", "x", [9, 5]),
    ("x = [mode()]", "push(x, 5)", "x", [9, 5]),
]


@pytest.mark.parametrize(("reader", "last", "name", "kept"), CASES)
def test_the_reader_is_not_run_again_under_the_setting_below(cash_magics, mock_shell, reader, last, name, kept):
    cells = [SETUP, reader, PUSH, SET_BELOW, last]
    _run_all(cash_magics, cells)
    assert mock_shell.user_ns[name] == kept
    with pytest.raises(UpstreamRepairGap, match=VAR):
        run_cash_cell(cash_magics, last, cells=cells)
    # Nothing re-ran: the reader's value is what the cells above left.
    assert mock_shell.user_ns[name] == kept


@pytest.mark.parametrize(("reader", "last", "name", "kept"), CASES)
def test_a_stored_reader_is_restored_as_it_read(cash_magics, cash_instance, mock_shell, reader, last, name, kept):
    """Stored (as a stall can make a cheap statement on a busy machine),
    nothing re-runs: the cell is answered from the entries, which hold what
    the reader read when it ran, as a run from the top reads it there."""
    cash_instance.config.min_execution_time_to_cache_seconds = 0.0
    cells = [SETUP, reader, PUSH, SET_BELOW, last]
    _run_all(cash_magics, cells)
    run_cash_cell(cash_magics, last, cells=cells)
    assert mock_shell.user_ns[name] == kept


def test_without_the_setting_below_the_reader_is_run_again(cash_magics, mock_shell):
    """The positive control: the same cells with nothing below the reader
    changing what it reads rebuild ``x`` as before."""
    cells = [SETUP, "x = [mode()]", PUSH, "zz = 1", "x.append(5)"]
    _run_all(cash_magics, cells)
    run_cash_cell(cash_magics, cells[-1], cells=cells)
    assert mock_shell.user_ns["x"] == [9, 5]


def test_a_setting_made_above_the_reader_lets_it_run_again(cash_magics, mock_shell):
    """Set by a cell above the reader that ran after it (as an edited
    setting run again does): the value a re-run reads is the one a run from
    the top reads there, so the repair runs and rebuilds ``x`` with it, on
    the first run of the last cell and on the next."""
    cells = [SETUP, SET_BELOW, "x = [mode()]", PUSH, "x.append(5)"]
    for at in (0, 2, 1, 3, 4):
        run_cash_cell(cash_magics, cells[at], cells=cells)
    assert mock_shell.user_ns["x"] == [1, 5]
    run_cash_cell(cash_magics, cells[-1], cells=cells)
    assert mock_shell.user_ns["x"] == [1, 5]
