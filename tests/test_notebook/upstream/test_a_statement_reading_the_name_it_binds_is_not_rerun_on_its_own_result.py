"""A statement that reads the name it binds is not re-run on its own result.

``l = [1]``, ``def f(n): return [n, n + 5]``, ``f(5).append(4)``, ``l =
f(sum(l))``, a cell reading ``open`` and ``print(l)``: a plain kernel prints
``[1, 6]``. On the first Run All cash printed ``[7, 12]``.

``f(5).append(4)`` changes an object no name in its text holds
(``NOTEBOOK-UNSEEN-WRITES``), so every variable is taken as changed by it,
and so was the ``open`` IPython puts in the namespace. No cell binds that
``open``, so the next cell's check dropped it, and the cell reading it had
it rebuilt: ``f(5).append(4)`` again and, after it, ``l = f(sum(l))``. That
one ran on the ``l`` it had bound itself, since the append it followed
does not bind ``l``, and ``l = [1]`` stayed out of the plan.

IPython's own ``open`` is no variable of the notebook now, and a re-run
statement that changes a name in place takes it as an input: it gets the
version the cells above give, not one a later statement made.
"""

import IPython.core.interactiveshell as ipython_shell

from tests._cell_driver import run_cash_cell

CELLS = [
    "l = [1]",
    "def f(n):\n    return [n, n + 5]",
    "f(5).append(4)",
    "l = f(sum(l))",
    "def load(name):\n    with open(name) as fh:\n        return 1",
    "print(l)",
]


def _run_all(magics):
    for cell in CELLS:
        run_cash_cell(magics, cell, cells=CELLS)


def test_the_first_run_all_prints_what_a_plain_kernel_prints(cash_magics, mock_shell, capsys):
    # What a kernel holds: IPython binds its own ``open`` in the namespace.
    mock_shell.user_ns["open"] = ipython_shell._modified_open
    _run_all(cash_magics)
    assert mock_shell.user_ns["l"] == [1, 6]
    assert "[1, 6]" in capsys.readouterr().out
    assert mock_shell.user_ns["open"] is ipython_shell._modified_open


def test_a_name_no_cell_binds_brings_back_the_cells_above_in_order(cash_magics, mock_shell):
    """The plan, not only the ``open`` case, keeps the value right: a name
    put in the namespace outside any cell (an IPython startup file's) is
    taken as changed by the append too, and the cell reading it has the
    append re-run. ``l = f(sum(l))`` after it then starts from ``l = [1]``:
    the append only changes ``l`` in place, so it does not stand in for
    the statement that binds it."""
    mock_shell.user_ns["helper"] = len
    cells = [*CELLS[:4], "def load(name):\n    return helper(name)", CELLS[-1]]
    for cell in cells:
        run_cash_cell(cash_magics, cell, cells=cells)
    assert mock_shell.user_ns["l"] == [1, 6]


def test_a_cell_rerun_after_the_run_reads_what_the_cells_above_leave(cash_magics, mock_shell):
    """Run again, the cell reading ``l`` sees the ``[1, 6]`` a run from the
    top gives it."""
    mock_shell.user_ns["open"] = ipython_shell._modified_open
    _run_all(cash_magics)
    run_cash_cell(cash_magics, CELLS[-1], cells=CELLS)
    assert mock_shell.user_ns["l"] == [1, 6]
