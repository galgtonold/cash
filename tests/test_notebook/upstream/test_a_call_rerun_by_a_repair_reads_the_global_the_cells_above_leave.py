"""A call the upstream repair runs again reads each global its function reads
as the cells above the call leave it, not as a cell below bound it.

``RATE = 5`` beside ``def priced(x): return x * RATE``, ``d = priced(1)``,
a cell ``RATE = [1]``, then ``print(d)``. With ``RATE = 5`` edited to 8,
the last cell run alone must print 8, as Run All does. The repair ran
``def priced`` and ``d = priced(1)`` again but not ``RATE = 8``: the kernel's
``RATE`` has the lineage the whole notebook leaves it with, so it passed for
current, and ``d`` was ``[1]``. ``RATE = [1]`` runs again after, so the
cell below still reads ``[1]``.
"""

from __future__ import annotations

from tests._cell_driver import run_cash_cell

CELLS = ["RATE = 5\ndef priced(x):\n    return x * RATE", "d = priced(1)", "RATE = [1]", "print('got', d)"]


def test_the_edited_global_reaches_the_call(cash_magics, capsys):
    for cell in CELLS:
        run_cash_cell(cash_magics, cell, cells=CELLS)
    edited = [CELLS[0].replace("RATE = 5", "RATE = 8"), *CELLS[1:]]
    capsys.readouterr()

    run_cash_cell(cash_magics, edited[3], cells=edited)

    assert "got 8" in capsys.readouterr().out
    assert cash_magics.shell.user_ns["RATE"] == [1]


def test_a_global_read_directly_reaches_the_reader(cash_magics, capsys):
    """Positive control: the same shape with ``RATE`` named in the
    statement, which the repair already rebuilt in order."""
    cells = ["RATE = 5", "d = RATE * 1", "RATE = [1]", "print('got', d)"]
    for cell in cells:
        run_cash_cell(cash_magics, cell, cells=cells)
    edited = ["RATE = 8", *cells[1:]]
    capsys.readouterr()

    run_cash_cell(cash_magics, edited[3], cells=edited)

    assert "got 8" in capsys.readouterr().out
    assert cash_magics.shell.user_ns["RATE"] == [1]
