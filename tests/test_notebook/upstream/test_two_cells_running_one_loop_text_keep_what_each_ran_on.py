"""Two cells running a loop of one text each keep the outcome of their own run.

The simulation takes a loop's output lineages from what the runtime
recorded when it last ran the loop on the same inputs
(``TrackingState.control_outcomes``). Filed by the loop's text alone, the
second cell's ``for row in n: row.append(len(row))`` replaced the first
one's record; the first copy was then simulated by its formula, which no
runtime lineage matches, and the check of a cell reading ``i``, built on
``n`` before both loops, took ``n`` for stale and re-ran ``i = rated(...)``.
That re-run read ``CFG['rate']`` as a cell below had set it: ``print(i)``
showed 36 where plain Python shows 12. Nothing above had changed.
"""

from __future__ import annotations

import pytest

from tests._cell_driver import run_cash_cell

LOOP = "for row in n:\n    row.append(len(row))"
CELLS = [
    "CFG = {'rate': 4}\ndef rated(x):\n    return x * CFG['rate']",
    "n = [[1], [2]]",
    "i = rated(sum(map(sum, n)))",
    LOOP,
    LOOP + "\n# the same loop again",
    "CFG['rate'] = i",
    "print(i)",
]


@pytest.fixture
def magics(cash_magics):
    cash_magics.cash_on("")
    cash_magics.badges.mode = "off"
    return cash_magics


def _plain(cells):
    ns: dict = {}
    for cell in cells:
        exec(cell, ns)
    return ns


def _run_all(m, cells):
    for cell in cells:
        run_cash_cell(m, cell, cells=cells)


def test_a_value_built_before_both_loops_is_not_computed_again(magics, capsys):
    _run_all(magics, CELLS)
    plain = _plain(CELLS)
    ns = magics.shell.user_ns
    assert ns["i"] == plain["i"] == 12
    assert capsys.readouterr().out.splitlines()[-1] == "12"
    assert ns["CFG"] == {"rate": 12}
    assert ns["n"] == plain["n"] == [[1, 1, 2], [2, 1, 2]]


def test_the_list_both_loops_fill_is_not_rebuilt(magics):
    """A cell reading the list, built from a name above, finds it as both
    loops left it: the object itself, not one the check rebuilt."""
    cells = ["k = 2", "n = [[1], [k]]", LOOP, LOOP + "\n# the same loop again", "print(n)"]
    _run_all(magics, cells[:-1])
    n = magics.shell.user_ns["n"]
    run_cash_cell(magics, cells[-1], cells=cells)
    assert magics.shell.user_ns["n"] is n
    assert n == _plain(cells)["n"] == [[1, 1, 2], [2, 1, 2]]


def test_with_one_loop_cell_the_value_was_already_right(magics):
    """Control: the second copy of the loop is what it takes."""
    cells = [*CELLS[:4], *CELLS[5:]]
    _run_all(magics, cells)
    assert magics.shell.user_ns["i"] == _plain(cells)["i"] == 12
