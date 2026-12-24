"""A repair puts back a loop target that a later cell above the one being run bound.

``for row in n2: ...`` run again to bring ``n2`` up to date binds ``row``
to a row of ``n2``. When a cell between it and the cell being run has a
``for row in n6: ...`` of its own over the same items as before, a run from
the top leaves ``row`` on a row of ``n6`` where the cell starts, and plain
Jupyter does too: the live binding is put back
(``UpstreamChecker._keep_live_bindings``). When what that loop walks has
changed, its live binding is not what a run from the top gives, and it is
not put back.
"""

from __future__ import annotations

import pytest

from cash.notebook.upstream.checker import UpstreamChecker
from tests._cell_driver import run_cash_cell

#: A loop over ``n2``, then a loop over ``n6`` that leaves ``row`` on a row
#: of ``n6``, then a cell reading ``n2``.
CELLS = [
    "i1 = 2",
    "n2 = [[i1]]",
    "for row in n2:\n    row.append(0)",
    "n6 = [[1]]",
    "for row in n6:\n    row.append(1)",
    "print(n2)",
]
#: The same loop over ``n2`` in a second cell, as the random program had it.
TWICE = [*CELLS[:3], "for row in n2:\n    row.append(0)\n# the same loop again", *CELLS[3:]]


@pytest.fixture
def magics(cash_magics):
    cash_magics.cash_on("")
    cash_magics.badges.mode = "off"
    return cash_magics


def _run(m, cells, *idx):
    for i in idx or range(len(cells)):
        run_cash_cell(m, cells[i], cells=cells)


def _plain(cells):
    ns: dict = {}
    for cell in cells:
        exec(cell, ns)
    return ns


def _edit_and_run_last(m, cells):
    """Run every cell, then edit ``i1`` and run the last cell: its check
    re-runs the cells that build ``n2``."""
    _run(m, cells)
    assert m.shell.user_ns["row"] == _plain(cells)["row"]
    edited = ["i1 = 3", *cells[1:]]
    _run(m, edited, 0, len(edited) - 1)
    return edited


@pytest.mark.parametrize("cells", [CELLS, TWICE], ids=["one n2 loop", "two n2 loops"])
def test_an_edit_above_leaves_the_loop_target_of_the_cell_below_it(magics, cells):
    edited = _edit_and_run_last(magics, cells)
    ns = magics.shell.user_ns
    plain = _plain(edited)
    assert ns["n2"] == plain["n2"]
    assert ns["row"] == plain["row"] == [1, 1]
    assert ns["row"] is ns["n6"][-1]


def test_without_the_put_back_the_repair_leaves_the_loop_target_from_above(magics, monkeypatch):
    """Guard for the test above: without the put-back the repair's ``row``
    stays, so that test is what proves it."""
    monkeypatch.setattr(UpstreamChecker, "_keep_live_bindings", lambda self, *a, **k: None)
    _edit_and_run_last(magics, CELLS)
    ns = magics.shell.user_ns
    assert ns["row"] == [3, 0]
    assert ns["row"] is ns["n2"][-1]


def test_a_run_of_every_cell_leaves_the_loop_target_of_the_last_loop(magics):
    _run(magics, TWICE)
    ns = magics.shell.user_ns
    assert ns["row"] == _plain(TWICE)["row"] == [1, 1]
    assert ns["row"] is ns["n6"][-1]
    assert ns["n2"] == [[2, 0, 0]]


def test_a_loop_target_whose_loop_walks_other_items_now_is_not_put_back(magics):
    """``n6`` is built from ``i1`` too: after the edit its loop walks another
    row, so the ``row`` it left before the edit is not what a run from the
    top has, and it is not put back."""
    cells = [*CELLS[:3], "n6 = [[i1]]", *CELLS[4:]]
    _run(magics, cells)
    stale = magics.shell.user_ns["row"]
    assert stale == _plain(cells)["row"] == [2, 1]
    edited = ["i1 = 3", *cells[1:]]
    _run(magics, edited, 0, len(edited) - 1)
    ns = magics.shell.user_ns
    assert ns["n2"] == _plain(edited)["n2"]
    assert ns["row"] is not stale
    assert ns["row"] != [2, 1]
