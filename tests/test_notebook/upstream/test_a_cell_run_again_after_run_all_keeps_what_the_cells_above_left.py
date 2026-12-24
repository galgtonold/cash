"""A cell run again after Run All gets the values the cells above left,
not values rebuilt from a change the cell itself or one below it made.

``KEPT.append(x)`` in ``keep``, ``l = [1]``, then ``t = [keep(l)]`` and
``f = [keep(l), sum(l)]`` in one cell, and a last cell ``g = f``, a loop
changing ``l`` in place and ``print(g)``. ``KEPT`` holds ``l``, so the
loop moved ``KEPT`` on with ``l``; run again, the last cell's check took
``KEPT``, last written above, for an unsaved edit there and rebuilt
everything that read it: ``f = [keep(l), sum(l)]`` ran again on a
``KEPT`` rebuilt without ``t = [keep(l)]`` and printed ``[1, 1]`` where
plain Python prints ``[2, 1]``.

``box = Box(rated(3))``, with ``rated`` reading ``CFG['tags']``, then
``box.add(3)`` and ``print(box.n)``, then ``CFG['tags'].append(4)`` in the
last cell. Run again, the print cell's check rebuilt ``box`` for its own
``box.add(3)``, and ``rated`` read the list the last cell had grown: 14
where plain Python prints 13. No re-run gives what a run from the top
gives there, so the repair is refused (``NOTEBOOK-REPAIR-GAP``) and the
cell runs on the values in memory.

Each statement takes under a millisecond, below the store floor, which is
pinned out of reach so that a stall on a busy machine cannot store one and
turn the repair into a restore.
"""

import pytest

from cash.notebook.upstream.replay import UpstreamRepairGap
from tests._cell_driver import run_cash_cell

KEPT_TWICE = [
    "KEPT = []\ndef keep(x):\n    KEPT.append(x)\n    return len(KEPT)",
    "l = [1]",
    "t = [keep(l)]\nf = [keep(l), sum(l)]",
    "g = f\nfor i, v in enumerate(l):\n    l[i] = v + 1\nu = repr(g)",
]

BOX = [
    "CFG = {'rate': 4, 'tags': [1]}\ndef rated(x):\n    return x * CFG['rate'] + len(CFG['tags'])",
    "class Box:\n"
    "    def __init__(self, n):\n"
    "        self.n = n\n"
    "        self.items = [1]\n"
    "    def add(self, x):\n"
    "        self.items.append(x)\n"
    "box = Box(rated(3))",
    "box.add(3)\nu = box.n",
    "CFG['tags'].append(4)",
]


@pytest.fixture(autouse=True)
def _nothing_stored(cash_instance):
    """No statement gets an entry, however long a stall makes it measure."""
    cash_instance.config.min_execution_time_to_cache_seconds = 3600.0


def _run_all(magics, cells):
    for cell in cells:
        run_cash_cell(magics, cell, cells=cells)


def test_a_loop_changing_a_list_a_global_holds_does_not_rebuild_what_called_the_function(cash_magics, mock_shell):
    _run_all(cash_magics, KEPT_TWICE)
    ns = mock_shell.user_ns
    assert ns["u"] == "[2, 1]"
    run_cash_cell(cash_magics, KEPT_TWICE[3], cells=KEPT_TWICE)
    assert ns["u"] == "[2, 1]"
    assert ns["f"] == [2, 1]
    assert ns["t"] == [1]
    assert len(ns["KEPT"]) == 2
    assert ns["KEPT"][0] is ns["l"]


def test_without_the_loop_the_cell_run_again_prints_the_same(cash_magics, mock_shell):
    """The positive control: nothing below changes ``l``, and the cell run
    again prints what plain Python prints."""
    cells = [*KEPT_TWICE[:3], "g = f\nu = repr(g)"]
    _run_all(cash_magics, cells)
    run_cash_cell(cash_magics, cells[3], cells=cells)
    assert mock_shell.user_ns["u"] == "[2, 1]"


def test_a_rebuild_whose_function_reads_a_global_a_cell_below_changed_is_refused(cash_magics, mock_shell):
    _run_all(cash_magics, BOX)
    ns = mock_shell.user_ns
    assert ns["u"] == 13
    with pytest.raises(UpstreamRepairGap, match="CFG"):
        run_cash_cell(cash_magics, BOX[2], cells=BOX)
    # Nothing re-ran: ``box`` is what the cells left in memory.
    assert ns["box"].n == 13
    assert ns["box"].items == [1, 3]


def test_without_the_change_below_the_box_is_rebuilt_as_the_cells_above_leave_it(cash_magics, mock_shell):
    """The positive control: nothing below changes ``CFG``, so the repair
    rebuilds ``box`` and the cell gives what a run from the top gives."""
    cells = [*BOX[:3], "zz = 0"]
    _run_all(cash_magics, cells)
    run_cash_cell(cash_magics, cells[2], cells=cells)
    assert mock_shell.user_ns["u"] == 13


def test_a_change_below_to_a_part_the_function_does_not_read_lets_the_box_be_rebuilt(cash_magics, mock_shell):
    """``CFG['other'].append(4)`` below, and ``rated`` reads only ``rate``
    and ``tags``: a rebuild reads what a run from the top reads there."""
    cells = [
        "CFG = {'rate': 4, 'tags': [1], 'other': []}\ndef rated(x):\n    return x * CFG['rate'] + len(CFG['tags'])",
        BOX[1],
        BOX[2],
        "CFG['other'].append(4)",
    ]
    _run_all(cash_magics, cells)
    run_cash_cell(cash_magics, cells[2], cells=cells)
    assert mock_shell.user_ns["u"] == 13
