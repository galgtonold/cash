"""An alias of an attribute follows a change made twice through a method.

``l = box.items``, then two cells ``box.add(0)`` (which appends to
``box.items``). On a first run the second cell's statement has the text
of the first, so cash took it for that statement run again on its own
output and rebuilt ``box`` from the top before running it. The rebuilt
``box`` holds a new list, so ``l``, bound to the old one, missed the
second append: plain Python prints ``[1, 0, 0] [1, 0, 0]``.
"""

from __future__ import annotations

from tests._cell_driver import run_cash_cell

BOX = (
    "class Box:\n"
    "    def __init__(self):\n"
    "        self.items = [1]\n"
    "    def add(self, x):\n"
    "        self.items.append(x)\n"
    "box = Box()"
)
CELLS = [BOX, "l = box.items", "box.add(0)", "box.add(0)\nprint(box.items, l)"]


def test_the_alias_sees_both_changes(cash_magics, capsys):
    ids = [f"c{n}" for n in range(len(CELLS))]

    for n, cell in enumerate(CELLS):
        run_cash_cell(cash_magics, cell, cells=CELLS, cell_ids=ids, cell_id=ids[n])

    assert "[1, 0, 0] [1, 0, 0]" in capsys.readouterr().out
    ns = cash_magics.shell.user_ns
    assert ns["l"] is ns["box"].items


def test_a_rerun_of_the_second_cell_still_starts_from_the_cells_above(cash_magics, capsys):
    ids = [f"c{n}" for n in range(len(CELLS))]
    for n, cell in enumerate(CELLS):
        run_cash_cell(cash_magics, cell, cells=CELLS, cell_ids=ids, cell_id=ids[n])
    capsys.readouterr()

    run_cash_cell(cash_magics, CELLS[3], cells=CELLS, cell_ids=ids, cell_id=ids[3])

    assert cash_magics.shell.user_ns["box"].items == [1, 0, 0]
