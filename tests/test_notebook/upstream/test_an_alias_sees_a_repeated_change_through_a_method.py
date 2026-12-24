"""An alias of an attribute follows a change made twice through a method.

``l = box.items``, then two cells ``box.add(0)`` (which appends to
``box.items``). On a first run the second cell's statement has the text
of the first, so cash took it for that statement run again on its own
output and rebuilt ``box`` from the top before running it. The rebuilt
``box`` holds a new list, so ``l``, bound to the old one, missed the
second append: plain Python prints ``[1, 0, 0] [1, 0, 0]``. The same
held when the alias was taken through a second name for ``box`` (``b2 =
box; l = b2.items``): the change moved ``b2`` too, and the object's tag
then held ``b2``'s lineage, not ``box``'s.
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


SECOND_NAME = [BOX, "b2 = box\nl = b2.items", "box.add(0)", "box.add(0)\nprint(box.items, l)"]


def test_an_alias_taken_through_a_second_name_sees_both_changes(cash_magics, capsys):
    ids = [f"c{n}" for n in range(len(SECOND_NAME))]

    for n, cell in enumerate(SECOND_NAME):
        run_cash_cell(cash_magics, cell, cells=SECOND_NAME, cell_ids=ids, cell_id=ids[n])

    assert "[1, 0, 0] [1, 0, 0]" in capsys.readouterr().out
    ns = cash_magics.shell.user_ns
    assert ns["l"] is ns["box"].items
    assert ns["b2"] is ns["box"]


def test_a_rerun_with_a_second_name_still_starts_from_the_cells_above(cash_magics, capsys):
    ids = [f"c{n}" for n in range(len(SECOND_NAME))]
    for n, cell in enumerate(SECOND_NAME):
        run_cash_cell(cash_magics, cell, cells=SECOND_NAME, cell_ids=ids, cell_id=ids[n])
    capsys.readouterr()

    run_cash_cell(cash_magics, SECOND_NAME[3], cells=SECOND_NAME, cell_ids=ids, cell_id=ids[3])

    assert cash_magics.shell.user_ns["box"].items == [1, 0, 0]
