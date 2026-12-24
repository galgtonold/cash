"""A cell run again after Run All prints what plain Python prints, not a
value rebuilt from a change the cell itself or one below it made.

``keep`` appends its argument to ``KEPT``; ``t = [keep(l)]`` and ``f =
[keep(l), sum(l)]`` share a cell, and the last cell changes ``l`` in a loop
and prints ``f``. Run again, it printed ``[1, 1]``: the loop had moved
``KEPT``, which holds ``l``, and the check took that for an unsaved edit
above and ran ``f = ...`` again on a ``KEPT`` rebuilt without ``t``'s call.

``box = Box(rated(3))`` with ``rated`` reading ``CFG['tags']``, ``box.add(3)``
and ``print(box.n)`` below it, and ``CFG['tags'].append(4)`` in the last
cell. Run again, the print cell rebuilt ``box`` with the grown list and
printed 14. Now that repair is refused (``NOTEBOOK-REPAIR-GAP``) and the
cell prints 13, from the values in memory.
"""

import pytest

pytestmark = [pytest.mark.integration, pytest.mark.timeout(240)]


def test_a_loop_changing_a_list_a_global_holds_prints_the_value_built_above(nb_runner):
    cells = [
        "KEPT = []\ndef keep(x):\n    KEPT.append(x)\n    return len(KEPT)",
        "l = [1]",
        "t = [keep(l)]\nf = [keep(l), sum(l)]",
        "g = f\nfor i, v in enumerate(l):\n    l[i] = v + 1\nprint('G', g)",
    ]
    nb_runner.create_notebook(cells)
    nb_runner.start_kernel()
    nb_runner.run_all()
    assert "G [2, 1]" in nb_runner.get_output(4), nb_runner.get_raw_output(4)
    nb_runner.run_cell(4)
    assert "G [2, 1]" in nb_runner.get_output(4), nb_runner.get_raw_output(4)
    assert nb_runner.peek("(t, len(KEPT), KEPT[0] is l, KEPT[1] is l)") == "([1], 2, True, True)"


def test_an_object_built_by_a_function_reading_a_global_changed_below_keeps_its_value(nb_runner):
    cells = [
        "CFG = {'rate': 4, 'tags': [1]}\ndef rated(x):\n    return x * CFG['rate'] + len(CFG['tags'])",
        "class Box:\n"
        "    def __init__(self, n):\n"
        "        self.n = n\n"
        "        self.items = [1]\n"
        "    def add(self, x):\n"
        "        self.items.append(x)\n"
        "box = Box(rated(3))",
        "box.add(3)\nprint('N', box.n)",
        "CFG['tags'].append(4)",
    ]
    nb_runner.create_notebook(cells)
    nb_runner.start_kernel()
    nb_runner.run_all()
    assert "N 13" in nb_runner.get_output(3), nb_runner.get_raw_output(3)
    nb_runner.run_cell(3)
    assert "N 13" in nb_runner.get_output(3), nb_runner.get_raw_output(3)
    assert "NOTEBOOK-REPAIR-GAP" in nb_runner.get_raw_output(3), nb_runner.get_raw_output(3)[-600:]
    assert nb_runner.peek("box.items") == "[1, 3, 3]"
