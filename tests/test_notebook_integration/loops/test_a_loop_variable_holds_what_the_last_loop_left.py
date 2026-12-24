"""A loop variable holds what the last loop binding it left, after a repair too.

A cell's check that runs ``for row in n2`` again to rebuild ``n2`` binds
``row`` to a row of ``n2``. When ``for row in n6`` in a cell below that one
walks the same items as before, a run from the top leaves ``row`` on a row
of ``n6``, and so does cash now. Nothing prints ``row``, so only the
kernel's state shows it.

The random program had the same ``n2`` loop in two cells, which after one
Run All re-ran both loops for the cell reading ``n2``.
"""

import pytest

pytestmark = [pytest.mark.loops, pytest.mark.upstream, pytest.mark.timeout(120)]

CELLS = [
    "i1 = len(dict(dict(dict(dict({'k1': 7, 'k2': 2})))))\nn2 = [[1][:2], [v * 2 for v in list(list([i1, i1]))]]",
    "def upto(n):\n    for i in [1]:\n        yield i * 1",
    "for row in n2:\n    row.append(len(row))",
    "for row in n2:\n    row.append(len(row))\ni4 = len(dict(dict({'k1': i1, 'k2': i1})))",
    "def pure(x, y=6):\n    return x * 9 + y",
    "n6 = [list(upto(i4)), list(upto(i1))]",
    "i8 = i1 + 1",
    "for row in n6:\n    row.append(1)",
    "print(i4, i8, n2)",
]


def _plain() -> dict:
    ns: dict = {}
    for cell in CELLS:
        exec(cell, ns)
    return ns


def test_the_loop_variable_holds_the_last_loops_item_after_run_all(nb_runner):
    plain = _plain()
    nb_runner.create_notebook(CELLS)
    nb_runner.start_kernel()
    nb_runner.run_all()
    assert f"{plain['i4']} {plain['i8']} {plain['n2']}" in nb_runner.get_output(9)
    assert nb_runner.peek("row") == repr(plain["row"]) == "[1, 1]"
    assert nb_runner.peek("row is n6[-1]") == "True"
    assert nb_runner.peek("n2") == repr(plain["n2"])


EDITED = [
    "i1 = 2",
    "n2 = [[i1]]",
    "for row in n2:\n    row.append(0)",
    "n6 = [[1]]",
    "for row in n6:\n    row.append(1)",
    "print(n2)",
]


def test_an_edit_above_leaves_the_loop_variable_of_the_cell_below_it(nb_runner):
    """Edited, ``i1 = 3`` makes the check of ``print(n2)`` run ``for row in
    n2`` again, which binds ``row``; ``for row in n6`` below it walks the
    same row as before, so ``row`` is put back on it, as a run from the top
    leaves it."""
    nb_runner.create_notebook(EDITED)
    nb_runner.start_kernel()
    nb_runner.run_all()
    nb_runner.set_cell_source(1, "i1 = 3")
    nb_runner.run_cells([1, 6])
    plain: dict = {}
    for cell in ["i1 = 3", *EDITED[1:]]:
        exec(cell, plain)
    assert repr(plain["n2"]) in nb_runner.get_output(6)
    assert nb_runner.peek("row") == repr(plain["row"]) == "[1, 1]"
    assert nb_runner.peek("row is n6[-1]") == "True"
