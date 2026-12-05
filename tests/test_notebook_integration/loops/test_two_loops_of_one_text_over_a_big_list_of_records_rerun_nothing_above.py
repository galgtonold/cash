"""Two loops of one text over a big list of records re-run nothing above.

``for p in points: total += p.x`` over 200,000 records, then a tuple over
the same records, a change through ``p``, and the same loop again (a
comment apart). The share check of the first loop is told at C speed that
each record is held by the list alone, so it finds ``p`` shares with
``points`` only; the second finds the tuple too and gives up, linking
``total`` as well. The edges were recorded by the loop's text, so the
simulation of the first loop took the second's: ``p.x = 4343`` moved
``total`` there and not at run time, and every Run All re-ran all eight
statements above the last cell. A structure's edges are now read where the
lineages it read match, as its outcome is.

The first loop is marked ``@cash:persist``, which gives its share check
1 s (`SHARE_CHECK_PERSIST_FLOOR_S`) in place of 0.1 s. The check costs
0.08 to 0.15 s of CPU on Linux (two heap scans for what holds ``p`` on
Python 3.14, more in a kernel reused by other tests), past the 0.1 s it
would have; on Windows under ``-n 3`` it ran out. The mark sits on the
line above the ``for``: ``persist`` is statement-scoped, and above the
cell's first line it marked ``total = 0`` alone, so the loop kept 0.1 s.
The second loop is not marked: its check, which also finds the tuple,
costs over 2 s, so it gives up at 0.1 s. Under a 1 s budget it would end
either way, by where the budget checks fall.
"""

import ast

import pytest

from cash.analysis.annotations import get_statement_annotations

pytestmark = [pytest.mark.integration, pytest.mark.loops, pytest.mark.timeout(600)]

CELLS = [
    "%cash_badge print\nclass P:\n    def __init__(s, i):\n        s.x = i\npoints = [P(i) for i in range(200000)]",
    "total = 0\n# @cash:persist\nfor p in points:\n    total += p.x",
    "tp = tuple(points)",
    "p = tp[150000]",
    "p.x = 4343",
    "total = 0\nfor p in points:\n    total += p.x  # 2",
    "n = len(points)",
]


def test_the_last_cell_reruns_nothing_above(nb_runner):
    nb_runner.create_notebook(CELLS)
    nb_runner.start_kernel()
    outputs = []
    for _ in range(3):
        nb_runner.run_all()
        outputs.append(nb_runner.get_raw_output(7))
    nb_runner.restart()
    for _ in range(2):
        nb_runner.run_all()
        outputs.append(nb_runner.get_raw_output(7))
    assert not [out for out in outputs if "Upstream" in out], outputs
    assert nb_runner.peek("total") == str(sum(range(200000)) - 150000 + 4343)


def test_the_first_loop_is_checked_within_its_budget(nb_runner):
    """What the test above stands on, in a kernel: the first loop's share
    check ends with the holder it found, not with its budget run out, and
    the second loop's gives up."""
    nb_runner.create_notebook(CELLS)
    nb_runner.start_kernel()
    nb_runner.run_all()
    raw = nb_runner.get_raw_output(2)
    assert "holds an object another variable or container also holds" in raw, raw
    assert "would take longer" not in raw, raw
    assert "would take longer than 0.1s" in nb_runner.get_raw_output(6), nb_runner.get_raw_output(6)


def test_the_persist_mark_reaches_the_first_loop_only():
    """The budgets the test above relies on: 1 s for the first loop, its
    mark read for the ``for`` statement and not for ``total = 0``, and
    0.1 s for the second."""
    marked = {}
    for cell in (CELLS[1], CELLS[5]):
        for node in ast.parse(cell).body:
            marked[(cell, ast.unparse(node).splitlines()[0])] = get_statement_annotations(cell, node).persist
    assert marked == {
        (CELLS[1], "total = 0"): False,
        (CELLS[1], "for p in points:"): True,
        (CELLS[5], "total = 0"): False,
        (CELLS[5], "for p in points:"): False,
    }
