"""Re-running a cell after a statement cash takes as changing every variable
gives what plain Python gives, in a real kernel.

``make(7).append(i)`` writes into what ``make(7)`` returns, which may be an
object a variable holds (NOTEBOOK-UNSEEN-WRITES). Each variable was taken as
changed by it, the ``1`` in ``i`` too: running its cell again ran ``i =
keep(7)`` above it again, and ``keep`` recorded its call twice. Re-run on the
way to another name, the statement was taken to make every variable afresh,
and ``push(l2, 5)`` below it appended its 5 a second time.
"""

import pytest

pytestmark = [pytest.mark.integration, pytest.mark.timeout(300)]


def test_the_cell_reading_an_int_runs_no_call_above_again(nb_runner):
    nb_runner.create_notebook(
        [
            "KEPT = []\ndef keep(x):\n    KEPT.append(x)\n    return len(KEPT)",
            "def make(n):\n    return [n]",
            "i = keep(7)",
            "r = [i]\nmake(7).append(i)\nprint(r)",
        ]
    )
    nb_runner.start_kernel()
    nb_runner.run_all()
    nb_runner.run_cell(4)
    nb_runner.run_cell(4)
    assert nb_runner.peek("KEPT") == "[7]"
    assert nb_runner.peek("r") == "[1]"


def test_a_change_in_place_below_the_unseen_write_is_made_once(nb_runner):
    nb_runner.create_notebook(
        [
            "l1 = []\nl2 = [9, 4, 8]",
            "def memo_list(n):\n    return [1]",
            "def push(items, x):\n    items.append(x)",
            "memo_list(9).append(4)",
            "push(l2, 5)",
            "push(l1, 9)\nl4 = l2",
        ]
    )
    nb_runner.start_kernel()
    nb_runner.run_all()
    nb_runner.run_cell(6)
    assert nb_runner.peek("l4") == "[9, 4, 8, 5]"
    assert nb_runner.peek("l2") == "[9, 4, 8, 5]"
