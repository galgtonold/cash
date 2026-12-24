"""Run All keeps an alias of an attribute through a change made twice by a
method.

``l = box.items``, then two cells ``box.add(0)``. The second's statement
has the text of the first, so its first run was taken for that statement
run again on its own output, and ``box`` was rebuilt from the top: a new
object with a new list, so ``l`` missed the second append (``[1, 0, 0]
[1, 0]`` where plain Python prints ``[1, 0, 0] [1, 0, 0]``). An alias
taken through a second name (``b2 = box; l = b2.items``) missed it the
same way.
"""

import pytest

pytestmark = [pytest.mark.integration, pytest.mark.mutations, pytest.mark.timeout(180)]

BOX = (
    "class Box:\n"
    "    def __init__(self):\n"
    "        self.items = [1]\n"
    "    def add(self, x):\n"
    "        self.items.append(x)\n"
    "box = Box()"
)


def test_the_alias_sees_both_changes(nb_runner):
    cells = ["import cash\n%cash_on", BOX, "l = box.items", "box.add(0)", "box.add(0)\nprint(box.items, l)"]
    nb_runner.create_notebook(cells)
    nb_runner.start_kernel()

    nb_runner.run_all()

    assert "[1, 0, 0] [1, 0, 0]" in nb_runner.get_output(5), nb_runner.get_raw_output(5)
    assert nb_runner.peek("l is box.items") == "True"


def test_an_alias_taken_through_a_second_name_sees_both_changes(nb_runner):
    cells = ["import cash\n%cash_on", BOX, "b2 = box\nl = b2.items", "box.add(0)", "box.add(0)\nprint(box.items, l)"]
    nb_runner.create_notebook(cells)
    nb_runner.start_kernel()

    nb_runner.run_all()

    assert "[1, 0, 0] [1, 0, 0]" in nb_runner.get_output(5), nb_runner.get_raw_output(5)
    assert nb_runner.peek("l is box.items and b2 is box") == "True"
