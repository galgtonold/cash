"""A ``functools.partial`` stored with the variable it holds is that
variable's object again after a restart, for a cell run alone.

``put = functools.partial(heapq.heappush, heap)``: after a restart, the
cell reading ``put`` and ``heap`` run alone restored ``put`` before
``heap``, with a copy of ``heap`` of its own, then ``heap`` as another
object. ``put(7)`` then pushed onto the copy, and ``heap`` never saw it,
where in plain Python the two names reach one list. Only when the
partial's statement is on disk: here every statement is (``%cash_persist
on``).
"""

import pytest

pytestmark = [pytest.mark.integration, pytest.mark.timeout(240), pytest.mark.fresh_kernel]

CELLS = [
    "import cash\n%cash_on\n%cash_persist on",
    "import functools\nimport heapq\nheap = [5]",
    "put = functools.partial(heapq.heappush, heap)",
    "out = (len(heap), put.func.__name__)",
]

#: Whether the partial holds ``heap`` itself, and a push through it reaches ``heap``.
STATE = "(put.args[0] is heap, (put(7), 7 in heap)[1])"
EXPECTED = "(True, True)"


def test_the_partial_holds_the_notebooks_object_after_a_restart(nb_runner):
    nb_runner.create_notebook(CELLS)
    nb_runner.start_kernel()
    nb_runner.run_all()
    assert nb_runner.peek("put.args[0] is heap") == "True"

    nb_runner.restart()
    nb_runner.run_cell(1)
    nb_runner.run_cell(4)

    assert "NOTEBOOK-REPAIR-GAP" not in nb_runner.get_output(4), nb_runner.get_output(4)
    assert nb_runner.peek(STATE) == EXPECTED
