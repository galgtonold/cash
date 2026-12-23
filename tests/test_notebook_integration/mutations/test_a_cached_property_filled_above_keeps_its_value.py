"""A ``functools.cached_property`` filled in one cell keeps its value when a
cell below changes the object in place, as in a plain kernel.

``lazy = Lazy([1])``, ``print({lazy.total})``, ``lazy.items.append(6)``,
``print([lazy.total])``: a plain kernel prints ``{10}`` and ``[10]``. On the
first Run All cash printed ``[16]``: reading the property stored its answer
on the object, the check before the append took that for the append's own
earlier run, and rebuilt ``lazy`` without it.
"""

import pytest

pytestmark = [pytest.mark.integration, pytest.mark.timeout(240)]

LAZY = (
    "import functools\n"
    "class Lazy:\n"
    "    def __init__(self, items):\n"
    "        self.items = items\n"
    "    @functools.cached_property\n"
    "    def total(self):\n"
    "        return sum(self.items) + 9\n"
    "lazy = Lazy([1])"
)


def test_the_filled_value_survives_the_change_below(nb_runner):
    nb_runner.create_notebook([LAZY, "print({lazy.total})", "lazy.items.append(6)", "print([lazy.total])"])
    nb_runner.start_kernel()
    for _ in range(2):
        nb_runner.run_all()
        assert "{10}" in nb_runner.get_output(2), nb_runner.get_raw_output(2)
        assert "[10]" in nb_runner.get_output(4), nb_runner.get_raw_output(4)
        assert nb_runner.peek("lazy.items") == "[1, 6]"
