"""A ``functools.cached_property`` filled by a read slow enough to be
stored keeps its value across Run All, as in a plain kernel.

``lazy = Lazy([1])``, ``print({lazy.total})``, ``lazy.items.append(6)``,
``print([lazy.total])``: a plain kernel prints ``{10}`` and ``[10]`` on
every Run All. Once the read took longer than the store floor (a slow
property, or a quick one on a loaded machine) the second Run All served
it without filling ``total`` on the ``lazy`` made again above it, and the
last cell printed ``[16]``.
"""

import pytest

pytestmark = [pytest.mark.integration, pytest.mark.timeout(240)]

LAZY = (
    "import functools, time\n"
    "class Lazy:\n"
    "    def __init__(self, items):\n"
    "        self.items = items\n"
    "    @functools.cached_property\n"
    "    def total(self):\n"
    "        time.sleep(0.2)\n"
    "        return sum(self.items) + 9\n"
    "lazy = Lazy([1])"
)


def test_the_filled_value_survives_every_run_all(nb_runner):
    nb_runner.create_notebook([LAZY, "print({lazy.total})", "lazy.items.append(6)", "print([lazy.total])"])
    nb_runner.start_kernel()
    for _ in range(3):
        nb_runner.run_all()
        assert "{10}" in nb_runner.get_output(2), nb_runner.get_raw_output(2)
        assert "[10]" in nb_runner.get_output(4), nb_runner.get_raw_output(4)
        assert nb_runner.peek("lazy.items") == "[1, 6]"
