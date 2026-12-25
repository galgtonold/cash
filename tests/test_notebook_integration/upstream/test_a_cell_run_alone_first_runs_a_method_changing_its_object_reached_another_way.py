"""A cell run alone first runs the calls above it of a method that changes
its own object, reached another way than ``obj.method()``, as Restart and
Run All does: a bound method kept under a name whose value is kept (``f =
s.take``, ``a = f()``), a ``functools.partial`` of a function changing what
it is handed, a method of an item (``r = rs[0].up()``) and one changing its
object through ``super()``.

Run alone in a fresh kernel, and alone again after a restart with the cache
holding the cells above (the method slow enough to be stored): each printed
what the object held before the call above.
"""

import pytest

pytestmark = [pytest.mark.integration, pytest.mark.upstream, pytest.mark.timeout(240), pytest.mark.fresh_kernel]

_CLASS = (
    "import time\n"
    "class S:\n"
    "    def __init__(self):\n"
    "        self.xs = [1, 2, 3]\n"
    "    def take(self):\n"
    "        time.sleep(0.2)\n"
    "        return self.xs.pop(0)\n"
    "    def up(self):\n"
    "        time.sleep(0.2)\n"
    "        self.xs.append(4)\n"
    "        return 0\n"
    "class C(S):\n"
    "    def up(self):\n"
    "        super().up()\n"
    "        return 0\n"
)

CASES = {
    "a_bound_method_kept_under_a_name": ([_CLASS + "s = S()", "f = s.take", "a = f()"], "print('R', f())", "R 2"),
    "a_partial": (
        [
            "import functools\ndef push(l, x):\n    l.append(x)\nbag = [1]",
            "put = functools.partial(push, bag)",
            "put(3)",
        ],
        "print('R', bag)",
        "R [1, 3]",
    ),
    "a_method_of_an_item": ([_CLASS + "s = S()\nrs = [s]", "r = rs[0].up()"], "print('R', rs[0].xs)", "R [1, 2, 3, 4]"),
    "a_method_changing_its_object_through_super": (
        [_CLASS + "s = C()", "r = s.up()"],
        "print('R', s.xs)",
        "R [1, 2, 3, 4]",
    ),
}


@pytest.mark.parametrize("case", sorted(CASES))
def test_the_last_cell_run_alone_prints_what_run_all_prints(nb_runner, case):
    above, reader, expected = CASES[case]
    cells = ["import cash\n%cash_on", *above, reader]
    nb_runner.create_notebook(cells)
    nb_runner.start_kernel()

    nb_runner.run_cell(len(cells))
    fresh = nb_runner.get_output(len(cells))
    nb_runner.run_all()
    run_all = nb_runner.get_output(len(cells))
    nb_runner.restart()
    nb_runner.run_cell(1)
    nb_runner.run_cell(len(cells))
    restarted = nb_runner.get_output(len(cells))

    for output in (fresh, run_all, restarted):
        assert expected in output, (fresh, run_all, restarted)
        assert "NOTEBOOK-REPAIR-GAP" not in output, output
