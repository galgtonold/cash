"""A cell run alone in a fresh kernel first runs the calls above it of a
bound method kept under a name, as Restart and Run All does.

``bag = [1]`` and ``put = bag.append``, ``put(3)``, then ``print(bag)``:
Run All prints ``[1, 3]``. Run alone, the last cell had cash leave
``put(3)`` out, since its text names only ``put``, and printed ``[1]``.
Likewise a method of the notebook's own class kept as ``f = s.up``.
"""

import pytest

pytestmark = [pytest.mark.integration, pytest.mark.upstream, pytest.mark.timeout(180), pytest.mark.fresh_kernel]

CASES = {
    "a_list_append": (["bag = [1]\nput = bag.append", "put(3)"], "print('R', bag)", "R [1, 3]"),
    "a_method_of_the_notebooks_class": (
        [
            "class S:\n    def __init__(self):\n        self.xs = [1]\n"
            "    def up(self):\n        self.xs.append(3)\ns = S()\nf = s.up",
            "f()",
        ],
        "print('R', s.xs)",
        "R [1, 3]",
    ),
}


@pytest.mark.parametrize("case", sorted(CASES))
def test_the_last_cell_run_alone_prints_what_run_all_prints(nb_runner, case):
    above, reader, expected = CASES[case]
    cells = ["import cash\n%cash_on", *above, reader]
    nb_runner.create_notebook(cells)
    nb_runner.start_kernel()

    nb_runner.run_cell(len(cells))

    output = nb_runner.get_output(len(cells))
    assert expected in output, nb_runner.get_raw_output(len(cells))
    assert "NOTEBOOK-REPAIR-GAP" not in output, nb_runner.get_raw_output(len(cells))
