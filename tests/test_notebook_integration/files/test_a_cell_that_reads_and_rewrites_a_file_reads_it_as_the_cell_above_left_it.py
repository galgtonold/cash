"""A cell that reads a file, appends its length to a list from the cell
above and writes the file again, run a second time after Run All, prints
what a run from the top prints.

The re-run rebuilds the list from the cell above, and the read ran on the
file the cell's own last write had left: ``[2, 5]`` where plain Python,
after a Restart and Run All, prints ``[2, 1]``.
"""

import pytest

pytestmark = [pytest.mark.integration, pytest.mark.timeout(180)]

CELLS = [
    "import cash\n%cash_on",
    "l = [2]\nwith open('o.txt', 'w') as f:\n    f.write('5')",
    "i = len(open('o.txt').read())\nl.append(i)\nn = open('o.txt', 'w').write('abcde')\nprint(l)",
]

HELPER_CELLS = [
    "import cash\n%cash_on",
    "i1 = 1\nl2 = [v * 2 for v in [r['v'] for r in [dict(r) for r in [{'v': i1}, {'v': i1}]]]]",
    "def save(items):\n    with open('out.txt', 'w') as fh:\n        fh.write('\\n'.join(map(str, items)))\nsave([5])",
    "i1 = len(open('out.txt').read())\nfor i in [1]:\n    l2.append(i * i1)\ni5 = save(l2)\nprint(l2)",
]


def test_the_cell_run_again_prints_what_a_run_from_the_top_prints(nb_runner):
    nb_runner.create_notebook(CELLS)
    nb_runner.start_kernel()
    nb_runner.run_all()
    assert nb_runner.get_output(3).strip() == "[2, 1]", nb_runner.get_raw_output(3)

    nb_runner.run_cells([3])

    assert nb_runner.get_output(3).strip() == "[2, 1]", nb_runner.get_raw_output(3)
    assert nb_runner.peek("open('o.txt').read()") == "'abcde'"


def test_a_write_through_a_helper_is_read_as_the_cell_above_left_it(nb_runner):
    nb_runner.create_notebook(HELPER_CELLS)
    nb_runner.start_kernel()
    nb_runner.run_all()
    assert nb_runner.get_output(4).strip() == "[2, 2, 1]", nb_runner.get_raw_output(4)

    nb_runner.run_cells([4])

    assert nb_runner.get_output(4).strip() == "[2, 2, 1]", nb_runner.get_raw_output(4)
