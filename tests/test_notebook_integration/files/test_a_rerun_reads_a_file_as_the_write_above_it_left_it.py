"""Running the last cell again after Run All reads a file above it as the
write above the read left it.

``l`` holds the length of a file a cell above wrote, and a cell below the
read writes the file again. Run again, the last cell (``l.append(9)``,
``print(sum(l))``) rebuilds ``l`` from the cells above; the read ran on the
file the write below had left, and the cell printed 13 where plain Python,
after a Restart and Run All, prints 15.
"""

import pytest

pytestmark = [pytest.mark.integration, pytest.mark.timeout(180)]

CELLS = [
    "import cash\n%cash_on",
    "with open('o.txt', 'w') as f:\n    f.write('abcd')",
    "l = [len(open('o.txt').read()), 2]",
    "n = [open('o.txt', 'w').write('xy'), [l]]",
    "l.append(9)\ni = sum(l)\nprint(i)",
]


def test_the_last_cell_run_again_prints_what_a_run_from_the_top_prints(nb_runner):
    nb_runner.create_notebook(CELLS)
    nb_runner.start_kernel()
    nb_runner.run_all()
    assert nb_runner.get_output(5).strip() == "15", nb_runner.get_raw_output(5)

    nb_runner.run_cells([5])

    assert nb_runner.get_output(5).strip() == "15", nb_runner.get_raw_output(5)
    assert nb_runner.peek("l") == "[4, 2, 9]"
    assert nb_runner.peek("open('o.txt').read()") == "'xy'"
