"""A statement that reads the name it binds runs once on a Run All.

``l = f(sum(l))`` below ``f(5).append(4)``, which cash takes as changing
every variable (``NOTEBOOK-UNSEEN-WRITES``), and a cell reading ``open``:
the first Run All printed ``[7, 12]``, ``l = f(sum(l))`` run a second time
on its own result, where a plain kernel prints ``[1, 6]``.
"""

import textwrap

import pytest

pytestmark = [pytest.mark.timeout(90)]

CELLS = [
    "l = [1]",
    textwrap.dedent("""\
        def f(n):
            return [n, n + 5]
    """),
    "f(5).append(4)",
    "l = f(sum(l))",
    textwrap.dedent("""\
        def load(name):
            with open(name) as fh:
                return 1
    """),
    "print(l)",
]


def test_the_first_run_all_prints_what_a_plain_kernel_prints(nb_runner):
    nb_runner.create_notebook(CELLS)
    nb_runner.start_kernel()
    nb_runner.run_all()
    assert "[1, 6]" in nb_runner.get_output(6), nb_runner.get_output(6)
    assert nb_runner.peek("l") == "[1, 6]"
    assert "NOTEBOOK-UNSEEN-WRITES" in nb_runner.get_raw_output(3)


def test_the_cell_rerun_after_the_run_all_still_prints_it(nb_runner):
    nb_runner.create_notebook(CELLS)
    nb_runner.start_kernel()
    nb_runner.run_all()
    nb_runner.run_cell(6)
    assert "[1, 6]" in nb_runner.get_output(6), nb_runner.get_output(6)
    assert nb_runner.peek("l") == "[1, 6]"
