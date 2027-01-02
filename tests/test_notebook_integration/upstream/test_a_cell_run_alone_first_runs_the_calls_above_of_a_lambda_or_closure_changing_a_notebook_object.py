"""A cell run alone first runs the calls above it of a lambda or a closure
that change a notebook object, as Restart and Run All does.

``bag = [1]``, ``put = lambda x: bag.append(x)``, ``put(3)``, then
``print(bag)``: Run All prints ``[1, 3]``. Run alone in a fresh kernel, or
after a restart, the last cell had cash leave ``put(3)`` out, since its
text names only ``put``, and printed ``[1]``. Likewise ``put = mk(bag)``
with ``mk`` returning a lambda or a nested ``def`` that changes what it was
handed. With every statement stored, a Run All after a restart served
``put(3)`` as a call that changes nothing.
"""

import pytest

pytestmark = [pytest.mark.integration, pytest.mark.upstream, pytest.mark.timeout(180), pytest.mark.fresh_kernel]

#: Every statement stored, however quick.
STORE_ALL = (
    "import cash\ncash.configure(call_cost_floor_seconds=0.0, min_execution_time_to_cache_seconds=0.0)\n%cash_on"
)

CASES = {
    "a_lambda": ["bag = [1]", "put = lambda x: bag.append(x)", "put(3)"],
    "a_lambda_a_factory_returned": [
        "bag = [1]",
        "def mk(b):\n    return lambda x: b.append(x)",
        "put = mk(bag)",
        "put(3)",
    ],
    "a_nested_def_handing_its_cell_on": [
        "bag = [1]",
        "def grow(b, x):\n    b.append(x)\ndef mk(b):\n    def inner(x):\n        grow(b, x)\n    return inner",
        "put = mk(bag)",
        "put(3)",
    ],
}
READER = "print('R', bag)"
EXPECTED = "R [1, 3]"


def _check(nb_runner, cell: int) -> None:
    output = nb_runner.get_output(cell)
    assert EXPECTED in output, nb_runner.get_raw_output(cell)
    assert "NOTEBOOK-REPAIR-GAP" not in output, nb_runner.get_raw_output(cell)


@pytest.mark.parametrize("case", sorted(CASES))
def test_the_last_cell_run_alone_prints_what_run_all_prints(nb_runner, case):
    cells = ["import cash\n%cash_on", *CASES[case], READER]
    nb_runner.create_notebook(cells)
    nb_runner.start_kernel()

    nb_runner.run_cell(len(cells))

    _check(nb_runner, len(cells))


@pytest.mark.parametrize("case", sorted(CASES))
def test_stored_the_last_cell_prints_what_run_all_prints_after_a_restart(nb_runner, case):
    cells = [STORE_ALL, *CASES[case], READER]
    nb_runner.create_notebook(cells)
    nb_runner.start_kernel()
    nb_runner.run_all()
    _check(nb_runner, len(cells))

    nb_runner.restart()
    nb_runner.run_cell(1)
    nb_runner.run_cell(len(cells))
    _check(nb_runner, len(cells))

    nb_runner.restart()
    nb_runner.run_all()
    _check(nb_runner, len(cells))
