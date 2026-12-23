"""A cell run alone in a fresh kernel calls a function with the globals the
cells above it leave, as Restart and Run All does.

``K = 3`` beside ``def scaled(x): return x * K``, ``K = 6`` in the next
cell, then ``print(scaled(2))``: Run All prints 12. Run alone in a fresh
kernel, cash brought the cells above up to date and printed 6: it rebuilt
the ``K`` the function reads from the ``K = 3`` beside the ``def``, where a
function reads its globals when it is called. The same with
``@functools.lru_cache`` on the function, called in the cell run or in a
cell above it.
"""

import pytest

pytestmark = [pytest.mark.integration, pytest.mark.upstream, pytest.mark.timeout(180), pytest.mark.fresh_kernel]

LRU = "import functools\nBASE = 2\n@functools.lru_cache(maxsize=3)\ndef memo(x):\n    return x + BASE"

CASES = {
    "a_global_set_again_below_its_function": (
        ["K = 3\ndef scaled(x):\n    return x * K", "K = 6"],
        "print('R', scaled(2))",
        "R 12",
    ),
    "an_lru_cache_function_called_in_a_cell_above": (
        [LRU, "BASE = 5\ni3 = memo(1)"],
        "print('R', i3)",
        "R 6",
    ),
    "an_lru_cache_function_called_in_the_cell_run": (
        [LRU, "BASE = 5"],
        "print('R', memo(1))",
        "R 6",
    ),
}


@pytest.mark.parametrize("case", sorted(CASES))
def test_the_last_cell_run_alone_prints_what_run_all_prints(nb_runner, case):
    above, reader, expected = CASES[case]
    cells = ["import cash\n%cash_on", *above, reader]
    nb_runner.create_notebook(cells)
    nb_runner.start_kernel()

    nb_runner.run_cell(len(cells))

    assert expected in nb_runner.get_output(len(cells)), nb_runner.get_raw_output(len(cells))
