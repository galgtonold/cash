"""A cell run alone first runs the library calls above it that change what
they are handed, in a fresh kernel and after a restart, as Restart and Run
All does.

``import heapq``, ``heap = [5]``, ``heapq.heappush(heap, 3)``,
``print(sorted(heap))``: Run All prints ``[3, 5]``. Run alone in a fresh
kernel, the last cell printed ``[5]``: cash made ``heap`` again and left
the push out, as a library function was taken to leave its argument alone
until it had been seen running. The same through ``put =
functools.partial(heapq.heappush, heap)``, and after a restart.
"""

import pytest

pytestmark = [pytest.mark.integration, pytest.mark.upstream, pytest.mark.timeout(180), pytest.mark.fresh_kernel]

CASES = {
    "heappush": ["import heapq", "heap = [5]", "heapq.heappush(heap, 3)"],
    "heappush_through_a_partial": [
        "import heapq, functools",
        "heap = [5]",
        "put = functools.partial(heapq.heappush, heap)",
        "put(3)",
    ],
}

READER = "print('R', sorted(heap))"


@pytest.mark.parametrize("case", sorted(CASES))
def test_the_last_cell_run_alone_prints_what_run_all_prints(nb_runner, case):
    cells = ["import cash\n%cash_on", *CASES[case], READER]
    nb_runner.create_notebook(cells)
    nb_runner.start_kernel()

    nb_runner.run_cell(len(cells))
    assert "R [3, 5]" in nb_runner.get_output(len(cells)), nb_runner.get_raw_output(len(cells))

    nb_runner.run_all()
    nb_runner.restart()
    nb_runner.run_cell(1)  # %cash_on in the new kernel
    nb_runner.run_cell(len(cells))

    assert "R [3, 5]" in nb_runner.get_output(len(cells)), nb_runner.get_raw_output(len(cells))
