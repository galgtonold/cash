"""A cell run alone in a fresh kernel runs first the calls above it that
change what it reads, as Restart and Run All does.

``@functools.lru_cache`` on ``def memo(x): return x + BASE`` with ``BASE =
6``, then ``a = memo(2)``, ``BASE = 1``, ``b = memo(2)`` and ``print(b)``:
Run All prints 8, the answer ``a``'s call left in the memo. Run alone in a
fresh kernel, the last cell had cash leave ``a = memo(2)`` out, since
nothing reads ``a``, and printed 3. The same with ``a = next(stream)``
above ``b = next(stream)`` on ``iter(range(5, 40))`` (5 for 6).
"""

import pytest

pytestmark = [pytest.mark.integration, pytest.mark.upstream, pytest.mark.timeout(180), pytest.mark.fresh_kernel]

CASES = {
    "an_lru_cache_call_above_a_rebinding_of_its_global": (
        [
            "import functools\nBASE = 6\n@functools.lru_cache\ndef memo(x):\n    return x + BASE",
            "a = memo(2)",
            "BASE = 1",
            "b = memo(2)",
        ],
        "print('R', b)",
        "R 8",
    ),
    "a_draw_from_an_iterator_above": (
        ["stream = iter(range(5, 40))", "a = next(stream)", "b = next(stream)"],
        "print('R', b)",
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
