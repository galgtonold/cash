"""A cell run alone in a fresh kernel runs first the calls above it that
change what it reads, as Restart and Run All does.

``@functools.lru_cache`` on ``def memo(x): return x + BASE`` with ``BASE =
6``, then ``a = memo(2)``, ``BASE = 1``, ``b = memo(2)`` and ``print(b)``:
Run All prints 8, the answer ``a``'s call left in the memo. Run alone in a
fresh kernel, the last cell had cash leave ``a = memo(2)`` out, since
nothing reads ``a``, and printed 3. The same with ``a = next(stream)``
above ``b = next(stream)`` on ``iter(range(5, 40))`` (5 for 6), and with
``a = lib.note(8)`` above ``b = lib.note(1)`` on a module of the user's
whose ``note`` appends to a list it holds (1 for 2).
"""

import pytest

pytestmark = [pytest.mark.integration, pytest.mark.upstream, pytest.mark.timeout(180), pytest.mark.fresh_kernel]

LIB = 'CONFIG = {"seen": []}\ndef note(x):\n    CONFIG["seen"].append(x)\n    return len(CONFIG["seen"])\n'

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
    "a_call_above_changing_a_module": (
        ["import lib_note_alone as lib", "a = lib.note(8)", "b = lib.note(1)"],
        "print('R', b)",
        "R 2",
    ),
}


@pytest.mark.parametrize("case", sorted(CASES))
def test_the_last_cell_run_alone_prints_what_run_all_prints(nb_runner, case):
    above, reader, expected = CASES[case]
    (nb_runner.work_dir / "lib_note_alone.py").write_text(LIB, encoding="utf-8")
    cells = ["import cash\n%cash_on", *above, reader]
    nb_runner.create_notebook(cells)
    nb_runner.start_kernel()

    nb_runner.run_cell(len(cells))

    assert expected in nb_runner.get_output(len(cells)), nb_runner.get_raw_output(len(cells))
