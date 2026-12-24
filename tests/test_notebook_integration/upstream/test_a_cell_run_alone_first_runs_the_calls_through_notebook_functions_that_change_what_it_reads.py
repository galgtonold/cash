"""A cell run alone in a fresh kernel first runs the calls above it that
change what it reads inside a function, method or lambda the notebook
defines, as Restart and Run All does.

``import lib`` and ``def f(x): return lib.note(x)`` in one cell, ``a =
f(8)``, ``b = f(1)``, then ``print(b)``, where ``note`` appends to a list
the module holds: Run All prints 2. Run alone, the last cell had cash leave
``a = f(8)`` out, since nothing reads ``a`` and its text does not name
``lib``, and printed 1. The same through a method of a class the notebook
defines and through a lambda. And ``a = [next(stream) for _ in range(k)]``
below ``k = 2`` ran without ``k``: a NameError where Run All prints 2.
Likewise ``a = outer(2)``, ``outer`` calling an ``lru_cache`` function
that reads ``BASE`` (3 for 8), and ``a = take()``, ``take`` calling
``next(stream)`` (5 for 6).
"""

import pytest

pytestmark = [pytest.mark.integration, pytest.mark.upstream, pytest.mark.timeout(180), pytest.mark.fresh_kernel]

LIB = 'CONFIG = {"seen": []}\ndef note(x):\n    CONFIG["seen"].append(x)\n    return len(CONFIG["seen"])\n'

CASES = {
    "a_call_of_a_notebook_function": (
        ["import lib_note_through as lib\ndef f(x):\n    return lib.note(x)", "a = f(8)", "b = f(1)"],
        "print('R', b)",
        "R 2",
    ),
    "a_call_of_a_method_of_a_notebook_class": (
        [
            "import lib_note_through as lib\nclass Noter:\n    def add(self, x):\n        return lib.note(x)",
            "n = Noter()",
            "a = n.add(8)",
            "b = lib.note(1)",
        ],
        "print('R', b)",
        "R 2",
    ),
    "a_call_of_a_lambda": (
        ["import lib_note_through as lib\ng = lambda x: lib.note(x)", "a = g(8)", "b = lib.note(1)"],
        "print('R', b)",
        "R 2",
    ),
    "a_call_of_a_function_calling_a_memo": (
        [
            "import functools\nBASE = 6\n@functools.lru_cache\ndef memo(x):\n    return x + BASE",
            "def outer(x):\n    return memo(x) * 10",
            "a = outer(2)",
            "BASE = 1",
            "b = memo(2)",
        ],
        "print('R', b)",
        "R 8",
    ),
    "a_call_of_a_function_drawing_from_a_stream": (
        ["stream = iter(range(5, 40))\ndef take():\n    return next(stream)", "a = take()", "b = take()"],
        "print('R', b)",
        "R 6",
    ),
    "a_draw_that_reads_another_name": (
        ["stream = iter(range(10))", "k = 2", "a = [next(stream) for _ in range(k)]"],
        "print('R', next(stream))",
        "R 2",
    ),
}


@pytest.mark.parametrize("case", sorted(CASES))
def test_the_last_cell_run_alone_prints_what_run_all_prints(nb_runner, case):
    above, reader, expected = CASES[case]
    (nb_runner.work_dir / "lib_note_through.py").write_text(LIB, encoding="utf-8")
    cells = ["import cash\n%cash_on", *above, reader]
    nb_runner.create_notebook(cells)
    nb_runner.start_kernel()

    nb_runner.run_cell(len(cells))

    output = nb_runner.get_output(len(cells))
    assert expected in output, nb_runner.get_raw_output(len(cells))
    assert "NOTEBOOK-REPAIR-GAP" not in output, nb_runner.get_raw_output(len(cells))
