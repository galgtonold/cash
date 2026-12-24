"""A cell run alone first leaves out a call above it that changes a module
and that nothing the cell needs reads, so a Run All after it prints what
plain Python prints.

``box = Box(lib.note(1))`` and ``b = 1`` in one cell, ``box.items.append(b)``,
``s = {b}``, then ``print(box.n)``, where ``note`` appends to a list the
module holds and returns its length. Running ``s = {b}`` alone ran
``lib.note`` too, as what ``box.items.append(b)`` reads should ``b`` turn out
a stream; Run All then ran it again and printed 2, plain Python 1.
"""

import pytest

pytestmark = [pytest.mark.integration, pytest.mark.upstream, pytest.mark.timeout(180), pytest.mark.fresh_kernel]

LIB = 'CONFIG = {"seen": []}\ndef note(x):\n    CONFIG["seen"].append(x)\n    return len(CONFIG["seen"])\n'


def test_a_cell_run_alone_then_run_all_prints_what_plain_python_prints(nb_runner):
    (nb_runner.work_dir / "lib_note_single.py").write_text(LIB, encoding="utf-8")
    cells = [
        "import cash\n%cash_on",
        "class Box:\n    def __init__(self, n):\n        self.n = n\n        self.items = [1]\nimport lib_note_single as lib",
        "box = Box(lib.note(1))\nb = 1",
        "box.items.append(b)",
        "s = {b}",
        "print('N', box.n)",
    ]
    nb_runner.create_notebook(cells)
    nb_runner.start_kernel()

    nb_runner.run_cell(5)
    assert nb_runner.peek("lib.CONFIG['seen']") == "[]", nb_runner.get_raw_output(5)
    nb_runner.run_all()

    output = nb_runner.get_output(6)
    assert "N 1" in output, nb_runner.get_raw_output(6)
    assert "NOTEBOOK-REPAIR-GAP" not in output, nb_runner.get_raw_output(6)
