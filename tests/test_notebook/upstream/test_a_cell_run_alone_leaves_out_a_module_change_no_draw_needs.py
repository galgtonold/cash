"""A cell run alone leaves out a statement above it that changes a module
when only a draw that turns out none would have read what it makes.

``box = Box(lib.note(1))`` and ``b = 1`` in one cell, ``box.items.append(b)``
below, then ``s = {b}``. Run alone first, ``s = {b}`` needs ``b`` only, but
cash took ``box.items.append(b)`` for a draw from ``b`` should ``b`` turn
out a stream, and ran what it reads first, before ``b`` was made: so
``lib.note`` ran. Run All then ran it again, and ``print(box.n)`` showed 2
where plain Python shows 1. The statement that changes the module now waits
for the draw's answer, as a run of the cell alone left it out before; one
that turns out to need it is refused (``NOTEBOOK-REPAIR-GAP``) rather than
run without it.
"""

from __future__ import annotations

import sys

import pytest

from cash.notebook.upstream.replay import UpstreamRepairGap
from tests._cell_driver import run_cash_cell

MODULE = "lib_note_single"
LIB = 'CONFIG = {"seen": []}\ndef note(x):\n    CONFIG["seen"].append(x)\n    return len(CONFIG["seen"])\n'
BOX = f"class Box:\n    def __init__(self, n):\n        self.n = n\n        self.items = [1]\nimport {MODULE} as lib"


@pytest.fixture
def lib_module(tmp_path, monkeypatch):
    (tmp_path / f"{MODULE}.py").write_text(LIB, encoding="utf-8")
    monkeypatch.syspath_prepend(str(tmp_path))
    sys.modules.pop(MODULE, None)
    yield
    sys.modules.pop(MODULE, None)


def _seen() -> list:
    return sys.modules[MODULE].CONFIG["seen"] if MODULE in sys.modules else []


def test_a_cell_run_alone_then_run_all_gives_what_plain_python_gives(cash_magics, lib_module):
    cells = [BOX, "box = Box(lib.note(1))\nb = 1", "box.items.append(b)", "s = {b}", "out = box.n"]

    run_cash_cell(cash_magics, cells[3], cells=cells)
    assert cash_magics.shell.user_ns["s"] == {1}
    assert _seen() == []
    for cell in cells:
        run_cash_cell(cash_magics, cell, cells=cells)

    assert cash_magics.shell.user_ns["out"] == 1
    assert _seen() == [1]


def test_a_draw_that_turns_out_one_without_the_module_change_is_refused(cash_magics, lib_module):
    cells = [BOX, "box = Box(lib.note(1))\nb = iter(range(5))", "box.items.append(next(b))", "out = next(b)"]

    with pytest.raises(UpstreamRepairGap, match="box = Box"):
        run_cash_cell(cash_magics, cells[3], cells=cells)

    assert _seen() == []


def test_a_draw_s_input_that_changes_no_module_still_runs_before_the_answer(cash_magics):
    """Positive control: ``k = 3`` above the stream is made, as before."""
    cells = ["k = 3", "stream = iter(range(10))", "a = [next(stream) for _ in range(k)]", "out = next(stream)"]

    run_cash_cell(cash_magics, cells[3], cells=cells)

    assert cash_magics.shell.user_ns["out"] == 3
